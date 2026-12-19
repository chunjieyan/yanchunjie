"""Extended Suite I (Part B) Post-Hoc Diagnostics, Statistical Engine & Robust Cost Profiler.

Generates five brand-new Extended Suite I-B publication CSVs under ``<runs-root>/rev3_results/``:
  1. ext2_28pair_idcanon_vs_lbsp.csv        — Full 28-pair (7 backbones x 4 datasets x 3 seeds)
                                                 LBSP-Mean vs ID-Canon vs Control with HKSJ,
                                                 per-dataset, backbone-level, and dataset-clustered meta!
  2. ext2_robust_cost_profile.csv           — Strictly single-process (WORKERS=1), 5x interleaved
                                                 paired trials with GPU-vectorized seen_mask,
                                                 reporting mean +/- SD and median [IQR] for train & infer.
  3. ext2_onlineretail_basket_and_wbt.csv   — Online Retail full next-invoice Basket Recall@10/20,
                                                 Basket HR@10, Basket NDCG@10 + sibling-exclusion check
                                                 + Whole-Bucket Truncation results (Online Retail & ML-1M).
  4. ext2_causal_swap_and_singleton_grad.csv— Singleton |B_m|=1 gradient baseline vs tied |B_m|>=2
                                                 + Direct Causal Swap Intervention on |B_m|>=3 users
                                                 (Early-Only Swap vs Final-Slot Swap vs Full B_m Perm).
  5. ext2_grid_and_tisasrec.csv      — Beauty 2x2 validation-guided grid search summary +
                                                 TiSASRec Sports/Toys cross-seed overlap + 5-dataset
                                                 unpooled Shuffle OOD-free sensitivity & Ref-Perm audit.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F

from .benchmark_costs import benchmark_inference
from .eval_legacy_checkpoints import load_legacy_state_dict
from .eval_ext1_diagnostics import _cfg_key, _fmt, _mean_sd, _write_csv
from .eval_stage5_diagnostics import (
    discover_extra_checkpoints,
    discover_legacy_sasrec,
    evaluate_distinct_last_bucket_stability,
)
from .models import build_model
from .protocol import (
    MAX_LEN,
    PERMUTATION_SEEDS,
    FrozenDatasetBundle,
    _resolve_data_file,
    build_time_matrix_gpu,
    metrics_from_ranks,
    stability_summary,
)
from .train_eval import _ticoserec_augment_batch, evaluate_panel

SEEDS_3 = (42, 2026, 3407)
SEEDS_5 = (42, 2026, 3407, 1001, 2025)
ALL_5_DATASETS = ("ml1m", "beauty", "sports", "toys", "onlineretail")


def _seed_u64(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little", signed=False)


def _hksj_meta(effects: Sequence[float], ses: Sequence[float]) -> dict:
    """DerSimonian-Laird + Hartung-Knapp-Sidik-Jonkman (HKSJ, modified q >= 1)."""
    pairs = [(float(e), float(s)) for e, s in zip(effects, ses) if math.isfinite(e) and math.isfinite(s)]
    k = len(pairs)
    if k < 2:
        return {
            "k": k, "mu": float("nan"), "hk_lo": float("nan"), "hk_hi": float("nan"),
            "hk_p": float("nan"), "dl_p": float("nan"), "I2": float("nan"),
        }
    y = np.asarray([p[0] for p in pairs], dtype=float)
    v = np.maximum(np.asarray([p[1] for p in pairs], dtype=float) ** 2, 1e-12)
    w = 1.0 / v
    mu_fe = float(np.sum(w * y) / np.sum(w))
    Q = float(np.sum(w * (y - mu_fe) ** 2))
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - (k - 1)) / max(C, 1e-12))
    w_re = 1.0 / (v + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    var_dl = 1.0 / float(np.sum(w_re))
    se_dl = math.sqrt(var_dl)
    dl_p = float(2.0 * stats.norm.sf(abs(mu_re / se_dl)))
    q_hk = max(1.0, float(np.sum(w_re * (y - mu_re) ** 2) / max(1, k - 1)))
    se_hk = math.sqrt(q_hk * var_dl)
    t_crit = float(stats.t.ppf(0.975, df=k - 1))
    hk_p = float(2.0 * stats.t.sf(abs(mu_re / se_hk), df=k - 1))
    I2 = max(0.0, 100.0 * (Q - (k - 1)) / Q) if Q > 0 else 0.0
    return {
        "k": k, "mu": mu_re,
        "hk_lo": mu_re - t_crit * se_hk, "hk_hi": mu_re + t_crit * se_hk,
        "hk_p": hk_p, "dl_p": dl_p, "I2": I2,
    }


def _discover_all_runs(runs_root: Path) -> List[dict]:
    """Discover ALL completed runs (including whole_bucket_trunc=True)."""
    jobs = []
    seen = set()
    for done in sorted(runs_root.glob("*/*/COMPLETED.json")):
        jdir = done.parent
        cfg_p, met_p, pt_p = jdir / "config.json", jdir / "metrics.json", jdir / "best_model.pt"
        if not (cfg_p.is_file() and met_p.is_file()):
            continue
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        met = json.loads(met_p.read_text(encoding="utf-8"))
        wbt = bool(cfg.get("whole_bucket_trunc", False))
        k = (_cfg_key(cfg), wbt, int(cfg["seed"]))
        if k in seen:
            continue
        seen.add(k)
        jobs.append({"block": jdir.parent.name, "dir": jdir, "cfg": cfg, "met": met, "wbt": wbt, "pt": pt_p if pt_p.is_file() else None})
    return jobs


# =============================================================================
# 1. R1 + R4: Full 28-Pair ID-Canon vs LBSP-Mean vs Control + HKSJ Meta
# =============================================================================
def build_r1_28pair_table(
    project_root: Path,
    all_runs: List[dict],
    legacy_metrics: Dict[Tuple[str, str, int], dict],
) -> List[dict]:
    """Build complete 28-pair (7 backbones x 4 datasets x 3 seeds) ID-Canon vs LBSP-Mean table.

    - Reads Stage 1-4 3-seed Control & LBSP-Mean from results_neurocomputing_264/suite_ledger.csv
      (and legacy_42 SASRec metrics).
    - On Amazon (Beauty, Sports, Toys = 21/28 pairs), raw file_order is 100.0% ascending ASIN,
      so ID-Canon training & canonical evaluation are mathematically bit-exact to Control.
    - On ML-1M (7/28 pairs), reads the freshly trained 3-seed ID-Canon runs from Ext-1/Ext-2!
    """
    ledger_p = project_root / "results_neurocomputing_264" / "suite_ledger.csv"
    s4: Dict[Tuple[str, str, str, int], Tuple[float, float]] = {}
    if ledger_p.is_file():
        with ledger_p.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("pooling") in ("none", "lbsp_mean") and r.get("complete_ndcg10"):
                    s4[(r["dataset"], r["backbone"], r["pooling"], int(r["seed"]))] = (
                        float(r["complete_ndcg10"]) * 1000.0,
                        float(r["affected_ndcg10"]) * 1000.0,
                    )

    # Also index Ext-1/Ext-2 standard runs (L=50, d=64, do=0.2, lr=1e-3, strict=0, shuf=0, g=1, wbt=0)
    rev_std: Dict[Tuple[str, str, str, int], Tuple[float, float]] = {}
    for (ds, pool, s), m in legacy_metrics.items():
        rev_std[(ds, "sasrec", pool, s)] = (
            m["accuracy"]["complete"]["ndcg10"] * 1000.0,
            m["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0,
        )
    for j in all_runs:
        if j["wbt"]:
            continue
        ds, bb, pool, ml, hs, do, lr, st, shuf, gr = _cfg_key(j["cfg"])
        if (ml, hs, do, lr, st, shuf, gr) == (50, 64, 0.2, 0.001, False, False, 1):
            s = int(j["cfg"]["seed"])
            rev_std[(ds, bb, pool, s)] = (
                j["met"]["accuracy"]["complete"]["ndcg10"] * 1000.0,
                j["met"]["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0,
            )

    backbones_7 = ("sasrec", "tisasrec", "gru4rec", "bsarec", "ticoserec", "tim4rec", "rearec")
    datasets_4 = ("ml1m", "beauty", "sports", "toys")

    rows = []
    full_diffs_canon, full_ses_canon = [], []
    aff_diffs_canon, aff_ses_canon = [], []
    by_ds_canon = defaultdict(list)

    for ds in datasets_4:
        for bb in backbones_7:
            ctrl_f, ctrl_a, lbsp_f, lbsp_a, canon_f, canon_a = [], [], [], [], [], []
            src_note = ""
            for s in SEEDS_3:
                # Matched Control & LBSP-Mean source:
                if bb == "sasrec":
                    c_pair = rev_std.get((ds, "sasrec", "none", s))
                    l_pair = rev_std.get((ds, "sasrec", "lbsp_mean", s))
                elif ds == "ml1m" and bb == "tim4rec" and (ds, bb, "none", s) in rev_std and (ds, bb, "lbsp_mean", s) in rev_std:
                    # Matched Ext-1 triple for ML-1M TiM4Rec
                    c_pair = rev_std[(ds, bb, "none", s)]
                    l_pair = rev_std[(ds, bb, "lbsp_mean", s)]
                else:
                    c_pair = s4.get((ds, bb, "none", s)) or rev_std.get((ds, bb, "none", s))
                    l_pair = s4.get((ds, bb, "lbsp_mean", s)) or rev_std.get((ds, bb, "lbsp_mean", s))

                if ds == "ml1m":
                    k_pair = rev_std.get((ds, bb, "lbsp_canon", s))
                    src_note = "ml1m_trained_id_canon"
                else:
                    # Amazon raw logs are 100.0% ascending ASIN -> ID-Canon training & ref eval == Control
                    k_pair = c_pair
                    src_note = "amazon_exact_asin_equiv"

                if c_pair and l_pair and k_pair:
                    ctrl_f.append(c_pair[0]); ctrl_a.append(c_pair[1])
                    lbsp_f.append(l_pair[0]); lbsp_a.append(l_pair[1])
                    canon_f.append(k_pair[0]); canon_a.append(k_pair[1])

            if not ctrl_f:
                continue
            n_s = len(ctrl_f)
            df_c = [l - k for l, k in zip(lbsp_f, canon_f)]
            da_c = [l - k for l, k in zip(lbsp_a, canon_a)]
            df_ctrl = [l - c for l, c in zip(lbsp_f, ctrl_f)]
            da_ctrl = [l - c for l, c in zip(lbsp_a, ctrl_a)]

            mf, sdf = _mean_sd(df_c)
            ma, sda = _mean_sd(da_c)
            sef = (sdf / math.sqrt(n_s)) if n_s > 1 else float("nan")
            sea = (sda / math.sqrt(n_s)) if n_s > 1 else float("nan")
            pf = float(2.0 * stats.t.sf(abs(mf) / max(sef, 1e-12), df=n_s - 1)) if n_s > 1 else float("nan")
            pa = float(2.0 * stats.t.sf(abs(ma) / max(sea, 1e-12), df=n_s - 1)) if n_s > 1 else float("nan")

            if n_s >= 2:
                full_diffs_canon.append(mf); full_ses_canon.append(max(sef, 1e-6))
                aff_diffs_canon.append(ma); aff_ses_canon.append(max(sea, 1e-6))
                by_ds_canon[ds].append((mf, max(sef, 1e-6), ma, max(sea, 1e-6)))

            rows.append(
                {
                    "row_type": "cell", "dataset": ds, "backbone": bb, "n_seeds": n_s,
                    "source_note": src_note,
                    "ctrl_full_mean": _fmt(_mean_sd(ctrl_f)[0], 3),
                    "id_canon_full_mean": _fmt(_mean_sd(canon_f)[0], 3),
                    "id_canon_full_sd": _fmt(_mean_sd(canon_f)[1], 3),
                    "lbsp_full_mean": _fmt(_mean_sd(lbsp_f)[0], 3),
                    "delta_lbsp_minus_idcanon_full": _fmt(mf, 3),
                    "delta_lbsp_minus_idcanon_full_se": _fmt(sef, 3),
                    "p_lbsp_vs_idcanon_full": _fmt(pf, 5),
                    "ctrl_aff_mean": _fmt(_mean_sd(ctrl_a)[0], 3),
                    "id_canon_aff_mean": _fmt(_mean_sd(canon_a)[0], 3),
                    "lbsp_aff_mean": _fmt(_mean_sd(lbsp_a)[0], 3),
                    "delta_lbsp_minus_idcanon_aff": _fmt(ma, 3),
                    "delta_lbsp_minus_idcanon_aff_se": _fmt(sea, 3),
                    "p_lbsp_vs_idcanon_aff": _fmt(pa, 5),
                    "delta_lbsp_minus_ctrl_full": _fmt(_mean_sd(df_ctrl)[0], 3),
                    "delta_lbsp_minus_ctrl_aff": _fmt(_mean_sd(da_ctrl)[0], 3),
                }
            )

    # Append HKSJ overall + per-dataset + dataset-clustered summaries
    if len(full_diffs_canon) >= 2:
        hf = _hksj_meta(full_diffs_canon, full_ses_canon)
        ha = _hksj_meta(aff_diffs_canon, aff_ses_canon)
        f_pos = sum(1 for v in full_diffs_canon if v > 0)
        a_pos = sum(1 for v in aff_diffs_canon if v > 0)
        rows.append(
            {
                "row_type": "META_HKSJ_ALL", "dataset": f"ALL({hf['k']})", "backbone": f"posF={f_pos}/{hf['k']}|posA={a_pos}/{ha['k']}",
                "n_seeds": hf["k"], "source_note": f"I2_F={hf['I2']:.1f}%|I2_A={ha['I2']:.1f}%",
                "ctrl_full_mean": "", "id_canon_full_mean": "", "id_canon_full_sd": "", "lbsp_full_mean": "",
                "delta_lbsp_minus_idcanon_full": _fmt(hf["mu"], 3),
                "delta_lbsp_minus_idcanon_full_se": f"[{hf['hk_lo']:+.3f}, {hf['hk_hi']:+.3f}]",
                "p_lbsp_vs_idcanon_full": _fmt(hf["hk_p"], 7),
                "ctrl_aff_mean": "", "id_canon_aff_mean": "", "lbsp_aff_mean": "",
                "delta_lbsp_minus_idcanon_aff": _fmt(ha["mu"], 3),
                "delta_lbsp_minus_idcanon_aff_se": f"[{ha['hk_lo']:+.3f}, {ha['hk_hi']:+.3f}]",
                "p_lbsp_vs_idcanon_aff": _fmt(ha["hk_p"], 7),
                "delta_lbsp_minus_ctrl_full": "", "delta_lbsp_minus_ctrl_aff": "",
            }
        )
        for ds in datasets_4:
            pts = by_ds_canon.get(ds, [])
            if len(pts) >= 2:
                df_h = _hksj_meta([p[0] for p in pts], [p[1] for p in pts])
                da_h = _hksj_meta([p[2] for p in pts], [p[3] for p in pts])
                pf_n = sum(1 for p in pts if p[0] > 0)
                pa_n = sum(1 for p in pts if p[2] > 0)
                rows.append(
                    {
                        "row_type": "META_HKSJ_DATASET", "dataset": ds, "backbone": f"posF={pf_n}/{len(pts)}|posA={pa_n}/{len(pts)}",
                        "n_seeds": len(pts), "source_note": "per_dataset_hksj",
                        "ctrl_full_mean": "", "id_canon_full_mean": "", "id_canon_full_sd": "", "lbsp_full_mean": "",
                        "delta_lbsp_minus_idcanon_full": _fmt(df_h["mu"], 3),
                        "delta_lbsp_minus_idcanon_full_se": f"[{df_h['hk_lo']:+.3f}, {df_h['hk_hi']:+.3f}]",
                        "p_lbsp_vs_idcanon_full": _fmt(df_h["hk_p"], 6),
                        "ctrl_aff_mean": "", "id_canon_aff_mean": "", "lbsp_aff_mean": "",
                        "delta_lbsp_minus_idcanon_aff": _fmt(da_h["mu"], 3),
                        "delta_lbsp_minus_idcanon_aff_se": f"[{da_h['hk_lo']:+.3f}, {da_h['hk_hi']:+.3f}]",
                        "p_lbsp_vs_idcanon_aff": _fmt(da_h["hk_p"], 6),
                        "delta_lbsp_minus_ctrl_full": "", "delta_lbsp_minus_ctrl_aff": "",
                    }
                )
    return rows


# =============================================================================
# 2. R3: 5x Independent Interleaved Paired Single-Process Cost Profiler
# =============================================================================
def run_r3_robust_cost_profiler(
    bundles: Dict[str, FrozenDatasetBundle],
    device: torch.device,
    smoke: bool = False,
) -> List[dict]:
    """Strictly WORKERS=1, 5 independent outer trials alternating Control vs Pooling so thermal
    and clock drift cancel out, reporting mean +/- SD and median [IQR] for train & infer."""
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    ds_list = ("beauty",) if smoke else ("ml1m", "beauty")
    n_trials = 2 if smoke else 5
    inf_inner = 3 if smoke else 10
    max_pos = 1024 if smoke else None

    specs = (
        [("sasrec", "none"), ("sasrec", "lbsp_mean"), ("gru4rec", "none"), ("gru4rec", "lbsp_mean")]
        if smoke
        else [
            ("sasrec", "none"), ("sasrec", "lbsp_mean"), ("sasrec", "lbsp_mean_card"),
            ("sasrec", "lbsp_max"), ("sasrec", "lbsp_attn"), ("sasrec", "lbsp_deepsets"),
            ("sasrec", "lbsp_canon"), ("sasrec", "lbsp_pop_canon"),
            ("sasrec", "lb_tied_pos"), ("sasrec", "ab_tied_pos"), ("sasrec", "absp_mean"),
            ("tisasrec", "none"), ("tisasrec", "lbsp_mean"),
            ("gru4rec", "none"), ("gru4rec", "lbsp_mean"),
            ("fmlprec", "none"),
            ("bsarec", "none"), ("bsarec", "lbsp_mean"),
            ("lrurec", "none"),
            ("ticoserec", "none"), ("ticoserec", "lbsp_mean"),
            ("lsab", "none"),
            ("tim4rec", "none"), ("tim4rec", "lbsp_mean"),
            ("rearec", "none"), ("rearec", "lbsp_mean"),
        ]
    )

    def _profile_one_trial(bb: str, pool: str, b: FrozenDatasetBundle) -> dict:
        need_time = bb in ("tisasrec", "tim4rec")
        is_cl = bb == "ticoserec"
        is_reasoning = bb == "rearec"
        td = b.materialize_train_tensors(pooling_mode=pool, need_time_features=need_time, need_raw_buckets=is_cl, max_positions=max_pos)
        seq_gpu = torch.from_numpy(td["seq"]).to(device=device, dtype=torch.int32)
        grp_gpu = torch.from_numpy(td["group_positions"]).to(device=device, dtype=torch.int16)
        nt_gpu = torch.from_numpy(td["num_tokens"]).to(device=device, dtype=torch.int32)
        tgt_gpu = torch.from_numpy(td["targets"]).to(device=device, dtype=torch.int64)
        off_gpu = torch.from_numpy(td["token_offsets"]).to(device=device, dtype=torch.int32) if need_time else None
        scl_gpu = torch.from_numpy(td["token_scales"]).to(device=device, dtype=torch.int32) if need_time else None
        rb_gpu = torch.from_numpy(td["raw_buckets"]).to(device=device, dtype=torch.int64) if is_cl else None
        rl_gpu = torch.from_numpy(td["raw_lengths"]).to(device=device, dtype=torch.int32) if is_cl else None

        model = build_model(bb, b.num_items, pooling_mode=pool, max_len=b.max_len).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        try:
            opt = torch.optim.Adam(model.parameters(), lr=0.001, fused=(device.type == "cuda"))
        except (TypeError, RuntimeError):
            opt = torch.optim.Adam(model.parameters(), lr=0.001)
        n_train = int(seq_gpu.size(0))
        bs = 128
        gen = torch.Generator(device=device).manual_seed(42)

        def _one_ep() -> None:
            model.train()
            order = torch.randperm(n_train, generator=gen, device=device)
            ep_s, ep_g, ep_n, ep_t = seq_gpu[order], grp_gpu[order], nt_gpu[order], tgt_gpu[order]
            ep_o = off_gpu[order] if need_time else None
            ep_sc = scl_gpu[order] if need_time else None
            ep_rb = rb_gpu[order] if is_cl else None
            ep_rl = rl_gpu[order] if is_cl else None
            for s0 in range(0, n_train, bs):
                s1 = min(s0 + bs, n_train)
                b_s, b_g, b_n, b_t = ep_s[s0:s1].long(), ep_g[s0:s1].long(), ep_n[s0:s1].long(), ep_t[s0:s1]
                b_tm = build_time_matrix_gpu(ep_o[s0:s1].long(), ep_sc[s0:s1].long(), b_n) if need_time else None
                opt.zero_grad(set_to_none=True)
                if is_reasoning:
                    ce, pl, cl = model.prl_training_losses(b_s, b_g, b_n, b_t, epoch=3, rng_gen=gen)
                    loss = ce + model.pl_weight * pl + model.cl_weight * cl
                else:
                    sc = model.score_all(b_s, b_g, b_n, b_tm)
                    ce = F.cross_entropy(sc[:, 1:], b_t - 1)
                    if is_cl:
                        s1a, g1a, nt1a = _ticoserec_augment_batch(b_s, ep_rb[s0:s1], ep_rl[s0:s1].long(), model.mask_token_id, pool, gen)
                        s2a, g2a, nt2a = _ticoserec_augment_batch(b_s, ep_rb[s0:s1], ep_rl[s0:s1].long(), model.mask_token_id, pool, gen)
                        z12 = model.encode(torch.cat([s1a, s2a], 0), torch.cat([g1a, g2a], 0), torch.cat([nt1a, nt2a], 0))
                        z1, z2 = z12.chunk(2, dim=0)
                        loss = ce + model.cl_weight * model.contrastive_loss(z1, z2)
                    else:
                        loss = ce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

        # 1 warm-up epoch, then 1 timed epoch per outer trial (5 independent interleaved trials -> 5 independent epochs!)
        _one_ep()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        _one_ep()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_s = time.perf_counter() - t0
        tr_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

        inf = benchmark_inference(
            model, b, pool, device, need_time=need_time, eval_batch_size=256, repeats=inf_inner, warmup_passes=3
        )
        del model, opt, seq_gpu, grp_gpu, nt_gpu, tgt_gpu, off_gpu, scl_gpu, rb_gpu, rl_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "num_params": n_params,
            "train_ep_s": ep_s,
            "train_vram": tr_vram,
            "inf_ms_u": inf["ms_per_user"],
            "inf_vram": inf["peak_vram_mb"],
        }

    rows = []
    for ds in ds_list:
        b = bundles[ds]
        # Accumulate across n_trials interleaved outer passes!
        acc: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
        for tr_idx in range(n_trials):
            order = list(specs) if (tr_idx % 2 == 0) else list(reversed(specs))
            for bb, pool in order:
                acc[(bb, pool)].append(_profile_one_trial(bb, pool, b))
        for bb, pool in specs:
            recs = acc[(bb, pool)]
            tr_vals = [r["train_ep_s"] for r in recs]
            inf_vals = [r["inf_ms_u"] for r in recs]
            tr_m, tr_sd = _mean_sd(tr_vals)
            inf_m, inf_sd = _mean_sd(inf_vals)
            tr_q = np.percentile(tr_vals, [25, 50, 75])
            inf_q = np.percentile(inf_vals, [25, 50, 75])
            row = {
                "gpu": gpu_name, "dataset": ds, "backbone": bb, "pooling": pool,
                "n_trials": n_trials, "num_params": recs[0]["num_params"],
                "train_epoch_mean_s": round(tr_m, 4), "train_epoch_sd_s": round(tr_sd, 4),
                "train_epoch_median_s": round(float(tr_q[1]), 4), "train_epoch_iqr_s": round(float(tr_q[2] - tr_q[0]), 4),
                "train_peak_vram_mib": round(max(r["train_vram"] for r in recs), 2),
                "infer_ms_per_user_mean": round(inf_m, 5), "infer_ms_per_user_sd": round(inf_sd, 5),
                "infer_ms_per_user_median": round(float(inf_q[1]), 5), "infer_ms_per_user_iqr": round(float(inf_q[2] - inf_q[0]), 5),
                "infer_peak_vram_mib": round(max(r["inf_vram"] for r in recs), 2),
            }
            rows.append(row)
            print(
                f"  [R3 5x-Cost] {ds:6s} | {bb:9s} | {pool:14s} | ep={tr_m:.3f}+/-{tr_sd:.3f}s "
                f"| inf={inf_m:.4f}+/-{inf_sd:.4f}ms/u | vram={row['train_peak_vram_mib']:.1f}MiB",
                flush=True,
            )
    return rows


# =============================================================================
# 3. R6: Online Retail Full Basket-Level Metrics & Sibling Exclusion + WBT Summary
# =============================================================================
@torch.no_grad()
def evaluate_onlineretail_basket(
    model: torch.nn.Module,
    bundle: FrozenDatasetBundle,
    pooling_mode: str,
    user_test_baskets: Dict[str, List[int]],
    device: torch.device,
    need_time: bool = False,
    eval_batch_size: int = 256,
) -> dict:
    """Evaluate Top-K predictions against the FULL next invoice basket Y_u^basket
    AND compare single-target NDCG@10 with vs without masking same-invoice siblings."""
    model.eval()
    rows = bundle.panels["original"]
    tensors = bundle.materialize_panel_tensors("original", pooling_mode, need_time_features=need_time)
    total = len(rows)

    rec10, rec20, hr10, b_ndcg10 = [], [], [], []
    ranks_incl, ranks_excl = [], []

    for start in range(0, total, eval_batch_size):
        end = min(start + eval_batch_size, total)
        seq_t = torch.from_numpy(tensors["seq"][start:end]).long().to(device)
        grp_t = torch.from_numpy(tensors["group_positions"][start:end]).long().to(device)
        nt_t = torch.from_numpy(tensors["num_tokens"][start:end]).long().to(device)
        tgt_t = torch.from_numpy(tensors["targets"][start:end]).long().to(device)
        seen_t = torch.from_numpy(tensors["seen_mask"][start:end]).long().to(device)
        tm_t = (
            build_time_matrix_gpu(
                torch.from_numpy(tensors["token_offsets"][start:end]).long().to(device),
                torch.from_numpy(tensors["token_scales"][start:end]).long().to(device),
                nt_t,
            )
            if need_time
            else None
        )
        scores = model.score_all(seq_t, grp_t, nt_t, tm_t)
        scores = scores.clone()
        scores[:, 0] = float("-inf")
        scores.scatter_(1, seen_t, float("-inf"))

        # 1. Single-target (siblings included)
        t_sc = scores.gather(1, tgt_t.unsqueeze(1))
        r_in = ((scores > t_sc).sum(dim=1) + 1).cpu().tolist()
        ranks_incl.extend(r_in)

        # 2. Top-20 for full next-invoice basket metrics
        top20 = scores.topk(20, dim=1).indices.cpu().tolist()

        # 3. Single-target (same-invoice siblings excluded from candidates)
        scores_ex = scores.clone()
        batch_rows = rows[start:end]
        for i, row in enumerate(batch_rows):
            bask = user_test_baskets.get(row["user_id"], [row["target_idx"]])
            sibs = [it for it in bask if it != row["target_idx"]]
            if sibs:
                scores_ex[i, sibs] = float("-inf")
        t_sc_ex = scores_ex.gather(1, tgt_t.unsqueeze(1))
        r_ex = ((scores_ex > t_sc_ex).sum(dim=1) + 1).cpu().tolist()
        ranks_excl.extend(r_ex)

        # Compute exact Basket Recall@10, Basket Recall@20, Basket HR@10, Basket NDCG@10
        for row, t20 in zip(batch_rows, top20):
            bask_set = set(user_test_baskets.get(row["user_id"], [row["target_idx"]]))
            b_sz = max(1, len(bask_set))
            t10 = t20[:10]
            hits10 = sum(1 for it in t10 if it in bask_set)
            hits20 = sum(1 for it in t20 if it in bask_set)
            rec10.append(hits10 / b_sz)
            rec20.append(hits20 / b_sz)
            hr10.append(1.0 if hits10 > 0 else 0.0)
            dcg = sum(1.0 / math.log2(pos + 2) for pos, it in enumerate(t10) if it in bask_set)
            idcg = sum(1.0 / math.log2(pos + 2) for pos in range(min(10, b_sz)))
            b_ndcg10.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        "single_ndcg10_sibs_incl_e3": metrics_from_ranks(ranks_incl)["ndcg10"] * 1000.0,
        "single_ndcg10_sibs_excl_e3": metrics_from_ranks(ranks_excl)["ndcg10"] * 1000.0,
        "basket_recall10_pct": float(np.mean(rec10)) * 100.0,
        "basket_recall20_pct": float(np.mean(rec20)) * 100.0,
        "basket_hr10_pct": float(np.mean(hr10)) * 100.0,
        "basket_ndcg10_e3": float(np.mean(b_ndcg10)) * 1000.0,
    }


def build_onlineretail_baskets(bundle: FrozenDatasetBundle, data_root: Path, project_root: Path) -> Dict[str, List[int]]:
    """Extract the FULL test invoice basket (all items sharing target_timestamp) per user."""
    ev_path = _resolve_data_file(data_root, project_root, bundle.spec["event_source"])
    test_path = _resolve_data_file(data_root, project_root, bundle.spec["test"])
    u_test_ts = {}
    with test_path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            u_test_ts[r["user_id"]] = int(r["target_timestamp"])
    baskets: Dict[str, List[int]] = defaultdict(list)
    with ev_path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            u = r["user_id"]
            if u in u_test_ts and int(r["time_bucket"]) == u_test_ts[u]:
                baskets[u].append(bundle.item_map[r["item_id"]])
    return baskets


# =============================================================================
# 4. R7: Singleton |B_m|=1 Gradient Baseline + Direct Causal Swap Intervention
# =============================================================================
def run_r7_causal_swap_and_singleton_grad(
    model: torch.nn.Module,
    backbone: str,
    bundle: FrozenDatasetBundle,
    device: torch.device,
    max_users: int = 800,
) -> dict:
    """R7 Probes on fitted unpooled Control checkpoint:
      (A) Gradient attribution ratio on TIED |B_m|>=2 vs SINGLETON |B_m|=1 (nt>=2).
      (B) Direct Causal Swap Intervention on |B_m|>=3 users:
            - Early-Only Swap: keep final slot L-1 fixed, permute only earlier slots L-k..L-2
            - Final-Slot Swap: swap L-1 with one earlier slot in L-k..L-2 (keep rest unchanged)
            - Full B_m Perm:   standard random permutation of entire B_m
    """
    model.eval()
    orig = bundle.panels["original"]
    need_time = backbone in ("tisasrec", "tim4rec")
    L = bundle.max_len
    out: dict = {}

    # --- (A) Gradient ratio on |B_m|>=2 vs |B_m|==1 ---
    tied_rows = [r for r in orig if r["last_bucket_size"] >= 2][:max_users]
    sing_rows = [r for r in orig if r["last_bucket_size"] == 1 and len(r["items"]) >= 2][:max_users]

    def _grad_ratios(rows_sub: List[dict], is_tied: bool) -> Tuple[float, float]:
        if not rows_sub:
            return float("nan"), float("nan")
        tensors = bundle.materialize_panel_tensors("original", "none", need_time_features=need_time, rows_override=rows_sub)
        ratios, shares = [], []
        saved_emb = {}

        def _hook(_mod, _inp, output):
            output.retain_grad()
            saved_emb["e"] = output

        h = model.item_embedding.register_forward_hook(_hook)
        try:
            bs = 128
            with torch.backends.cudnn.flags(enabled=False):
                for s0 in range(0, len(rows_sub), bs):
                    s1 = min(s0 + bs, len(rows_sub))
                    model.zero_grad(set_to_none=True)
                    seq_t = torch.from_numpy(tensors["seq"][s0:s1]).long().to(device)
                    grp_t = torch.from_numpy(tensors["group_positions"][s0:s1]).long().to(device)
                    nt_t = torch.from_numpy(tensors["num_tokens"][s0:s1]).long().to(device)
                    seen_t = torch.from_numpy(tensors["seen_mask"][s0:s1]).long().to(device)
                    tm_t = (
                        build_time_matrix_gpu(
                            torch.from_numpy(tensors["token_offsets"][s0:s1]).long().to(device),
                            torch.from_numpy(tensors["token_scales"][s0:s1]).long().to(device),
                            nt_t,
                        )
                        if need_time
                        else None
                    )
                    with torch.enable_grad():
                        sc = model.score_all(seq_t, grp_t, nt_t, tm_t)
                        masked = sc.clone()
                        masked[:, 0] = -1e9
                        masked.scatter_(1, seen_t, -1e9)
                        masked.max(dim=1).values.sum().backward()
                    gnorm = saved_emb["e"].grad.detach().norm(dim=-1).cpu().numpy()
                    for bi, row in enumerate(rows_sub[s0:s1]):
                        nt_i = int(tensors["num_tokens"][s0 + bi])
                        if nt_i < 2:
                            continue
                        if is_tied:
                            k = min(int(row["last_bucket_size"]), nt_i)
                            if k < 2:
                                continue
                            bm_g = gnorm[bi, L - k : L]
                            g_last = float(bm_g[-1])
                            g_ref = float(np.mean(bm_g[:-1]))
                            denom = float(np.sum(bm_g))
                        else:
                            g_last = float(gnorm[bi, L - 1])
                            g_ref = float(gnorm[bi, L - 2])
                            denom = g_last + g_ref
                        if g_ref > 1e-12 and denom > 1e-12:
                            ratios.append(g_last / g_ref)
                            shares.append(g_last / denom)
        finally:
            h.remove()
            model.zero_grad(set_to_none=True)
        return (
            float(np.median(ratios)) if ratios else float("nan"),
            float(np.mean(shares)) if shares else float("nan"),
        )

    r_tied, sh_tied = _grad_ratios(tied_rows, is_tied=True)
    r_sing, sh_sing = _grad_ratios(sing_rows, is_tied=False)
    out["n_tied_grad"] = len(tied_rows)
    out["n_singleton_grad"] = len(sing_rows)
    out["grad_tied_last_vs_early_median"] = r_tied
    out["grad_tied_last_share_in_bm"] = sh_tied
    out["grad_singleton_last_vs_prev_median"] = r_sing
    out["grad_singleton_last_share_last2"] = sh_sing

    # --- (B) Direct Causal Swap Intervention on |B_m| >= 3 users ---
    k3_rows = [r for r in orig if r["last_bucket_size"] >= 3][:max_users]
    out["n_k3_swap_users"] = len(k3_rows)
    if k3_rows:
        # Reference predictions on canonical view
        t_ref = bundle.materialize_panel_tensors("original", "none", need_time_features=need_time, rows_override=k3_rows)
        _, p_ref = evaluate_panel(model, k3_rows, t_ref, bundle.idx_to_raw, device, need_time_features=need_time)

        def _eval_perturbed_views(views_list: List[List[dict]]) -> Tuple[float, float, float]:
            """Compare each perturbed view directly against canonical reference p_ref."""
            ovs, hfs, drs = [], [], []
            for v_rows in views_list:
                tv = bundle.materialize_panel_tensors("original", "none", need_time_features=need_time, rows_override=v_rows)
                _, pv = evaluate_panel(model, v_rows, tv, bundle.idx_to_raw, device, need_time_features=need_time)
                for pr, p2 in zip(p_ref, pv):
                    ovs.append(len(set(pr["top10_list"]) & set(p2["top10_list"])) / 10.0)
                    hfs.append(1.0 if ((pr["rank"] <= 10) != (p2["rank"] <= 10)) else 0.0)
                    drs.append(abs(int(pr["rank"]) - int(p2["rank"])))
            return float(np.mean(ovs)) * 100.0, float(np.mean(hfs)) * 100.0, float(np.mean(drs))

        # Build 5 views for each of the 3 intervention arms (strictly matched per user!)
        early_views: List[List[dict]] = [[] for _ in range(5)]
        final_views: List[List[dict]] = [[] for _ in range(5)]
        full_views: List[List[dict]] = [[] for _ in range(5)]

        for row in k3_rows:
            its = list(row["items"])
            n = len(its)
            k = min(int(row["last_bucket_size"]), n)
            prefix = its[: n - k]
            bm = its[n - k :]  # length k >= 3; bm[-1] is final slot, bm[:-1] are earlier tied slots
            rng = np.random.default_rng(_seed_u64(f"r7_swap|{bundle.dataset_name}|{row['sample_id']}"))

            for v_i in range(5):
                # Arm 1: Early-Only Swap (bm[-1] STRICTLY FIXED; strictly non-identity perm of bm[:-1]!)
                early_part = list(bm[:-1])
                if len(early_part) == 2:
                    perm_e = [early_part[1], early_part[0]]
                else:
                    for _ in range(10):
                        ord_e = rng.permutation(len(early_part)).tolist()
                        cand_e = [early_part[j] for j in ord_e]
                        if cand_e != early_part:
                            perm_e = cand_e
                            break
                    else:
                        perm_e = early_part[1:] + early_part[:1]
                early_views[v_i].append({**row, "items": prefix + perm_e + [bm[-1]], "seen_mask_items": its})

                # Arm 2: Final-Slot Swap (swap bm[-1] with earlier slot idx in 0..k-2, keeping rest fixed!)
                swap_idx = v_i % (k - 1)
                swapped = list(bm)
                swapped[swap_idx], swapped[-1] = swapped[-1], swapped[swap_idx]
                final_views[v_i].append({**row, "items": prefix + swapped, "seen_mask_items": its})

                # Arm 3: Full B_m Random Permutation (non-identity)
                for _ in range(10):
                    ord_f = rng.permutation(k).tolist()
                    cand_f = [bm[j] for j in ord_f]
                    if cand_f != bm:
                        perm_f = cand_f
                        break
                else:
                    perm_f = bm[1:] + bm[:1]
                full_views[v_i].append({**row, "items": prefix + perm_f, "seen_mask_items": its})

        e_ov, e_hf, e_dr = _eval_perturbed_views(early_views)
        f_ov, f_hf, f_dr = _eval_perturbed_views(final_views)
        a_ov, a_hf, a_dr = _eval_perturbed_views(full_views)
        out["early_only_swap_ov10_pct"] = e_ov
        out["early_only_swap_hf_pct"] = e_hf
        out["early_only_swap_mean_drank"] = e_dr
        out["final_slot_swap_ov10_pct"] = f_ov
        out["final_slot_swap_hf_pct"] = f_hf
        out["final_slot_swap_mean_drank"] = f_dr
        out["full_bm_perm_ov10_pct"] = a_ov
        out["full_bm_perm_hf_pct"] = a_hf
        out["full_bm_perm_mean_drank"] = a_dr
    return out


# =============================================================================
# Main Extended Suite I (Part B) Diagnostic Orchestrator
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--extra-runs-roots", default="")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-cost-bench", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("CUDA required (pass --allow-cpu only for local smoke tests)")

    out_dir = args.runs_root / "rev3_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_runs = _discover_all_runs(args.runs_root)
    legacy_pts = discover_legacy_sasrec(args.project_root, args.data_root, args.project_root / "legacy_sasrec_pts")
    extra_roots = [Path(p.strip()) for p in args.extra_runs_roots.split(",") if p.strip()]
    extra_pts = discover_extra_checkpoints(extra_roots)
    print(
        f"[Ext2-Diag] Discovered {len(all_runs)} Ext1/Ext2 completed runs, {len(legacy_pts)} legacy SASRec pts, "
        f"{len(extra_pts)} extra Stage pts.",
        flush=True,
    )

    bundles: Dict[str, FrozenDatasetBundle] = {}

    def get_bundle(ds: str) -> FrozenDatasetBundle:
        if ds not in bundles:
            bundles[ds] = FrozenDatasetBundle(ds, args.data_root, args.project_root, verify_hashes=False, max_len=50)
        return bundles[ds]

    # Index checkpoints (non-WBT standard) + evaluate legacy SASRec metrics quickly
    ckpt_index: Dict[Tuple, Path] = {}
    legacy_metrics: Dict[Tuple[str, str, int], dict] = {}
    for (ds, bb, pool, st, gr, s), pt in extra_pts.items():
        ckpt_index[((ds, bb, pool, 50, 64, 0.2, 0.001, st, False, gr), False, s)] = pt

    for (ds, pool, s), pt in sorted(legacy_pts.items()):
        ck = (ds, "sasrec", pool, 50, 64, 0.2, 0.001, False, False, 1)
        ckpt_index[(ck, False, s)] = pt
        b = get_bundle(ds)
        mdl = build_model("sasrec", b.num_items, pooling_mode=pool, max_len=50).to(device)
        mdl.load_state_dict(load_legacy_state_dict(pt, "sasrec", device), strict=True)
        orig_t = b.materialize_panel_tensors("original", pool, need_time_features=False)
        _, orig_p = evaluate_panel(mdl, b.panels["original"], orig_t, b.idx_to_raw, device)
        ranks = [p["rank"] for p in orig_p]
        lb_aff = [i for i, f in enumerate(b.last_bucket_affected) if f]
        legacy_metrics[(ds, pool, s)] = {
            "accuracy": {
                "complete": metrics_from_ranks(ranks),
                "last_bucket_affected": metrics_from_ranks([ranks[i] for i in lb_aff]),
            }
        }

    for j in all_runs:
        ck = _cfg_key(j["cfg"])
        s = int(j["cfg"]["seed"])
        if j["pt"] is not None:
            ckpt_index[(ck, j["wbt"], s)] = j["pt"]

    # ------------------------------------------------------------------
    # 1. ext2_28pair_idcanon_vs_lbsp.csv
    # ------------------------------------------------------------------
    r1_rows = build_r1_28pair_table(args.project_root, all_runs, legacy_metrics)
    _write_csv(out_dir / "ext2_28pair_idcanon_vs_lbsp.csv", r1_rows)
    print(f"[Ext2-Diag] 1/5 Wrote ext2_28pair_idcanon_vs_lbsp.csv ({len(r1_rows)} rows)", flush=True)

    # ------------------------------------------------------------------
    # 2. ext2_robust_cost_profile.csv (5x Interleaved Single-Process)
    # ------------------------------------------------------------------
    if not args.skip_cost_bench:
        print("[Ext2-Diag] Running R3 5x Interleaved Single-Process Cost Profiler (WORKERS=1)...", flush=True)
        for ds in (("beauty",) if args.smoke else ("ml1m", "beauty")):
            get_bundle(ds)
        r3_rows = run_r3_robust_cost_profiler(bundles, device, smoke=args.smoke)
        _write_csv(out_dir / "ext2_robust_cost_profile.csv", r3_rows)
        print(f"[Ext2-Diag] 2/5 Wrote ext2_robust_cost_profile.csv ({len(r3_rows)} rows)", flush=True)

    # ------------------------------------------------------------------
    # 3. ext2_onlineretail_basket_and_wbt.csv
    # ------------------------------------------------------------------
    print("[Ext2-Diag] Running R6 Online Retail Full-Basket Metrics & Whole-Bucket Truncation Summary...", flush=True)
    r6_rows = []
    b_or = get_bundle("onlineretail")
    or_baskets = build_onlineretail_baskets(b_or, args.data_root, args.project_root)
    mean_bask_sz = float(np.mean([len(v) for v in or_baskets.values()]))
    print(f"  Online Retail test invoices: N={len(or_baskets)}, mean next-invoice basket size={mean_bask_sz:.2f}", flush=True)

    or_specs = [
        ("sasrec", "none", False),
        ("sasrec", "none", True),
        ("sasrec", "lbsp_mean", False),
        ("sasrec", "lbsp_canon", False),
        ("sasrec", "lbsp_pop_canon", False),
        ("sasrec", "lb_tied_pos", False),
        ("sasrec", "lbsp_canon", True),
        ("sasrec", "lbsp_pop_canon", True),
        ("sasrec", "lbsp_mean_card", False),
        ("sasrec", "ab_tied_pos", False),
        ("tim4rec", "none", False),
        ("tim4rec", "lbsp_mean", False),
        ("bsarec", "none", False),
        ("bsarec", "lbsp_mean", False),
        ("gru4rec", "none", False),
        ("gru4rec", "lbsp_mean", False),
    ]
    for bb, pool, shuf in or_specs:
        ck = ("onlineretail", bb, pool, 50, 64, 0.2, 0.001, False, shuf, 1)
        need_time = bb in ("tisasrec", "tim4rec")
        s_res = []
        for s in SEEDS_3:
            pt = ckpt_index.get((ck, False, s))
            if pt is None:
                continue
            mdl = build_model(bb, b_or.num_items, pooling_mode=pool, max_len=50).to(device)
            mdl.load_state_dict(load_legacy_state_dict(pt, bb, device), strict=True)
            s_res.append(evaluate_onlineretail_basket(mdl, b_or, pool, or_baskets, device, need_time=need_time))
        if not s_res:
            continue
        r6_rows.append(
            {
                "section": "onlineretail_basket_eval", "dataset": "onlineretail",
                "backbone": bb, "pooling": pool, "train_shuffle": int(shuf), "whole_bucket_trunc": 0,
                "n_seeds": len(s_res),
                "mean_target_basket_size": round(mean_bask_sz, 2),
                "single_ndcg10_sibs_incl_e3": _fmt(_mean_sd([x["single_ndcg10_sibs_incl_e3"] for x in s_res])[0], 3),
                "single_ndcg10_sibs_excl_e3": _fmt(_mean_sd([x["single_ndcg10_sibs_excl_e3"] for x in s_res])[0], 3),
                "basket_recall10_pct": _fmt(_mean_sd([x["basket_recall10_pct"] for x in s_res])[0], 2),
                "basket_recall10_sd": _fmt(_mean_sd([x["basket_recall10_pct"] for x in s_res])[1], 2),
                "basket_recall20_pct": _fmt(_mean_sd([x["basket_recall20_pct"] for x in s_res])[0], 2),
                "basket_hr10_pct": _fmt(_mean_sd([x["basket_hr10_pct"] for x in s_res])[0], 2),
                "basket_ndcg10_e3": _fmt(_mean_sd([x["basket_ndcg10_e3"] for x in s_res])[0], 3),
                "basket_ndcg10_sd": _fmt(_mean_sd([x["basket_ndcg10_e3"] for x in s_res])[1], 3),
                "wbt_dropped_test_users": "", "affected_ndcg10_e3": "", "lb5_aff_ov": "", "ab5_early_only_ov": "",
            }
        )

    # Part B: Whole-Bucket Truncation vs Standard Truncation comparison
    wbt_groups = defaultdict(list)
    for j in all_runs:
        if j["wbt"]:
            ds, bb, pool, ml, hs, do, lr, st, shuf, gr = _cfg_key(j["cfg"])
            wbt_groups[(ds, bb, pool)].append(j["met"])
    for (ds, bb, pool), mets in sorted(wbt_groups.items()):
        r6_rows.append(
            {
                "section": "whole_bucket_truncation", "dataset": ds,
                "backbone": bb, "pooling": pool, "train_shuffle": 0, "whole_bucket_trunc": 1,
                "n_seeds": len(mets), "mean_target_basket_size": "",
                "single_ndcg10_sibs_incl_e3": _fmt(_mean_sd([m["accuracy"]["complete"]["ndcg10"] * 1000.0 for m in mets])[0], 3),
                "single_ndcg10_sibs_excl_e3": _fmt(_mean_sd([m["accuracy"]["complete"]["ndcg10"] * 1000.0 for m in mets])[1], 3),
                "basket_recall10_pct": "", "basket_recall10_sd": "", "basket_recall20_pct": "",
                "basket_hr10_pct": "", "basket_ndcg10_e3": "", "basket_ndcg10_sd": "",
                "wbt_dropped_test_users": mets[0].get("n_boundary_buckets_dropped_test", ""),
                "affected_ndcg10_e3": _fmt(_mean_sd([m["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0 for m in mets])[0], 3),
                "lb5_aff_ov": _fmt(_mean_sd([m["stability"]["last_bucket_5perm"]["affected"]["overlap10"] * 100.0 for m in mets])[0], 2),
                "ab5_early_only_ov": _fmt(_mean_sd([m["stability"]["all_bucket_5perm"]["ab_only_early_affected"]["overlap10"] * 100.0 for m in mets])[0], 2),
            }
        )
    _write_csv(out_dir / "ext2_onlineretail_basket_and_wbt.csv", r6_rows)
    print(f"[Ext2-Diag] 3/5 Wrote ext2_onlineretail_basket_and_wbt.csv ({len(r6_rows)} rows)", flush=True)

    # ------------------------------------------------------------------
    # 4. ext2_causal_swap_and_singleton_grad.csv
    # ------------------------------------------------------------------
    print("[Ext2-Diag] Running R7 Direct Causal Swap Intervention & |B_m|=1 Singleton Gradient Baseline...", flush=True)
    r7_rows = []
    for ds in (("beauty",) if args.smoke else ("ml1m", "beauty", "onlineretail")):
        b = get_bundle(ds)
        for bb in ("sasrec", "tisasrec", "tim4rec", "bsarec", "fmlprec", "gru4rec"):
            ck = (ds, bb, "none", 50, 64, 0.2, 0.001, False, False, 1)
            s_probes = []
            for s in SEEDS_3:
                pt = ckpt_index.get((ck, False, s))
                if pt is None:
                    continue
                mdl = build_model(bb, b.num_items, pooling_mode="none", max_len=50).to(device)
                mdl.load_state_dict(load_legacy_state_dict(pt, bb, device), strict=True)
                pr = run_r7_causal_swap_and_singleton_grad(mdl, bb, b, device, max_users=(128 if args.smoke else 800))
                if pr:
                    s_probes.append(pr)
            if not s_probes:
                continue
            agg = {"dataset": ds, "backbone": bb, "n_seeds": len(s_probes)}
            for k in sorted({k for d in s_probes for k in d.keys()}):
                vals = [d[k] for d in s_probes if k in d and d[k] is not None and math.isfinite(float(d[k]))]
                agg[k] = _fmt(_mean_sd(vals)[0], 3) if vals else ""
            r7_rows.append(agg)
    _write_csv(out_dir / "ext2_causal_swap_and_singleton_grad.csv", r7_rows)
    print(f"[Ext2-Diag] 4/5 Wrote ext2_causal_swap_and_singleton_grad.csv ({len(r7_rows)} rows)", flush=True)

    # ------------------------------------------------------------------
    # 5. ext2_grid_and_tisasrec.csv (R8 2x2 Grid + Minor 5 TiSASRec Cross-Seed + R5 Shuffle)
    # ------------------------------------------------------------------
    print("[Ext2-Diag] Building R8 Beauty 2x2 Grid, Minor-5 TiSASRec Cross-Seed & R5 Shuffle Sensitivity...", flush=True)
    r8_rows = []

    def _cross_seed_ov(ds: str, bb: str, pool: str, hs: int, do: float, lr: float, shuf: bool) -> Tuple[float, float]:
        ck = (ds, bb, pool, 50, hs, do, lr, False, shuf, 1)
        pts = [(s, ckpt_index[(ck, False, s)]) for s in SEEDS_5 if (ck, False, s) in ckpt_index][:3]
        if len(pts) < 2:
            return float("nan"), float("nan")
        b = get_bundle(ds)
        need_time = bb in ("tisasrec", "tim4rec")
        t_orig = b.materialize_panel_tensors("original", pool, need_time_features=need_time)
        aff_idx = [i for i, f in enumerate(b.last_bucket_affected) if f]
        tops_f, tops_a = [], []
        for _, pt in pts:
            mdl = build_model(bb, b.num_items, pooling_mode=pool, max_len=50, hidden_size=hs, dropout=do).to(device)
            mdl.load_state_dict(load_legacy_state_dict(pt, bb, device), strict=True)
            _, preds = evaluate_panel(mdl, b.panels["original"], t_orig, b.idx_to_raw, device, need_time_features=need_time)
            tops_f.append([set(p["top10_list"]) for p in preds])
            tops_a.append([set(preds[i]["top10_list"]) for i in aff_idx])
        pairs = list(itertools.combinations(range(len(tops_f)), 2))
        cf = 100.0 * float(np.mean([np.mean([len(tops_f[a][u] & tops_f[b_][u]) / 10.0 for a, b_ in pairs]) for u in range(len(tops_f[0]))]))
        ca = 100.0 * float(np.mean([np.mean([len(tops_a[a][u] & tops_a[b_][u]) / 10.0 for a, b_ in pairs]) for u in range(len(tops_a[0]))])) if aff_idx else float("nan")
        return cf, ca

    # Group non-WBT runs by config key
    by_ck = defaultdict(list)
    for j in all_runs:
        if not j["wbt"]:
            by_ck[_cfg_key(j["cfg"])].append(j["met"])

    # Part A: Beauty 2x2 grid corners
    for bb in ("sasrec", "gru4rec"):
        for hs, do, lr in ((64, 0.2, 0.001), (64, 0.3, 0.0005), (128, 0.2, 0.001), (128, 0.3, 0.0005)):
            for pool in ("none", "lbsp_mean"):
                ck = ("beauty", bb, pool, 50, hs, do, lr, False, False, 1)
                mets = by_ck.get(ck, [])
                if not mets:
                    continue
                val_m = [m["best_validation"]["ndcg10"] * 1000.0 for m in mets if "best_validation" in m]
                cf, ca = _cross_seed_ov("beauty", bb, pool, hs, do, lr, False)
                r8_rows.append(
                    {
                        "section": "r8_beauty_2x2_grid", "dataset": "beauty", "backbone": bb, "pooling": pool,
                        "train_shuffle": 0, "hidden_size": hs, "dropout": do, "lr": lr, "n_seeds": len(mets),
                        "val_ndcg10_mean_e3": _fmt(_mean_sd(val_m)[0], 3),
                        "complete_ndcg10_mean_e3": _fmt(_mean_sd([m["accuracy"]["complete"]["ndcg10"] * 1000.0 for m in mets])[0], 3),
                        "complete_ndcg10_sd_e3": _fmt(_mean_sd([m["accuracy"]["complete"]["ndcg10"] * 1000.0 for m in mets])[1], 3),
                        "affected_ndcg10_mean_e3": _fmt(_mean_sd([m["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0 for m in mets])[0], 3),
                        "lb5_aff_ov": _fmt(_mean_sd([m["stability"]["last_bucket_5perm"]["affected"]["overlap10"] * 100.0 for m in mets])[0], 2),
                        "distinct_ov": "", "ref_minus_perm_aff_e3": "",
                        "cross_seed_full_ov": _fmt(cf, 2), "cross_seed_aff_ov": _fmt(ca, 2),
                    }
                )

    # Part B: Minor 5 TiSASRec Sports & Toys (and Beauty/ML-1M if available) Cross-Seed Overlap
    for ds in ("ml1m", "beauty", "sports", "toys"):
        ck = (ds, "tisasrec", "none", 50, 64, 0.2, 0.001, False, False, 1)
        mets = by_ck.get(ck, [])
        cf, ca = _cross_seed_ov(ds, "tisasrec", "none", 64, 0.2, 0.001, False)
        if mets or math.isfinite(cf):
            r8_rows.append(
                {
                    "section": "minor5_tisasrec_cross_seed", "dataset": ds, "backbone": "tisasrec", "pooling": "none",
                    "train_shuffle": 0, "hidden_size": 64, "dropout": 0.2, "lr": 0.001, "n_seeds": len(mets),
                    "val_ndcg10_mean_e3": "",
                    "complete_ndcg10_mean_e3": _fmt(_mean_sd([m["accuracy"]["complete"]["ndcg10"] * 1000.0 for m in mets])[0], 3) if mets else "",
                    "complete_ndcg10_sd_e3": _fmt(_mean_sd([m["accuracy"]["complete"]["ndcg10"] * 1000.0 for m in mets])[1], 3) if mets else "",
                    "affected_ndcg10_mean_e3": _fmt(_mean_sd([m["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0 for m in mets])[0], 3) if mets else "",
                    "lb5_aff_ov": _fmt(_mean_sd([m["stability"]["last_bucket_5perm"]["affected"]["overlap10"] * 100.0 for m in mets])[0], 2) if mets else "",
                    "distinct_ov": "", "ref_minus_perm_aff_e3": "",
                    "cross_seed_full_ov": _fmt(cf, 2), "cross_seed_aff_ov": _fmt(ca, 2),
                }
            )

    # Part C: R5 Plain Unpooled Shuffle OOD-Free Sensitivity & Ref-Perm Audit across all 5 datasets
    for ds in ALL_5_DATASETS:
        ck = (ds, "sasrec", "none", 50, 64, 0.2, 0.001, False, True, 1)
        mets = by_ck.get(ck, [])
        if not mets:
            continue
        b = get_bundle(ds)
        d_ovs = []
        for s in SEEDS_3:
            pt = ckpt_index.get((ck, False, s))
            if pt is not None:
                mdl = build_model("sasrec", b.num_items, pooling_mode="none", max_len=50).to(device)
                mdl.load_state_dict(load_legacy_state_dict(pt, "sasrec", device), strict=True)
                dr = evaluate_distinct_last_bucket_stability(mdl, b, "none", device, need_time=False, grain=1)
                if dr["n_users"] > 0:
                    d_ovs.append(dr["overlap10_distinct"] * 100.0)
        cf, ca = _cross_seed_ov(ds, "sasrec", "none", 64, 0.2, 0.001, True)
        r8_rows.append(
            {
                "section": "r5_shuffle_ood_free_ref", "dataset": ds, "backbone": "sasrec", "pooling": "none",
                "train_shuffle": 1, "hidden_size": 64, "dropout": 0.2, "lr": 0.001, "n_seeds": len(mets),
                "val_ndcg10_mean_e3": "",
                "complete_ndcg10_mean_e3": _fmt(_mean_sd([m["accuracy"]["complete"]["ndcg10"] * 1000.0 for m in mets])[0], 3),
                "complete_ndcg10_sd_e3": _fmt(_mean_sd([m["accuracy"]["complete"]["ndcg10"] * 1000.0 for m in mets])[1], 3),
                "affected_ndcg10_mean_e3": _fmt(_mean_sd([m["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0 for m in mets])[0], 3),
                "lb5_aff_ov": _fmt(_mean_sd([m["stability"]["last_bucket_5perm"]["affected"]["overlap10"] * 100.0 for m in mets])[0], 2),
                "distinct_ov": _fmt(_mean_sd(d_ovs)[0], 2) if d_ovs else "",
                "ref_minus_perm_aff_e3": _fmt(_mean_sd([m["ref_vs_perm_audit"]["affected_delta_ref_minus_lbperm_e3"] for m in mets if "ref_vs_perm_audit" in m])[0], 3),
                "cross_seed_full_ov": _fmt(cf, 2), "cross_seed_aff_ov": _fmt(ca, 2),
            }
        )

    _write_csv(out_dir / "ext2_grid_and_tisasrec.csv", r8_rows)
    print(f"[Ext2-Diag] 5/5 Wrote ext2_grid_and_tisasrec.csv ({len(r8_rows)} rows)", flush=True)
    print(f"[Ext2-Diag] ALL 5 EXTENDED SUITE I-B (REV-3) DIAGNOSTICS COMPLETE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
