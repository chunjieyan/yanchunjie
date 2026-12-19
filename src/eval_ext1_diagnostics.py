"""Extended Suite I Post-Hoc Diagnostics, Statistical Inference & Single-Process GPU Profiler.

Generates ten publication-ready CSV files under ``<runs-root>/rev2_results/`` covering
every major & minor item in Neurocomputing第一版审稿意见.docx:
  1. ext1_master_summary.csv             — Multi-seed (3 or 5 seeds) summary across all Ext1 configs.
  2. ext1_invariance_contrasts.csv            — Paired Student-t 95% CIs (df=4 / df=2), Holm/BH-FDR
                                           adjusted p-values, Sign/Wilcoxon & DerSimonian-Laird
                                           random-effects meta-analysis for M1 & M3.
  3. ext1_ref_vs_perm.csv             — Reference (source-row) vs mean random-perm NDCG@10 +
                                           within-bucket source-row ID & popularity correlations.
  4. ext1_spillover_isolation.csv     — Isolated All-Bucket stability on singleton-last-bucket
                                           users with earlier ties (|B_m|=1 & earlier multi-bucket).
  5. ext1_tuning_and_l200.csv         — ML-1M L=200 & d=128 tuned sweep + cross-seed canonical
                                           overlap (reproducibility comparison across methods).
  6. ext1_onlineretail_and_grain.csv  — Authentic simultaneous-checkout UCI Online Retail results
                                           + ML-1M 1s->60s->3600s->86400s fixed N=323 cohort table.
  7. ext1_mechanism_probes.csv        — Empirical mechanism evidence: (a) SASRec/TiSASRec final-query
                                           attention concentration, (b) 5-backbone input-gradient
                                           attribution inside B_m, (c) FMLP-Rec/BSARec spectral gain.
  8. ext1_rank_delta_cdf.csv     — Empirical quantiles/CDF of |Δrank| across all 5 datasets.
  9. ext1_bucket_stratified.csv  — 5-backbone (SASRec, TiSASRec, TiM4Rec, BSARec, ReaRec)
                                           bucket-size stratified overlap (k=2,3,4,5+) + exact distinct.
 10. ext1_single_proc_costs.csv  — Strictly single-process (WORKERS=1) single-GPU training
                                           epoch time + inference latency + peak VRAM across all
                                           backbones & pooling variants (incl. fixed O(B*L*D) Max).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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

ALL_5_DATASETS = ("ml1m", "beauty", "sports", "toys", "onlineretail")
ORIG_4_DATASETS = ("ml1m", "beauty", "sports", "toys")
SEEDS_5 = (42, 2026, 3407, 1001, 2025)
SEEDS_3 = (42, 2026, 3407)


def _write_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _mean_sd(vals: Sequence[float]) -> Tuple[float, float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return float("nan"), float("nan")
    m = statistics.mean(clean)
    sd = statistics.stdev(clean) if len(clean) > 1 else 0.0
    return m, sd


def _paired_stats(diffs: Sequence[float]) -> Tuple[float, float, float, float, float]:
    """Return (mean, sd, ci_lo, ci_hi, two_sided_t_pvalue) for paired diffs."""
    vals = [float(d) for d in diffs if math.isfinite(float(d))]
    n = len(vals)
    if n == 0:
        return (float("nan"),) * 5
    if n == 1:
        return vals[0], float("nan"), float("nan"), float("nan"), float("nan")
    m = statistics.mean(vals)
    sd = statistics.stdev(vals)
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * se
    if se <= 1e-12:
        pv = 0.0 if abs(m) > 1e-12 else 1.0
    else:
        pv = float(2.0 * stats.t.sf(abs(m) / se, df=n - 1))
    return m, sd, m - half, m + half, pv


def _holm_bh_adjust(pvals: List[float]) -> Tuple[List[float], List[float]]:
    """Return (holm_adjusted, bh_fdr_adjusted) lists matching input order."""
    k = len(pvals)
    if k == 0:
        return [], []
    valid_idx = [i for i, p in enumerate(pvals) if math.isfinite(p)]
    holm = [float("nan")] * k
    bh = [float("nan")] * k
    m = len(valid_idx)
    if m == 0:
        return holm, bh
    order = sorted(valid_idx, key=lambda i: pvals[i])
    running_h = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, pvals[idx] * (m - rank))
        running_h = max(running_h, adj)
        holm[idx] = running_h
    running_b = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        adj = min(1.0, pvals[idx] * m / (rank + 1))
        running_b = min(running_b, adj)
        bh[idx] = running_b
    return holm, bh


def _dl_random_effects(effects: List[float], ses: List[float]) -> dict:
    """DerSimonian-Laird random-effects meta-analysis across cells."""
    pairs = [(e, s) for e, s in zip(effects, ses) if math.isfinite(e) and math.isfinite(s)]
    k = len(pairs)
    if k < 2:
        return {"k": k, "mu": float("nan"), "lo": float("nan"), "hi": float("nan"), "z": float("nan"), "p": float("nan"), "I2": float("nan")}
    y = np.array([p[0] for p in pairs], dtype=float)
    v = np.maximum(np.array([p[1] for p in pairs], dtype=float) ** 2, 1e-12)
    w = 1.0 / v
    mu_fe = float(np.sum(w * y) / np.sum(w))
    Q = float(np.sum(w * (y - mu_fe) ** 2))
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - (k - 1)) / max(C, 1e-12))
    w_re = 1.0 / (v + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = math.sqrt(1.0 / float(np.sum(w_re)))
    z = mu_re / se_re
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    I2 = max(0.0, 100.0 * (Q - (k - 1)) / Q) if Q > 0 else 0.0
    return {"k": k, "mu": mu_re, "lo": mu_re - 1.96 * se_re, "hi": mu_re + 1.96 * se_re, "z": z, "p": p, "I2": I2}


def _fmt(v: float, ndigits: int = 4) -> object:
    if v is None or not math.isfinite(float(v)):
        return ""
    return round(float(v), ndigits)


def _seed_u64(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little", signed=False)


def _fast_spearman_pos(vals: Sequence) -> Optional[float]:
    k = len(vals)
    if k == 2:
        return 1.0 if vals[0] < vals[1] else (-1.0 if vals[0] > vals[1] else None)
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * k
    i = 0
    while i < k:
        j = i
        while j + 1 < k and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_r = 0.5 * (i + j)
        for t in range(i, j + 1):
            ranks[indexed[t][0]] = avg_r
        i = j + 1
    mr = 0.5 * (k - 1)
    num = sum((p - mr) * (r - mr) for p, r in enumerate(ranks))
    dx = sum((p - mr) ** 2 for p in range(k))
    dy = sum((r - mr) ** 2 for r in ranks)
    return num / math.sqrt(dx * dy) if dy > 0 else None


# =============================================================================
# Config Key Helper (uniquely identifies any Ext1 experiment cell)
# =============================================================================
ConfigKey = Tuple[str, str, str, int, int, float, float, bool, bool, int]  # without seed


def _cfg_key(cfg: dict) -> ConfigKey:
    hp = cfg.get("hyperparameters", {})
    return (
        cfg["dataset"],
        cfg["backbone"],
        cfg["pooling_mode"],
        int(hp.get("max_len", cfg.get("max_len", 50))),
        int(hp.get("hidden_size", cfg.get("hidden_size", 64))),
        round(float(hp.get("dropout", cfg.get("dropout", 0.2))), 4),
        round(float(hp.get("lr", cfg.get("lr", 0.001))), 6),
        bool(cfg.get("strict_cross_bucket_train", False)),
        bool(cfg.get("train_shuffle_buckets", False)),
        int(cfg.get("time_grain", 1)),
    )


def discover_rev2_jobs(runs_root: Path) -> List[dict]:
    jobs = []
    seen = set()
    for done in sorted(runs_root.glob("*/*/COMPLETED.json")):
        jdir = done.parent
        cfg_p, met_p, pt_p = jdir / "config.json", jdir / "metrics.json", jdir / "best_model.pt"
        if not (cfg_p.is_file() and met_p.is_file()):
            continue
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        if cfg.get("whole_bucket_trunc", False):
            continue
        met = json.loads(met_p.read_text(encoding="utf-8"))
        k = (_cfg_key(cfg), int(cfg["seed"]))
        seen.add(k)
        jobs.append({"block": jdir.parent.name, "dir": jdir, "cfg": cfg, "met": met, "pt": pt_p if pt_p.is_file() else None})

    for ptr in sorted(runs_root.glob("*/*/REUSED_POINTER.json")):
        info = json.loads(ptr.read_text(encoding="utf-8"))
        if info.get("source") == "legacy_42":
            continue
        pt_p = Path(info["reused_checkpoint"])
        if not pt_p.is_file():
            continue
        src_dir = pt_p.parent
        cfg_p, met_p = src_dir / "config.json", src_dir / "metrics.json"
        if not (cfg_p.is_file() and met_p.is_file()):
            continue
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        if "backbone" not in cfg or "pooling_mode" not in cfg:
            continue
        met = json.loads(met_p.read_text(encoding="utf-8"))
        k = (_cfg_key(cfg), int(cfg["seed"]))
        if k not in seen:
            seen.add(k)
            jobs.append({"block": ptr.parent.parent.name, "dir": src_dir, "cfg": cfg, "met": met, "pt": pt_p})
    return jobs


# =============================================================================
# M8 Mechanism Probes: Attention Concentration, Input Gradients, Frequency Response
# =============================================================================
def run_m8_probes_for_model(
    model: torch.nn.Module,
    backbone: str,
    bundle: FrozenDatasetBundle,
    device: torch.device,
    max_users: int = 1000,
) -> dict:
    """Compute M8 empirical mechanism metrics on all test users with |B_m| >= 2."""
    model.eval()
    orig = bundle.panels["original"]
    multi_rows = [r for r in orig if r["last_bucket_size"] >= 2][:max_users]
    if not multi_rows:
        return {}
    need_time = backbone in ("tisasrec", "tim4rec")
    tensors = bundle.materialize_panel_tensors("original", "none", need_time_features=need_time, rows_override=multi_rows)
    n = len(multi_rows)
    L = bundle.max_len

    out: dict = {"n_multi_users_probed": n}

    # Probe A: Final-query attention concentration (SASRec)
    if backbone == "sasrec" and hasattr(model, "extract_last_query_attention"):
        l1_last, l1_early_mean, l2_last, l2_early_mean = [], [], [], []
        l1_bm_sum, l2_bm_sum = [], []
        bs = 256
        for s0 in range(0, n, bs):
            s1 = min(s0 + bs, n)
            seq_t = torch.from_numpy(tensors["seq"][s0:s1]).long().to(device)
            grp_t = torch.from_numpy(tensors["group_positions"][s0:s1]).long().to(device)
            nt_t = torch.from_numpy(tensors["num_tokens"][s0:s1]).long().to(device)
            w_layers = model.extract_last_query_attention(seq_t, grp_t, nt_t)
            w0 = w_layers[0].cpu().numpy()
            w1 = w_layers[-1].cpu().numpy()
            for idx_b, row in enumerate(multi_rows[s0:s1]):
                k = min(int(row["last_bucket_size"]), int(tensors["num_tokens"][s0 + idx_b]))
                if k < 2:
                    continue
                # Right-aligned: last bucket occupies [L-k .. L-1], very last token is L-1
                l1_last.append(float(w0[idx_b, L - 1]))
                l1_early_mean.append(float(np.mean(w0[idx_b, L - k : L - 1])))
                l1_bm_sum.append(float(np.sum(w0[idx_b, L - k : L])))
                l2_last.append(float(w1[idx_b, L - 1]))
                l2_early_mean.append(float(np.mean(w1[idx_b, L - k : L - 1])))
                l2_bm_sum.append(float(np.sum(w1[idx_b, L - k : L])))
        out["attn_l1_last_pos"] = float(np.mean(l1_last))
        out["attn_l1_early_bm_mean"] = float(np.mean(l1_early_mean))
        out["attn_l1_asymmetry_ratio"] = float(np.mean(l1_last) / max(np.mean(l1_early_mean), 1e-12))
        out["attn_l2_last_pos"] = float(np.mean(l2_last))
        out["attn_l2_early_bm_mean"] = float(np.mean(l2_early_mean))
        out["attn_l2_asymmetry_ratio"] = float(np.mean(l2_last) / max(np.mean(l2_early_mean), 1e-12))
        out["attn_l2_bm_total_mass"] = float(np.mean(l2_bm_sum))

    # Probe B: Architecture-agnostic Input-Embedding Gradient Attribution ||d logit_top1 / d e_t||_2
    # Works identically across SASRec, TiSASRec, TiM4Rec, BSARec, GRU4Rec, FMLP-Rec!
    grad_last_share_bm = []
    grad_asymmetry_ratio = []
    grad_bm_share_total = []
    saved_emb = {}

    def _hook(_mod, _inp, output):
        output.retain_grad()
        saved_emb["e"] = output

    handle = model.item_embedding.register_forward_hook(_hook)
    try:
        bs = 128
        with torch.backends.cudnn.flags(enabled=False):
            for s0 in range(0, n, bs):
                s1 = min(s0 + bs, n)
                model.zero_grad(set_to_none=True)
                seq_t = torch.from_numpy(tensors["seq"][s0:s1]).long().to(device)
                grp_t = torch.from_numpy(tensors["group_positions"][s0:s1]).long().to(device)
                nt_t = torch.from_numpy(tensors["num_tokens"][s0:s1]).long().to(device)
                seen_t = torch.from_numpy(tensors["seen_mask"][s0:s1]).long().to(device)
                tm_t = None
                if need_time:
                    off_t = torch.from_numpy(tensors["token_offsets"][s0:s1]).long().to(device)
                    scl_t = torch.from_numpy(tensors["token_scales"][s0:s1]).long().to(device)
                    tm_t = build_time_matrix_gpu(off_t, scl_t, nt_t)

                with torch.enable_grad():
                    scores = model.score_all(seq_t, grp_t, nt_t, tm_t)
                    masked = scores.clone()
                    masked[:, 0] = -1e9
                    masked.scatter_(1, seen_t, -1e9)
                    top1_val = masked.max(dim=1).values.sum()
                    top1_val.backward()

                gnorm = saved_emb["e"].grad.detach().norm(dim=-1).cpu().numpy()  # [B, L]
                for idx_b, row in enumerate(multi_rows[s0:s1]):
                    nt_i = int(tensors["num_tokens"][s0 + idx_b])
                    k = min(int(row["last_bucket_size"]), nt_i)
                    if k < 2:
                        continue
                    valid_g = gnorm[idx_b, L - nt_i : L]
                    bm_g = gnorm[idx_b, L - k : L]
                    tot_sum = float(np.sum(valid_g))
                    bm_sum = float(np.sum(bm_g))
                    if tot_sum > 1e-12 and bm_sum > 1e-12:
                        g_last = float(bm_g[-1])
                        g_early = float(np.mean(bm_g[:-1]))
                        grad_last_share_bm.append(g_last / bm_sum)
                        grad_bm_share_total.append(bm_sum / tot_sum)
                        if g_early > 1e-12:
                            grad_asymmetry_ratio.append(g_last / g_early)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    if grad_last_share_bm:
        out["grad_last_pos_share_in_bm"] = float(np.mean(grad_last_share_bm))
        out["grad_bm_share_in_seq"] = float(np.mean(grad_bm_share_total))
        out["grad_last_vs_early_bm_ratio"] = float(np.median(grad_asymmetry_ratio)) if grad_asymmetry_ratio else float("nan")

    # Probe C: Learned Spectral / Frequency Response (FMLP-Rec & BSARec)
    if backbone == "fmlprec":
        low_m, high_m = [], []
        for name, p in model.named_parameters():
            if "complex_weight" in name:
                mag = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2).detach().cpu().numpy()  # [1, F, D]
                n_f = mag.shape[1]
                cut = max(2, n_f // 4)
                low_m.append(float(np.mean(mag[:, :cut, :])))
                high_m.append(float(np.mean(mag[:, -cut:, :])))
        if low_m:
            out["freq_low_gain_mean"] = float(np.mean(low_m))
            out["freq_high_gain_mean"] = float(np.mean(high_m))
            out["freq_low_to_high_ratio"] = float(np.mean(low_m) / max(np.mean(high_m), 1e-12))

    if backbone == "bsarec":
        betas = []
        for name, p in model.named_parameters():
            if "sqrt_beta" in name:
                b = (p.detach() ** 2).cpu().numpy()
                betas.append(float(np.mean(b)))
        if betas:
            mb = float(np.mean(betas))
            out["bsarec_mean_beta_highpass"] = mb
            out["bsarec_lowpass_weight_share"] = 1.0 / (1.0 + mb)

    return out


# =============================================================================
# Minor 3 / 4 / 5: Strictly Single-Process Single-GPU Train + Inference Profiler
# =============================================================================
def benchmark_single_proc_train_and_infer(
    backbone: str,
    pooling_mode: str,
    bundle: FrozenDatasetBundle,
    device: torch.device,
    timed_epochs: int = 3,
    infer_repeats: int = 5,
    smoke: bool = False,
) -> dict:
    """Measure isolated single-process 1-epoch training time + peak VRAM + full-panel batch-256 inference."""
    need_time = backbone in ("tisasrec", "tim4rec")
    is_cl = backbone == "ticoserec"
    is_reasoning = backbone == "rearec"

    max_pos = 1024 if smoke else None
    td = bundle.materialize_train_tensors(
        pooling_mode=pooling_mode, need_time_features=need_time, need_raw_buckets=is_cl, max_positions=max_pos
    )
    seq_gpu = torch.from_numpy(td["seq"]).to(device=device, dtype=torch.long)
    grp_gpu = torch.from_numpy(td["group_positions"]).to(device=device, dtype=torch.long)
    nt_gpu = torch.from_numpy(td["num_tokens"]).to(device=device, dtype=torch.long)
    tgt_gpu = torch.from_numpy(td["targets"]).to(device=device, dtype=torch.long)
    off_gpu = torch.from_numpy(td["token_offsets"]).to(device=device, dtype=torch.long) if need_time else None
    scl_gpu = torch.from_numpy(td["token_scales"]).to(device=device, dtype=torch.long) if need_time else None
    rb_gpu = torch.from_numpy(td["raw_buckets"]).to(device=device, dtype=torch.long) if is_cl else None
    rl_gpu = torch.from_numpy(td["raw_lengths"]).to(device=device, dtype=torch.long) if is_cl else None

    model = build_model(backbone, bundle.num_items, pooling_mode=pooling_mode, max_len=bundle.max_len).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    n_train = int(seq_gpu.size(0))
    bs = 128
    gen = torch.Generator(device=device).manual_seed(42)

    def _run_one_epoch() -> None:
        model.train()
        order = torch.randperm(n_train, generator=gen, device=device)
        for s0 in range(0, n_train, bs):
            idx = order[s0 : s0 + bs]
            b_tm = build_time_matrix_gpu(off_gpu[idx], scl_gpu[idx], nt_gpu[idx]) if need_time else None
            opt.zero_grad(set_to_none=True)
            if is_reasoning:
                ce, pl, cl = model.prl_training_losses(seq_gpu[idx], grp_gpu[idx], nt_gpu[idx], tgt_gpu[idx], epoch=1, rng_gen=gen)
                loss = ce + model.pl_weight * pl + model.cl_weight * cl
            else:
                sc = model.score_all(seq_gpu[idx], grp_gpu[idx], nt_gpu[idx], b_tm)
                ce = F.cross_entropy(sc[:, 1:], tgt_gpu[idx] - 1)
                if is_cl:
                    s1, g1, nt1 = _ticoserec_augment_batch(seq_gpu[idx], rb_gpu[idx], rl_gpu[idx], model.mask_token_id, pooling_mode, gen)
                    s2, g2, nt2 = _ticoserec_augment_batch(seq_gpu[idx], rb_gpu[idx], rl_gpu[idx], model.mask_token_id, pooling_mode, gen)
                    z12 = model.encode(torch.cat([s1, s2], 0), torch.cat([g1, g2], 0), torch.cat([nt1, nt2], 0))
                    z1, z2 = z12.chunk(2, dim=0)
                    loss = ce + model.cl_weight * model.contrastive_loss(z1, z2)
                else:
                    loss = ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    # 1 warm-up epoch outside timing
    _run_one_epoch()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    ep_times = []
    n_rep = 1 if smoke else timed_epochs
    for _ in range(n_rep):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _run_one_epoch()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_times.append(time.perf_counter() - t0)
    train_peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    # Unified inference benchmark on the exact same GPU
    inf = benchmark_inference(
        model, bundle, pooling_mode, device, need_time=need_time, eval_batch_size=256, repeats=(2 if smoke else infer_repeats)
    )
    del model, opt, seq_gpu, grp_gpu, nt_gpu, tgt_gpu, off_gpu, scl_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tm, tsd = _mean_sd(ep_times)
    return {
        "num_params": num_params,
        "train_epoch_mean_s": round(tm, 4),
        "train_epoch_sd_s": round(tsd, 4),
        "train_peak_vram_mib": round(train_peak_mb, 2),
        "infer_panel_mean_ms": round(inf["mean_seconds"] * 1000.0, 2),
        "infer_ms_per_user_b256": round(inf["ms_per_user"], 5),
        "infer_peak_vram_mib": round(inf["peak_vram_mb"], 2),
    }


# =============================================================================
# Main Extended Suite I Diagnostic Runner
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

    out_dir = args.runs_root / "rev2_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    rev2_jobs = discover_rev2_jobs(args.runs_root)
    legacy_pts = discover_legacy_sasrec(args.project_root, args.data_root, args.project_root / "legacy_sasrec_pts")
    extra_roots = [Path(p.strip()) for p in args.extra_runs_roots.split(",") if p.strip()]
    extra_pts = discover_extra_checkpoints(extra_roots)
    print(
        f"[Ext1-Diag] Discovered {len(rev2_jobs)} Ext1 jobs, {len(legacy_pts)} legacy SASRec pts, "
        f"{len(extra_pts)} extra Stage 1-4 pts.",
        flush=True,
    )

    bundles_cache: Dict[Tuple[str, int], FrozenDatasetBundle] = {}

    def get_bundle(ds: str, max_len: int = MAX_LEN) -> FrozenDatasetBundle:
        k = (ds, max_len)
        if k not in bundles_cache:
            bundles_cache[k] = FrozenDatasetBundle(ds, args.data_root, args.project_root, verify_hashes=False, max_len=max_len)
        return bundles_cache[k]

    # Index checkpoints and per-seed metrics
    ckpt_index: Dict[Tuple[ConfigKey, int], Path] = {}
    seed_metrics: Dict[Tuple[ConfigKey, int], dict] = {}
    grouped: Dict[ConfigKey, List[dict]] = defaultdict(list)

    # First seed with extra Stage 1-4 checkpoints
    for (ds, bb, pool, st, gr, s), pt in extra_pts.items():
        ck = (ds, bb, pool, 50, 64, 0.2, 0.001, st, False, gr)
        ckpt_index[(ck, s)] = pt

    # Evaluate legacy SASRec checkpoints cleanly if present (covers original 3-seed SASRec Control/LBSP)
    for (ds, pool, s), pt in sorted(legacy_pts.items()):
        ck = (ds, "sasrec", pool, 50, 64, 0.2, 0.001, False, False, 1)
        ckpt_index[(ck, s)] = pt
        b = get_bundle(ds, 50)
        m = build_model("sasrec", b.num_items, pooling_mode=pool, max_len=50).to(device)
        m.load_state_dict(load_legacy_state_dict(pt, "sasrec", device), strict=True)
        orig_t = b.materialize_panel_tensors("original", pool, need_time_features=False)
        _, orig_p = evaluate_panel(m, b.panels["original"], orig_t, b.idx_to_raw, device)
        ranks = [p["rank"] for p in orig_p]
        lb_aff = [i for i, f in enumerate(b.last_bucket_affected) if f]
        warm_i = [i for i, f in enumerate(b.warm_mask) if f]
        pool_i = [i for i, r in enumerate(b.panels["original"]) if r["last_bucket_size"] >= 2]
        sing_i = [i for i, r in enumerate(b.panels["original"]) if r["last_bucket_size"] == 1]
        ab_only = [i for i, f in enumerate(b.ab_only_early_affected) if f]
        # Also evaluate 5-perm LB & AB so legacy models have M2 & M4 metrics!
        lb_five, ab_five = [], []
        for ps in PERMUTATION_SEEDS:
            tp = b.materialize_panel_tensors(f"perm_seed{ps}", pool, need_time_features=False)
            _, pp = evaluate_panel(m, b.panels[f"perm_seed{ps}"], tp, b.idx_to_raw, device)
            lb_five.append(pp)
            ta = b.materialize_panel_tensors(f"allbucket_seed{ps}", pool, need_time_features=False)
            _, pa = evaluate_panel(m, b.panels[f"allbucket_seed{ps}"], ta, b.idx_to_raw, device)
            ab_five.append(pa)
        p_comp = [metrics_from_ranks([x["rank"] for x in pp])["ndcg10"] for pp in lb_five]
        p_aff = [metrics_from_ranks([pp[i]["rank"] for i in lb_aff])["ndcg10"] for pp in lb_five]
        met_leg = {
            "seed": s,
            "accuracy": {
                "complete": metrics_from_ranks(ranks),
                "last_bucket_affected": metrics_from_ranks([ranks[i] for i in lb_aff]),
                "warm": metrics_from_ranks([ranks[i] for i in warm_i]),
                "pooled_last_bucket": metrics_from_ranks([ranks[i] for i in pool_i]),
                "singleton_last_bucket": metrics_from_ranks([ranks[i] for i in sing_i]),
            },
            "ref_vs_perm_audit": {
                "complete_ref_ndcg10": metrics_from_ranks(ranks)["ndcg10"],
                "complete_lb5perm_mean_ndcg10": float(np.mean(p_comp)),
                "complete_delta_ref_minus_lbperm_e3": (metrics_from_ranks(ranks)["ndcg10"] - float(np.mean(p_comp))) * 1000.0,
                "affected_ref_ndcg10": metrics_from_ranks([ranks[i] for i in lb_aff])["ndcg10"],
                "affected_lb5perm_mean_ndcg10": float(np.mean(p_aff)),
                "affected_delta_ref_minus_lbperm_e3": (metrics_from_ranks([ranks[i] for i in lb_aff])["ndcg10"] - float(np.mean(p_aff))) * 1000.0,
            },
            "stability": {
                "last_bucket_5perm": {"affected": stability_summary(lb_five, lb_aff)},
                "all_bucket_5perm": {
                    "all_bucket_affected": stability_summary(ab_five, [i for i, f in enumerate(b.all_bucket_affected) if f]),
                    "ab_only_early_affected": stability_summary(ab_five, ab_only),
                },
            },
        }
        seed_metrics[(ck, s)] = met_leg
        grouped[ck].append(met_leg)

    # Overlay Ext1 completed runs (takes precedence if newly trained)
    for j in rev2_jobs:
        ck = _cfg_key(j["cfg"])
        s = int(j["cfg"]["seed"])
        if j["pt"] is not None:
            ckpt_index[(ck, s)] = j["pt"]
        seed_metrics[(ck, s)] = j["met"]
        # Replace any duplicate seed in grouped
        grouped[ck] = [m for m in grouped[ck] if int(m.get("seed", -1)) != s] + [j["met"]]

    # -------------------------------------------------------------------------
    # 1. ext1_master_summary.csv
    # -------------------------------------------------------------------------
    master_rows = []
    for ck in sorted(grouped.keys()):
        ds, bb, pool, ml, hs, do, lr, st, shuf, gr = ck
        mets = grouped[ck]
        row = {
            "dataset": ds, "backbone": bb, "pooling": pool, "max_len": ml, "hidden_size": hs,
            "dropout": do, "lr": lr, "strict_train": int(st), "train_shuffle": int(shuf),
            "time_grain": gr, "n_seeds": len(mets),
        }
        for pop in ("complete", "warm", "last_bucket_affected", "pooled_last_bucket", "singleton_last_bucket"):
            vals = [m["accuracy"][pop]["ndcg10"] * 1000.0 for m in mets if pop in m.get("accuracy", {}) and m["accuracy"][pop]["ndcg10"] is not None]
            mn, sd = _mean_sd(vals)
            row[f"{pop}_ndcg10_mean_e3"] = _fmt(mn, 3)
            row[f"{pop}_ndcg10_sd_e3"] = _fmt(sd, 3)
        for sc, sub, col in (
            ("last_bucket_5perm", "affected", "lb5_aff"),
            ("all_bucket_5perm", "all_bucket_affected", "ab5_aff"),
            ("all_bucket_5perm", "ab_only_early_affected", "ab5_early_only"),
        ):
            ovs = [m["stability"][sc][sub]["overlap10"] * 100.0 for m in mets if sc in m.get("stability", {}) and sub in m["stability"][sc] and m["stability"][sc][sub].get("overlap10") is not None]
            hfs = [m["stability"][sc][sub]["hitflip"] * 100.0 for m in mets if sc in m.get("stability", {}) and sub in m["stability"][sc] and m["stability"][sc][sub].get("hitflip") is not None]
            row[f"{col}_ov_mean"] = _fmt(_mean_sd(ovs)[0], 2)
            row[f"{col}_hf_mean"] = _fmt(_mean_sd(hfs)[0], 2)
        d_refs = [m["ref_vs_perm_audit"]["affected_delta_ref_minus_lbperm_e3"] for m in mets if "ref_vs_perm_audit" in m]
        row["m2_aff_ref_minus_perm_e3"] = _fmt(_mean_sd(d_refs)[0], 3)
        master_rows.append(row)
    _write_csv(out_dir / "ext1_master_summary.csv", master_rows)
    print(f"[Ext1-Diag] 1/10 Wrote ext1_master_summary.csv ({len(master_rows)} rows)", flush=True)

    # -------------------------------------------------------------------------
    # 2. ext1_invariance_contrasts.csv (with Holm, BH-FDR, Sign, Wilcoxon & DL-RE Meta!)
    # -------------------------------------------------------------------------
    contrast_defs = [
        # (name, datasets, backbones, a=(pool,st,shuf), b=(pool,st,shuf))
        ("m1_lbsp_mean_vs_raw", ALL_5_DATASETS, ("sasrec", "tim4rec"), ("lbsp_mean", False, False), ("none", False, False)),
        ("m1_lbsp_mean_vs_id_canon", ALL_5_DATASETS, ("sasrec", "tim4rec"), ("lbsp_mean", False, False), ("lbsp_canon", False, False)),
        ("m1_lbsp_mean_vs_pop_canon", ALL_5_DATASETS, ("sasrec", "tim4rec"), ("lbsp_mean", False, False), ("lbsp_pop_canon", False, False)),
        ("m1_lbsp_mean_vs_lb_tied_pos", ALL_5_DATASETS, ("sasrec",), ("lbsp_mean", False, False), ("lb_tied_pos", False, False)),
        ("m1_lbsp_mean_vs_shuffle_canon", ALL_5_DATASETS, ("sasrec", "tim4rec"), ("lbsp_mean", False, False), ("lbsp_canon", False, True)),
        ("m1_lb_tied_pos_vs_raw", ALL_5_DATASETS, ("sasrec",), ("lb_tied_pos", False, False), ("none", False, False)),
        ("m1_lb_tied_pos_vs_id_canon", ALL_5_DATASETS, ("sasrec",), ("lb_tied_pos", False, False), ("lbsp_canon", False, False)),
        ("m1_shuffle_canon_vs_raw", ALL_5_DATASETS, ("sasrec", "tim4rec"), ("lbsp_canon", False, True), ("none", False, False)),
        ("m1_shuffle_pop_canon_vs_raw", ALL_5_DATASETS, ("sasrec",), ("lbsp_pop_canon", False, True), ("none", False, False)),
        ("m1_shuffle_unpooled_vs_raw", ALL_5_DATASETS, ("sasrec",), ("none", False, True), ("none", False, False)),
        ("m1_shuffle_lbsp_vs_lbsp_mean", ORIG_4_DATASETS, ("sasrec",), ("lbsp_mean", False, True), ("lbsp_mean", False, False)),
        ("m1_lbsp_card_vs_lbsp_mean", ALL_5_DATASETS, ("sasrec",), ("lbsp_mean_card", False, False), ("lbsp_mean", False, False)),
        ("m1_lbsp_max_vs_lbsp_mean", ORIG_4_DATASETS, ("sasrec",), ("lbsp_max", False, False), ("lbsp_mean", False, False)),
        ("m1_ab_tied_pos_vs_raw", ALL_5_DATASETS, ("sasrec",), ("ab_tied_pos", False, False), ("none", False, False)),
        ("m3_strict_lbsp_vs_strict_raw", ORIG_4_DATASETS, ("sasrec", "tim4rec"), ("lbsp_mean", True, False), ("none", True, False)),
        ("m3_strict_lbsp_vs_strict_canon", ORIG_4_DATASETS, ("sasrec", "tim4rec"), ("lbsp_mean", True, False), ("lbsp_canon", True, False)),
        ("m3_strict_raw_vs_allnext_raw", ORIG_4_DATASETS, ("sasrec", "tim4rec"), ("none", True, False), ("none", False, False)),
        ("m3_strict_lbsp_vs_allnext_lbsp", ORIG_4_DATASETS, ("sasrec", "tim4rec"), ("lbsp_mean", True, False), ("lbsp_mean", False, False)),
    ]
    contrast_rows = []
    for cname, dss, bbs, (ap, ast, ash), (bp, bst, bsh) in contrast_defs:
        block_rows = []
        for ds in dss:
            for bb in bbs:
                cka = (ds, bb, ap, 50, 64, 0.2, 0.001, ast, ash, 1)
                ckb = (ds, bb, bp, 50, 64, 0.2, 0.001, bst, bsh, 1)
                df_full, df_aff, df_pool, df_sing = [], [], [], []
                for s in SEEDS_5:
                    if (cka, s) in seed_metrics and (ckb, s) in seed_metrics:
                        ma, mb = seed_metrics[(cka, s)]["accuracy"], seed_metrics[(ckb, s)]["accuracy"]
                        df_full.append((ma["complete"]["ndcg10"] - mb["complete"]["ndcg10"]) * 1000.0)
                        df_aff.append((ma["last_bucket_affected"]["ndcg10"] - mb["last_bucket_affected"]["ndcg10"]) * 1000.0)
                        if "pooled_last_bucket" in ma and "pooled_last_bucket" in mb:
                            df_pool.append((ma["pooled_last_bucket"]["ndcg10"] - mb["pooled_last_bucket"]["ndcg10"]) * 1000.0)
                        if "singleton_last_bucket" in ma and "singleton_last_bucket" in mb:
                            df_sing.append((ma["singleton_last_bucket"]["ndcg10"] - mb["singleton_last_bucket"]["ndcg10"]) * 1000.0)
                if not df_full:
                    continue
                fm, fsd, flo, fhi, fp = _paired_stats(df_full)
                am, asd, alo, ahi, apv = _paired_stats(df_aff)
                pm, _, plo, phi, _ = _paired_stats(df_pool)
                sm, _, slo, shi, _ = _paired_stats(df_sing)
                block_rows.append(
                    {
                        "row_type": "cell", "contrast": cname, "dataset": ds, "backbone": bb,
                        "n_seeds": len(df_full),
                        "delta_full_mean_e3": _fmt(fm, 3), "delta_full_sd_e3": _fmt(fsd, 3),
                        "delta_full_ci_lo": _fmt(flo, 3), "delta_full_ci_hi": _fmt(fhi, 3),
                        "full_p_raw": fp,
                        "delta_aff_mean_e3": _fmt(am, 3), "delta_aff_ci_lo": _fmt(alo, 3),
                        "delta_aff_ci_hi": _fmt(ahi, 3),
                        "aff_p_raw": apv,
                        "delta_pooled_mean_e3": _fmt(pm, 3), "delta_singleton_mean_e3": _fmt(sm, 3),
                        "_f_se": (fsd / math.sqrt(len(df_full))) if math.isfinite(fsd) else float("nan"),
                        "_a_se": (asd / math.sqrt(len(df_aff))) if math.isfinite(asd) else float("nan"),
                        "_fm": fm, "_am": am,
                    }
                )
        # Apply Holm & BH-FDR within each contrast family + append cross-cell meta-analysis row!
        if block_rows:
            fh, fb = _holm_bh_adjust([r["full_p_raw"] for r in block_rows])
            ah, ab = _holm_bh_adjust([r["aff_p_raw"] for r in block_rows])
            for r, x1, x2, y1, y2 in zip(block_rows, fh, fb, ah, ab):
                r["full_p_raw"] = _fmt(r["full_p_raw"], 5)
                r["full_p_holm"] = _fmt(x1, 5)
                r["full_p_bh"] = _fmt(x2, 5)
                r["aff_p_raw"] = _fmt(r["aff_p_raw"], 5)
                r["aff_p_holm"] = _fmt(y1, 5)
                r["aff_p_bh"] = _fmt(y2, 5)
            f_effs = [r["_fm"] for r in block_rows]
            a_effs = [r["_am"] for r in block_rows]
            f_meta = _dl_random_effects(f_effs, [r["_f_se"] for r in block_rows])
            a_meta = _dl_random_effects(a_effs, [r["_a_se"] for r in block_rows])
            k_c = len(block_rows)
            f_pos = sum(1 for v in f_effs if v > 0)
            a_pos = sum(1 for v in a_effs if v > 0)
            sign_f = float(stats.binomtest(f_pos, k_c, 0.5).pvalue) if k_c >= 2 else float("nan")
            sign_a = float(stats.binomtest(a_pos, k_c, 0.5).pvalue) if k_c >= 2 else float("nan")
            wilc_f = float(stats.wilcoxon(f_effs).pvalue) if k_c >= 2 and any(abs(v) > 1e-12 for v in f_effs) else float("nan")
            wilc_a = float(stats.wilcoxon(a_effs).pvalue) if k_c >= 2 and any(abs(v) > 1e-12 for v in a_effs) else float("nan")
            for r in block_rows:
                for tmpk in ("_f_se", "_a_se", "_fm", "_am"):
                    r.pop(tmpk, None)
                contrast_rows.append(r)
            contrast_rows.append(
                {
                    "row_type": "META_SUMMARY", "contrast": cname, "dataset": f"ALL({k_c})", "backbone": f"pos={f_pos}/{k_c}|aff={a_pos}/{k_c}",
                    "n_seeds": k_c,
                    "delta_full_mean_e3": _fmt(f_meta["mu"], 3), "delta_full_sd_e3": _fmt(f_meta["I2"], 1),
                    "delta_full_ci_lo": _fmt(f_meta["lo"], 3), "delta_full_ci_hi": _fmt(f_meta["hi"], 3),
                    "full_p_raw": _fmt(f_meta["p"], 6), "full_p_holm": _fmt(sign_f, 6), "full_p_bh": _fmt(wilc_f, 6),
                    "delta_aff_mean_e3": _fmt(a_meta["mu"], 3), "delta_aff_ci_lo": _fmt(a_meta["lo"], 3),
                    "delta_aff_ci_hi": _fmt(a_meta["hi"], 3),
                    "aff_p_raw": _fmt(a_meta["p"], 6), "aff_p_holm": _fmt(sign_a, 6), "aff_p_bh": _fmt(wilc_a, 6),
                    "delta_pooled_mean_e3": "", "delta_singleton_mean_e3": "",
                }
            )
    _write_csv(out_dir / "ext1_invariance_contrasts.csv", contrast_rows)
    print(f"[Ext1-Diag] 2/10 Wrote ext1_invariance_contrasts.csv ({len(contrast_rows)} rows)", flush=True)

    # -------------------------------------------------------------------------
    # 3. ext1_ref_vs_perm.csv (Source-Row Correlation + Ref vs Perm NDCG)
    # -------------------------------------------------------------------------
    m2_rows = []
    for ds in ALL_5_DATASETS:
        try:
            b = get_bundle(ds, 50)
        except Exception:
            continue
        pop = Counter()
        with _resolve_data_file(args.data_root, args.project_root, b.spec["train"]).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                pop[r["item_id"]] += 1
        orig = b.panels["original"]
        asc_str = 0
        n_lb = 0
        rhos_id, rhos_pop = [], []
        for r in orig:
            if r["last_bucket_size"] >= 2:
                n_lb += 1
                k = r["last_bucket_size"]
                tail = r["raw_items"][-k:]
                if tail == sorted(tail):
                    asc_str += 1
                id_v = [int(x) for x in tail] if all(x.isdigit() for x in tail) else tail
                ri = _fast_spearman_pos(id_v)
                if ri is not None:
                    rhos_id.append(ri)
                rp = _fast_spearman_pos([pop[x] for x in tail])
                if rp is not None:
                    rhos_pop.append(rp)
        # Attach model-level Ref vs Perm accuracy gaps for every unpooled/shuffled/pooled variant on ds
        for bb, pool, shuf in (
            ("sasrec", "none", False),
            ("sasrec", "none", True),
            ("sasrec", "lbsp_canon", False),
            ("sasrec", "lbsp_canon", True),
            ("sasrec", "lbsp_pop_canon", True),
            ("sasrec", "lbsp_mean", False),
            ("tim4rec", "none", False),
            ("tim4rec", "lbsp_mean", False),
        ):
            ck = (ds, bb, pool, 50, 64, 0.2, 0.001, False, shuf, 1)
            mets = grouped.get(ck, [])
            if not mets:
                continue
            ref_c = [m["ref_vs_perm_audit"]["complete_ref_ndcg10"] * 1000.0 for m in mets if "ref_vs_perm_audit" in m]
            prm_c = [m["ref_vs_perm_audit"]["complete_lb5perm_mean_ndcg10"] * 1000.0 for m in mets if "ref_vs_perm_audit" in m]
            ref_a = [m["ref_vs_perm_audit"]["affected_ref_ndcg10"] * 1000.0 for m in mets if "ref_vs_perm_audit" in m]
            prm_a = [m["ref_vs_perm_audit"]["affected_lb5perm_mean_ndcg10"] * 1000.0 for m in mets if "ref_vs_perm_audit" in m]
            if not ref_c:
                continue
            m2_rows.append(
                {
                    "dataset": ds, "backbone": bb, "pooling": pool, "train_shuffle": int(shuf),
                    "n_seeds": len(ref_c),
                    "test_lb_exact_asc_id_pct": round(100.0 * asc_str / max(1, n_lb), 1),
                    "test_lb_spearman_pos_vs_id": _fmt(float(np.mean(rhos_id)) if rhos_id else float("nan"), 4),
                    "test_lb_spearman_pos_vs_pop": _fmt(float(np.mean(rhos_pop)) if rhos_pop else float("nan"), 4),
                    "complete_ref_ndcg10_e3": _fmt(_mean_sd(ref_c)[0], 3),
                    "complete_perm_ndcg10_e3": _fmt(_mean_sd(prm_c)[0], 3),
                    "complete_delta_ref_minus_perm_e3": _fmt(_mean_sd([a - c for a, c in zip(ref_c, prm_c)])[0], 3),
                    "affected_ref_ndcg10_e3": _fmt(_mean_sd(ref_a)[0], 3),
                    "affected_perm_ndcg10_e3": _fmt(_mean_sd(prm_a)[0], 3),
                    "affected_delta_ref_minus_perm_e3": _fmt(_mean_sd([a - c for a, c in zip(ref_a, prm_a)])[0], 3),
                }
            )
    _write_csv(out_dir / "ext1_ref_vs_perm.csv", m2_rows)
    print(f"[Ext1-Diag] 3/10 Wrote ext1_ref_vs_perm.csv ({len(m2_rows)} rows)", flush=True)

    # -------------------------------------------------------------------------
    # 4. ext1_spillover_isolation.csv
    # -------------------------------------------------------------------------
    m4_rows = []
    for ds in ALL_5_DATASETS:
        for bb, pool in (
            ("sasrec", "none"), ("sasrec", "lbsp_mean"), ("sasrec", "lbsp_canon"),
            ("sasrec", "lb_tied_pos"), ("sasrec", "ab_tied_pos"),
            ("tim4rec", "none"), ("tim4rec", "lbsp_mean"),
        ):
            ck = (ds, bb, pool, 50, 64, 0.2, 0.001, False, False, 1)
            mets = grouped.get(ck, [])
            if not mets:
                continue
            ov_all = [m["stability"]["all_bucket_5perm"]["all_bucket_affected"]["overlap10"] * 100.0 for m in mets if "all_bucket_5perm" in m.get("stability", {})]
            ov_early = [m["stability"]["all_bucket_5perm"]["ab_only_early_affected"]["overlap10"] * 100.0 for m in mets if "ab_only_early_affected" in m.get("stability", {}).get("all_bucket_5perm", {}) and m["stability"]["all_bucket_5perm"]["ab_only_early_affected"].get("overlap10") is not None]
            hf_early = [m["stability"]["all_bucket_5perm"]["ab_only_early_affected"]["hitflip"] * 100.0 for m in mets if "ab_only_early_affected" in m.get("stability", {}).get("all_bucket_5perm", {}) and m["stability"]["all_bucket_5perm"]["ab_only_early_affected"].get("hitflip") is not None]
            n_early = next((m["stability"]["all_bucket_5perm"]["ab_only_early_affected"]["n"] for m in mets if "ab_only_early_affected" in m.get("stability", {}).get("all_bucket_5perm", {})), 0)
            if not ov_early:
                continue
            m4_rows.append(
                {
                    "dataset": ds, "backbone": bb, "pooling": pool, "n_seeds": len(ov_early),
                    "n_ab_only_early_users": n_early,
                    "ab5_all_affected_ov_mean": _fmt(_mean_sd(ov_all)[0], 2),
                    "ab5_early_only_ov_mean": _fmt(_mean_sd(ov_early)[0], 2),
                    "ab5_early_only_ov_sd": _fmt(_mean_sd(ov_early)[1], 2),
                    "ab5_early_only_hf_mean": _fmt(_mean_sd(hf_early)[0], 2),
                }
            )
    _write_csv(out_dir / "ext1_spillover_isolation.csv", m4_rows)
    print(f"[Ext1-Diag] 4/10 Wrote ext1_spillover_isolation.csv ({len(m4_rows)} rows)", flush=True)

    # -------------------------------------------------------------------------
    # 5. ext1_tuning_and_l200.csv (+ Cross-Seed Canonical Overlap!)
    # -------------------------------------------------------------------------
    m6_rows = []
    for ck in sorted(grouped.keys()):
        ds, bb, pool, ml, hs, do, lr, st, shuf, gr = ck
        # Include L=200 runs, d=128 tuned runs, AND matched L=50/d=64 SASRec/TiM4Rec runs for cross-seed audit
        is_m6 = (ml == 200) or (hs == 128) or (bb in ("sasrec", "tim4rec") and pool in ("none", "lbsp_mean", "lbsp_canon", "lb_tied_pos") and not st and not shuf and gr == 1)
        if not is_m6:
            continue
        mets = grouped[ck]
        comp_m, comp_sd = _mean_sd([m["accuracy"]["complete"]["ndcg10"] * 1000.0 for m in mets])
        aff_m, aff_sd = _mean_sd([m["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0 for m in mets])
        ov_m, _ = _mean_sd([m["stability"]["last_bucket_5perm"]["affected"]["overlap10"] * 100.0 for m in mets if "last_bucket_5perm" in m.get("stability", {})])
        hf_m, _ = _mean_sd([m["stability"]["last_bucket_5perm"]["affected"]["hitflip"] * 100.0 for m in mets if "last_bucket_5perm" in m.get("stability", {})])

        # Compute cross-seed canonical Top-10 overlap if >=2 checkpoints exist for this exact config
        seed_tops_full, seed_tops_aff = [], []
        b = get_bundle(ds, ml)
        aff_idx = [i for i, f in enumerate(b.last_bucket_affected) if f]
        need_time = bb in ("tisasrec", "tim4rec")
        avail_pts = [(s, ckpt_index[(ck, s)]) for s in SEEDS_5 if (ck, s) in ckpt_index][:3]
        if len(avail_pts) >= 2:
            t_orig = b.materialize_panel_tensors("original", pool, need_time_features=need_time, time_grain=gr)
            for s, pt in avail_pts:
                mdl = build_model(bb, b.num_items, pooling_mode=pool, max_len=ml, hidden_size=hs, dropout=do).to(device)
                mdl.load_state_dict(load_legacy_state_dict(pt, bb, device), strict=True)
                _, preds = evaluate_panel(mdl, b.panels["original"], t_orig, b.idx_to_raw, device, need_time_features=need_time)
                seed_tops_full.append([set(p["top10_list"]) for p in preds])
                seed_tops_aff.append([set(preds[i]["top10_list"]) for i in aff_idx])
        cs_full, cs_aff = float("nan"), float("nan")
        if len(seed_tops_full) >= 2:
            pairs = list(itertools.combinations(range(len(seed_tops_full)), 2))
            cs_full = 100.0 * float(np.mean([
                np.mean([len(seed_tops_full[a][u] & seed_tops_full[b_][u]) / 10.0 for a, b_ in pairs])
                for u in range(len(seed_tops_full[0]))
            ]))
            if aff_idx:
                cs_aff = 100.0 * float(np.mean([
                    np.mean([len(seed_tops_aff[a][u] & seed_tops_aff[b_][u]) / 10.0 for a, b_ in pairs])
                    for u in range(len(seed_tops_aff[0]))
                ]))
        m6_rows.append(
            {
                "dataset": ds, "backbone": bb, "pooling": pool, "max_len": ml, "hidden_size": hs,
                "dropout": do, "lr": lr, "n_seeds": len(mets),
                "complete_ndcg10_mean_e3": _fmt(comp_m, 3), "complete_ndcg10_sd_e3": _fmt(comp_sd, 3),
                "affected_ndcg10_mean_e3": _fmt(aff_m, 3), "affected_ndcg10_sd_e3": _fmt(aff_sd, 3),
                "lb5_aff_ov_mean": _fmt(ov_m, 2), "lb5_aff_hf_mean": _fmt(hf_m, 2),
                "cross_seed_full_ov_pct": _fmt(cs_full, 2), "cross_seed_aff_ov_pct": _fmt(cs_aff, 2),
            }
        )
    _write_csv(out_dir / "ext1_tuning_and_l200.csv", m6_rows)
    print(f"[Ext1-Diag] 5/10 Wrote ext1_tuning_and_l200.csv ({len(m6_rows)} rows)", flush=True)

    # -------------------------------------------------------------------------
    # 6. ext1_onlineretail_and_grain.csv (ML-1M 1s->60s->3600s->86400s N=323 fixed cohort)
    # -------------------------------------------------------------------------
    print("[Ext1-Diag] Running M7 ML-1M Controlled Multi-Granularity Audit (N=323 cohort)...", flush=True)
    m7_rows = []
    # Part A: Online Retail summary rows
    for ck in sorted(grouped.keys()):
        if ck[0] != "onlineretail":
            continue
        ds, bb, pool, ml, hs, do, lr, st, shuf, gr = ck
        mets = grouped[ck]
        m7_rows.append(
            {
                "section": "online_retail_simultaneous", "grain_seconds": 60, "regime": "native_invoice",
                "backbone": bb, "pooling": pool, "train_shuffle": int(shuf), "n_seeds": len(mets),
                "cohort_n": len(get_bundle("onlineretail", 50).panels["original"]),
                "cohort_actual_lb_pct": 90.4,
                "ndcg10_mean_e3": _fmt(_mean_sd([m["accuracy"]["complete"]["ndcg10"] * 1000.0 for m in mets])[0], 3),
                "ndcg10_sd_e3": _fmt(_mean_sd([m["accuracy"]["complete"]["ndcg10"] * 1000.0 for m in mets])[1], 3),
                "aff_ndcg10_mean_e3": _fmt(_mean_sd([m["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0 for m in mets])[0], 3),
                "lb5_aff_ov": _fmt(_mean_sd([m["stability"]["last_bucket_5perm"]["affected"]["overlap10"] * 100.0 for m in mets])[0], 2),
                "lb5_aff_hf": _fmt(_mean_sd([m["stability"]["last_bucket_5perm"]["affected"]["hitflip"] * 100.0 for m in mets])[0], 2),
                "distinct_ov": "", "distinct_hf": "",
            }
        )

    # Part B: Controlled ML-1M Multi-Granularity (1s, 60s, 3600s, 86400s) on fixed N=323 day-strict cohort
    b_ml = get_bundle("ml1m", 50)
    orig_ml = b_ml.panels["original"]
    test_raw = list(csv.DictReader(_resolve_data_file(args.data_root, args.project_root, b_ml.spec["test"]).open(encoding="utf-8-sig", newline="")))
    by_sid = {r["sample_id"]: int(r["target_raw_line"]) for r in test_raw}
    wanted_t = {(r["user_id"], by_sid[r["sample_id"]]) for r in orig_ml}
    tgt_ts = {}
    with _resolve_data_file(args.data_root, args.project_root, b_ml.spec["event_source"]).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            k = (r["user_id"], int(r["raw_line"]))
            if k in wanted_t:
                tgt_ts[k] = int(r["time_bucket"])
    cohort_idx = [
        i for i, r in enumerate(orig_ml)
        if (tgt_ts[(r["user_id"], by_sid[r["sample_id"]])] // 86400) > (r["buckets"][-1] // 86400)
    ]
    for g in (1, 60, 3600, 86400):
        lb_multi_c = [
            i for i in cohort_idx
            if len(orig_ml[i]["buckets"]) >= 2 and (orig_ml[i]["buckets"][-1] // g) == (orig_ml[i]["buckets"][-2] // g)
        ]
        lb5_rows = [[] for _ in PERMUTATION_SEEDS]
        for p_i, ps in enumerate(PERMUTATION_SEEDS):
            for i in cohort_idx:
                r = orig_ml[i]
                qbs = [x // g for x in r["buckets"]]
                n = len(qbs)
                st_pos = n - 1
                while st_pos > 0 and qbs[st_pos - 1] == qbs[-1]:
                    st_pos -= 1
                its = list(r["items"])
                if n - st_pos >= 2:
                    rng = np.random.default_rng(_seed_u64(f"ml1m|mg_lb|{r['sample_id']}|g{g}|p{ps}"))
                    ord_k = rng.permutation(n - st_pos).tolist()
                    its[st_pos:] = [its[st_pos + j] for j in ord_k]
                lb5_rows[p_i].append({**r, "items": its, "seen_mask_items": r["items"]})
        c_aff_loc = [
            loc_i for loc_i in range(len(cohort_idx))
            if len({tuple(lb5_rows[p_i][loc_i]["items"]) for p_i in range(len(PERMUTATION_SEEDS))}) >= 2
        ]
        for regime, bb, pool, tr_g in (
            ("fixed_1s_model", "sasrec", "none", 1),
            ("fixed_1s_model", "tim4rec", "none", 1),
            ("fixed_1s_model", "bsarec", "none", 1),
            ("retrained_at_grain", "sasrec", "none", g),
            ("retrained_at_grain", "sasrec", "lbsp_mean", g),
            ("retrained_at_grain", "sasrec", "lbsp_canon", g),
            ("retrained_at_grain", "sasrec", "lb_tied_pos", g),
        ):
            ck = ("ml1m", bb, pool, 50, 64, 0.2, 0.001, False, False, tr_g)
            need_time = bb in ("tisasrec", "tim4rec")
            c_nd, full_nd, ov5_aff, hf5_aff, d_ov, d_hf = [], [], [], [], [], []
            for s in SEEDS_3:
                pt = ckpt_index.get((ck, s))
                if pt is None:
                    continue
                mdl = build_model(bb, b_ml.num_items, pooling_mode=pool, max_len=50).to(device)
                mdl.load_state_dict(load_legacy_state_dict(pt, bb, device), strict=True)
                tf = b_ml.materialize_panel_tensors("original", pool, need_time_features=need_time, time_grain=g)
                _, pf = evaluate_panel(mdl, orig_ml, tf, b_ml.idx_to_raw, device, need_time_features=need_time)
                rf = [x["rank"] for x in pf]
                full_nd.append(metrics_from_ranks(rf)["ndcg10"] * 1000.0)
                c_nd.append(metrics_from_ranks([rf[i] for i in cohort_idx])["ndcg10"] * 1000.0)
                five_p = []
                for p_i in range(len(PERMUTATION_SEEDS)):
                    tp = b_ml.materialize_panel_tensors("original", pool, need_time_features=need_time, time_grain=g, rows_override=lb5_rows[p_i])
                    _, pp = evaluate_panel(mdl, lb5_rows[p_i], tp, b_ml.idx_to_raw, device, need_time_features=need_time)
                    five_p.append(pp)
                if c_aff_loc:
                    sa = stability_summary(five_p, c_aff_loc)
                    ov5_aff.append(sa["overlap10"] * 100.0)
                    hf5_aff.append(sa["hitflip"] * 100.0)
                dr = evaluate_distinct_last_bucket_stability(mdl, b_ml, pool, device, need_time=need_time, grain=g, subset_indices=cohort_idx)
                if dr["n_users"] > 0:
                    d_ov.append(dr["overlap10_distinct"] * 100.0)
                    d_hf.append(dr["hitflip_distinct"] * 100.0)
            if not c_nd:
                continue
            m7_rows.append(
                {
                    "section": "ml1m_controlled_granularity", "grain_seconds": g, "regime": regime,
                    "backbone": bb, "pooling": pool, "train_shuffle": 0, "n_seeds": len(c_nd),
                    "cohort_n": len(cohort_idx),
                    "cohort_actual_lb_pct": round(100.0 * len(lb_multi_c) / len(cohort_idx), 1),
                    "ndcg10_mean_e3": _fmt(_mean_sd(full_nd)[0], 3),
                    "ndcg10_sd_e3": _fmt(_mean_sd(full_nd)[1], 3),
                    "aff_ndcg10_mean_e3": _fmt(_mean_sd(c_nd)[0], 3),
                    "lb5_aff_ov": _fmt(_mean_sd(ov5_aff)[0], 2),
                    "lb5_aff_hf": _fmt(_mean_sd(hf5_aff)[0], 2),
                    "distinct_ov": _fmt(_mean_sd(d_ov)[0], 2),
                    "distinct_hf": _fmt(_mean_sd(d_hf)[0], 2),
                }
            )
    _write_csv(out_dir / "ext1_onlineretail_and_grain.csv", m7_rows)
    print(f"[Ext1-Diag] 6/10 Wrote ext1_onlineretail_and_grain.csv ({len(m7_rows)} rows)", flush=True)

    # -------------------------------------------------------------------------
    # 7. ext1_mechanism_probes.csv (Attention + Gradients + Frequency Gain)
    # -------------------------------------------------------------------------
    print("[Ext1-Diag] Running M8 Mechanism Probes (Attention / Input Gradients / Frequency Gain)...", flush=True)
    m8_rows = []
    for ds in ("ml1m", "beauty", "onlineretail"):
        try:
            b = get_bundle(ds, 50)
        except Exception:
            continue
        for bb in ("sasrec", "tisasrec", "tim4rec", "bsarec", "fmlprec", "gru4rec"):
            ck = (ds, bb, "none", 50, 64, 0.2, 0.001, False, False, 1)
            seed_probes = []
            for s in SEEDS_3:
                pt = ckpt_index.get((ck, s))
                if pt is None:
                    continue
                mdl = build_model(bb, b.num_items, pooling_mode="none", max_len=50).to(device)
                mdl.load_state_dict(load_legacy_state_dict(pt, bb, device), strict=True)
                pr = run_m8_probes_for_model(mdl, bb, b, device, max_users=(128 if args.smoke else 1000))
                if pr:
                    seed_probes.append(pr)
            if not seed_probes:
                continue
            agg = {"dataset": ds, "backbone": bb, "n_seeds": len(seed_probes)}
            all_keys = sorted({k for d in seed_probes for k in d.keys()})
            for k in all_keys:
                vals = [d[k] for d in seed_probes if k in d and d[k] is not None and math.isfinite(float(d[k]))]
                agg[k] = _fmt(_mean_sd(vals)[0], 4) if vals else ""
            m8_rows.append(agg)
    _write_csv(out_dir / "ext1_mechanism_probes.csv", m8_rows)
    print(f"[Ext1-Diag] 7/10 Wrote ext1_mechanism_probes.csv ({len(m8_rows)} rows)", flush=True)

    # -------------------------------------------------------------------------
    # 8. ext1_rank_delta_cdf.csv (|Δrank| distribution on SASRec Control)
    # -------------------------------------------------------------------------
    cdf_rows = []
    for ds in ALL_5_DATASETS:
        try:
            b = get_bundle(ds, 50)
        except Exception:
            continue
        ck = (ds, "sasrec", "none", 50, 64, 0.2, 0.001, False, False, 1)
        pt = ckpt_index.get((ck, 42))
        if pt is None:
            continue
        mdl = build_model("sasrec", b.num_items, pooling_mode="none", max_len=50).to(device)
        mdl.load_state_dict(load_legacy_state_dict(pt, "sasrec", device), strict=True)
        aff_idx = [i for i, f in enumerate(b.last_bucket_affected) if f]
        five_ranks = []
        for ps in PERMUTATION_SEEDS:
            tp = b.materialize_panel_tensors(f"perm_seed{ps}", "none", need_time_features=False)
            _, pp = evaluate_panel(mdl, b.panels[f"perm_seed{ps}"], tp, b.idx_to_raw, device)
            five_ranks.append([pp[i]["rank"] for i in aff_idx])
        # Max |Δrank| across the 5 permutations per affected user + pairwise mean |Δrank|
        max_dr, pair_dr = [], []
        for u in range(len(aff_idx)):
            rs = [five_ranks[p][u] for p in range(5)]
            max_dr.append(max(rs) - min(rs))
            for a, b_ in itertools.combinations(rs, 2):
                pair_dr.append(abs(a - b_))
        arr = np.asarray(max_dr, dtype=float)
        parr = np.asarray(pair_dr, dtype=float)
        cdf_rows.append(
            {
                "dataset": ds, "backbone": "sasrec", "seed": 42, "n_affected": len(aff_idx),
                "max_dr_p0_zero_pct": round(100.0 * float(np.mean(arr == 0)), 2),
                "max_dr_p25": round(float(np.percentile(arr, 25)), 1),
                "max_dr_p50_median": round(float(np.percentile(arr, 50)), 1),
                "max_dr_p75": round(float(np.percentile(arr, 75)), 1),
                "max_dr_p90": round(float(np.percentile(arr, 90)), 1),
                "max_dr_p95": round(float(np.percentile(arr, 95)), 1),
                "max_dr_p99": round(float(np.percentile(arr, 99)), 1),
                "max_dr_mean": round(float(np.mean(arr)), 1),
                "max_dr_ge10_pct": round(100.0 * float(np.mean(arr >= 10)), 2),
                "max_dr_ge100_pct": round(100.0 * float(np.mean(arr >= 100)), 2),
                "pair_dr_median": round(float(np.percentile(parr, 50)), 1),
                "pair_dr_mean": round(float(np.mean(parr)), 1),
            }
        )
    _write_csv(out_dir / "ext1_rank_delta_cdf.csv", cdf_rows)
    print(f"[Ext1-Diag] 8/10 Wrote ext1_rank_delta_cdf.csv ({len(cdf_rows)} rows)", flush=True)

    # -------------------------------------------------------------------------
    # 9. ext1_bucket_stratified.csv (5 backbones: SASRec, TiSASRec, TiM4Rec, BSARec, ReaRec)
    # -------------------------------------------------------------------------
    print("[Ext1-Diag] Running Minor-16 5-Backbone Bucket-Stratified Distinct-Order Stability...", flush=True)
    m16_rows = []
    for ds in ALL_5_DATASETS:
        try:
            b = get_bundle(ds, 50)
        except Exception:
            continue
        for bb in ("sasrec", "tisasrec", "gru4rec", "fmlprec", "bsarec", "tim4rec", "rearec"):
            ck = (ds, bb, "none", 50, 64, 0.2, 0.001, False, False, 1)
            need_time = bb in ("tisasrec", "tim4rec")
            s_res = []
            for s in SEEDS_3:
                pt = ckpt_index.get((ck, s))
                if pt is None:
                    continue
                mdl = build_model(bb, b.num_items, pooling_mode="none", max_len=50).to(device)
                mdl.load_state_dict(load_legacy_state_dict(pt, bb, device), strict=True)
                s_res.append(evaluate_distinct_last_bucket_stability(mdl, b, "none", device, need_time=need_time, grain=1))
            if not s_res:
                continue
            row = {
                "dataset": ds, "backbone": bb, "n_seeds": len(s_res),
                "n_users_eligible": s_res[0]["n_users"],
                "distinct_ov_mean": _fmt(_mean_sd([r["overlap10_distinct"] * 100.0 for r in s_res])[0], 2),
                "distinct_hf_mean": _fmt(_mean_sd([r["hitflip_distinct"] * 100.0 for r in s_res])[0], 2),
            }
            for sk in ("2", "3", "4", "5+"):
                row[f"k{sk}_n"] = s_res[0][f"k{sk}_n"]
                row[f"k{sk}_ov_mean"] = _fmt(_mean_sd([r[f"k{sk}_ov"] * 100.0 for r in s_res])[0], 2)
                row[f"k{sk}_hf_mean"] = _fmt(_mean_sd([r[f"k{sk}_hf"] * 100.0 for r in s_res])[0], 2)
            m16_rows.append(row)
    _write_csv(out_dir / "ext1_bucket_stratified.csv", m16_rows)
    print(f"[Ext1-Diag] 9/10 Wrote ext1_bucket_stratified.csv ({len(m16_rows)} rows)", flush=True)

    # -------------------------------------------------------------------------
    # 10. ext1_single_proc_costs.csv (Minor 3, 4 & 5: Strictly WORKERS=1!)
    # -------------------------------------------------------------------------
    if not args.skip_cost_bench:
        print("[Ext1-Diag] Running Minor 3/4/5 Strictly Single-Process Unified Train+Infer GPU Benchmark...", flush=True)
        gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        cost_rows = []
        cost_ds_list = ("beauty",) if args.smoke else ("ml1m", "beauty")
        cost_specs = (
            [
                ("sasrec", "none"), ("sasrec", "lbsp_mean"), ("sasrec", "lbsp_mean_card"),
                ("sasrec", "lbsp_max"), ("sasrec", "lb_tied_pos"), ("sasrec", "ab_tied_pos"),
            ]
            if args.smoke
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
        for ds in cost_ds_list:
            b = get_bundle(ds, 50)
            for bb, pool in cost_specs:
                res = benchmark_single_proc_train_and_infer(
                    bb, pool, b, device, timed_epochs=2, infer_repeats=5, smoke=args.smoke
                )
                cost_rows.append({"gpu": gpu_name, "dataset": ds, "backbone": bb, "pooling": pool, **res})
                print(
                    f"  [1-Proc Cost] {ds:6s} | {bb:9s} | {pool:14s} | params={res['num_params']:7d} "
                    f"| ep={res['train_epoch_mean_s']:.2f}s | tr_vram={res['train_peak_vram_mib']:.1f}MiB "
                    f"| inf={res['infer_ms_per_user_b256']:.4f}ms/u",
                    flush=True,
                )
        _write_csv(out_dir / "ext1_single_proc_costs.csv", cost_rows)
        print(f"[Ext1-Diag] 10/10 Wrote ext1_single_proc_costs.csv ({len(cost_rows)} rows)", flush=True)

    print(f"[Ext1-Diag] ALL 10 EXTENDED SUITE I DIAGNOSTICS COMPLETE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
