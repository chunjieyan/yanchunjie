"""Extended Suite II Post-Hoc Diagnostics & LMM Engine.

Generates six brand-new Extended Suite II publication CSVs under ``<runs-root>/rev4_results/``:
  1. ext3_cross_backbone_shufcanon.csv           — 3-seed Control vs Shuffle vs Shuffle+Canon vs LBSP-Mean
                                                      across {SASRec, TiM4Rec, BSARec, GRU4Rec, ReaRec} x
                                                      {Beauty, Sports, Toys, Online Retail}, incl. full Online
                                                      Retail Basket R@10/R@20/HR@10/B-NDCG@10 & paired contrasts.
  2. ext3_samebuild_ml1m_and_lmm.csv             — 100% same-build PyTorch 2.5.1 ML-1M LBSP-Mean vs ID-Canon
                                                      (all 7 backbones x 3 seeds + 5-seed ML-1M SASRec), cross-build
                                                      shift audit, AND pure-SciPy Crossed Random-Effects REML LMM
                                                      (Wald, ML-LRT, conservative t, HKSJ, dataset-cluster t).
  3. ext3_ml1m_daystrict_and_train_infer.csv
                                                    — 5-seed same-build ML-1M SASRec Day-Strict (N=323) vs
                                                      Same-Day (N=622) x Singleton/Pooled decomposition, zero-training
                                                      2x2 Train-vs-Infer pooling ablation, Beauty/5-dataset Val-vs-Test
                                                      cold-target & temporal-gap audit, and M10 Beauty GRU4Rec 3-seed
                                                      corner summary.
  4. ext3_swap_and_grad_3seed.csv                — Complete 3-seed Table 8a causal swap & 3-ratio gradient probes
                                                      (Singleton Last/Prev, Tied Last/Prev [identical denom], Tied
                                                      Last/Early-Mean) with mean +/- SD, 3-seed Table 8c |Delta r| CDF
                                                      across all 5 datasets, and 3-seed Within-Model vs Cross-Seed
                                                      overlap table across all 5 datasets.
  5. ext3_wbt_pretrunc_and_basket.csv           — True pre-truncation LB-5 & AB-5 permutation audit of all 3 seeds
                                                      of R6 Whole-Bucket Truncation (ML-1M SASRec, Online Retail
                                                      SASRec & TiM4Rec) on Full (N=1883), Pre-Trunc-Safe |B_m|<50
                                                      (N=1794), and Oversized |B_m|>=50 (N=89) subsets + full Basket
                                                      metrics (mean +/- SD).
  6. shuffle_canon_cost_profile.csv                 — Strictly single-process (WORKERS=1) 5x interleaved RTX 4090 cost
                                                      profile for SASRec Control, ID-Canon, Shuffle, Shuffle+Canon,
                                                      and LBSP-Mean using actual _shuffle_tied_buckets_gpu.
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
from scipy import optimize, stats
import torch
import torch.nn.functional as F

from .benchmark_costs import benchmark_inference
from .eval_legacy_checkpoints import load_legacy_state_dict
from .eval_ext1_diagnostics import _cfg_key, _fmt, _mean_sd, _paired_stats, _write_csv
from .eval_ext2_diagnostics import _hksj_meta, build_onlineretail_baskets, evaluate_onlineretail_basket
from .eval_stage5_diagnostics import (
    discover_extra_checkpoints,
    discover_legacy_sasrec,
)
from .models import build_model
from .protocol import (
    MAX_LEN,
    PERMUTATION_SEEDS,
    FrozenDatasetBundle,
    _resolve_data_file,
    apply_allbucket_permutation,
    build_time_matrix_gpu,
    metrics_from_ranks,
    stability_summary,
)
from .train_eval import _shuffle_tied_buckets_gpu, evaluate_panel

SEEDS_3 = (42, 2026, 3407)
SEEDS_5 = (42, 2026, 3407, 1001, 2025)
ALL_5_DATASETS = ("ml1m", "beauty", "sports", "toys", "onlineretail")

# Discovery priority (higher wins when selecting the canonical checkpoint/metrics for a config)
_BLOCK_PRIORITY = {
    "R8_rev4_m6_samebuild_ml1m": 90,
    "R9_rev4_m5_m10_fills": 85,
    "R7_rev4_m2_shufcanon": 80,
    "R6_whole_bucket_trunc": 70,
    "R5_refs_m8": 60,
    "R4_m7_retail_grain": 55,
    "R3_m6_tuning_l200": 50,
    "R2_m3_strict": 45,
    "R1_m1_baselines": 40,
}


def _seed_u64(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little", signed=False)


# =============================================================================
# Pure-SciPy Crossed Random-Effects Linear Mixed Model (REML + ML-LRT)
# =============================================================================
def fit_crossed_reml_lmm(
    obs: List[Tuple[str, str, float]],
) -> dict:
    """Fit exact crossed random-effects LMM via REML (plus ML-LRT for H0: beta0 = 0).

    Parameters
    ----------
    obs : list of (dataset, backbone, y_value)
        Seed-level paired differences y_{d,b,s}.
        If D >= 2 datasets and B >= 2 backbones:
            y_{d,b,s} = beta0 + u_d + v_b + w_{d,b} + eps_{d,b,s}
            with u_d ~ N(0, sig_d^2), v_b ~ N(0, sig_b^2), w_{d,b} ~ N(0, sig_db^2), eps ~ N(0, sig_e^2).
        If D == 1 dataset and B >= 2 backbones (e.g., ML-1M 7 same-build backbones):
            y_{b,s} = beta0 + v_b + eps_{b,s}
            with v_b ~ N(0, sig_b^2), eps ~ N(0, sig_e^2).
    """
    clean = [(d, b, float(y)) for d, b, y in obs if math.isfinite(float(y))]
    n = len(clean)
    if n < 3:
        return {"n_obs": n, "error": "too_few_obs"}

    ds_list = sorted({d for d, _, _ in clean})
    bb_list = sorted({b for _, b, _ in clean})
    cell_list = sorted({(d, b) for d, b, _ in clean})
    D, B, C = len(ds_list), len(bb_list), len(cell_list)
    ds_idx = {d: i for i, d in enumerate(ds_list)}
    bb_idx = {b: i for i, b in enumerate(bb_list)}
    cell_idx = {c: i for i, c in enumerate(cell_list)}

    y = np.asarray([v for _, _, v in clean], dtype=np.float64)
    ones = np.ones((n, 1), dtype=np.float64)
    I_n = np.eye(n, dtype=np.float64)

    Zd = np.zeros((n, D), dtype=np.float64)
    Zb = np.zeros((n, B), dtype=np.float64)
    Zdb = np.zeros((n, C), dtype=np.float64)
    for i, (d, b, _) in enumerate(clean):
        Zd[i, ds_idx[d]] = 1.0
        Zb[i, bb_idx[b]] = 1.0
        Zdb[i, cell_idx[(d, b)]] = 1.0

    Md = Zd @ Zd.T
    Mb = Zb @ Zb.T
    Mdb = Zdb @ Zdb.T

    single_ds = D < 2
    y_var = max(float(np.var(y, ddof=1)), 1e-6)

    def _build_V(theta: np.ndarray) -> np.ndarray:
        if single_ds:
            sb2, se2 = float(theta[0]), float(theta[1])
            return sb2 * Mb + se2 * I_n
        sd2, sb2, sdb2, se2 = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])
        return sd2 * Md + sb2 * Mb + sdb2 * Mdb + se2 * I_n

    def _neg2ll(theta: np.ndarray, reml: bool = True, fix_zero: bool = False) -> float:
        V = _build_V(theta)
        try:
            L = np.linalg.cholesky(V)
        except np.linalg.LinAlgError:
            return 1e30
        logdet_V = 2.0 * float(np.sum(np.log(np.diag(L))))
        # Solve V^{-1} ones and V^{-1} y via Cholesky
        u_ones = np.linalg.solve(L, ones)
        u_y = np.linalg.solve(L, y[:, None])
        xvx = float((u_ones.T @ u_ones).item())
        if xvx <= 1e-18 or not math.isfinite(xvx):
            return 1e30
        if fix_zero:
            r_quad = float((u_y.T @ u_y).item())
            return logdet_V + r_quad + n * math.log(2.0 * math.pi)
        beta = float((u_ones.T @ u_y).item()) / xvx
        u_r = u_y - beta * u_ones
        r_quad = float((u_r.T @ u_r).item())
        if reml:
            return logdet_V + math.log(xvx) + r_quad + (n - 1) * math.log(2.0 * math.pi)
        return logdet_V + r_quad + n * math.log(2.0 * math.pi)

    def _opt(reml: bool, fix_zero: bool) -> Tuple[np.ndarray, float]:
        if single_ds:
            bounds = [(0.0, None), (1e-8, None)]
            starts = [
                np.array([0.3 * y_var, 0.7 * y_var]),
                np.array([0.7 * y_var, 0.3 * y_var]),
                np.array([0.0, y_var]),
            ]
        else:
            bounds = [(0.0, None), (0.0, None), (0.0, None), (1e-8, None)]
            starts = [
                np.array([0.15 * y_var, 0.15 * y_var, 0.20 * y_var, 0.50 * y_var]),
                np.array([0.50 * y_var, 0.05 * y_var, 0.10 * y_var, 0.35 * y_var]),
                np.array([0.02 * y_var, 0.35 * y_var, 0.15 * y_var, 0.48 * y_var]),
                np.array([0.0, 0.0, 0.35 * y_var, 0.65 * y_var]),
                np.array([0.0, 0.0, 0.0, y_var]),
            ]
        best_th, best_val = starts[0], float("inf")
        for s0 in starts:
            res = optimize.minimize(
                _neg2ll, s0, args=(reml, fix_zero), method="L-BFGS-B", bounds=bounds,
                options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 500},
            )
            if math.isfinite(float(res.fun)) and float(res.fun) < best_val:
                best_val = float(res.fun)
                best_th = res.x.copy()
        return best_th, best_val

    th_reml, _ = _opt(reml=True, fix_zero=False)
    V_hat = _build_V(th_reml)
    L_hat = np.linalg.cholesky(V_hat)
    u_ones = np.linalg.solve(L_hat, ones)
    u_y = np.linalg.solve(L_hat, y[:, None])
    xvx = float((u_ones.T @ u_ones).item())
    beta_hat = float((u_ones.T @ u_y).item()) / xvx
    se_hat = math.sqrt(1.0 / xvx)
    z_val = beta_hat / max(se_hat, 1e-12)
    wald_p = float(2.0 * stats.norm.sf(abs(z_val)))

    # Conservative t-test with df = D-1 (when D>=2) or B-1 (when D==1)
    df_cons = max(1, (D - 1) if D >= 2 else (B - 1))
    t_cons_p = float(2.0 * stats.t.sf(abs(z_val), df=df_cons))
    t_crit_cons = float(stats.t.ppf(0.975, df=df_cons))

    # Exact ML Likelihood Ratio Test (H0: beta0 = 0)
    _, ml_full = _opt(reml=False, fix_zero=False)
    _, ml_null = _opt(reml=False, fix_zero=True)
    lrt_stat = max(0.0, ml_null - ml_full)
    lrt_p = float(stats.chi2.sf(lrt_stat, df=1))

    # Dataset-clustered t-test (collapsed to D dataset means) when D >= 2
    ds_means = [float(np.mean([v for d, _, v in clean if d == ds])) for ds in ds_list]
    if D >= 2:
        dm, dsd, dlo, dhi, dp = _paired_stats(ds_means)
    else:
        dm, dsd, dlo, dhi, dp = float("nan"), float("nan"), float("nan"), float("nan"), float("nan")

    # Cell-level HKSJ random-effects meta-analysis for direct comparison
    cell_effs, cell_ses = [], []
    for c in cell_list:
        vals = [v for d, b, v in clean if (d, b) == c]
        if len(vals) >= 2:
            cm, csd = _mean_sd(vals)
            cell_effs.append(cm)
            cell_ses.append(max(csd / math.sqrt(len(vals)), 1e-6))
    hksj = _hksj_meta(cell_effs, cell_ses) if len(cell_effs) >= 2 else {"mu": float("nan"), "hk_lo": float("nan"), "hk_hi": float("nan"), "hk_p": float("nan")}

    if single_ds:
        sd2, sb2, sdb2, se2 = 0.0, float(th_reml[0]), 0.0, float(th_reml[1])
    else:
        sd2, sb2, sdb2, se2 = float(th_reml[0]), float(th_reml[1]), float(th_reml[2]), float(th_reml[3])

    return {
        "n_obs": n, "n_datasets": D, "n_backbones": B, "n_cells": C,
        "lmm_beta0": beta_hat, "lmm_se": se_hat,
        "lmm_wald_ci_lo": beta_hat - 1.96 * se_hat, "lmm_wald_ci_hi": beta_hat + 1.96 * se_hat,
        "lmm_wald_p": wald_p,
        "lmm_lrt_chi2": lrt_stat, "lmm_lrt_p": lrt_p,
        "lmm_cons_df": df_cons,
        "lmm_cons_ci_lo": beta_hat - t_crit_cons * se_hat, "lmm_cons_ci_hi": beta_hat + t_crit_cons * se_hat,
        "lmm_cons_t_p": t_cons_p,
        "var_dataset": sd2, "var_backbone": sb2, "var_cell": sdb2, "var_resid": se2,
        "hksj_mu": hksj["mu"], "hksj_ci_lo": hksj["hk_lo"], "hksj_ci_hi": hksj["hk_hi"], "hksj_p": hksj["hk_p"],
        "ds_cluster_mean": dm, "ds_cluster_ci_lo": dlo, "ds_cluster_ci_hi": dhi, "ds_cluster_p": dp,
    }


# =============================================================================
# Run Discovery (Preserving Block Isolation & Priority)
# =============================================================================
def _discover_runs_structured(runs_root: Path) -> Tuple[List[dict], Dict[Tuple, dict], Dict[Tuple, dict]]:
    """Return:
      - all_records: list of every completed job record
      - by_block: {(block, cfg_key, wbt, seed): record}
      - best_by_key: {(cfg_key, wbt, seed): highest-priority record}
    """
    all_records: List[dict] = []
    by_block: Dict[Tuple, dict] = {}
    best_by_key: Dict[Tuple, dict] = {}

    for done in sorted(runs_root.glob("*/*/COMPLETED.json")):
        jdir = done.parent
        blk = jdir.parent.name
        cfg_p, met_p, pt_p = jdir / "config.json", jdir / "metrics.json", jdir / "best_model.pt"
        if not (cfg_p.is_file() and met_p.is_file()):
            continue
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        met = json.loads(met_p.read_text(encoding="utf-8"))
        wbt = bool(cfg.get("whole_bucket_trunc", False))
        ck = _cfg_key(cfg)
        seed = int(cfg["seed"])
        rec = {
            "block": blk,
            "priority": _BLOCK_PRIORITY.get(blk, 10),
            "dir": jdir,
            "cfg": cfg,
            "met": met,
            "wbt": wbt,
            "ck": ck,
            "seed": seed,
            "torch_version": cfg.get("torch_version", "unknown"),
            "pt": pt_p if pt_p.is_file() else None,
        }
        all_records.append(rec)
        by_block[(blk, ck, wbt, seed)] = rec
        k = (ck, wbt, seed)
        if k not in best_by_key or rec["priority"] >= best_by_key[k]["priority"]:
            best_by_key[k] = rec
    return all_records, by_block, best_by_key


def _load_suite_ledger(project_root: Path) -> Dict[Tuple[str, str, str, int], dict]:
    """Load Stage 1-4 per-seed metrics from results_neurocomputing_264/suite_ledger.csv."""
    out: Dict[Tuple[str, str, str, int], dict] = {}
    p = project_root / "results_neurocomputing_264" / "suite_ledger.csv"
    if not p.is_file():
        return out
    with p.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if not r.get("complete_ndcg10"):
                continue
            key = (r["dataset"], r["backbone"], r["pooling"], int(r["seed"]))
            out[key] = {
                "complete_ndcg10": float(r["complete_ndcg10"]),
                "affected_ndcg10": float(r["affected_ndcg10"]),
                "lb_ov": float(r["lb_affected_overlap10"]),
                "lb_hf": float(r["lb_affected_hitflip"]),
                "ab_ov": float(r["ab_affected_overlap10"]),
                "stage": r.get("stage", "264_pt24"),
            }
    return out


# =============================================================================
# Probe Helper: 3-Ratio Gradient Attribution + Direct Causal Swap Intervention
# =============================================================================
def run_rev4_swap_and_3ratio_grad(
    model: torch.nn.Module,
    backbone: str,
    bundle: FrozenDatasetBundle,
    device: torch.device,
    max_users: int = 800,
) -> dict:
    """R7/M8 Probe with IDENTICAL-DENOMINATOR gradient ratios:
      - grad_singleton_last_vs_prev_median:  |B_m|=1, g[L-1] / g[L-2]
      - grad_tied_last_vs_prev_median:       |B_m|>=2, g[L-1] / g[L-2]  (EXACT SAME DENOMINATOR!)
      - grad_tied_last_vs_early_mean_median: |B_m|>=2, g[L-1] / mean(g[L-k:L-1])
    Plus Direct Causal Swap Intervention on |B_m|>=3 users (Early-Only, Final-Slot, Full B_m).
    """
    model.eval()
    orig = bundle.panels["original"]
    need_time = backbone in ("tisasrec", "tim4rec")
    L = bundle.max_len
    out: dict = {}

    tied_rows = [r for r in orig if r["last_bucket_size"] >= 2][:max_users]
    sing_rows = [r for r in orig if r["last_bucket_size"] == 1 and len(r["items"]) >= 2][:max_users]

    def _run_grad(rows_sub: List[dict], is_tied: bool) -> dict:
        if not rows_sub:
            return {"r_prev": float("nan"), "r_early_mean": float("nan"), "share": float("nan")}
        tensors = bundle.materialize_panel_tensors("original", "none", need_time_features=need_time, rows_override=rows_sub)
        r_prev_list, r_early_list, shares = [], [], []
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
                        g_last = float(gnorm[bi, L - 1])
                        g_prev = float(gnorm[bi, L - 2])
                        if g_prev > 1e-12:
                            r_prev_list.append(g_last / g_prev)
                        if is_tied:
                            k = min(int(row["last_bucket_size"]), nt_i)
                            if k < 2:
                                continue
                            bm_g = gnorm[bi, L - k : L]
                            g_early = float(np.mean(bm_g[:-1]))
                            denom = float(np.sum(bm_g))
                            if g_early > 1e-12:
                                r_early_list.append(g_last / g_early)
                            if denom > 1e-12:
                                shares.append(g_last / denom)
                        else:
                            denom = g_last + g_prev
                            if denom > 1e-12:
                                shares.append(g_last / denom)
        finally:
            h.remove()
            model.zero_grad(set_to_none=True)
        return {
            "r_prev": float(np.median(r_prev_list)) if r_prev_list else float("nan"),
            "r_early_mean": float(np.median(r_early_list)) if r_early_list else float("nan"),
            "share": float(np.mean(shares)) if shares else float("nan"),
        }

    gt = _run_grad(tied_rows, is_tied=True)
    gs = _run_grad(sing_rows, is_tied=False)
    out["n_tied_grad"] = len(tied_rows)
    out["n_singleton_grad"] = len(sing_rows)
    out["grad_singleton_last_vs_prev_median"] = gs["r_prev"]
    out["grad_singleton_last_share_last2"] = gs["share"]
    out["grad_tied_last_vs_prev_median"] = gt["r_prev"]
    out["grad_tied_last_vs_early_mean_median"] = gt["r_early_mean"]
    out["grad_tied_last_share_in_bm"] = gt["share"]

    # Direct Causal Swap Intervention on |B_m| >= 3 users
    k3_rows = [r for r in orig if r["last_bucket_size"] >= 3][:max_users]
    out["n_k3_swap_users"] = len(k3_rows)
    if k3_rows:
        t_ref = bundle.materialize_panel_tensors("original", "none", need_time_features=need_time, rows_override=k3_rows)
        _, p_ref = evaluate_panel(model, k3_rows, t_ref, bundle.idx_to_raw, device, need_time_features=need_time)

        def _eval_views(views_list: List[List[dict]]) -> Tuple[float, float, float]:
            ovs, hfs, drs = [], [], []
            for v_rows in views_list:
                tv = bundle.materialize_panel_tensors("original", "none", need_time_features=need_time, rows_override=v_rows)
                _, pv = evaluate_panel(model, v_rows, tv, bundle.idx_to_raw, device, need_time_features=need_time)
                for pr, p2 in zip(p_ref, pv):
                    ovs.append(len(set(pr["top10_list"]) & set(p2["top10_list"])) / 10.0)
                    hfs.append(1.0 if ((pr["rank"] <= 10) != (p2["rank"] <= 10)) else 0.0)
                    drs.append(abs(int(pr["rank"]) - int(p2["rank"])))
            return float(np.mean(ovs)) * 100.0, float(np.mean(hfs)) * 100.0, float(np.mean(drs))

        early_views: List[List[dict]] = [[] for _ in range(5)]
        final_views: List[List[dict]] = [[] for _ in range(5)]
        full_views: List[List[dict]] = [[] for _ in range(5)]

        for row in k3_rows:
            its = list(row["items"])
            n = len(its)
            k = min(int(row["last_bucket_size"]), n)
            prefix = its[: n - k]
            bm = its[n - k :]
            rng = np.random.default_rng(_seed_u64(f"r7_swap|{bundle.dataset_name}|{row['sample_id']}"))

            for v_i in range(5):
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

                swap_idx = v_i % (k - 1)
                swapped = list(bm)
                swapped[swap_idx], swapped[-1] = swapped[-1], swapped[swap_idx]
                final_views[v_i].append({**row, "items": prefix + swapped, "seen_mask_items": its})

                for _ in range(10):
                    ord_f = rng.permutation(k).tolist()
                    cand_f = [bm[j] for j in ord_f]
                    if cand_f != bm:
                        perm_f = cand_f
                        break
                else:
                    perm_f = bm[1:] + bm[:1]
                full_views[v_i].append({**row, "items": prefix + perm_f, "seen_mask_items": its})

        e_ov, e_hf, e_dr = _eval_views(early_views)
        f_ov, f_hf, f_dr = _eval_views(final_views)
        a_ov, a_hf, a_dr = _eval_views(full_views)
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
# Pre-Truncation Whole-Bucket Permutation Builder (Works on OnlineRetail + ML-1M!)
# =============================================================================
def build_true_pretruncation_wbt_panels(
    bundle: FrozenDatasetBundle,
    data_root: Path,
    project_root: Path,
) -> dict:
    """Permute FULL pre-target history BEFORE applying whole_bucket_trunc!

    Returns:
      - whole_orig: canonical WBT panel (matches bundle.panels['original'] when bundle.whole_bucket_trunc=True)
      - pre_lb5: 5 panels permuting FULL raw last bucket B_m BEFORE WBT
      - pre_ab5: 5 panels permuting ALL raw buckets BEFORE WBT
      - raw_bm_sizes: full pre-truncation |B_m| per user
      - safe_idx: indices with raw |B_m| < max_len (strictly pre-truncation safe!)
      - oversized_idx: indices with raw |B_m| >= max_len (single bucket overflows L=50)
      - lb_aff_all / lb_aff_safe / lb_aff_over: affected indices under pre_lb5
      - spillover_only_idx: singleton |B_m|=1 with earlier tied bucket intact under pre_ab5
    """
    orig = bundle.panels["original"]
    ev_path = _resolve_data_file(data_root, project_root, bundle.spec["event_source"])
    test_path = _resolve_data_file(data_root, project_root, bundle.spec["test"])
    L = bundle.max_len

    sid_to_trl = {}
    with test_path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            sid_to_trl[r["sample_id"]] = int(r["target_raw_line"])

    test_users = {r["user_id"] for r in orig}
    user_events: Dict[str, List[Tuple[int, int, str]]] = defaultdict(list)
    with ev_path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            u = r["user_id"]
            if u in test_users:
                user_events[u].append((int(r["time_bucket"]), int(r["raw_line"]), r["item_id"]))
    for u in user_events:
        user_events[u].sort(key=lambda x: (x[0], x[1]))

    def _apply_wbt(seq_evs: List[Tuple[int, int, str]]) -> Tuple[List[Tuple[int, int, str]], bool]:
        if len(seq_evs) <= L:
            return seq_evs, False
        tail = seq_evs[-L:]
        if seq_evs[-L - 1][0] == tail[0][0]:
            split_b = tail[0][0]
            trimmed = [e for e in tail if e[0] != split_b]
            if trimmed:
                return trimmed, True
        return tail, False

    def _to_row(base_r: dict, seq_evs: List[Tuple[int, int, str]]) -> dict:
        its = [bundle.item_map[e[2]] for e in seq_evs]
        bs = [e[0] for e in seq_evs]
        k = 1
        while k < len(bs) and bs[-1 - k] == bs[-1]:
            k += 1
        return {
            **base_r,
            "raw_items": [e[2] for e in seq_evs],
            "raw_lines": [e[1] for e in seq_evs],
            "items": its,
            "buckets": bs,
            "last_bucket_size": k,
            "seen_mask_items": its,
        }

    whole_orig: List[dict] = []
    pre_lb5: List[List[dict]] = [[] for _ in PERMUTATION_SEEDS]
    pre_ab5: List[List[dict]] = [[] for _ in PERMUTATION_SEEDS]
    raw_bm_sizes: List[int] = []
    n_dropped = 0

    for r in orig:
        u = r["user_id"]
        trl = sid_to_trl[r["sample_id"]]
        evs = user_events[u]
        t_pos = next(i for i, e in enumerate(evs) if e[1] == trl)
        t_b = evs[t_pos][0]
        full_hist = [e for e in evs[:t_pos] if e[0] < t_b]

        # Full raw last bucket size BEFORE truncation!
        last_b = full_hist[-1][0]
        bm_k = 1
        while bm_k < len(full_hist) and full_hist[-1 - bm_k][0] == last_b:
            bm_k += 1
        raw_bm_sizes.append(bm_k)

        w_evs, dropped = _apply_wbt(full_hist)
        if dropped:
            n_dropped += 1
        whole_orig.append(_to_row(r, w_evs))

        f_items = [e[2] for e in full_hist]
        f_rls = [e[1] for e in full_hist]
        f_bs = [e[0] for e in full_hist]
        prefix_evs = full_hist[:-bm_k]
        bm_evs = full_hist[-bm_k:]

        for p_i, ps in enumerate(PERMUTATION_SEEDS):
            # 1. Pre-truncation Last-Bucket permutation (permute ALL bm_k events BEFORE WBT!)
            if bm_k >= 2:
                rng = np.random.default_rng(_seed_u64(f"rev4_prelb|{bundle.dataset_name}|{r['sample_id']}|{ps}"))
                ord_bm = rng.permutation(bm_k).tolist()
                p_lb_full = prefix_evs + [bm_evs[j] for j in ord_bm]
            else:
                p_lb_full = full_hist
            pre_lb5[p_i].append(_to_row(r, _apply_wbt(p_lb_full)[0]))

            # 2. Pre-truncation All-Bucket permutation (permute EVERY bucket BEFORE WBT!)
            p_it, p_rl, p_b = apply_allbucket_permutation(
                f_items, f_rls, f_bs, bundle.dataset_name, f"rev4_preab|{r['sample_id']}", ps
            )
            p_ab_full = list(zip(p_b, p_rl, p_it))
            pre_ab5[p_i].append(_to_row(r, _apply_wbt(p_ab_full)[0]))

    n_u = len(whole_orig)
    safe_idx = [i for i in range(n_u) if raw_bm_sizes[i] < L]
    over_idx = [i for i in range(n_u) if raw_bm_sizes[i] >= L]
    lb_aff_all = [
        i for i in range(n_u)
        if len({tuple(pre_lb5[p][i]["items"]) for p in range(len(PERMUTATION_SEEDS))}) >= 2
    ]
    lb_aff_safe = [i for i in lb_aff_all if raw_bm_sizes[i] < L]
    lb_aff_over = [i for i in lb_aff_all if raw_bm_sizes[i] >= L]
    ab_aff_all = [
        i for i in range(n_u)
        if len({tuple(pre_ab5[p][i]["items"]) for p in range(len(PERMUTATION_SEEDS))}) >= 2
    ]
    spill_only_idx = [i for i in ab_aff_all if raw_bm_sizes[i] == 1]

    return {
        "whole_orig": whole_orig,
        "pre_lb5": pre_lb5,
        "pre_ab5": pre_ab5,
        "raw_bm_sizes": raw_bm_sizes,
        "n_dropped": n_dropped,
        "safe_idx": safe_idx,
        "over_idx": over_idx,
        "lb_aff_all": lb_aff_all,
        "lb_aff_safe": lb_aff_safe,
        "lb_aff_over": lb_aff_over,
        "spill_only_idx": spill_only_idx,
    }


# =============================================================================
# Minor-7 5x Interleaved Cost Profiler incl. Shuffle & Shuffle+Canon
# =============================================================================
def run_minor7_shufcanon_cost_profiler(
    bundles: Dict[str, FrozenDatasetBundle],
    device: torch.device,
    smoke: bool = False,
) -> List[dict]:
    """Strictly WORKERS=1, 5x interleaved paired trials comparing Control, ID-Canon,
    Shuffle (train_shuffle=1), Shuffle+Canon (train_shuffle=1 + lbsp_canon), and LBSP-Mean
    using the exact production _shuffle_tied_buckets_gpu kernel!"""
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    ds_list = ("beauty",) if smoke else ("ml1m", "beauty")
    n_trials = 2 if smoke else 5
    inf_inner = 3 if smoke else 10
    max_pos = 1024 if smoke else None

    specs = [
        ("Control", "sasrec", "none", False),
        ("ID-Canon", "sasrec", "lbsp_canon", False),
        ("Shuffle", "sasrec", "none", True),
        ("Shuffle+Canon", "sasrec", "lbsp_canon", True),
        ("LBSP-Mean", "sasrec", "lbsp_mean", False),
    ]

    def _one_trial(bb: str, pool: str, shuf: bool, b: FrozenDatasetBundle) -> dict:
        td = b.materialize_train_tensors(
            pooling_mode=pool, need_time_features=False, need_raw_buckets=shuf, max_positions=max_pos
        )
        seq_gpu = torch.from_numpy(td["seq"]).to(device=device, dtype=torch.int32)
        grp_gpu = torch.from_numpy(td["group_positions"]).to(device=device, dtype=torch.int16)
        nt_gpu = torch.from_numpy(td["num_tokens"]).to(device=device, dtype=torch.int32)
        tgt_gpu = torch.from_numpy(td["targets"]).to(device=device, dtype=torch.int64)
        rb_gpu = torch.from_numpy(td["raw_buckets"]).to(device=device, dtype=torch.int64) if shuf else None
        rl_gpu = torch.from_numpy(td["raw_lengths"]).to(device=device, dtype=torch.int32) if shuf else None

        model = build_model(bb, b.num_items, pooling_mode=pool, max_len=b.max_len).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        try:
            opt = torch.optim.Adam(model.parameters(), lr=0.001, fused=(device.type == "cuda"))
        except (TypeError, RuntimeError):
            opt = torch.optim.Adam(model.parameters(), lr=0.001)
        n_train = int(seq_gpu.size(0))
        bs = 128
        gen = torch.Generator(device=device).manual_seed(42)
        aug_gen = torch.Generator(device=device).manual_seed(100045)

        def _one_ep() -> None:
            model.train()
            order = torch.randperm(n_train, generator=gen, device=device)
            ep_s, ep_g, ep_n, ep_t = seq_gpu[order], grp_gpu[order], nt_gpu[order], tgt_gpu[order]
            ep_rb = rb_gpu[order] if shuf else None
            ep_rl = rl_gpu[order] if shuf else None
            for s0 in range(0, n_train, bs):
                s1 = min(s0 + bs, n_train)
                b_s, b_g, b_n, b_t = ep_s[s0:s1].long(), ep_g[s0:s1].long(), ep_n[s0:s1].long(), ep_t[s0:s1]
                if shuf:
                    b_s = _shuffle_tied_buckets_gpu(b_s, ep_rb[s0:s1], ep_rl[s0:s1].long(), aug_gen)
                opt.zero_grad(set_to_none=True)
                sc = model.score_all(b_s, b_g, b_n, None)
                loss = F.cross_entropy(sc[:, 1:], b_t - 1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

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
            model, b, pool, device, need_time=False, eval_batch_size=256, repeats=inf_inner, warmup_passes=3
        )
        del model, opt, seq_gpu, grp_gpu, nt_gpu, tgt_gpu, rb_gpu, rl_gpu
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
        acc: Dict[str, List[dict]] = defaultdict(list)
        for tr_idx in range(n_trials):
            order = list(specs) if (tr_idx % 2 == 0) else list(reversed(specs))
            for label, bb, pool, shuf in order:
                acc[label].append(_one_trial(bb, pool, shuf, b))
        ctrl_tr = _mean_sd([r["train_ep_s"] for r in acc["Control"]])[0]
        ctrl_inf = _mean_sd([r["inf_ms_u"] for r in acc["Control"]])[0]
        for label, bb, pool, shuf in specs:
            recs = acc[label]
            tr_vals = [r["train_ep_s"] for r in recs]
            inf_vals = [r["inf_ms_u"] for r in recs]
            tr_m, tr_sd = _mean_sd(tr_vals)
            inf_m, inf_sd = _mean_sd(inf_vals)
            tr_q = np.percentile(tr_vals, [25, 50, 75])
            inf_q = np.percentile(inf_vals, [25, 50, 75])
            row = {
                "gpu": gpu_name, "dataset": ds, "method": label, "backbone": bb,
                "pooling": pool, "train_shuffle": int(shuf), "n_trials": n_trials,
                "num_params": recs[0]["num_params"],
                "train_epoch_mean_s": round(tr_m, 4), "train_epoch_sd_s": round(tr_sd, 4),
                "train_epoch_median_s": round(float(tr_q[1]), 4), "train_epoch_iqr_s": round(float(tr_q[2] - tr_q[0]), 4),
                "train_delta_vs_ctrl_pct": round(100.0 * (tr_m - ctrl_tr) / max(ctrl_tr, 1e-9), 2),
                "train_peak_vram_mib": round(max(r["train_vram"] for r in recs), 2),
                "infer_ms_per_user_mean": round(inf_m, 5), "infer_ms_per_user_sd": round(inf_sd, 5),
                "infer_ms_per_user_median": round(float(inf_q[1]), 5), "infer_ms_per_user_iqr": round(float(inf_q[2] - inf_q[0]), 5),
                "infer_delta_vs_ctrl_pct": round(100.0 * (inf_m - ctrl_inf) / max(ctrl_inf, 1e-9), 2),
                "infer_peak_vram_mib": round(max(r["inf_vram"] for r in recs), 2),
            }
            rows.append(row)
            print(
                f"  [Minor7 5x-Cost] {ds:6s} | {label:14s} | ep={tr_m:.3f}+/-{tr_sd:.3f}s ({row['train_delta_vs_ctrl_pct']:+.1f}%) "
                f"| inf={inf_m:.4f}+/-{inf_sd:.4f}ms/u ({row['infer_delta_vs_ctrl_pct']:+.1f}%)",
                flush=True,
            )
    return rows


# =============================================================================
# Main Extended Suite II Diagnostic Orchestrator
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

    out_dir = args.runs_root / "rev4_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records, by_block, best_by_key = _discover_runs_structured(args.runs_root)
    ledger_264 = _load_suite_ledger(args.project_root)
    legacy_pts = discover_legacy_sasrec(args.project_root, args.data_root, args.project_root / "legacy_sasrec_pts")
    extra_roots = [Path(p.strip()) for p in args.extra_runs_roots.split(",") if p.strip()]
    extra_pts = discover_extra_checkpoints(extra_roots)
    print(
        f"[Ext3-Diag] Discovered {len(all_records)} runs under {args.runs_root}, "
        f"{len(ledger_264)} Stage1-4 ledger rows, {len(legacy_pts)} legacy SASRec pts.",
        flush=True,
    )

    bundles: Dict[Tuple[str, bool], FrozenDatasetBundle] = {}

    def get_bundle(ds: str, wbt: bool = False) -> FrozenDatasetBundle:
        key = (ds, wbt)
        if key not in bundles:
            bundles[key] = FrozenDatasetBundle(
                ds, args.data_root, args.project_root, verify_hashes=False, max_len=50, whole_bucket_trunc=wbt
            )
        return bundles[key]

    # Evaluate legacy SASRec checkpoints once for legacy reference & cross-build audit
    legacy_metrics: Dict[Tuple[str, str, int], dict] = {}
    for (ds, pool, s), pt in sorted(legacy_pts.items()):
        b = get_bundle(ds, False)
        mdl = build_model("sasrec", b.num_items, pooling_mode=pool, max_len=50).to(device)
        mdl.load_state_dict(load_legacy_state_dict(pt, "sasrec", device), strict=True)
        orig_t = b.materialize_panel_tensors("original", pool, need_time_features=False)
        _, orig_p = evaluate_panel(mdl, b.panels["original"], orig_t, b.idx_to_raw, device)
        ranks = [p["rank"] for p in orig_p]
        lb_aff = [i for i, f in enumerate(b.last_bucket_affected) if f]
        if pool == "none":
            five_lb = []
            for ps in PERMUTATION_SEEDS:
                tp = b.materialize_panel_tensors(f"perm_seed{ps}", "none", need_time_features=False)
                _, pp = evaluate_panel(mdl, b.panels[f"perm_seed{ps}"], tp, b.idx_to_raw, device)
                five_lb.append(pp)
            st_lb = stability_summary(five_lb, lb_aff)
            lb_ov, lb_hf = st_lb["overlap10"], st_lb["hitflip"]
        else:
            lb_ov, lb_hf = 1.0, 0.0
        legacy_metrics[(ds, pool, s)] = {
            "complete_ndcg10": metrics_from_ranks(ranks)["ndcg10"],
            "affected_ndcg10": metrics_from_ranks([ranks[i] for i in lb_aff])["ndcg10"],
            "lb_ov": lb_ov,
            "lb_hf": lb_hf,
        }

    # Unified checkpoint lookup (highest priority first)
    def get_ckpt(ds: str, bb: str, pool: str, seed: int, shuf: bool = False, wbt: bool = False, hs: int = 64, do: float = 0.2, lr: float = 0.001, prefer_block: Optional[str] = None) -> Optional[Path]:
        ck = (ds, bb, pool, 50, hs, round(do, 4), round(lr, 6), False, shuf, 1)
        if prefer_block is not None:
            rec = by_block.get((prefer_block, ck, wbt, seed))
            if rec is not None and rec["pt"] is not None:
                return rec["pt"]
        rec = best_by_key.get((ck, wbt, seed))
        if rec is not None and rec["pt"] is not None:
            return rec["pt"]
        if not wbt and not shuf and (hs, round(do, 4), round(lr, 6)) == (64, 0.2, 0.001):
            if bb == "sasrec" and (ds, pool, seed) in legacy_pts:
                return legacy_pts[(ds, pool, seed)]
            ep = extra_pts.get((ds, bb, pool, False, 1, seed))
            if ep is not None:
                return ep
        return None

    # =========================================================================
    # 1. ext3_cross_backbone_shufcanon.csv
    # =========================================================================
    print("[Ext3-Diag] 1/6 Building M2 Cross-Backbone Shuffle+Canon & Shuffle comparison...", flush=True)
    b_or = get_bundle("onlineretail", False)
    or_baskets = build_onlineretail_baskets(b_or, args.data_root, args.project_root)
    m2_rows: List[dict] = []

    def _get_m2_seed_entry(ds: str, bb: str, pool: str, shuf: bool, seed: int) -> Optional[dict]:
        ck = (ds, bb, pool, 50, 64, 0.2, 0.001, False, shuf, 1)
        rec = best_by_key.get((ck, False, seed))
        if rec is not None:
            m = rec["met"]
            ab_sp = m.get("stability", {}).get("all_bucket_5perm", {}).get("ab_only_early_affected", {})
            entry = {
                "source": f"{rec['block']}|pt={rec['torch_version']}",
                "complete_e3": m["accuracy"]["complete"]["ndcg10"] * 1000.0,
                "affected_e3": m["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0,
                "lb_ov": m["stability"]["last_bucket_5perm"]["affected"]["overlap10"] * 100.0,
                "lb_hf": m["stability"]["last_bucket_5perm"]["affected"]["hitflip"] * 100.0,
                "ab_ov": m["stability"]["all_bucket_5perm"]["all_bucket_affected"]["overlap10"] * 100.0,
                "spill_ov": (ab_sp["overlap10"] * 100.0) if ab_sp.get("overlap10") is not None else float("nan"),
                "pt": rec["pt"],
            }
            return entry
        if not shuf:
            if (ds, bb, pool, seed) in ledger_264:
                lr_row = ledger_264[(ds, bb, pool, seed)]
                return {
                    "source": f"264_{lr_row['stage']}",
                    "complete_e3": lr_row["complete_ndcg10"] * 1000.0,
                    "affected_e3": lr_row["affected_ndcg10"] * 1000.0,
                    "lb_ov": lr_row["lb_ov"] * 100.0,
                    "lb_hf": lr_row["lb_hf"] * 100.0,
                    "ab_ov": lr_row["ab_ov"] * 100.0,
                    "spill_ov": float("nan"),
                    "pt": None,
                }
            if bb == "sasrec" and (ds, pool, seed) in legacy_metrics:
                lm = legacy_metrics[(ds, pool, seed)]
                return {
                    "source": "legacy_42",
                    "complete_e3": lm["complete_ndcg10"] * 1000.0,
                    "affected_e3": lm["affected_ndcg10"] * 1000.0,
                    "lb_ov": lm["lb_ov"] * 100.0,
                    "lb_hf": lm["lb_hf"] * 100.0,
                    "ab_ov": float("nan"),
                    "spill_ov": float("nan"),
                    "pt": legacy_pts.get((ds, pool, seed)),
                }
        return None

    m2_methods = [
        ("Control", "none", False),
        ("Shuffle", "none", True),
        ("Shuffle+Canon", "lbsp_canon", True),
        ("LBSP-Mean", "lbsp_mean", False),
    ]
    for ds in ("beauty", "sports", "toys", "onlineretail"):
        bbs = ("sasrec", "tim4rec", "bsarec", "gru4rec") if ds == "onlineretail" else ("sasrec", "tim4rec", "bsarec", "gru4rec", "rearec")
        for bb in bbs:
            need_time = bb in ("tisasrec", "tim4rec")
            by_method_seed: Dict[str, Dict[int, dict]] = defaultdict(dict)
            for mlabel, pool, shuf in m2_methods:
                for s in SEEDS_3:
                    ent = _get_m2_seed_entry(ds, bb, pool, shuf, s)
                    if ent is None:
                        continue
                    if ds == "onlineretail" and ent["pt"] is not None:
                        mdl = build_model(bb, b_or.num_items, pooling_mode=pool, max_len=50).to(device)
                        mdl.load_state_dict(load_legacy_state_dict(ent["pt"], bb, device), strict=True)
                        b_res = evaluate_onlineretail_basket(mdl, b_or, pool, or_baskets, device, need_time=need_time)
                        ent.update(b_res)
                    by_method_seed[mlabel][s] = ent

                s_list = [by_method_seed[mlabel][s] for s in SEEDS_3 if s in by_method_seed[mlabel]]
                if not s_list:
                    continue
                cm, csd = _mean_sd([x["complete_e3"] for x in s_list])
                am, asd = _mean_sd([x["affected_e3"] for x in s_list])
                b_rec10_m, b_rec10_sd = _mean_sd([x["basket_recall10_pct"] for x in s_list if "basket_recall10_pct" in x])
                b_rec20_m, _ = _mean_sd([x["basket_recall20_pct"] for x in s_list if "basket_recall20_pct" in x])
                b_hr10_m, _ = _mean_sd([x["basket_hr10_pct"] for x in s_list if "basket_hr10_pct" in x])
                b_nd_m, b_nd_sd = _mean_sd([x["basket_ndcg10_e3"] for x in s_list if "basket_ndcg10_e3" in x])
                b_ex_m, _ = _mean_sd([x["single_ndcg10_sibs_excl_e3"] for x in s_list if "single_ndcg10_sibs_excl_e3" in x])
                m2_rows.append(
                    {
                        "row_type": "method", "dataset": ds, "backbone": bb, "method": mlabel,
                        "n_seeds": len(s_list), "build_source": s_list[0]["source"],
                        "complete_ndcg10_mean_e3": _fmt(cm, 3), "complete_ndcg10_sd_e3": _fmt(csd, 3),
                        "affected_ndcg10_mean_e3": _fmt(am, 3), "affected_ndcg10_sd_e3": _fmt(asd, 3),
                        "lb5_aff_ov": _fmt(_mean_sd([x["lb_ov"] for x in s_list])[0], 2),
                        "lb5_aff_hf": _fmt(_mean_sd([x["lb_hf"] for x in s_list])[0], 2),
                        "ab5_all_ov": _fmt(_mean_sd([x["ab_ov"] for x in s_list])[0], 2),
                        "ab5_spillover_only_ov": _fmt(_mean_sd([x["spill_ov"] for x in s_list])[0], 2),
                        "or_single_sibs_excl_e3": _fmt(b_ex_m, 3),
                        "or_basket_r10_pct": _fmt(b_rec10_m, 2), "or_basket_r10_sd": _fmt(b_rec10_sd, 2),
                        "or_basket_r20_pct": _fmt(b_rec20_m, 2), "or_basket_hr10_pct": _fmt(b_hr10_m, 2),
                        "or_basket_ndcg10_e3": _fmt(b_nd_m, 3), "or_basket_ndcg10_sd": _fmt(b_nd_sd, 3),
                        "p_complete": "", "p_affected": "", "p_basket_ndcg10": "",
                    }
                )

            # Paired contrasts per (dataset, backbone)
            for cname, ma_k, mb_k in (
                ("Shuffle+Canon - LBSP-Mean", "Shuffle+Canon", "LBSP-Mean"),
                ("Shuffle+Canon - Control", "Shuffle+Canon", "Control"),
                ("Shuffle+Canon - Shuffle", "Shuffle+Canon", "Shuffle"),
                ("LBSP-Mean - Shuffle", "LBSP-Mean", "Shuffle"),
            ):
                common_s = [s for s in SEEDS_3 if s in by_method_seed[ma_k] and s in by_method_seed[mb_k]]
                if not common_s:
                    continue
                df_c = [by_method_seed[ma_k][s]["complete_e3"] - by_method_seed[mb_k][s]["complete_e3"] for s in common_s]
                df_a = [by_method_seed[ma_k][s]["affected_e3"] - by_method_seed[mb_k][s]["affected_e3"] for s in common_s]
                cm, csd, _, _, cp = _paired_stats(df_c)
                am, asd, _, _, ap = _paired_stats(df_a)
                bm, bsd, bp = float("nan"), float("nan"), float("nan")
                if ds == "onlineretail":
                    df_b = [
                        by_method_seed[ma_k][s]["basket_ndcg10_e3"] - by_method_seed[mb_k][s]["basket_ndcg10_e3"]
                        for s in common_s
                        if "basket_ndcg10_e3" in by_method_seed[ma_k][s] and "basket_ndcg10_e3" in by_method_seed[mb_k][s]
                    ]
                    if df_b:
                        bm, bsd, _, _, bp = _paired_stats(df_b)
                m2_rows.append(
                    {
                        "row_type": "contrast", "dataset": ds, "backbone": bb, "method": cname,
                        "n_seeds": len(common_s), "build_source": "paired_diff",
                        "complete_ndcg10_mean_e3": _fmt(cm, 3), "complete_ndcg10_sd_e3": _fmt(csd, 3),
                        "affected_ndcg10_mean_e3": _fmt(am, 3), "affected_ndcg10_sd_e3": _fmt(asd, 3),
                        "lb5_aff_ov": "", "lb5_aff_hf": "", "ab5_all_ov": "", "ab5_spillover_only_ov": "",
                        "or_single_sibs_excl_e3": "", "or_basket_r10_pct": "", "or_basket_r10_sd": "",
                        "or_basket_r20_pct": "", "or_basket_hr10_pct": "",
                        "or_basket_ndcg10_e3": _fmt(bm, 3), "or_basket_ndcg10_sd": _fmt(bsd, 3),
                        "p_complete": _fmt(cp, 5), "p_affected": _fmt(ap, 5), "p_basket_ndcg10": _fmt(bp, 5),
                    }
                )
    _write_csv(out_dir / "ext3_cross_backbone_shufcanon.csv", m2_rows)
    print(f"[Ext3-Diag] 1/6 Wrote ext3_cross_backbone_shufcanon.csv ({len(m2_rows)} rows)", flush=True)

    # =========================================================================
    # 2. ext3_samebuild_ml1m_and_lmm.csv (Same-Build ML-1M + Cross-Build Audit + REML LMM)
    # =========================================================================
    print("[Ext3-Diag] 2/6 Building M6 100% Same-Build ML-1M & Crossed REML LMM...", flush=True)
    m6_rows: List[dict] = []
    backbones_7 = ("sasrec", "tisasrec", "gru4rec", "bsarec", "ticoserec", "tim4rec", "rearec")

    # Section A: 100% Same-Build PyTorch 2.5.1 ML-1M LBSP-Mean vs ID-Canon (all 7 backbones x 3 seeds)
    ml1m_sb_full_obs: List[Tuple[str, str, float]] = []
    ml1m_sb_aff_obs: List[Tuple[str, str, float]] = []

    def _get_ml1m_pt251(bb: str, pool: str, seed: int) -> Optional[dict]:
        ck = ("ml1m", bb, pool, 50, 64, 0.2, 0.001, False, False, 1)
        # Prefer R8_rev4_m6_samebuild_ml1m, then R1_m1_baselines (for tim4rec & lbsp_canon seeds 42/2026/3407)
        for blk in ("R8_rev4_m6_samebuild_ml1m", "R1_m1_baselines"):
            rec = by_block.get((blk, ck, False, seed))
            if rec is not None:
                return rec
        return None

    for bb in backbones_7:
        l_f, l_a, k_f, k_a, c_f, c_a = [], [], [], [], [], []
        tv_l, tv_k, blk_l, blk_k = "", "", "", ""
        for s in SEEDS_3:
            rl = _get_ml1m_pt251(bb, "lbsp_mean", s)
            rk = _get_ml1m_pt251(bb, "lbsp_canon", s)
            rc = _get_ml1m_pt251(bb, "none", s)
            if rl is not None and rk is not None:
                lf = rl["met"]["accuracy"]["complete"]["ndcg10"] * 1000.0
                la = rl["met"]["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0
                kf = rk["met"]["accuracy"]["complete"]["ndcg10"] * 1000.0
                ka = rk["met"]["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0
                l_f.append(lf); l_a.append(la)
                k_f.append(kf); k_a.append(ka)
                ml1m_sb_full_obs.append(("ml1m", bb, lf - kf))
                ml1m_sb_aff_obs.append(("ml1m", bb, la - ka))
                tv_l, tv_k = rl["torch_version"], rk["torch_version"]
                blk_l, blk_k = rl["block"], rk["block"]
            if rc is not None:
                c_f.append(rc["met"]["accuracy"]["complete"]["ndcg10"] * 1000.0)
                c_a.append(rc["met"]["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0)
        if not l_f:
            continue
        df_m, df_sd, df_lo, df_hi, df_p = _paired_stats([a - b for a, b in zip(l_f, k_f)])
        da_m, da_sd, da_lo, da_hi, da_p = _paired_stats([a - b for a, b in zip(l_a, k_a)])
        m6_rows.append(
            {
                "section": "ml1m_samebuild_7bb", "dataset": "ml1m", "backbone": bb, "n_seeds": len(l_f),
                "build_lbsp": f"{blk_l}|pt={tv_l}", "build_canon": f"{blk_k}|pt={tv_k}",
                "ctrl_full_mean": _fmt(_mean_sd(c_f)[0], 3) if c_f else "",
                "idcanon_full_mean": _fmt(_mean_sd(k_f)[0], 3), "idcanon_full_sd": _fmt(_mean_sd(k_f)[1], 3),
                "lbsp_full_mean": _fmt(_mean_sd(l_f)[0], 3), "lbsp_full_sd": _fmt(_mean_sd(l_f)[1], 3),
                "delta_full_mean": _fmt(df_m, 3), "delta_full_ci_lo": _fmt(df_lo, 3), "delta_full_ci_hi": _fmt(df_hi, 3),
                "p_full": _fmt(df_p, 5),
                "idcanon_aff_mean": _fmt(_mean_sd(k_a)[0], 3), "lbsp_aff_mean": _fmt(_mean_sd(l_a)[0], 3),
                "delta_aff_mean": _fmt(da_m, 3), "delta_aff_ci_lo": _fmt(da_lo, 3), "delta_aff_ci_hi": _fmt(da_hi, 3),
                "p_aff": _fmt(da_p, 5),
                "extra_info": "",
            }
        )

    # 5-seed same-build ML-1M SASRec (Control, ID-Canon, LBSP-Mean)
    s5_ctrl_f, s5_ctrl_a, s5_can_f, s5_can_a, s5_lb_f, s5_lb_a = [], [], [], [], [], []
    for s in SEEDS_5:
        rc = _get_ml1m_pt251("sasrec", "none", s)
        rk = _get_ml1m_pt251("sasrec", "lbsp_canon", s)
        rl = _get_ml1m_pt251("sasrec", "lbsp_mean", s)
        if rc and rk and rl:
            s5_ctrl_f.append(rc["met"]["accuracy"]["complete"]["ndcg10"] * 1000.0)
            s5_ctrl_a.append(rc["met"]["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0)
            s5_can_f.append(rk["met"]["accuracy"]["complete"]["ndcg10"] * 1000.0)
            s5_can_a.append(rk["met"]["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0)
            s5_lb_f.append(rl["met"]["accuracy"]["complete"]["ndcg10"] * 1000.0)
            s5_lb_a.append(rl["met"]["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0)
    if len(s5_lb_f) >= 2:
        for cname, a_f, a_a, b_f, b_a in (
            ("sasrec_5seed_lbsp_vs_ctrl", s5_lb_f, s5_lb_a, s5_ctrl_f, s5_ctrl_a),
            ("sasrec_5seed_lbsp_vs_idcanon", s5_lb_f, s5_lb_a, s5_can_f, s5_can_a),
            ("sasrec_5seed_idcanon_vs_ctrl", s5_can_f, s5_can_a, s5_ctrl_f, s5_ctrl_a),
        ):
            df_m, _, df_lo, df_hi, df_p = _paired_stats([x - y for x, y in zip(a_f, b_f)])
            da_m, _, da_lo, da_hi, da_p = _paired_stats([x - y for x, y in zip(a_a, b_a)])
            m6_rows.append(
                {
                    "section": "ml1m_samebuild_sasrec_5seed", "dataset": "ml1m", "backbone": cname, "n_seeds": len(a_f),
                    "build_lbsp": "R8_pt251", "build_canon": "R8+R1_pt251",
                    "ctrl_full_mean": _fmt(_mean_sd(s5_ctrl_f)[0], 3),
                    "idcanon_full_mean": _fmt(_mean_sd(b_f)[0], 3), "idcanon_full_sd": _fmt(_mean_sd(b_f)[1], 3),
                    "lbsp_full_mean": _fmt(_mean_sd(a_f)[0], 3), "lbsp_full_sd": _fmt(_mean_sd(a_f)[1], 3),
                    "delta_full_mean": _fmt(df_m, 3), "delta_full_ci_lo": _fmt(df_lo, 3), "delta_full_ci_hi": _fmt(df_hi, 3),
                    "p_full": _fmt(df_p, 5),
                    "idcanon_aff_mean": _fmt(_mean_sd(b_a)[0], 3), "lbsp_aff_mean": _fmt(_mean_sd(a_a)[0], 3),
                    "delta_aff_mean": _fmt(da_m, 3), "delta_aff_ci_lo": _fmt(da_lo, 3), "delta_aff_ci_hi": _fmt(da_hi, 3),
                    "p_aff": _fmt(da_p, 5),
                    "extra_info": "5-seed same-build ML-1M SASRec",
                }
            )

    # Section B: Cross-Build Shift Audit (PyTorch 2.5.1 R8 vs PyTorch 2.4 / legacy_42 on ML-1M)
    for bb in backbones_7:
        for pool in ("lbsp_mean", "none"):
            old_f, new_f, old_a, new_a = [], [], [], []
            old_src = ""
            for s in SEEDS_3:
                rn = _get_ml1m_pt251(bb, pool, s)
                if rn is None:
                    continue
                if bb == "sasrec" and ("ml1m", pool, s) in legacy_metrics:
                    old_f.append(legacy_metrics[("ml1m", pool, s)]["complete_ndcg10"] * 1000.0)
                    old_a.append(legacy_metrics[("ml1m", pool, s)]["affected_ndcg10"] * 1000.0)
                    old_src = "legacy_42"
                elif ("ml1m", bb, pool, s) in ledger_264:
                    old_f.append(ledger_264[("ml1m", bb, pool, s)]["complete_ndcg10"] * 1000.0)
                    old_a.append(ledger_264[("ml1m", bb, pool, s)]["affected_ndcg10"] * 1000.0)
                    old_src = "264_pt24"
                else:
                    continue
                new_f.append(rn["met"]["accuracy"]["complete"]["ndcg10"] * 1000.0)
                new_a.append(rn["met"]["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0)
            if len(new_f) == 3:
                df_m, _, df_lo, df_hi, df_p = _paired_stats([a - b for a, b in zip(new_f, old_f)])
                da_m, _, da_lo, da_hi, da_p = _paired_stats([a - b for a, b in zip(new_a, old_a)])
                m6_rows.append(
                    {
                        "section": "ml1m_crossbuild_audit", "dataset": "ml1m", "backbone": f"{bb}__{pool}", "n_seeds": 3,
                        "build_lbsp": "pt251_new", "build_canon": old_src,
                        "ctrl_full_mean": "",
                        "idcanon_full_mean": _fmt(_mean_sd(old_f)[0], 3), "idcanon_full_sd": _fmt(_mean_sd(old_f)[1], 3),
                        "lbsp_full_mean": _fmt(_mean_sd(new_f)[0], 3), "lbsp_full_sd": _fmt(_mean_sd(new_f)[1], 3),
                        "delta_full_mean": _fmt(df_m, 3), "delta_full_ci_lo": _fmt(df_lo, 3), "delta_full_ci_hi": _fmt(df_hi, 3),
                        "p_full": _fmt(df_p, 5),
                        "idcanon_aff_mean": _fmt(_mean_sd(old_a)[0], 3), "lbsp_aff_mean": _fmt(_mean_sd(new_a)[0], 3),
                        "delta_aff_mean": _fmt(da_m, 3), "delta_aff_ci_lo": _fmt(da_lo, 3), "delta_aff_ci_hi": _fmt(da_hi, 3),
                        "p_aff": _fmt(da_p, 5),
                        "extra_info": "delta = new_pt251 - old_build",
                    }
                )

    # Section C: Crossed Random-Effects REML LMM on ALL 4 panels (Full & Affected!)
    # Assemble exact 28-pair (84 seed-level obs) for vs Control AND vs ID-Canon (with 100% same-build ML-1M!)
    amz_full_obs: List[Tuple[str, str, float]] = []
    amz_aff_obs: List[Tuple[str, str, float]] = []
    ctrl28_full_obs: List[Tuple[str, str, float]] = []
    ctrl28_aff_obs: List[Tuple[str, str, float]] = []

    for ds in ("ml1m", "beauty", "sports", "toys"):
        for bb in backbones_7:
            for s in SEEDS_3:
                # Matched Control vs LBSP-Mean pair (preferring same-build whenever both exist in same build!)
                c_f = c_a = l_f = l_a = None
                if ds == "ml1m" and bb in ("sasrec", "tisasrec", "tim4rec"):
                    rc = _get_ml1m_pt251(bb, "none", s)
                    rl = _get_ml1m_pt251(bb, "lbsp_mean", s)
                    if rc and rl:
                        c_f = rc["met"]["accuracy"]["complete"]["ndcg10"] * 1000.0
                        c_a = rc["met"]["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0
                        l_f = rl["met"]["accuracy"]["complete"]["ndcg10"] * 1000.0
                        l_a = rl["met"]["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0
                if c_f is None:
                    if bb == "sasrec" and (ds, "none", s) in legacy_metrics and (ds, "lbsp_mean", s) in legacy_metrics:
                        c_f = legacy_metrics[(ds, "none", s)]["complete_ndcg10"] * 1000.0
                        c_a = legacy_metrics[(ds, "none", s)]["affected_ndcg10"] * 1000.0
                        l_f = legacy_metrics[(ds, "lbsp_mean", s)]["complete_ndcg10"] * 1000.0
                        l_a = legacy_metrics[(ds, "lbsp_mean", s)]["affected_ndcg10"] * 1000.0
                    elif (ds, bb, "none", s) in ledger_264 and (ds, bb, "lbsp_mean", s) in ledger_264:
                        c_f = ledger_264[(ds, bb, "none", s)]["complete_ndcg10"] * 1000.0
                        c_a = ledger_264[(ds, bb, "none", s)]["affected_ndcg10"] * 1000.0
                        l_f = ledger_264[(ds, bb, "lbsp_mean", s)]["complete_ndcg10"] * 1000.0
                        l_a = ledger_264[(ds, bb, "lbsp_mean", s)]["affected_ndcg10"] * 1000.0
                    elif ds == "beauty" and bb == "tisasrec":
                        # 100% same-build PyTorch 2.5.1 pair (R5+R9 none vs R9 lbsp_mean)
                        ck_c = (ds, bb, "none", 50, 64, 0.2, 0.001, False, False, 1)
                        ck_l = (ds, bb, "lbsp_mean", 50, 64, 0.2, 0.001, False, False, 1)
                        rc = best_by_key.get((ck_c, False, s))
                        rl = by_block.get(("R9_rev4_m5_m10_fills", ck_l, False, s)) or best_by_key.get((ck_l, False, s))
                        if rc and rl:
                            c_f = rc["met"]["accuracy"]["complete"]["ndcg10"] * 1000.0
                            c_a = rc["met"]["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0
                            l_f = rl["met"]["accuracy"]["complete"]["ndcg10"] * 1000.0
                            l_a = rl["met"]["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0
                        elif rc and (ds, bb, "lbsp_mean", s) in ledger_264:
                            c_f = rc["met"]["accuracy"]["complete"]["ndcg10"] * 1000.0
                            c_a = rc["met"]["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0
                            l_f = ledger_264[(ds, bb, "lbsp_mean", s)]["complete_ndcg10"] * 1000.0
                            l_a = ledger_264[(ds, bb, "lbsp_mean", s)]["affected_ndcg10"] * 1000.0
                if c_f is not None and l_f is not None:
                    ctrl28_full_obs.append((ds, bb, l_f - c_f))
                    ctrl28_aff_obs.append((ds, bb, l_a - c_a))
                    if ds != "ml1m":
                        amz_full_obs.append((ds, bb, l_f - c_f))
                        amz_aff_obs.append((ds, bb, l_a - c_a))

    idcanon28_full_obs = ml1m_sb_full_obs + amz_full_obs
    idcanon28_aff_obs = ml1m_sb_aff_obs + amz_aff_obs

    lmm_specs = [
        ("vs_Control_all28", ctrl28_full_obs, ctrl28_aff_obs),
        ("vs_IDCanon_all28_samebuildML1M", idcanon28_full_obs, idcanon28_aff_obs),
        ("vs_IDCanon_ML1M_samebuild7", ml1m_sb_full_obs, ml1m_sb_aff_obs),
        ("vs_Control_Amazon21_equivIDCanon", amz_full_obs, amz_aff_obs),
    ]
    for lname, f_obs, a_obs in lmm_specs:
        rf = fit_crossed_reml_lmm(f_obs)
        ra = fit_crossed_reml_lmm(a_obs)
        if "error" in rf or "error" in ra:
            continue
        m6_rows.append(
            {
                "section": "crossed_reml_lmm", "dataset": f"D={rf['n_datasets']}|B={rf['n_backbones']}|C={rf['n_cells']}",
                "backbone": lname, "n_seeds": rf["n_obs"],
                "build_lbsp": f"LRT_pF={rf['lmm_lrt_p']:.6g}|LRT_pA={ra['lmm_lrt_p']:.6g}",
                "build_canon": f"HKSJ_pF={rf['hksj_p']:.6g}|HKSJ_pA={ra['hksj_p']:.6g}",
                "ctrl_full_mean": f"dsClus_pF={rf['ds_cluster_p']:.5g}|pA={ra['ds_cluster_p']:.5g}" if math.isfinite(rf["ds_cluster_p"]) else "",
                "idcanon_full_mean": _fmt(rf["var_dataset"], 4), "idcanon_full_sd": _fmt(rf["var_backbone"], 4),
                "lbsp_full_mean": _fmt(rf["var_cell"], 4), "lbsp_full_sd": _fmt(rf["var_resid"], 4),
                "delta_full_mean": _fmt(rf["lmm_beta0"], 3),
                "delta_full_ci_lo": _fmt(rf["lmm_wald_ci_lo"], 3), "delta_full_ci_hi": _fmt(rf["lmm_wald_ci_hi"], 3),
                "p_full": _fmt(rf["lmm_wald_p"], 6),
                "idcanon_aff_mean": f"cons_df={rf['lmm_cons_df']}|t_pF={rf['lmm_cons_t_p']:.5g}",
                "lbsp_aff_mean": f"t_pA={ra['lmm_cons_t_p']:.5g}",
                "delta_aff_mean": _fmt(ra["lmm_beta0"], 3),
                "delta_aff_ci_lo": _fmt(ra["lmm_wald_ci_lo"], 3), "delta_aff_ci_hi": _fmt(ra["lmm_wald_ci_hi"], 3),
                "p_aff": _fmt(ra["lmm_wald_p"], 6),
                "extra_info": (
                    f"HKSJ_F={rf['hksj_mu']:+.3f}[{rf['hksj_ci_lo']:+.3f},{rf['hksj_ci_hi']:+.3f}]; "
                    f"HKSJ_A={ra['hksj_mu']:+.3f}[{ra['hksj_ci_lo']:+.3f},{ra['hksj_ci_hi']:+.3f}]; "
                    f"LMM_seF={rf['lmm_se']:.3f},seA={ra['lmm_se']:.3f}"
                ),
            }
        )
        print(
            f"  [LMM] {lname:34s} (N={rf['n_obs']:2d}) | Full={rf['lmm_beta0']:+.3f}+/-{rf['lmm_se']:.3f} "
            f"(Wald p={rf['lmm_wald_p']:.4g}, LRT p={rf['lmm_lrt_p']:.4g}, HKSJ p={rf['hksj_p']:.4g}) | "
            f"Aff={ra['lmm_beta0']:+.3f}+/-{ra['lmm_se']:.3f} (Wald p={ra['lmm_wald_p']:.4g}, LRT p={ra['lmm_lrt_p']:.4g})",
            flush=True,
        )

    _write_csv(out_dir / "ext3_samebuild_ml1m_and_lmm.csv", m6_rows)
    print(f"[Ext3-Diag] 2/6 Wrote ext3_samebuild_ml1m_and_lmm.csv ({len(m6_rows)} rows)", flush=True)

    # =========================================================================
    # 3. ext3_ml1m_daystrict_and_train_infer.csv
    # =========================================================================
    print("[Ext3-Diag] 3/6 Running M3 ML-1M Day-Strict + 2x2 Train/Infer Ablation + Beauty Val/Test Gap Audit...", flush=True)
    m3_rows: List[dict] = []
    b_ml = get_bundle("ml1m", False)
    orig_ml = b_ml.panels["original"]
    test_ml_raw = list(csv.DictReader(_resolve_data_file(args.data_root, args.project_root, b_ml.spec["test"]).open(encoding="utf-8-sig", newline="")))
    by_sid_ml = {r["sample_id"]: int(r["target_raw_line"]) for r in test_ml_raw}
    wanted_ml = {(r["user_id"], by_sid_ml[r["sample_id"]]) for r in orig_ml}
    tgt_ts_ml: Dict[Tuple[str, int], int] = {}
    with _resolve_data_file(args.data_root, args.project_root, b_ml.spec["event_source"]).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            k = (r["user_id"], int(r["raw_line"]))
            if k in wanted_ml:
                tgt_ts_ml[k] = int(r["time_bucket"])

    subgroups_ml = {
        "complete_all": list(range(len(orig_ml))),
        "day_strict_N323": [i for i, r in enumerate(orig_ml) if (tgt_ts_ml[(r["user_id"], by_sid_ml[r["sample_id"]])] // 86400) > (r["buckets"][-1] // 86400)],
        "same_day_N622": [i for i, r in enumerate(orig_ml) if (tgt_ts_ml[(r["user_id"], by_sid_ml[r["sample_id"]])] // 86400) == (r["buckets"][-1] // 86400)],
        "singleton_Bm1": [i for i, r in enumerate(orig_ml) if r["last_bucket_size"] == 1],
        "pooled_Bm2plus": [i for i, r in enumerate(orig_ml) if r["last_bucket_size"] >= 2],
        "day_strict_x_singleton": [i for i, r in enumerate(orig_ml) if (tgt_ts_ml[(r["user_id"], by_sid_ml[r["sample_id"]])] // 86400) > (r["buckets"][-1] // 86400) and r["last_bucket_size"] == 1],
        "day_strict_x_pooled": [i for i, r in enumerate(orig_ml) if (tgt_ts_ml[(r["user_id"], by_sid_ml[r["sample_id"]])] // 86400) > (r["buckets"][-1] // 86400) and r["last_bucket_size"] >= 2],
        "same_day_x_singleton": [i for i, r in enumerate(orig_ml) if (tgt_ts_ml[(r["user_id"], by_sid_ml[r["sample_id"]])] // 86400) == (r["buckets"][-1] // 86400) and r["last_bucket_size"] == 1],
        "same_day_x_pooled": [i for i, r in enumerate(orig_ml) if (tgt_ts_ml[(r["user_id"], by_sid_ml[r["sample_id"]])] // 86400) == (r["buckets"][-1] // 86400) and r["last_bucket_size"] >= 2],
    }

    def _eval_ml1m_subgroups(pt: Path, infer_pool: str) -> Dict[str, float]:
        mdl = build_model("sasrec", b_ml.num_items, pooling_mode=infer_pool, max_len=50).to(device)
        mdl.load_state_dict(load_legacy_state_dict(pt, "sasrec", device), strict=True)
        t_orig = b_ml.materialize_panel_tensors("original", infer_pool, need_time_features=False)
        _, preds = evaluate_panel(mdl, orig_ml, t_orig, b_ml.idx_to_raw, device)
        ranks = [p["rank"] for p in preds]
        return {sg: metrics_from_ranks([ranks[i] for i in idxs])["ndcg10"] * 1000.0 for sg, idxs in subgroups_ml.items() if idxs}

    # Section A: 5-seed same-build ML-1M SASRec methods + 3-seed LB-TiedPos & Shuffle+Canon
    m3_specs = [
        ("Control_5seed_samebuild", "none", False, "none", SEEDS_5, "R8_rev4_m6_samebuild_ml1m"),
        ("LBSP-Mean_5seed_samebuild", "lbsp_mean", False, "lbsp_mean", SEEDS_5, "R8_rev4_m6_samebuild_ml1m"),
        ("ID-Canon_5seed_samebuild", "lbsp_canon", False, "lbsp_canon", SEEDS_5, None),
        ("LB-TiedPos_3seed", "lb_tied_pos", False, "lb_tied_pos", SEEDS_3, "R1_m1_baselines"),
        ("Shuffle+Canon_3seed", "lbsp_canon", True, "lbsp_canon", SEEDS_3, "R1_m1_baselines"),
    ]
    eval_cache: Dict[str, Dict[int, Dict[str, float]]] = defaultdict(dict)
    for label, tr_pool, shuf, inf_pool, s_seq, pref_blk in m3_specs:
        for s in s_seq:
            pt = get_ckpt("ml1m", "sasrec", tr_pool, s, shuf=shuf, prefer_block=pref_blk)
            if pt is None:
                continue
            eval_cache[label][s] = _eval_ml1m_subgroups(pt, inf_pool)
        if not eval_cache[label]:
            continue
        for sg, idxs in subgroups_ml.items():
            vals = [eval_cache[label][s][sg] for s in s_seq if s in eval_cache[label] and sg in eval_cache[label][s]]
            m_v, sd_v = _mean_sd(vals)
            m3_rows.append(
                {
                    "section": "ml1m_sasrec_subgroups", "dataset": "ml1m", "arm": label,
                    "subgroup": sg, "n_users": len(idxs), "n_seeds": len(vals),
                    "ndcg10_mean_e3": _fmt(m_v, 3), "ndcg10_sd_e3": _fmt(sd_v, 3),
                    "ci_lo": "", "ci_hi": "", "p_value": "", "notes": "",
                }
            )

    # Paired 5-seed contrast: LBSP-Mean - Control across every subgroup!
    c_seeds = [s for s in SEEDS_5 if s in eval_cache["Control_5seed_samebuild"] and s in eval_cache["LBSP-Mean_5seed_samebuild"]]
    if len(c_seeds) >= 2:
        for sg, idxs in subgroups_ml.items():
            diffs = [eval_cache["LBSP-Mean_5seed_samebuild"][s][sg] - eval_cache["Control_5seed_samebuild"][s][sg] for s in c_seeds]
            dm, dsd, dlo, dhi, dp = _paired_stats(diffs)
            m3_rows.append(
                {
                    "section": "ml1m_sasrec_5seed_contrast", "dataset": "ml1m", "arm": "LBSP-Mean - Control (5-seed)",
                    "subgroup": sg, "n_users": len(idxs), "n_seeds": len(c_seeds),
                    "ndcg10_mean_e3": _fmt(dm, 3), "ndcg10_sd_e3": _fmt(dsd, 3),
                    "ci_lo": _fmt(dlo, 3), "ci_hi": _fmt(dhi, 3), "p_value": _fmt(dp, 5), "notes": "same-build R8",
                }
            )

    # Section B: Zero-Training 2x2 Train-vs-Infer Pooling Ablation (5 same-build ML-1M SASRec seeds!)
    ablation_arms = [
        ("Train=Ctrl_Infer=Ctrl", "none", "none"),
        ("Train=Ctrl_Infer=LBSP", "none", "lbsp_mean"),
        ("Train=LBSP_Infer=Ctrl", "lbsp_mean", "none"),
        ("Train=LBSP_Infer=LBSP", "lbsp_mean", "lbsp_mean"),
    ]
    abl_cache: Dict[str, Dict[int, Dict[str, float]]] = defaultdict(dict)
    for alabel, tr_p, inf_p in ablation_arms:
        for s in SEEDS_5:
            pt = get_ckpt("ml1m", "sasrec", tr_p, s, prefer_block="R8_rev4_m6_samebuild_ml1m")
            if pt is None:
                continue
            abl_cache[alabel][s] = _eval_ml1m_subgroups(pt, inf_p)
        for sg in ("complete_all", "singleton_Bm1", "pooled_Bm2plus", "day_strict_N323", "same_day_N622"):
            vals = [abl_cache[alabel][s][sg] for s in SEEDS_5 if s in abl_cache[alabel]]
            if not vals:
                continue
            m_v, sd_v = _mean_sd(vals)
            m3_rows.append(
                {
                    "section": "ml1m_2x2_train_infer_ablation", "dataset": "ml1m", "arm": alabel,
                    "subgroup": sg, "n_users": len(subgroups_ml[sg]), "n_seeds": len(vals),
                    "ndcg10_mean_e3": _fmt(m_v, 3), "ndcg10_sd_e3": _fmt(sd_v, 3),
                    "ci_lo": "", "ci_hi": "", "p_value": "", "notes": "same-build 5-seed zero-retrain swap",
                }
            )
    # Key paired contrasts isolating training-dynamics vs inference-pooling effects!
    for clabel, arm_a, arm_b in (
        ("Training_Effect_on_CtrlInfer (TrLBSP/InfCtrl - TrCtrl/InfCtrl)", "Train=LBSP_Infer=Ctrl", "Train=Ctrl_Infer=Ctrl"),
        ("Inference_Effect_on_CtrlModel (TrCtrl/InfLBSP - TrCtrl/InfCtrl)", "Train=Ctrl_Infer=LBSP", "Train=Ctrl_Infer=Ctrl"),
        ("Inference_Effect_on_LBSPModel (TrLBSP/InfLBSP - TrLBSP/InfCtrl)", "Train=LBSP_Infer=LBSP", "Train=LBSP_Infer=Ctrl"),
    ):
        cs = [s for s in SEEDS_5 if s in abl_cache[arm_a] and s in abl_cache[arm_b]]
        if len(cs) >= 2:
            for sg in ("complete_all", "singleton_Bm1", "pooled_Bm2plus", "day_strict_N323", "same_day_N622"):
                diffs = [abl_cache[arm_a][s][sg] - abl_cache[arm_b][s][sg] for s in cs]
                dm, dsd, dlo, dhi, dp = _paired_stats(diffs)
                m3_rows.append(
                    {
                        "section": "ml1m_2x2_train_infer_contrast", "dataset": "ml1m", "arm": clabel,
                        "subgroup": sg, "n_users": len(subgroups_ml[sg]), "n_seeds": len(cs),
                        "ndcg10_mean_e3": _fmt(dm, 3), "ndcg10_sd_e3": _fmt(dsd, 3),
                        "ci_lo": _fmt(dlo, 3), "ci_hi": _fmt(dhi, 3), "p_value": _fmt(dp, 5), "notes": "",
                    }
                )

    # Section C: M10 #2 Val vs Test Cold-Target & Temporal-Gap Audit across ALL 5 datasets!
    for ds in ALL_5_DATASETS:
        b = get_bundle(ds, False)
        pop_cnt = Counter()
        with _resolve_data_file(args.data_root, args.project_root, b.spec["train"]).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                pop_cnt[r["item_id"]] += 1
        ev_ts: Dict[Tuple[str, int], int] = {}
        raw_val = list(csv.DictReader(_resolve_data_file(args.data_root, args.project_root, b.spec["val"]).open(encoding="utf-8-sig", newline="")))
        raw_tst = list(csv.DictReader(_resolve_data_file(args.data_root, args.project_root, b.spec["test"]).open(encoding="utf-8-sig", newline="")))
        wanted_all = set()
        for rr in raw_val + raw_tst:
            wanted_all.add((rr["user_id"], int(rr["target_raw_line"])))
        with _resolve_data_file(args.data_root, args.project_root, b.spec["event_source"]).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                k = (r["user_id"], int(r["raw_line"]))
                if k in wanted_all:
                    ev_ts[k] = int(r["time_bucket"])
        for pname, raw_p in (("validation", raw_val), ("original_test", raw_tst)):
            p_rows = b.panels["validation" if pname == "validation" else "original"]
            sid_trl = {r["sample_id"]: int(r["target_raw_line"]) for r in raw_p}
            warm_pct = 100.0 * float(np.mean([r["is_warm"] for r in p_rows]))
            freqs = [pop_cnt[r["target_item"]] for r in p_rows]
            lens = [len(r["items"]) for r in p_rows]
            lb_multi = 100.0 * float(np.mean([r["last_bucket_size"] >= 2 for r in p_rows]))
            gaps_d = [(ev_ts[(r["user_id"], sid_trl[r["sample_id"]])] - r["buckets"][-1]) / 86400.0 for r in p_rows]
            m3_rows.append(
                {
                    "section": "m10_val_vs_test_audit", "dataset": ds, "arm": pname,
                    "subgroup": f"warm={warm_pct:.1f}%|lb_multi={lb_multi:.1f}%",
                    "n_users": len(p_rows), "n_seeds": 1,
                    "ndcg10_mean_e3": round(float(np.mean(freqs)), 2),
                    "ndcg10_sd_e3": round(float(np.median(freqs)), 2),
                    "ci_lo": round(float(np.median(gaps_d)), 2),
                    "ci_hi": round(float(np.percentile(gaps_d, 90)), 2),
                    "p_value": round(float(np.mean(lens)), 2),
                    "notes": "cols: mean_tgt_freq, med_tgt_freq, med_gap_days, p90_gap_days, mean_hist_len",
                }
            )

    # Section D: M10 #1 Beauty GRU4Rec ALL 4 grid corners (now 3-seed for default, winner, runner-up, & d128/do0.3!)
    for hs, do, lr in ((64, 0.2, 0.001), (64, 0.3, 0.0005), (128, 0.2, 0.001), (128, 0.3, 0.0005)):
        for pool in ("none", "lbsp_mean"):
            ck = ("beauty", "gru4rec", pool, 50, hs, round(do, 4), round(lr, 6), False, False, 1)
            mets = []
            for s in SEEDS_3:
                rec = best_by_key.get((ck, False, s))
                if rec is not None:
                    mets.append(rec["met"])
                elif (hs, do, lr) == (64, 0.2, 0.001) and ("beauty", "gru4rec", pool, s) in ledger_264:
                    lr_r = ledger_264[("beauty", "gru4rec", pool, s)]
                    mets.append({
                        "accuracy": {"complete": {"ndcg10": lr_r["complete_ndcg10"]}, "last_bucket_affected": {"ndcg10": lr_r["affected_ndcg10"]}},
                        "stability": {"last_bucket_5perm": {"affected": {"overlap10": lr_r["lb_ov"]}}},
                    })
            if not mets:
                continue
            val_m = [m["best_validation"]["ndcg10"] * 1000.0 for m in mets if "best_validation" in m]
            comp_m, comp_sd = _mean_sd([m["accuracy"]["complete"]["ndcg10"] * 1000.0 for m in mets])
            aff_m, aff_sd = _mean_sd([m["accuracy"]["last_bucket_affected"]["ndcg10"] * 1000.0 for m in mets])
            ov_m, _ = _mean_sd([m["stability"]["last_bucket_5perm"]["affected"]["overlap10"] * 100.0 for m in mets])
            m3_rows.append(
                {
                    "section": "m10_beauty_gru4rec_grid_3seed", "dataset": "beauty",
                    "arm": f"gru4rec__{pool}__d{hs}_do{do}_lr{lr:g}",
                    "subgroup": f"val={_fmt(_mean_sd(val_m)[0], 3) if val_m else ''}|ov={ov_m:.2f}%",
                    "n_users": 2966, "n_seeds": len(mets),
                    "ndcg10_mean_e3": _fmt(comp_m, 3), "ndcg10_sd_e3": _fmt(comp_sd, 3),
                    "ci_lo": _fmt(aff_m, 3), "ci_hi": _fmt(aff_sd, 3),
                    "p_value": _fmt(_mean_sd(val_m)[0], 3) if val_m else "",
                    "notes": "ci_lo=aff_mean, ci_hi=aff_sd, p_value=val_ndcg10_e3",
                }
            )

    _write_csv(out_dir / "ext3_ml1m_daystrict_and_train_infer.csv", m3_rows)
    print(f"[Ext3-Diag] 3/6 Wrote ext3_ml1m_daystrict_and_train_infer.csv ({len(m3_rows)} rows)", flush=True)

    # =========================================================================
    # 4. ext3_swap_and_grad_3seed.csv (Table 8a 3-seed + Table 8c 3-seed + Cross-Seed All-5)
    # =========================================================================
    print("[Ext3-Diag] 4/6 Running M5 3-Seed Causal Swap, 3-Ratio Gradients, 3-Seed |Delta r| CDF & Cross-Seed...", flush=True)
    m5_rows: List[dict] = []

    # Section A: Full 3-seed Table 8a across ML-1M, Beauty, Online Retail
    t8a_grid = [
        ("ml1m", ("sasrec", "tisasrec", "tim4rec", "fmlprec", "gru4rec")),
        ("beauty", ("sasrec", "tisasrec", "tim4rec", "bsarec", "fmlprec", "gru4rec")),
        ("onlineretail", ("sasrec", "tim4rec", "bsarec", "gru4rec")),
    ]
    if args.smoke:
        t8a_grid = [("beauty", ("gru4rec",))]

    for ds, bbs in t8a_grid:
        b = get_bundle(ds, False)
        for bb in bbs:
            s_probes = []
            for s in SEEDS_3:
                pt = get_ckpt(ds, bb, "none", s)
                if pt is None:
                    continue
                mdl = build_model(bb, b.num_items, pooling_mode="none", max_len=50).to(device)
                mdl.load_state_dict(load_legacy_state_dict(pt, bb, device), strict=True)
                pr = run_rev4_swap_and_3ratio_grad(mdl, bb, b, device, max_users=(128 if args.smoke else 800))
                if pr:
                    s_probes.append(pr)
            if not s_probes:
                continue
            row = {"section": "table8a_3seed_swap_and_grad", "dataset": ds, "backbone": bb, "n_seeds": len(s_probes)}
            for k in (
                "n_k3_swap_users", "n_singleton_grad", "n_tied_grad",
                "early_only_swap_ov10_pct", "early_only_swap_hf_pct", "early_only_swap_mean_drank",
                "final_slot_swap_ov10_pct", "final_slot_swap_hf_pct", "final_slot_swap_mean_drank",
                "full_bm_perm_ov10_pct", "full_bm_perm_hf_pct", "full_bm_perm_mean_drank",
                "grad_singleton_last_vs_prev_median", "grad_singleton_last_share_last2",
                "grad_tied_last_vs_prev_median", "grad_tied_last_vs_early_mean_median", "grad_tied_last_share_in_bm",
            ):
                vals = [d[k] for d in s_probes if k in d and d[k] is not None and math.isfinite(float(d[k]))]
                m_v, sd_v = _mean_sd(vals)
                row[k] = _fmt(m_v, 3) if vals else ""
                if not k.startswith("n_"):
                    row[f"{k}_sd"] = _fmt(sd_v, 3) if len(vals) > 1 else ""
            m5_rows.append(row)

    # Section B: Full 3-seed Table 8c |Delta r| CDF on SASRec Control across ALL 5 datasets
    for ds in (("beauty",) if args.smoke else ALL_5_DATASETS):
        b = get_bundle(ds, False)
        aff_idx = [i for i, f in enumerate(b.last_bucket_affected) if f]
        seed_cdfs = []
        for s in SEEDS_3:
            pt = get_ckpt(ds, "sasrec", "none", s)
            if pt is None:
                continue
            mdl = build_model("sasrec", b.num_items, pooling_mode="none", max_len=50).to(device)
            mdl.load_state_dict(load_legacy_state_dict(pt, "sasrec", device), strict=True)
            five_ranks = []
            for ps in PERMUTATION_SEEDS:
                tp = b.materialize_panel_tensors(f"perm_seed{ps}", "none", need_time_features=False)
                _, pp = evaluate_panel(mdl, b.panels[f"perm_seed{ps}"], tp, b.idx_to_raw, device)
                five_ranks.append([pp[i]["rank"] for i in aff_idx])
            max_dr, pair_dr = [], []
            for u in range(len(aff_idx)):
                rs = [five_ranks[p][u] for p in range(5)]
                max_dr.append(max(rs) - min(rs))
                for a, b_ in itertools.combinations(rs, 2):
                    pair_dr.append(abs(a - b_))
            arr = np.asarray(max_dr, dtype=float)
            parr = np.asarray(pair_dr, dtype=float)
            seed_cdfs.append(
                {
                    "p0_zero_pct": 100.0 * float(np.mean(arr == 0)),
                    "p25": float(np.percentile(arr, 25)),
                    "p50": float(np.percentile(arr, 50)),
                    "p75": float(np.percentile(arr, 75)),
                    "p90": float(np.percentile(arr, 90)),
                    "p95": float(np.percentile(arr, 95)),
                    "p99": float(np.percentile(arr, 99)),
                    "mean": float(np.mean(arr)),
                    "ge10_pct": 100.0 * float(np.mean(arr >= 10)),
                    "ge100_pct": 100.0 * float(np.mean(arr >= 100)),
                    "pair_median": float(np.percentile(parr, 50)),
                    "pair_mean": float(np.mean(parr)),
                }
            )
        if seed_cdfs:
            row = {
                "section": "table8c_3seed_rank_delta_cdf", "dataset": ds, "backbone": "sasrec",
                "n_seeds": len(seed_cdfs), "n_k3_swap_users": len(aff_idx),
            }
            for k in ("p0_zero_pct", "p25", "p50", "p75", "p90", "p95", "p99", "mean", "ge10_pct", "ge100_pct", "pair_median", "pair_mean"):
                m_v, sd_v = _mean_sd([d[k] for d in seed_cdfs])
                row[f"dr_{k}"] = _fmt(m_v, 2)
                row[f"dr_{k}_sd"] = _fmt(sd_v, 2)
            m5_rows.append(row)

    # Section C: M9 + Minor 5 Complete Within-Model vs Cross-Seed Overlap Summary across ALL 5 Datasets
    cs_specs = [
        ("ml1m", "sasrec", "none"), ("ml1m", "sasrec", "lbsp_mean"), ("ml1m", "tisasrec", "none"), ("ml1m", "tim4rec", "none"),
        ("beauty", "sasrec", "none"), ("beauty", "sasrec", "lbsp_mean"), ("beauty", "tisasrec", "none"), ("beauty", "tim4rec", "none"),
        ("sports", "sasrec", "none"), ("sports", "sasrec", "lbsp_mean"), ("sports", "tisasrec", "none"), ("sports", "tim4rec", "none"),
        ("toys", "sasrec", "none"), ("toys", "sasrec", "lbsp_mean"), ("toys", "tisasrec", "none"), ("toys", "tim4rec", "none"),
        ("onlineretail", "sasrec", "none"), ("onlineretail", "sasrec", "lbsp_mean"), ("onlineretail", "tim4rec", "none"),
    ]
    if args.smoke:
        cs_specs = [("beauty", "gru4rec", "none")]
    for ds, bb, pool in cs_specs:
        b = get_bundle(ds, False)
        need_time = bb in ("tisasrec", "tim4rec")
        aff_idx = [i for i, f in enumerate(b.last_bucket_affected) if f]
        pts = [(s, get_ckpt(ds, bb, pool, s)) for s in SEEDS_3]
        pts = [(s, pt) for s, pt in pts if pt is not None]
        if len(pts) < 2:
            continue
        t_orig = b.materialize_panel_tensors("original", pool, need_time_features=need_time)
        tops_f, tops_a, within_ovs = [], [], []
        for s, pt in pts:
            mdl = build_model(bb, b.num_items, pooling_mode=pool, max_len=50).to(device)
            mdl.load_state_dict(load_legacy_state_dict(pt, bb, device), strict=True)
            _, preds = evaluate_panel(mdl, b.panels["original"], t_orig, b.idx_to_raw, device, need_time_features=need_time)
            tops_f.append([set(p["top10_list"]) for p in preds])
            tops_a.append([set(preds[i]["top10_list"]) for i in aff_idx])
            if pool == "none":
                five_p = []
                for ps in PERMUTATION_SEEDS:
                    tp = b.materialize_panel_tensors(f"perm_seed{ps}", "none", need_time_features=need_time)
                    _, pp = evaluate_panel(mdl, b.panels[f"perm_seed{ps}"], tp, b.idx_to_raw, device, need_time_features=need_time)
                    five_p.append(pp)
                within_ovs.append(stability_summary(five_p, aff_idx)["overlap10"] * 100.0)
            else:
                within_ovs.append(100.0)
        pairs = list(itertools.combinations(range(len(tops_f)), 2))
        cs_full = 100.0 * float(np.mean([np.mean([len(tops_f[a][u] & tops_f[b_][u]) / 10.0 for a, b_ in pairs]) for u in range(len(tops_f[0]))]))
        cs_aff = 100.0 * float(np.mean([np.mean([len(tops_a[a][u] & tops_a[b_][u]) / 10.0 for a, b_ in pairs]) for u in range(len(tops_a[0]))]))
        wm_m, wm_sd = _mean_sd(within_ovs)
        m5_rows.append(
            {
                "section": "m9_within_vs_cross_seed_all5", "dataset": ds, "backbone": f"{bb}__{pool}",
                "n_seeds": len(pts),
                "m9_within_lb5_ov": _fmt(wm_m, 2), "m9_within_lb5_sd": _fmt(wm_sd, 2),
                "m9_cross_seed_full_ov": _fmt(cs_full, 2), "m9_cross_seed_aff_ov": _fmt(cs_aff, 2),
            }
        )

    _write_csv(out_dir / "ext3_swap_and_grad_3seed.csv", m5_rows)
    print(f"[Ext3-Diag] 4/6 Wrote ext3_swap_and_grad_3seed.csv ({len(m5_rows)} rows)", flush=True)

    # =========================================================================
    # 5. ext3_wbt_pretrunc_and_basket.csv (True Pre-Truncation WBT + Basket Metrics!)
    # =========================================================================
    print("[Ext3-Diag] 5/6 Running M11 True Pre-Truncation Whole-Bucket Truncation & Basket Audit...", flush=True)
    m11_rows: List[dict] = []
    wbt_specs = [
        ("ml1m", "sasrec", "none"),
        ("ml1m", "sasrec", "lbsp_mean"),
        ("onlineretail", "sasrec", "none"),
        ("onlineretail", "sasrec", "lbsp_mean"),
        ("onlineretail", "tim4rec", "none"),
        ("onlineretail", "tim4rec", "lbsp_mean"),
    ]
    if args.smoke:
        wbt_specs = []

    pretrunc_cache: Dict[str, dict] = {}
    for ds, bb, pool in wbt_specs:
        b_wbt = get_bundle(ds, wbt=True)
        if ds not in pretrunc_cache:
            pretrunc_cache[ds] = build_true_pretruncation_wbt_panels(b_wbt, args.data_root, args.project_root)
        pt_info = pretrunc_cache[ds]
        need_time = bb in ("tisasrec", "tim4rec")

        seed_recs = []
        for s in SEEDS_3:
            pt = get_ckpt(ds, bb, pool, s, wbt=True, prefer_block="R6_whole_bucket_trunc")
            if pt is None:
                continue
            mdl = build_model(bb, b_wbt.num_items, pooling_mode=pool, max_len=50).to(device)
            mdl.load_state_dict(load_legacy_state_dict(pt, bb, device), strict=True)

            # Evaluate canonical WBT panel
            t_orig = b_wbt.materialize_panel_tensors("original", pool, need_time_features=need_time, rows_override=pt_info["whole_orig"])
            _, p_orig = evaluate_panel(mdl, pt_info["whole_orig"], t_orig, b_wbt.idx_to_raw, device, need_time_features=need_time)
            orig_ranks = [p["rank"] for p in p_orig]

            # Evaluate TRUE pre-truncation LB-5 and AB-5 panels
            five_lb, five_ab = [], []
            for p_i in range(len(PERMUTATION_SEEDS)):
                t_lb = b_wbt.materialize_panel_tensors("original", pool, need_time_features=need_time, rows_override=pt_info["pre_lb5"][p_i])
                _, p_lb = evaluate_panel(mdl, pt_info["pre_lb5"][p_i], t_lb, b_wbt.idx_to_raw, device, need_time_features=need_time)
                five_lb.append(p_lb)

                t_ab = b_wbt.materialize_panel_tensors("original", pool, need_time_features=need_time, rows_override=pt_info["pre_ab5"][p_i])
                _, p_ab = evaluate_panel(mdl, pt_info["pre_ab5"][p_i], t_ab, b_wbt.idx_to_raw, device, need_time_features=need_time)
                five_ab.append(p_ab)

            rec_s = {
                "full_ndcg10_e3": metrics_from_ranks(orig_ranks)["ndcg10"] * 1000.0,
                "aff_ndcg10_e3": metrics_from_ranks([orig_ranks[i] for i in pt_info["lb_aff_all"]])["ndcg10"] * 1000.0,
                "safe_ndcg10_e3": metrics_from_ranks([orig_ranks[i] for i in pt_info["safe_idx"]])["ndcg10"] * 1000.0,
                "pre_lb5_all_ov": stability_summary(five_lb, pt_info["lb_aff_all"])["overlap10"] * 100.0 if pt_info["lb_aff_all"] else float("nan"),
                "pre_lb5_all_hf": stability_summary(five_lb, pt_info["lb_aff_all"])["hitflip"] * 100.0 if pt_info["lb_aff_all"] else float("nan"),
                "pre_lb5_safe_ov": stability_summary(five_lb, pt_info["lb_aff_safe"])["overlap10"] * 100.0 if pt_info["lb_aff_safe"] else float("nan"),
                "pre_lb5_safe_hf": stability_summary(five_lb, pt_info["lb_aff_safe"])["hitflip"] * 100.0 if pt_info["lb_aff_safe"] else float("nan"),
                "pre_lb5_over_ov": stability_summary(five_lb, pt_info["lb_aff_over"])["overlap10"] * 100.0 if pt_info["lb_aff_over"] else float("nan"),
                "pre_ab5_spill_ov": stability_summary(five_ab, pt_info["spill_only_idx"])["overlap10"] * 100.0 if pt_info["spill_only_idx"] else float("nan"),
            }
            if ds == "onlineretail":
                # Evaluate exact next-invoice Basket metrics on WBT panel!
                b_res = evaluate_onlineretail_basket(mdl, b_wbt, pool, or_baskets, device, need_time=need_time)
                rec_s.update(b_res)
            seed_recs.append(rec_s)

        if not seed_recs:
            continue
        row = {
            "dataset": ds, "backbone": bb, "pooling": pool, "n_seeds": len(seed_recs),
            "n_total_users": len(pt_info["whole_orig"]),
            "n_boundary_dropped": pt_info["n_dropped"],
            "n_safe_bm_lt50": len(pt_info["safe_idx"]),
            "n_oversized_bm_ge50": len(pt_info["over_idx"]),
            "n_pre_lb_aff_all": len(pt_info["lb_aff_all"]),
            "n_pre_lb_aff_safe": len(pt_info["lb_aff_safe"]),
            "n_pre_lb_aff_over": len(pt_info["lb_aff_over"]),
            "n_pre_ab_spill_only": len(pt_info["spill_only_idx"]),
        }
        for k in (
            "full_ndcg10_e3", "aff_ndcg10_e3", "safe_ndcg10_e3",
            "pre_lb5_all_ov", "pre_lb5_all_hf", "pre_lb5_safe_ov", "pre_lb5_safe_hf",
            "pre_lb5_over_ov", "pre_ab5_spill_ov",
            "single_ndcg10_sibs_excl_e3", "basket_recall10_pct", "basket_recall20_pct",
            "basket_hr10_pct", "basket_ndcg10_e3",
        ):
            vals = [x[k] for x in seed_recs if k in x and math.isfinite(float(x[k]))]
            m_v, sd_v = _mean_sd(vals)
            row[f"{k}_mean"] = _fmt(m_v, 3) if vals else ""
            row[f"{k}_sd"] = _fmt(sd_v, 3) if len(vals) > 1 else ""
        m11_rows.append(row)
        print(
            f"  [M11 WBT] {ds:12s} | {bb:8s} | {pool:9s} | Full={row['full_ndcg10_e3_mean']}+/-{row['full_ndcg10_e3_sd']} "
            f"| PreLB_All={row['pre_lb5_all_ov_mean']}% | PreLB_Safe(<50)={row['pre_lb5_safe_ov_mean']}% "
            f"| PreLB_Over(>=50)={row['pre_lb5_over_ov_mean']}% | PreAB_Spill={row['pre_ab5_spill_ov_mean']}%",
            flush=True,
        )

    _write_csv(out_dir / "ext3_wbt_pretrunc_and_basket.csv", m11_rows)
    print(f"[Ext3-Diag] 5/6 Wrote ext3_wbt_pretrunc_and_basket.csv ({len(m11_rows)} rows)", flush=True)

    # =========================================================================
    # 6. shuffle_canon_cost_profile.csv (5x Interleaved Single-Process incl. Shuffle & Shuffle+Canon)
    # =========================================================================
    if not args.skip_cost_bench:
        print("[Ext3-Diag] 6/6 Running Minor-7 5x Interleaved Cost Profiler (incl. Shuffle & Shuffle+Canon)...", flush=True)
        cost_bundles = {ds: get_bundle(ds, False) for ds in (("beauty",) if args.smoke else ("ml1m", "beauty"))}
        m7_cost_rows = run_minor7_shufcanon_cost_profiler(cost_bundles, device, smoke=args.smoke)
        _write_csv(out_dir / "shuffle_canon_cost_profile.csv", m7_cost_rows)
        print(f"[Ext3-Diag] 6/6 Wrote shuffle_canon_cost_profile.csv ({len(m7_cost_rows)} rows)", flush=True)

    print(f"[Ext3-Diag] ALL 6 EXTENDED SUITE II DIAGNOSTICS COMPLETE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
