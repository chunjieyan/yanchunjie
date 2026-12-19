"""Stage-5 post-hoc diagnostic evaluator, 3-seed aggregator, and unified GPU cost profiler.

Produces six publication-ready CSV files under ``<runs-root>/stage5_results/``:
  1. stage5_distinct_stability.csv  — Exact distinct-order stability (exhaustive k=2,3;
                                      10 deduplicated distinct permutations for k>=4) + tie audit.
  2. stage5_whole_bucket_audit.csv  — Pre-truncation whole-bucket truncation vs hard L=50 audit.
  3. stage5_ml1m_multigrain.csv     — Single-dataset ML-1M 1s->60s->3600s->86400s fixed-cohort
                                      (N=323) sensitivity + retrained LBSP-Mean vs LBSP-Canon.
  4. stage5_master_summary.csv      — 3-seed mean +/- SD accuracy, stability, train counts, tie audit.
  5. stage5_paired_contrasts.csv    — 3-seed paired Student-t 95% CIs for 4-way mechanism & 2x2 train.
  6. stage5_cost_profile.csv        — Unified RTX 4090 batch-256 inference latency & peak VRAM.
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
import torch

from .benchmark_costs import benchmark_inference
from .eval_legacy_checkpoints import load_legacy_state_dict, sha256_file
from .models import build_model
from .pooling import canonicalize_and_group, is_absp_mode, is_lbsp_mode
from .protocol import (
    MAX_LEN,
    PERMUTATION_SEEDS,
    FrozenDatasetBundle,
    apply_allbucket_permutation,
    build_time_matrix_gpu,
    metrics_from_ranks,
    stability_summary,
)
from .train_eval import evaluate_panel

T_CRIT_95 = {2: 12.706204736432095, 3: 4.302652729911275}
DATASETS = ("ml1m", "beauty", "sports", "toys")
SEEDS = (42, 2026, 3407)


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
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not vals:
        return float("nan"), float("nan")
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, sd


def _paired_ci(diffs: Sequence[float]) -> Tuple[float, float, float, float]:
    m, sd = _mean_sd(diffs)
    n = len(diffs)
    if n < 2 or not math.isfinite(sd):
        return m, float("nan"), float("nan"), float("nan")
    t_crit = T_CRIT_95.get(n, 4.302652729911275)
    half = t_crit * (sd / math.sqrt(n))
    return m, sd, m - half, m + half


def _seed_u64(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little", signed=False)


# =============================================================================
# 1. Exact Distinct-Order Last-Bucket Permutations (Exhaustive k=2,3; 10 distinct k>=4)
# =============================================================================
def generate_distinct_tail_orders(
    items: List[int],
    buckets: List[int],
    dataset: str,
    sample_id: str,
    grain: int = 1,
    max_distinct_large: int = 10,
) -> Tuple[int, List[List[int]]]:
    """Return (last_bucket_size, list_of_distinct_full_item_sequences)."""
    qbs = buckets if grain == 1 else [b // grain for b in buckets]
    n = len(items)
    start = n - 1
    while start > 0 and qbs[start - 1] == qbs[-1]:
        start -= 1
    k = n - start
    if k < 2:
        return k, [list(items)]

    prefix = list(items[:start])
    tail = list(items[start:])
    if len(set(tail)) < 2:
        return k, [list(items)]

    if k <= 3:
        # Exhaustive over ALL distinct permutations (2! = 2 for k=2; 3! = 6 for k=3)
        seen = set()
        orders = []
        for perm in itertools.permutations(tail):
            if perm not in seen:
                seen.add(perm)
                orders.append(prefix + list(perm))
        return k, orders

    # For k >= 4: deterministic sampling WITHOUT replacement up to max_distinct_large
    rng = np.random.default_rng(_seed_u64(f"{dataset}|distinct_lb|{sample_id}|g{grain}"))
    seen = set()
    orders = []
    # Include canonical ascending order first only? Better: purely uniform distinct random orders
    attempts = 0
    max_attempts = max_distinct_large * 40
    while len(orders) < max_distinct_large and attempts < max_attempts:
        attempts += 1
        perm_idx = rng.permutation(k).tolist()
        cand = tuple(tail[i] for i in perm_idx)
        if cand not in seen:
            seen.add(cand)
            orders.append(prefix + list(cand))
    return k, orders


def evaluate_distinct_last_bucket_stability(
    model: torch.nn.Module,
    bundle: FrozenDatasetBundle,
    pooling_mode: str,
    device: torch.device,
    need_time: bool,
    grain: int = 1,
    subset_indices: Optional[Sequence[int]] = None,
    eval_batch_size: int = 256,
    max_distinct_large: int = 10,
) -> dict:
    """Compute exact distinct-order stability across all users with >=2 distinct tail orders."""
    orig = bundle.panels["original"]
    idxs = list(range(len(orig))) if subset_indices is None else list(subset_indices)

    flat_rows: List[dict] = []
    user_spans: List[Tuple[int, int, int, int]] = []  # (orig_idx, k, span_start, span_end)
    for i in idxs:
        r = orig[i]
        k, seqs = generate_distinct_tail_orders(
            r["items"], r["buckets"], bundle.dataset_name, r["sample_id"],
            grain=grain, max_distinct_large=max_distinct_large,
        )
        if len(seqs) < 2:
            continue
        sp0 = len(flat_rows)
        for seq_items in seqs:
            flat_rows.append(
                {
                    **r,
                    "items": seq_items,
                    "seen_mask_items": r["items"],
                }
            )
        user_spans.append((i, k, sp0, len(flat_rows)))

    if not flat_rows:
        return {"n_users": 0}

    tensors = bundle.materialize_panel_tensors(
        "original",
        pooling_mode,
        need_time_features=need_time,
        time_grain=grain,
        rows_override=flat_rows,
    )
    eval_m, preds = evaluate_panel(
        model,
        flat_rows,
        tensors,
        bundle.idx_to_raw,
        device,
        eval_batch_size=eval_batch_size,
        need_time_features=need_time,
    )

    strata = defaultdict(lambda: {"ov": [], "rc": [], "hf": [], "pairs": 0})
    all_ov, all_rc, all_hf = [], [], []
    total_pairs = 0
    for _, k, sp0, sp1 in user_spans:
        u_preds = preds[sp0:sp1]
        tops = [set(p["top10_list"]) for p in u_preds]
        ranks = [int(p["rank_unified"]) for p in u_preds]
        pair_ovs = []
        pair_rcs = []
        for a, b in itertools.combinations(range(len(u_preds)), 2):
            pair_ovs.append(len(tops[a] & tops[b]) / 10.0)
            pair_rcs.append(1.0 if ranks[a] != ranks[b] else 0.0)
        u_ov = math.fsum(pair_ovs) / len(pair_ovs)
        u_rc = math.fsum(pair_rcs) / len(pair_rcs)
        hits = [r <= 10 for r in ranks]
        u_hf = 1.0 if (any(hits) and not all(hits)) else 0.0

        all_ov.append(u_ov)
        all_rc.append(u_rc)
        all_hf.append(u_hf)
        total_pairs += len(pair_ovs)
        sk = str(k) if k <= 4 else "5+"
        strata[sk]["ov"].append(u_ov)
        strata[sk]["rc"].append(u_rc)
        strata[sk]["hf"].append(u_hf)
        strata[sk]["pairs"] += len(pair_ovs)

    n_u = len(user_spans)
    out = {
        "n_users": n_u,
        "total_distinct_pairs": total_pairs,
        "overlap10_distinct": math.fsum(all_ov) / n_u,
        "rank_change_distinct": math.fsum(all_rc) / n_u,
        "hitflip_distinct": math.fsum(all_hf) / n_u,
        "tie_audit": eval_m.get("tie_audit", {}),
    }
    for sk in ("2", "3", "4", "5+"):
        s = strata[sk]
        cnt = len(s["ov"])
        out[f"k{sk}_n"] = cnt
        out[f"k{sk}_ov"] = (math.fsum(s["ov"]) / cnt) if cnt else float("nan")
        out[f"k{sk}_hf"] = (math.fsum(s["hf"]) / cnt) if cnt else float("nan")
    return out


# =============================================================================
# 2. Pre-Truncation Whole-Bucket Window Audit
# =============================================================================
def build_pretruncation_whole_bucket_panels(
    bundle: FrozenDatasetBundle,
    data_root: Path,
) -> Tuple[List[int], List[dict], List[List[dict]], List[List[dict]]]:
    """Build:
      - cut_indices: test indices whose hard L=50 left boundary splits an earlier bucket
      - whole_orig: whole-bucket-aligned canonical panel (split leftmost bucket dropped)
      - hard50_pre_perms: 5 panels where FULL pre-truncation history is all-bucket permuted FIRST,
                          then hard-truncated to L=50
      - whole_pre_perms:  5 panels where FULL pre-truncation history is all-bucket permuted FIRST,
                          then whole-bucket truncated (dropping any split leftmost bucket)
    """
    orig = bundle.panels["original"]
    spec = bundle.spec
    test_users = {r["user_id"] for r in orig}
    user_events = defaultdict(list)
    with (data_root / spec["event_source"]).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            u = row["user_id"]
            if u in test_users:
                user_events[u].append((int(row["time_bucket"]), int(row["raw_line"]), row["item_id"]))

    cut_indices: List[int] = []
    whole_orig: List[dict] = []
    hard50_pre_perms: List[List[dict]] = [[] for _ in PERMUTATION_SEEDS]
    whole_pre_perms: List[List[dict]] = [[] for _ in PERMUTATION_SEEDS]

    for idx, r in enumerate(orig):
        u = r["user_id"]
        vis_rls = set(r["raw_lines"])
        evs = sorted(user_events[u], key=lambda x: (x[0], x[1]))
        vis_pos = [k for k, e in enumerate(evs) if e[1] in vis_rls]
        first_vis = min(vis_pos)
        last_vis = max(vis_pos)
        full_hist = evs[: last_vis + 1]  # complete history strictly before target

        is_cut = (first_vis > 0) and (evs[first_vis][0] == evs[first_vis - 1][0])
        if is_cut:
            cut_indices.append(idx)

        def make_whole_window(seq_evs: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
            if len(seq_evs) <= MAX_LEN:
                return seq_evs
            tail = seq_evs[-MAX_LEN:]
            dropped_last_b = seq_evs[-MAX_LEN - 1][0]
            if tail[0][0] == dropped_last_b:
                # Drop the partially cut leftmost bucket so every retained bucket is 100% intact!
                cut_b = tail[0][0]
                intact = [e for e in tail if e[0] != cut_b]
                if intact:
                    return intact
            return tail

        def row_from_evs(seq_evs: List[Tuple[int, int, str]]) -> dict:
            its = [bundle.item_map[e[2]] for e in seq_evs]
            bs = [e[0] for e in seq_evs]
            return {
                **r,
                "items": its,
                "buckets": bs,
                "seen_mask_items": its,
            }

        whole_orig.append(row_from_evs(make_whole_window(full_hist)))

        full_items = [e[2] for e in full_hist]
        full_rls = [e[1] for e in full_hist]
        full_bs = [e[0] for e in full_hist]
        for p_i, ps in enumerate(PERMUTATION_SEEDS):
            p_items, p_rls, p_bs = apply_allbucket_permutation(
                full_items, full_rls, full_bs, bundle.dataset_name, f"pretrunc|{r['sample_id']}", ps
            )
            p_evs = list(zip(p_bs, p_rls, p_items))
            hard50_pre_perms[p_i].append(row_from_evs(p_evs[-MAX_LEN:]))
            whole_pre_perms[p_i].append(row_from_evs(make_whole_window(p_evs)))

    return cut_indices, whole_orig, hard50_pre_perms, whole_pre_perms


# =============================================================================
# 3. Checkpoint Discovery (Stage-5 runs + Legacy SASRec Control/LBSP)
# =============================================================================
def discover_legacy_sasrec(
    project_root: Path, data_root: Path, legacy_pt_dir: Optional[Path]
) -> Dict[Tuple[str, str, int], Path]:
    """Return {(dataset, pooling_mode, seed): pt_path} for legacy SASRec Control & LBSP."""
    found: Dict[Tuple[str, str, int], Path] = {}
    # 1. Check packed legacy_pt_dir first (works on fresh AutoDL instances!)
    if legacy_pt_dir and legacy_pt_dir.is_dir():
        for ds in DATASETS:
            for pool in ("none", "lbsp_mean"):
                for s in SEEDS:
                    p = legacy_pt_dir / f"{ds}__sasrec__{pool}__seed{s}.pt"
                    if p.is_file():
                        found[(ds, pool, s)] = p
    if len(found) == 24:
        return found

    # 2. Fallback to manifests/legacy_42_checkpoints.json under data_root
    mf_path = project_root / "manifests" / "legacy_42_checkpoints.json"
    if not mf_path.is_file():
        return found
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    default_root = mf.get("default_server_root", "/root/autodl-tmp/time_uncertainty_rec").rstrip("/") + "/"
    sha_map = None
    for entry in mf.get("models", []):
        if entry.get("backbone") != "sasrec":
            continue
        pool = entry.get("pooling_mode")
        if pool not in ("none", "lbsp_mean"):
            continue
        key = (entry["dataset"], pool, int(entry["seed"]))
        if key in found:
            continue
        raw_p = entry.get("server_checkpoint_path") or ""
        rel = entry.get("relative_path") or entry.get("server_rel_path") or (
            raw_p[len(default_root):] if raw_p.startswith(default_root) else ""
        )
        cand = (data_root / rel) if rel else None
        if cand and cand.is_file() and cand.stat().st_size > 100_000:
            found[key] = cand
            continue
        if raw_p and Path(raw_p).is_file() and Path(raw_p).stat().st_size > 100_000:
            found[key] = Path(raw_p)
            continue
        # SHA256 fallback scan (ignore tiny mock fixture .pt files and unreadable dirs)
        want_sha = entry.get("checkpoint_sha256") or entry.get("sha256")
        if want_sha and data_root.is_dir():
            if sha_map is None:
                sha_map = {}
                import os as _os
                for dirpath, _, filenames in _os.walk(data_root, onerror=lambda _e: None):
                    for fn in filenames:
                        if not fn.endswith(".pt"):
                            continue
                        p = Path(dirpath) / fn
                        try:
                            if p.stat().st_size > 100_000:
                                sha_map[sha256_file(p)] = p
                        except OSError:
                            continue
            if want_sha in sha_map:
                found[key] = sha_map[want_sha]
    return found


def discover_stage5_jobs(runs_root: Path) -> List[dict]:
    """Discover all completed Stage-5 jobs (including REUSED_POINTER.json redirects)."""
    jobs = []
    seen = set()
    for done in sorted(runs_root.glob("*/*/COMPLETED.json")):
        jdir = done.parent
        cfg_p = jdir / "config.json"
        met_p = jdir / "metrics.json"
        pt_p = jdir / "best_model.pt"
        if not (cfg_p.is_file() and met_p.is_file()):
            continue
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        met = json.loads(met_p.read_text(encoding="utf-8"))
        key = (
            cfg["dataset"], cfg["backbone"], cfg["pooling_mode"],
            bool(cfg.get("strict_cross_bucket_train", False)),
            int(cfg.get("time_grain", 1)), int(cfg["seed"]),
        )
        seen.add(key)
        jobs.append({"block": jdir.parent.name, "dir": jdir, "cfg": cfg, "met": met, "pt": pt_p if pt_p.is_file() else None})

    for ptr in sorted(runs_root.glob("*/*/REUSED_POINTER.json")):
        info = json.loads(ptr.read_text(encoding="utf-8"))
        if info.get("source") == "legacy_42":
            continue
        pt_p = Path(info["reused_checkpoint"])
        if not pt_p.is_file():
            continue
        src_dir = pt_p.parent
        cfg_p = src_dir / "config.json"
        met_p = src_dir / "metrics.json"
        if not (cfg_p.is_file() and met_p.is_file()):
            continue
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        if "backbone" not in cfg or "pooling_mode" not in cfg or "dataset" not in cfg:
            continue
        met = json.loads(met_p.read_text(encoding="utf-8"))
        key = (
            cfg["dataset"], cfg["backbone"], cfg["pooling_mode"],
            bool(cfg.get("strict_cross_bucket_train", False)),
            int(cfg.get("time_grain", 1)), int(cfg["seed"]),
        )
        if key not in seen:
            seen.add(key)
            jobs.append({"block": ptr.parent.parent.name, "dir": src_dir, "cfg": cfg, "met": met, "pt": pt_p})
    return jobs


def discover_extra_checkpoints(extra_roots: List[Path]) -> Dict[Tuple[str, str, str, bool, int, int], Path]:
    """Scan optional Stage 1-4 run directories for reusable .pt checkpoints (e.g. tim4rec lbsp_mean)."""
    found: Dict[Tuple[str, str, str, bool, int, int], Path] = {}
    for root in extra_roots:
        if not root.is_dir():
            continue
        for done in sorted(root.rglob("COMPLETED.json")):
            jdir = done.parent
            cfg_p = jdir / "config.json"
            pt_p = jdir / "best_model.pt"
            if not (cfg_p.is_file() and pt_p.is_file()):
                continue
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                k = (
                    cfg["dataset"], cfg["backbone"], cfg["pooling_mode"],
                    bool(cfg.get("strict_cross_bucket_train", False)),
                    int(cfg.get("time_grain", 1)), int(cfg["seed"]),
                )
                found.setdefault(k, pt_p)
            except Exception:
                continue
    return found


# =============================================================================
# 4. Main Diagnostic + Aggregation Runner
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--legacy-pt-dir", type=Path, default=None)
    parser.add_argument("--prior-ledger-csv", type=Path, default=None)
    parser.add_argument("--extra-runs-roots", default="")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--skip-cost-bench", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("CUDA required (pass --allow-cpu only for local smoke testing)")

    out_dir = args.runs_root / "stage5_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    legacy_dir = args.legacy_pt_dir or (args.project_root / "legacy_sasrec_pts")
    legacy_pts = discover_legacy_sasrec(args.project_root, args.data_root, legacy_dir)
    s5_jobs = discover_stage5_jobs(args.runs_root)
    extra_roots = [Path(p.strip()) for p in args.extra_runs_roots.split(",") if p.strip()]
    extra_pts = discover_extra_checkpoints(extra_roots)
    print(
        f"[Diag] Discovered {len(s5_jobs)} Stage-5 jobs, {len(legacy_pts)} legacy SASRec checkpoints, "
        f"and {len(extra_pts)} extra checkpoints.",
        flush=True,
    )

    # Index checkpoints by (dataset, backbone, pooling, strict_train, time_grain, seed)
    ckpt_index: Dict[Tuple[str, str, str, bool, int, int], Path] = dict(extra_pts)
    for (ds, pool, seed), pt in legacy_pts.items():
        ckpt_index[(ds, "sasrec", pool, False, 1, seed)] = pt
    for j in s5_jobs:
        if j["pt"] is not None:
            c = j["cfg"]
            k = (
                c["dataset"], c["backbone"], c["pooling_mode"],
                bool(c.get("strict_cross_bucket_train", False)),
                int(c.get("time_grain", 1)), int(c["seed"]),
            )
            ckpt_index[k] = j["pt"]

    # -------------------------------------------------------------------------
    # A. Aggregate Stage-5 Master Summary & Paired Contrasts
    # -------------------------------------------------------------------------
    grouped: Dict[Tuple[str, str, str, bool, int], List[dict]] = defaultdict(list)
    for j in s5_jobs:
        c = j["cfg"]
        key = (
            c["dataset"], c["backbone"], c["pooling_mode"],
            bool(c.get("strict_cross_bucket_train", False)),
            int(c.get("time_grain", 1)),
        )
        grouped[key].append(j["met"])

    # Also evaluate legacy SASRec checkpoints if present so contrasts against SASRec Control/LBSP are self-contained
    bundles_cache: Dict[str, FrozenDatasetBundle] = {}

    def get_bundle(ds: str) -> FrozenDatasetBundle:
        if ds not in bundles_cache:
            bundles_cache[ds] = FrozenDatasetBundle(ds, args.data_root, args.project_root, verify_hashes=False)
        return bundles_cache[ds]

    legacy_seed_metrics: Dict[Tuple[str, str, str, bool, int, int], dict] = {}
    for (ds, pool, seed), pt in sorted(legacy_pts.items()):
        b = get_bundle(ds)
        m = build_model("sasrec", b.num_items, pooling_mode=pool, max_len=MAX_LEN).to(device)
        m.load_state_dict(load_legacy_state_dict(pt, "sasrec", device), strict=True)
        orig_t = b.materialize_panel_tensors("original", pool, need_time_features=False)
        orig_m, orig_preds = evaluate_panel(m, b.panels["original"], orig_t, b.idx_to_raw, device)
        ranks = [p["rank"] for p in orig_preds]
        lb_aff = [i for i, f in enumerate(b.last_bucket_affected) if f]
        warm_i = [i for i, f in enumerate(b.warm_mask) if f]
        pool_i = [i for i, r in enumerate(b.panels["original"]) if r["last_bucket_size"] >= 2]
        sing_i = [i for i, r in enumerate(b.panels["original"]) if r["last_bucket_size"] == 1]
        legacy_seed_metrics[(ds, "sasrec", pool, False, 1, seed)] = {
            "seed": seed,
            "accuracy": {
                "complete": metrics_from_ranks(ranks),
                "last_bucket_affected": metrics_from_ranks([ranks[i] for i in lb_aff]),
                "warm": metrics_from_ranks([ranks[i] for i in warm_i]),
                "pooled_last_bucket": metrics_from_ranks([ranks[i] for i in pool_i]),
                "singleton_last_bucket": metrics_from_ranks([ranks[i] for i in sing_i]),
            },
            "tie_audit_original": orig_m.get("tie_audit", {}),
        }

    # Build seed lookup across prior Stage 1-4 ledger, legacy SASRec, and Stage-5 runs
    seed_lookup: Dict[Tuple[str, str, str, bool, int, int], dict] = {}
    prior_ledger = args.prior_ledger_csv or (args.project_root / "results_neurocomputing_264" / "suite_ledger.csv")
    if prior_ledger.is_file():
        with prior_ledger.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("status") != "COMPLETED":
                    continue
                k = (row["dataset"], row["backbone"], row["pooling"], False, 1, int(row["seed"]))
                seed_lookup[k] = {
                    "seed": int(row["seed"]),
                    "accuracy": {
                        "complete": {"ndcg10": float(row["complete_ndcg10"])},
                        "last_bucket_affected": {"ndcg10": float(row["affected_ndcg10"])},
                        "warm": {"ndcg10": float(row["warm_ndcg10"])},
                    },
                }
        print(f"[Diag] Loaded {len(seed_lookup)} prior per-seed records from {prior_ledger.name}", flush=True)
    seed_lookup.update(legacy_seed_metrics)
    for j in s5_jobs:
        c = j["cfg"]
        k = (
            c["dataset"], c["backbone"], c["pooling_mode"],
            bool(c.get("strict_cross_bucket_train", False)),
            int(c.get("time_grain", 1)), int(c["seed"]),
        )
        seed_lookup[k] = j["met"]

    # Master summary CSV
    master_rows = []
    for key in sorted(grouped.keys()):
        ds, bb, pool, st, gr = key
        mets = grouped[key]
        row = {
            "dataset": ds, "backbone": bb, "pooling": pool,
            "strict_train": int(st), "time_grain": gr, "n_seeds": len(mets),
            "train_positions_all": mets[0].get("train_positions_all", ""),
            "train_positions_used": mets[0].get("train_positions_used", ""),
            "train_retained_pct": round(100.0 * mets[0].get("train_positions_retained_frac", 1.0), 2),
        }
        for pop in ("complete", "warm", "last_bucket_affected", "pooled_last_bucket", "singleton_last_bucket"):
            vals = [m["accuracy"][pop]["ndcg10"] * 1000.0 for m in mets if pop in m["accuracy"] and m["accuracy"][pop]["ndcg10"] is not None]
            mn, sd = _mean_sd(vals)
            row[f"{pop}_ndcg10_mean_e3"] = round(mn, 4)
            row[f"{pop}_ndcg10_sd_e3"] = round(sd, 4)
        for scope, sub in (("last_bucket_5perm", "affected"), ("all_bucket_5perm", "all_bucket_affected")):
            ovs = [m["stability"][scope][sub]["overlap10"] * 100.0 for m in mets if scope in m.get("stability", {})]
            hfs = [m["stability"][scope][sub]["hitflip"] * 100.0 for m in mets if scope in m.get("stability", {})]
            row[f"{scope}_ov_mean"] = round(_mean_sd(ovs)[0], 3)
            row[f"{scope}_hf_mean"] = round(_mean_sd(hfs)[0], 3)
        row["tie_hr10_strict_mismatches"] = sum(
            m.get("tie_audit_original", {}).get("hr10_strict_vs_top10_mismatches", 0) for m in mets
        )
        row["tie_hr10_unified_mismatches"] = sum(
            m.get("tie_audit_original", {}).get("hr10_unified_vs_top10_mismatches", 0) for m in mets
        )
        row["users_with_target_tie_total"] = sum(
            m.get("tie_audit_original", {}).get("users_with_target_score_tie", 0) for m in mets
        )
        master_rows.append(row)
    _write_csv(out_dir / "stage5_master_summary.csv", master_rows)
    print(f"[Diag] Wrote stage5_master_summary.csv ({len(master_rows)} configs)", flush=True)

    # Paired contrasts CSV (mechanism disentanglement + 2x2 strict training + ML-1M multigrain)
    contrast_specs = [
        # (label, ds_list, bb_list, a_pool, a_st, b_pool, b_st, grain)
        ("lbsp_canon_vs_raw", DATASETS, ("sasrec", "tim4rec"), "lbsp_canon", False, "none", False, 1),
        ("lbsp_keep1_vs_raw", DATASETS, ("sasrec", "tim4rec"), "lbsp_keep1", False, "none", False, 1),
        ("lbsp_mean_vs_canon", DATASETS, ("sasrec", "tim4rec"), "lbsp_mean", False, "lbsp_canon", False, 1),
        ("lbsp_mean_vs_keep1", DATASETS, ("sasrec", "tim4rec"), "lbsp_mean", False, "lbsp_keep1", False, 1),
        ("lbsp_keep1_vs_canon", DATASETS, ("sasrec", "tim4rec"), "lbsp_keep1", False, "lbsp_canon", False, 1),
        ("absp_canon_vs_raw", DATASETS, ("sasrec",), "absp_canon", False, "none", False, 1),
        ("absp_keep1_vs_raw", DATASETS, ("sasrec",), "absp_keep1", False, "none", False, 1),
        ("absp_keep1_vs_canon", DATASETS, ("sasrec",), "absp_keep1", False, "absp_canon", False, 1),
        ("absp_mean_vs_canon", DATASETS, ("sasrec",), "absp_mean", False, "absp_canon", False, 1),
        ("strict_lbsp_vs_strict_raw", DATASETS, ("sasrec", "tim4rec"), "lbsp_mean", True, "none", True, 1),
        ("strict_raw_vs_allnext_raw", DATASETS, ("sasrec", "tim4rec"), "none", True, "none", False, 1),
        ("strict_lbsp_vs_allnext_lbsp", DATASETS, ("sasrec", "tim4rec"), "lbsp_mean", True, "lbsp_mean", False, 1),
        ("ml1m_grain60s_mean_vs_canon", ("ml1m",), ("sasrec",), "lbsp_mean", False, "lbsp_canon", False, 60),
        ("ml1m_grain3600s_mean_vs_canon", ("ml1m",), ("sasrec",), "lbsp_mean", False, "lbsp_canon", False, 3600),
        ("ml1m_grain86400s_mean_vs_canon", ("ml1m",), ("sasrec",), "lbsp_mean", False, "lbsp_canon", False, 86400),
    ]
    def _fmt(v: float) -> object:
        return round(v, 4) if math.isfinite(v) else ""

    contrast_rows = []
    for label, dss, bbs, ap, ast, bp, bst, gr in contrast_specs:
        for ds in dss:
            for bb in bbs:
                diffs_full, diffs_aff, diffs_pool, diffs_sing = [], [], [], []
                for s in SEEDS:
                    ka = (ds, bb, ap, ast, gr, s)
                    kb = (ds, bb, bp, bst, gr, s)
                    if ka in seed_lookup and kb in seed_lookup:
                        ma, mb = seed_lookup[ka]["accuracy"], seed_lookup[kb]["accuracy"]
                        diffs_full.append((ma["complete"]["ndcg10"] - mb["complete"]["ndcg10"]) * 1000.0)
                        diffs_aff.append((ma["last_bucket_affected"]["ndcg10"] - mb["last_bucket_affected"]["ndcg10"]) * 1000.0)
                        if "pooled_last_bucket" in ma and "pooled_last_bucket" in mb:
                            diffs_pool.append((ma["pooled_last_bucket"]["ndcg10"] - mb["pooled_last_bucket"]["ndcg10"]) * 1000.0)
                        if "singleton_last_bucket" in ma and "singleton_last_bucket" in mb:
                            diffs_sing.append((ma["singleton_last_bucket"]["ndcg10"] - mb["singleton_last_bucket"]["ndcg10"]) * 1000.0)
                if len(diffs_full) >= 1:
                    fm, fsd, flo, fhi = _paired_ci(diffs_full)
                    am, asd, alo, ahi = _paired_ci(diffs_aff)
                    pm, _, plo, phi = _paired_ci(diffs_pool) if diffs_pool else (float("nan"), float("nan"), float("nan"), float("nan"))
                    sm, _, slo, shi = _paired_ci(diffs_sing) if diffs_sing else (float("nan"), float("nan"), float("nan"), float("nan"))
                    contrast_rows.append(
                        {
                            "contrast": label, "dataset": ds, "backbone": bb, "time_grain": gr, "n_seeds": len(diffs_full),
                            "delta_full_mean_e3": _fmt(fm), "delta_full_sd_e3": _fmt(fsd),
                            "delta_full_ci_lo": _fmt(flo), "delta_full_ci_hi": _fmt(fhi),
                            "delta_aff_mean_e3": _fmt(am), "delta_aff_ci_lo": _fmt(alo), "delta_aff_ci_hi": _fmt(ahi),
                            "delta_pooled_mean_e3": _fmt(pm), "delta_pooled_ci_lo": _fmt(plo), "delta_pooled_ci_hi": _fmt(phi),
                            "delta_singleton_mean_e3": _fmt(sm), "delta_singleton_ci_lo": _fmt(slo), "delta_singleton_ci_hi": _fmt(shi),
                        }
                    )
    _write_csv(out_dir / "stage5_paired_contrasts.csv", contrast_rows)
    print(f"[Diag] Wrote stage5_paired_contrasts.csv ({len(contrast_rows)} contrasts)", flush=True)

    # -------------------------------------------------------------------------
    # B. Exact Distinct-Order Stability (Exhaustive k=2,3; 10 distinct k>=4)
    # -------------------------------------------------------------------------
    print("[Diag] Running Exact Distinct-Order Last-Bucket Stability audit...", flush=True)
    distinct_rows = []
    target_distinct_models = [
        ("sasrec", "none", False),
        ("sasrec", "lbsp_mean", False),
        ("sasrec", "lbsp_canon", False),
        ("sasrec", "lbsp_keep1", False),
        ("sasrec", "none", True),
        ("sasrec", "lbsp_mean", True),
        ("tim4rec", "none", False),
        ("tim4rec", "lbsp_mean", False),
        ("tim4rec", "lbsp_canon", False),
        ("tim4rec", "lbsp_keep1", False),
        ("tim4rec", "none", True),
        ("tim4rec", "lbsp_mean", True),
        ("bsarec", "none", False),
    ]
    for ds in DATASETS:
        b = get_bundle(ds)
        for bb, pool, st in target_distinct_models:
            seed_res = []
            for s in SEEDS:
                pt = ckpt_index.get((ds, bb, pool, st, 1, s))
                if pt is None:
                    continue
                need_time = bb in ("tisasrec", "tim4rec")
                model = build_model(bb, b.num_items, pooling_mode=pool, max_len=MAX_LEN).to(device)
                model.load_state_dict(load_legacy_state_dict(pt, bb, device), strict=True)
                res = evaluate_distinct_last_bucket_stability(
                    model, b, pool, device, need_time=need_time, grain=1
                )
                seed_res.append(res)
            if not seed_res:
                continue
            ov_m, ov_sd = _mean_sd([r["overlap10_distinct"] * 100.0 for r in seed_res])
            rc_m, rc_sd = _mean_sd([r["rank_change_distinct"] * 100.0 for r in seed_res])
            hf_m, hf_sd = _mean_sd([r["hitflip_distinct"] * 100.0 for r in seed_res])
            row = {
                "dataset": ds, "backbone": bb, "pooling": pool, "strict_train": int(st),
                "n_seeds": len(seed_res),
                "n_users_distinct_eligible": seed_res[0]["n_users"],
                "total_distinct_pairs_per_seed": seed_res[0]["total_distinct_pairs"],
                "distinct_ov_mean": round(ov_m, 3), "distinct_ov_sd": round(ov_sd, 3),
                "distinct_rank_change_mean": round(rc_m, 3),
                "distinct_hitflip_mean": round(hf_m, 3), "distinct_hitflip_sd": round(hf_sd, 3),
                "tie_hr10_strict_mismatches": sum(r["tie_audit"].get("hr10_strict_vs_top10_mismatches", 0) for r in seed_res),
                "tie_hr10_unified_mismatches": sum(r["tie_audit"].get("hr10_unified_vs_top10_mismatches", 0) for r in seed_res),
            }
            for sk in ("2", "3", "4", "5+"):
                row[f"k{sk}_n"] = seed_res[0][f"k{sk}_n"]
                row[f"k{sk}_ov_mean"] = round(_mean_sd([r[f"k{sk}_ov"] * 100.0 for r in seed_res])[0], 2)
            distinct_rows.append(row)
    _write_csv(out_dir / "stage5_distinct_stability.csv", distinct_rows)
    print(f"[Diag] Wrote stage5_distinct_stability.csv ({len(distinct_rows)} rows)", flush=True)

    # -------------------------------------------------------------------------
    # C. Pre-Truncation Whole-Bucket Window Audit
    # -------------------------------------------------------------------------
    print("[Diag] Running Pre-Truncation Whole-Bucket Window Audit...", flush=True)
    wb_rows = []
    wb_models = [
        ("sasrec", "none"),
        ("sasrec", "lbsp_mean"),
        ("sasrec", "absp_mean"),
        ("sasrec", "absp_canon"),
        ("sasrec", "absp_keep1"),
        ("tim4rec", "none"),
    ]
    for ds in DATASETS:
        b = get_bundle(ds)
        cut_idx, whole_orig, hard50_perms, whole_perms = build_pretruncation_whole_bucket_panels(b, args.data_root)
        n_test = len(b.panels["original"])
        all_idx = list(range(n_test))
        for bb, pool in wb_models:
            need_time = bb in ("tisasrec", "tim4rec")
            hard_ndcg, whole_ndcg, hard_cut_ndcg, whole_cut_ndcg = [], [], [], []
            hard_ab_ov, whole_ab_ov, hard_cut_ov, whole_cut_ov = [], [], [], []
            for s in SEEDS:
                pt = ckpt_index.get((ds, bb, pool, False, 1, s))
                if pt is None:
                    continue
                model = build_model(bb, b.num_items, pooling_mode=pool, max_len=MAX_LEN).to(device)
                model.load_state_dict(load_legacy_state_dict(pt, bb, device), strict=True)

                # Canonical accuracy: hard L=50 vs whole-bucket window
                t_hard = b.materialize_panel_tensors("original", pool, need_time_features=need_time)
                _, p_hard = evaluate_panel(model, b.panels["original"], t_hard, b.idx_to_raw, device, need_time_features=need_time)
                t_whole = b.materialize_panel_tensors("original", pool, need_time_features=need_time, rows_override=whole_orig)
                _, p_whole = evaluate_panel(model, whole_orig, t_whole, b.idx_to_raw, device, need_time_features=need_time)

                r_hard = [p["rank"] for p in p_hard]
                r_whole = [p["rank"] for p in p_whole]
                hard_ndcg.append(metrics_from_ranks(r_hard)["ndcg10"] * 1000.0)
                whole_ndcg.append(metrics_from_ranks(r_whole)["ndcg10"] * 1000.0)
                if cut_idx:
                    hard_cut_ndcg.append(metrics_from_ranks([r_hard[i] for i in cut_idx])["ndcg10"] * 1000.0)
                    whole_cut_ndcg.append(metrics_from_ranks([r_whole[i] for i in cut_idx])["ndcg10"] * 1000.0)

                # Pre-truncation 5-perm all-bucket stability: hard L=50 vs whole-bucket
                hp_preds, wp_preds = [], []
                for p_i in range(len(PERMUTATION_SEEDS)):
                    thp = b.materialize_panel_tensors("original", pool, need_time_features=need_time, rows_override=hard50_perms[p_i])
                    _, php = evaluate_panel(model, hard50_perms[p_i], thp, b.idx_to_raw, device, need_time_features=need_time)
                    hp_preds.append(php)
                    twp = b.materialize_panel_tensors("original", pool, need_time_features=need_time, rows_override=whole_perms[p_i])
                    _, pwp = evaluate_panel(model, whole_perms[p_i], twp, b.idx_to_raw, device, need_time_features=need_time)
                    wp_preds.append(pwp)

                hard_ab_ov.append(stability_summary(hp_preds, all_idx)["overlap10"] * 100.0)
                whole_ab_ov.append(stability_summary(wp_preds, all_idx)["overlap10"] * 100.0)
                if cut_idx:
                    hard_cut_ov.append(stability_summary(hp_preds, cut_idx)["overlap10"] * 100.0)
                    whole_cut_ov.append(stability_summary(wp_preds, cut_idx)["overlap10"] * 100.0)

            if not hard_ndcg:
                continue
            wb_rows.append(
                {
                    "dataset": ds, "backbone": bb, "pooling": pool, "n_seeds": len(hard_ndcg),
                    "n_test": n_test, "n_cut_users": len(cut_idx), "cut_pct": round(100.0 * len(cut_idx) / n_test, 2),
                    "hard50_full_ndcg10_e3": round(_mean_sd(hard_ndcg)[0], 3),
                    "whole_full_ndcg10_e3": round(_mean_sd(whole_ndcg)[0], 3),
                    "hard50_cut_ndcg10_e3": round(_mean_sd(hard_cut_ndcg)[0], 3) if cut_idx else "",
                    "whole_cut_ndcg10_e3": round(_mean_sd(whole_cut_ndcg)[0], 3) if cut_idx else "",
                    "pretrunc_hard50_all_ov": round(_mean_sd(hard_ab_ov)[0], 3),
                    "pretrunc_whole_all_ov": round(_mean_sd(whole_ab_ov)[0], 3),
                    "pretrunc_hard50_cut_ov": round(_mean_sd(hard_cut_ov)[0], 3) if cut_idx else "",
                    "pretrunc_whole_cut_ov": round(_mean_sd(whole_cut_ov)[0], 3) if cut_idx else "",
                }
            )
    _write_csv(out_dir / "stage5_whole_bucket_audit.csv", wb_rows)
    print(f"[Diag] Wrote stage5_whole_bucket_audit.csv ({len(wb_rows)} rows)", flush=True)

    # -------------------------------------------------------------------------
    # D. Single-Dataset ML-1M Multi-Granularity Quantization (1s -> 60s -> 3600s -> 86400s)
    # -------------------------------------------------------------------------
    print("[Diag] Running ML-1M Multi-Granularity Quantization Audit (N=323 fixed cohort)...", flush=True)
    b_ml = get_bundle("ml1m")
    orig_ml = b_ml.panels["original"]
    test_raw = list(csv.DictReader((args.data_root / b_ml.spec["test"]).open(encoding="utf-8-sig", newline="")))
    by_sid = {r["sample_id"]: int(r["target_raw_line"]) for r in test_raw}
    wanted_t = {(r["user_id"], by_sid[r["sample_id"]]) for r in orig_ml}
    tgt_ts = {}
    with (args.data_root / b_ml.spec["event_source"]).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            k = (row["user_id"], int(row["raw_line"]))
            if k in wanted_t:
                tgt_ts[k] = int(row["time_bucket"])
    cohort_idx = [
        i for i, r in enumerate(orig_ml)
        if (tgt_ts[(r["user_id"], by_sid[r["sample_id"]])] // 86400) > (r["buckets"][-1] // 86400)
    ]

    mg_rows = []
    # Fixed-model diagnostic (1s-trained checkpoints evaluated under quantized bucket permutations)
    for g in (1, 60, 3600, 86400):
        # Build deterministic 5-sample last-bucket & all-bucket permutation panels at grain g
        lb_multi_cohort = [
            i for i in cohort_idx
            if len(orig_ml[i]["buckets"]) >= 2 and (orig_ml[i]["buckets"][-1] // g) == (orig_ml[i]["buckets"][-2] // g)
        ]
        # Build 5-perm last-bucket rows at grain g for cohort_idx
        lb5_rows: List[List[dict]] = [[] for _ in PERMUTATION_SEEDS]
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

        # Evaluate unpooled fixed models (SASRec, TiM4Rec, BSARec) + grain-matched retrained SASRec LBSP-Mean/Canon
        eval_specs = [
            ("fixed_model", "sasrec", "none", 1),
            ("fixed_model", "tim4rec", "none", 1),
            ("fixed_model", "bsarec", "none", 1),
            ("retrained_at_grain", "sasrec", "lbsp_mean", g),
            ("retrained_at_grain", "sasrec", "lbsp_canon", g),
        ]
        cohort_rows = [orig_ml[i] for i in cohort_idx]
        cohort_lb_aff_local = [
            loc_i for loc_i in range(len(cohort_idx))
            if len({tuple(lb5_rows[p_i][loc_i]["items"]) for p_i in range(len(PERMUTATION_SEEDS))}) >= 2
        ]

        for regime, bb, pool, train_g in eval_specs:
            need_time = bb in ("tisasrec", "tim4rec")
            c_ndcgs, full_ndcgs, ov5_all, ov5_aff, hf5_aff, dist_ov, dist_hf = [], [], [], [], [], [], []
            for s in SEEDS:
                pt = ckpt_index.get(("ml1m", bb, pool, False, train_g, s))
                if pt is None:
                    continue
                model = build_model(bb, b_ml.num_items, pooling_mode=pool, max_len=MAX_LEN).to(device)
                model.load_state_dict(load_legacy_state_dict(pt, bb, device), strict=True)
                eval_grain = g

                # Canonical accuracy on cohort & full panel
                t_full = b_ml.materialize_panel_tensors("original", pool, need_time_features=need_time, time_grain=eval_grain)
                _, p_full = evaluate_panel(model, orig_ml, t_full, b_ml.idx_to_raw, device, need_time_features=need_time)
                r_full = [p["rank"] for p in p_full]
                full_ndcgs.append(metrics_from_ranks(r_full)["ndcg10"] * 1000.0)
                c_ndcgs.append(metrics_from_ranks([r_full[i] for i in cohort_idx])["ndcg10"] * 1000.0)

                # 5-sample LB stability on cohort at grain g
                five_p = []
                for p_i in range(len(PERMUTATION_SEEDS)):
                    tp = b_ml.materialize_panel_tensors("original", pool, need_time_features=need_time, time_grain=eval_grain, rows_override=lb5_rows[p_i])
                    _, pp = evaluate_panel(model, lb5_rows[p_i], tp, b_ml.idx_to_raw, device, need_time_features=need_time)
                    five_p.append(pp)
                ov5_all.append(stability_summary(five_p, list(range(len(cohort_idx))))["overlap10"] * 100.0)
                if cohort_lb_aff_local:
                    s_aff = stability_summary(five_p, cohort_lb_aff_local)
                    ov5_aff.append(s_aff["overlap10"] * 100.0)
                    hf5_aff.append(s_aff["hitflip"] * 100.0)

                # Exact distinct-order LB stability on cohort at grain g
                # Note: for fixed_model (unpooled), pool='none' so eval_grain doesn't change grouping,
                # while generate_distinct_tail_orders permutes at target grain g!
                # For retrained_at_grain, materialize_panel_tensors pools at grain g!
                d_res = evaluate_distinct_last_bucket_stability(
                    model, b_ml, pool, device, need_time=need_time,
                    grain=g, subset_indices=cohort_idx,
                )
                if d_res["n_users"] > 0:
                    dist_ov.append(d_res["overlap10_distinct"] * 100.0)
                    dist_hf.append(d_res["hitflip_distinct"] * 100.0)

            if not c_ndcgs:
                continue
            mg_rows.append(
                {
                    "grain_seconds": g, "regime": regime, "backbone": bb, "pooling": pool,
                    "n_seeds": len(c_ndcgs), "cohort_n": len(cohort_idx),
                    "cohort_actual_lb_multi": len(lb_multi_cohort),
                    "cohort_actual_lb_pct": round(100.0 * len(lb_multi_cohort) / len(cohort_idx), 1),
                    "cohort_5sample_lb_aff": len(cohort_lb_aff_local),
                    "cohort_ndcg10_mean_e3": round(_mean_sd(c_ndcgs)[0], 3),
                    "full945_ndcg10_mean_e3": round(_mean_sd(full_ndcgs)[0], 3),
                    "cohort_5sample_all_ov": round(_mean_sd(ov5_all)[0], 2),
                    "cohort_5sample_aff_ov": round(_mean_sd(ov5_aff)[0], 2) if ov5_aff else "",
                    "cohort_5sample_aff_hf": round(_mean_sd(hf5_aff)[0], 2) if hf5_aff else "",
                    "cohort_distinct_ov": round(_mean_sd(dist_ov)[0], 2) if dist_ov else "",
                    "cohort_distinct_hf": round(_mean_sd(dist_hf)[0], 2) if dist_hf else "",
                }
            )
    _write_csv(out_dir / "stage5_ml1m_multigrain.csv", mg_rows)
    print(f"[Diag] Wrote stage5_ml1m_multigrain.csv ({len(mg_rows)} rows)", flush=True)

    # -------------------------------------------------------------------------
    # E. Unified Single-GPU Cost Profile for Seed-42 Stage-5 Configurations
    # -------------------------------------------------------------------------
    if not args.skip_cost_bench:
        print("[Diag] Running Unified Seed-42 Single-GPU Cost Profile...", flush=True)
        cost_rows = []
        gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        for j in sorted(s5_jobs, key=lambda x: (x["cfg"]["dataset"], x["cfg"]["backbone"], x["cfg"]["pooling_mode"])):
            c = j["cfg"]
            if int(c["seed"]) != 42 or j["pt"] is None:
                continue
            ds = c["dataset"]
            bb = c["backbone"]
            pool = c["pooling_mode"]
            b = get_bundle(ds)
            need_time = bb in ("tisasrec", "tim4rec")
            model = build_model(bb, b.num_items, pooling_mode=pool, max_len=MAX_LEN).to(device)
            model.load_state_dict(load_legacy_state_dict(j["pt"], bb, device), strict=True)
            inf = benchmark_inference(
                model,
                b,
                pool,
                device,
                need_time=need_time,
                eval_batch_size=256,
                repeats=args.repeats,
                time_grain=int(c.get("time_grain", 1)),
            )
            cost_rows.append(
                {
                    "gpu": gpu_name, "dataset": ds, "backbone": bb, "pooling": pool,
                    "strict_train": int(c.get("strict_cross_bucket_train", False)),
                    "time_grain": int(c.get("time_grain", 1)),
                    "num_params": c.get("num_params", ""),
                    "mean_epoch_seconds": round(j["met"]["runtime"]["mean_epoch_seconds"], 3),
                    "infer_ms_per_user_b256": round(inf["ms_per_user"], 5),
                    "infer_peak_vram_mib": round(inf["peak_vram_mb"], 2),
                }
            )
        _write_csv(out_dir / "stage5_cost_profile.csv", cost_rows)
        print(f"[Diag] Wrote stage5_cost_profile.csv ({len(cost_rows)} rows)", flush=True)

    print(f"[Diag] ALL STAGE-5 DIAGNOSTICS COMPLETE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
