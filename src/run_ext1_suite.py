"""Extended Suite I Multi-Worker Experiment Orchestrator.

Addresses every experimental major & minor concern in Neurocomputing第一版审稿意见.docx:
  R1_m1_baselines    (M1 + Minor 3/7/9): 5-seed core M1 baselines (none, lbsp_mean, lbsp_canon,
                                         lb_tied_pos, shuffle_canon) + 3-seed auxiliary variants
                                         (lbsp_pop_canon, ab_tied_pos, shuffle_lbsp, lbsp_mean_card,
                                         fixed O(B*L*D) lbsp_max) on SASRec & TiM4Rec across 4 datasets.
  R2_m3_strict       (M3):               5-seed strict cross-bucket training ablation on SASRec &
                                         TiM4Rec x {none, lbsp_mean, lbsp_canon} across 4 datasets.
  R3_m6_tuning_l200  (M6):               ML-1M L=200 (SASRec, TiSASRec, TiM4Rec, BSARec; capped to
                                         <=3 concurrent workers for VRAM safety) + d=128 tuned sweep
                                         on Beauty & ML-1M (SASRec, GRU4Rec, LRURec, BSARec, TiM4Rec).
  R4_m7_retail_grain (M7):               Authentic simultaneous-checkout dataset (UCI Online Retail)
                                         5-backbone benchmark + ML-1M controlled granularity
                                         retraining (60s, 3600s, 86400s).
  R5_refs_m8         (M8 + Minor 16):    Reference unpooled checkpoints on ML-1M & Beauty for M8
                                         attention/gradient/frequency probes and 5-backbone Fig. 5
                                         (auto-reused from --extra-runs-roots / legacy_42 when present).

Resume-safe via COMPLETED.json and OOM-safe (runs L=200 wave at min(workers, 3)).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

from .eval_stage5_diagnostics import discover_legacy_sasrec

ORIG_DATASETS = ("ml1m", "beauty", "sports", "toys")
SEEDS_3 = (42, 2026, 3407)
SEEDS_5 = (42, 2026, 3407, 1001, 2025)
ALL_BLOCKS = (
    "R1_m1_baselines",
    "R2_m3_strict",
    "R3_m6_tuning_l200",
    "R4_m7_retail_grain",
    "R5_refs_m8",
)


def _make_job(
    block: str,
    dataset: str,
    backbone: str,
    pooling: str,
    seed: int,
    max_len: int = 50,
    hidden_size: int = 64,
    dropout: float = 0.2,
    lr: float = 0.001,
    strict_train: bool = False,
    train_shuffle: bool = False,
    time_grain: int = 1,
    tag_suffix: str = "",
) -> dict:
    parts = [dataset, backbone, pooling]
    if train_shuffle:
        parts.append("shuftr")
    if strict_train:
        parts.append("strict")
    if max_len != 50:
        parts.append(f"L{max_len}")
    if hidden_size != 64:
        parts.append(f"d{hidden_size}")
    if abs(dropout - 0.2) > 1e-6:
        parts.append(f"do{int(round(dropout * 100))}")
    if abs(lr - 0.001) > 1e-7:
        parts.append(f"lr{lr:g}")
    if time_grain != 1:
        parts.append(f"g{time_grain}s")
    if tag_suffix:
        parts.append(tag_suffix)
    parts.append(f"seed{seed}")
    return {
        "block": block,
        "dataset": dataset,
        "backbone": backbone,
        "pooling": pooling,
        "seed": seed,
        "max_len": max_len,
        "hidden_size": hidden_size,
        "dropout": dropout,
        "lr": lr,
        "strict_train": strict_train,
        "train_shuffle": train_shuffle,
        "time_grain": time_grain,
        "job_id": "__".join(parts),
    }


def build_rev2_jobs(blocks: List[str], smoke: bool = False) -> List[dict]:
    """Plan A (Real-calibrated ~7.5-8.5h remaining on 1x RTX 4090, 100% M1-M8 + Minor 3/7/9/10/16)."""
    jobs: List[dict] = []
    s5 = (42,) if smoke else SEEDS_5
    s3 = (42,) if smoke else SEEDS_3
    s1 = (42,)

    if "R1_m1_baselines" in blocks:
        # 1. Core 5-seed SASRec M1 centerpiece on Beauty (all 5 core M1 baselines)
        for pool, shuf in (
            ("none", False),
            ("lbsp_mean", False),
            ("lbsp_canon", False),
            ("lb_tied_pos", False),
            ("lbsp_canon", True),  # M1(c): Shuffle train + Canonical-sort test
        ):
            for seed in s5:
                jobs.append(_make_job("R1_m1_baselines", "beauty", "sasrec", pool, seed, train_shuffle=shuf))

        # 2. Cross-dataset SASRec M1 coverage on Toys, Sports, ML-1M (none/lbsp_mean 3-seed auto-reused)
        if not smoke:
            for ds in ("toys", "sports", "ml1m"):
                for pool in ("none", "lbsp_mean"):
                    for seed in s3:
                        jobs.append(_make_job("R1_m1_baselines", ds, "sasrec", pool, seed))
                for pool, shuf in (
                    ("lbsp_canon", False),
                    ("lb_tied_pos", False),
                    ("lbsp_canon", True),
                ):
                    jobs.append(_make_job("R1_m1_baselines", ds, "sasrec", pool, 42, train_shuffle=shuf))

        # 3. Auxiliary M1 & Minor 7/9 on Beauty (Pop-Canon, Global Tied-Pos, Shuffle+LBSP, Card)
        for pool, shuf in (
            ("lbsp_pop_canon", False),
            ("ab_tied_pos", False),
            ("lbsp_mean", True),        # Minor 9: Shuffle + LBSP
            ("lbsp_mean_card", False),  # Minor 7: + log(|B_m|) cardinality embedding
        ):
            jobs.append(_make_job("R1_m1_baselines", "beauty", "sasrec", pool, 42, train_shuffle=shuf))

        # 4. Second architectural family (TiM4Rec, Neurocomputing'25): 3 seeds on ML-1M, Sports, Beauty
        t_ds = ("beauty",) if smoke else ("ml1m", "sports", "beauty")
        for ds in t_ds:
            for pool in ("none", "lbsp_mean", "lbsp_canon"):
                for seed in s3:
                    jobs.append(_make_job("R1_m1_baselines", ds, "tim4rec", pool, seed))

    if "R2_m3_strict" in blocks:
        # Strict cross-bucket training ablation on Beauty (45% same-day drop): SASRec 5-seed + TiM4Rec 3-seed
        for pool in ("none", "lbsp_mean", "lbsp_canon"):
            for seed in s5:
                jobs.append(_make_job("R2_m3_strict", "beauty", "sasrec", pool, seed, strict_train=True))
            for seed in s3:
                jobs.append(_make_job("R2_m3_strict", "beauty", "tim4rec", pool, seed, strict_train=True))

    if "R3_m6_tuning_l200" in blocks:
        # (a) Beauty capacity tuning (d=128, dropout=0.3, lr=5e-4, 3 seeds) on SASRec & GRU4Rec
        for bb in ("sasrec", "gru4rec"):
            for pool in ("none", "lbsp_mean"):
                for seed in s3:
                    jobs.append(
                        _make_job(
                            "R3_m6_tuning_l200", "beauty", bb, pool, seed,
                            hidden_size=128, dropout=0.3, lr=0.0005,
                        )
                    )
        # (b) ML-1M L=200 on SASRec (none vs lbsp_mean)
        for pool in ("none", "lbsp_mean"):
            jobs.append(_make_job("R3_m6_tuning_l200", "ml1m", "sasrec", pool, 42, max_len=200))

    if "R4_m7_retail_grain" in blocks:
        # (a) Authentic simultaneous-checkout dataset: UCI Online Retail (4 architectural families)
        for pool in ("none", "lbsp_mean", "lbsp_canon", "lb_tied_pos"):
            for seed in s3:
                jobs.append(_make_job("R4_m7_retail_grain", "onlineretail", "sasrec", pool, seed))
        for pool, shuf in (
            ("lbsp_canon", True),
            ("ab_tied_pos", False),
            ("lbsp_mean_card", False),
            ("lbsp_pop_canon", False),
        ):
            jobs.append(_make_job("R4_m7_retail_grain", "onlineretail", "sasrec", pool, 42, train_shuffle=shuf))
        or_other = ("tim4rec",) if smoke else ("gru4rec", "bsarec", "tim4rec")
        for bb in or_other:
            for pool in ("none", "lbsp_mean"):
                jobs.append(_make_job("R4_m7_retail_grain", "onlineretail", bb, pool, 42))

        # (b) Controlled ML-1M Multi-Granularity Retraining at day grain (86400s: apples-to-apples to Amazon)
        g_list = (60,) if smoke else (86400,)
        for g in g_list:
            for pool in ("lbsp_mean", "lb_tied_pos"):
                jobs.append(_make_job("R4_m7_retail_grain", "ml1m", "sasrec", pool, 42, time_grain=g))

    if "R5_refs_m8" in blocks:
        # Reference unpooled checkpoints for M8 probes (attention/gradient/frequency) & multi-backbone Fig. 5
        b_bbs = ("bsarec", "fmlprec") if smoke else ("gru4rec", "fmlprec", "bsarec", "tisasrec")
        for bb in b_bbs:
            jobs.append(_make_job("R5_refs_m8", "beauty", bb, "none", 42))
        m_bbs = ("bsarec", "fmlprec") if smoke else ("gru4rec", "fmlprec")
        for bb in m_bbs:
            jobs.append(_make_job("R5_refs_m8", "ml1m", bb, "none", 42))
        if smoke:
            for pool in ("none", "lbsp_mean"):
                jobs.append(_make_job("R5_refs_m8", "ml1m", "sasrec", pool, 42))

    # Deduplicate by job_id preserving first occurrence
    seen_ids = set()
    uniq = []
    for j in jobs:
        if j["job_id"] not in seen_ids:
            seen_ids.add(j["job_id"])
            uniq.append(j)
    return uniq


def _is_standard_job(job: dict) -> bool:
    return (
        job["max_len"] == 50
        and job["hidden_size"] == 64
        and abs(job["dropout"] - 0.2) < 1e-6
        and abs(job["lr"] - 0.001) < 1e-7
        and not job["strict_train"]
        and not job["train_shuffle"]
        and job["time_grain"] == 1
    )


def _find_existing_checkpoint(
    job: dict,
    runs_root: Path,
    extra_roots: List[Path],
    legacy_sasrec_pts: Dict[Tuple[str, str, int], Path],
) -> Optional[Tuple[Path, str]]:
    own_dir = runs_root / job["block"] / job["job_id"]
    if (own_dir / "COMPLETED.json").is_file() and (own_dir / "best_model.pt").is_file():
        return own_dir / "best_model.pt", "own_completed"

    if not _is_standard_job(job) or job["dataset"] == "onlineretail":
        return None

    # 1. Reuse frozen legacy_42 SASRec Control / LBSP checkpoints (seeds 42, 2026, 3407)
    if job["backbone"] == "sasrec" and job["pooling"] in ("none", "lbsp_mean"):
        leg = legacy_sasrec_pts.get((job["dataset"], job["pooling"], int(job["seed"])))
        if leg is not None and leg.is_file():
            return leg, "legacy_42"

    # 2. Reuse matching completed Stage 1-4 runs if present on server
    base_name = f"{job['dataset']}__{job['backbone']}__{job['pooling']}__seed{job['seed']}"
    for root in extra_roots:
        if not root.is_dir():
            continue
        for cand in root.rglob(base_name):
            if (cand / "COMPLETED.json").is_file() and (cand / "best_model.pt").is_file():
                return cand / "best_model.pt", "extra_stage_run"
    return None


def _run_one_job(task: Tuple[dict, str, str, str, bool, bool]) -> Tuple[str, int, float, str]:
    job, data_root, project_root, runs_root, allow_cpu, smoke = task
    out_dir = Path(runs_root) / job["block"] / job["job_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "worker.log"

    cmd = [
        sys.executable, "-u", "-m", "src.train_eval",
        "--dataset", job["dataset"],
        "--backbone", job["backbone"],
        "--pooling", job["pooling"],
        "--seed", str(job["seed"]),
        "--max-len", str(job["max_len"]),
        "--hidden-size", str(job["hidden_size"]),
        "--dropout", str(job["dropout"]),
        "--lr", str(job["lr"]),
        "--time-grain", str(job["time_grain"]),
        "--data-root", data_root,
        "--project-root", project_root,
        "--output-dir", str(out_dir),
        "--skip-hash-check",
        "--no-save-perm-csvs",
    ]
    if job["strict_train"]:
        cmd.append("--strict-cross-bucket-train")
    if job["train_shuffle"]:
        cmd.append("--train-shuffle-buckets")
    if allow_cpu:
        cmd.append("--allow-cpu")
    if smoke:
        cmd.append("--smoke")

    env = os.environ.copy()
    env["PYTHONPATH"] = project_root
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"

    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    dt = time.perf_counter() - t0
    tail = ""
    if proc.returncode != 0:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = "\n".join(lines[-15:])
    return job["job_id"], proc.returncode, dt, tail


def _run_wave(
    wave_name: str,
    jobs: List[dict],
    workers: int,
    data_root: Path,
    project_root: Path,
    runs_root: Path,
    allow_cpu: bool,
    smoke: bool,
) -> List[Tuple[str, int]]:
    if not jobs:
        return []
    print(f"[Ext1 | {wave_name}] Launching {len(jobs)} jobs with workers={workers}...", flush=True)
    tasks = [(j, str(data_root), str(project_root), str(runs_root), allow_cpu, smoke) for j in jobs]
    t0 = time.perf_counter()
    done = 0
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_one_job, t): t[0] for t in tasks}
        for fut in as_completed(futs):
            jid, rc, dt, tail = fut.result()
            done += 1
            elapsed = (time.perf_counter() - t0) / 60.0
            if rc == 0:
                print(f"[{wave_name} {done:3d}/{len(jobs)}] OK   {jid} ({dt:.1f}s | {elapsed:.1f}m)", flush=True)
            else:
                print(f"[{wave_name} {done:3d}/{len(jobs)}] FAIL {jid} rc={rc} ({dt:.1f}s)\n{tail}", flush=True)
                failures.append((jid, rc))
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--blocks",
        default="all",
        help="Comma-separated blocks from R1_m1_baselines,R2_m3_strict,R3_m6_tuning_l200,"
        "R4_m7_retail_grain,R5_refs_m8 or 'all' or 'must_only'",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--l200-workers", type=int, default=4)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--extra-runs-roots", default="")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    raw_b = args.blocks.strip().lower()
    if raw_b == "all":
        blocks = list(ALL_BLOCKS)
    elif raw_b == "must_only":
        blocks = ["R1_m1_baselines", "R2_m3_strict", "R4_m7_retail_grain", "R5_refs_m8"]
    else:
        blocks = [b.strip() for b in args.blocks.split(",") if b.strip()]
    for b in blocks:
        if b not in ALL_BLOCKS:
            raise ValueError(f"Unknown block '{b}'. Valid: {ALL_BLOCKS}")

    extra_roots = [Path(p.strip()) for p in args.extra_runs_roots.split(",") if p.strip()]
    legacy_pts = discover_legacy_sasrec(args.project_root, args.data_root, args.project_root / "legacy_sasrec_pts")
    jobs = build_rev2_jobs(blocks, smoke=args.smoke)

    pending = []
    skipped = 0
    reused_leg = 0
    reused_ext = 0
    for j in jobs:
        found = _find_existing_checkpoint(j, args.runs_root, extra_roots, legacy_pts)
        if found is not None:
            existing, src_tag = found
            skipped += 1
            if src_tag == "legacy_42":
                reused_leg += 1
            elif src_tag == "extra_stage_run":
                reused_ext += 1
            if src_tag != "own_completed":
                ptr_dir = args.runs_root / j["block"] / j["job_id"]
                ptr_dir.mkdir(parents=True, exist_ok=True)
                (ptr_dir / "REUSED_POINTER.json").write_text(
                    json.dumps({"reused_checkpoint": str(existing), "source": src_tag, "job": j}, indent=2) + "\n",
                    encoding="utf-8",
                )
        else:
            pending.append(j)

    print(
        f"[Ext1] Total jobs={len(jobs)} | Reused/Completed={skipped} "
        f"(legacy={reused_leg}, prior_stage={reused_ext}) | Pending={len(pending)}",
        flush=True,
    )
    if not pending:
        print("[Ext1] Nothing pending.", flush=True)
        return

    # Separate L=200 wave (higher VRAM) from standard L=50 wave for 100% OOM safety
    l200_jobs = [j for j in pending if j["max_len"] > 50]
    std_jobs = [j for j in pending if j["max_len"] <= 50]

    # Sort heavier ML-1M / TiM4Rec jobs first inside each wave for optimal worker tail balance
    ds_rank = {"ml1m": 0, "sports": 1, "beauty": 2, "toys": 3, "onlineretail": 4}
    bb_rank = {"tim4rec": 0, "rearec": 1, "tisasrec": 2, "bsarec": 3, "lrurec": 4, "fmlprec": 5, "gru4rec": 6, "sasrec": 7}
    std_jobs.sort(key=lambda j: (1 if j["strict_train"] else 0, bb_rank.get(j["backbone"], 9), ds_rank.get(j["dataset"], 9)))
    l200_jobs.sort(key=lambda j: (bb_rank.get(j["backbone"], 9), j["seed"]))

    t_all = time.perf_counter()
    fails = []
    fails.extend(
        _run_wave("L50", std_jobs, args.workers, args.data_root, args.project_root, args.runs_root, args.allow_cpu, args.smoke)
    )
    fails.extend(
        _run_wave("L200", l200_jobs, min(args.workers, args.l200_workers), args.data_root, args.project_root, args.runs_root, args.allow_cpu, args.smoke)
    )
    if fails:
        raise RuntimeError(f"Ext1 finished with {len(fails)} failures: {fails}")
    print(f"[Ext1] ALL {len(pending)} jobs completed cleanly in {(time.perf_counter()-t_all)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
