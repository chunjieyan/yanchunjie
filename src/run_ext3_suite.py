"""Extended Suite II Incremental Orchestrator.

100% Plan-A coverage of ALL remaining experimental items in Neurocomputing第三版审稿意见.md
while keeping all 257 completed Ext-1 / Ext-2 checkpoints untouched under --runs-root:

  Block R7_rev4_m2_shufcanon (63 light jobs — resolves M2 cross-backbone Shuffle+Canon & Shuffle):
    - Shuffle+Canon (lbsp_canon + train_shuffle=True):
        {tim4rec, bsarec, gru4rec} x {beauty, sports, toys, onlineretail} x 3 seeds (36)
        rearec x {beauty, sports, toys} x 3 seeds (9)
    - Plain unpooled Shuffle (none + train_shuffle=True):
        {tim4rec, bsarec, gru4rec} x {beauty, onlineretail} x 3 seeds (18)

  Block R8_rev4_m6_samebuild_ml1m (30 ML-1M jobs — resolves M6 same-build ML-1M & M3 5-seed SASRec):
    - STRICT SAME-BUILD ISOLATION: never reuses legacy_42 or PyTorch-2.4 checkpoints!
      Only skips if already completed inside R8_rev4_m6_samebuild_ml1m.
    - Fresh PyTorch 2.5.1 ML-1M lbsp_mean x {sasrec, tisasrec, gru4rec, bsarec, ticoserec, rearec} x 3 seeds (18)
      (combined with ml1m/tim4rec already in PyTorch 2.5.1 R1_m1_baselines -> 7/7 same-build ML-1M pairs!)
    - Fresh PyTorch 2.5.1 ML-1M tisasrec none x 3 seeds (3) -> completes 28/28 exact seed-level LMM + Table 8a!
    - Fresh PyTorch 2.5.1 5-seed ML-1M SASRec:
        none x 5 seeds (42, 2026, 3407, 1001, 2025) (5)
        lbsp_mean x 2 extra seeds (1001, 2025) (2)
        lbsp_canon x 2 extra seeds (1001, 2025) (2)

  Block R9_rev4_m5_m10_fills (19 fast jobs — resolves M5 Table 8a 3-seed, M6 Beauty TiSASRec same-build & M10):
    - Table 8a 1-seed -> 3-seed completion (seed 42 already in PyTorch 2.5.1 R5_refs_m8):
        ml1m   x {fmlprec, gru4rec} x none x seeds (2026, 3407) (4)
        beauty x {tisasrec, bsarec, fmlprec, gru4rec} x none x seeds (2026, 3407) (8)
    - Beauty TiSASRec same-build PyTorch 2.5.1 lbsp_mean x 3 seeds (3) -> 28/28 100% within-build paired LMM!
    - Beauty GRU4Rec validation runner-up corner (d=64, do=0.3, lr=5e-4; seed 42 in R3_m6_tuning_l200):
        beauty x gru4rec x {none, lbsp_mean} x (d=64, do=0.3, lr=0.0005) x seeds (2026, 3407) (4)

Total = 112 jobs (Wave 1 ML1M = 34 jobs, workers=6, LJF; Wave 2 Light = 78 jobs, workers=8, LJF).
Estimated runtime on 1x RTX 4090: ~3.0-3.4 hours. Resume-safe via COMPLETED.json!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import List, Tuple

SEEDS_3 = (42, 2026, 3407)
SEEDS_5 = (42, 2026, 3407, 1001, 2025)
SEEDS_EXTRA_2 = (1001, 2025)
SEEDS_FILL_2 = (2026, 3407)

# Approximate relative cost weight (minutes) for Longest-Job-First scheduling
_COST_WEIGHT = {
    ("ml1m", "rearec"): 95.0,
    ("ml1m", "tisasrec"): 48.0,
    ("ml1m", "ticoserec"): 46.0,
    ("ml1m", "tim4rec"): 40.0,
    ("ml1m", "bsarec"): 24.0,
    ("ml1m", "sasrec"): 18.0,
    ("ml1m", "fmlprec"): 14.0,
    ("ml1m", "gru4rec"): 12.0,
    ("sports", "rearec"): 18.0,
    ("beauty", "rearec"): 14.0,
    ("toys", "rearec"): 12.0,
    ("sports", "tim4rec"): 10.0,
    ("beauty", "tisasrec"): 8.0,
    ("beauty", "tim4rec"): 7.0,
    ("onlineretail", "tim4rec"): 6.5,
    ("toys", "tim4rec"): 6.0,
    ("sports", "bsarec"): 6.0,
    ("beauty", "bsarec"): 5.0,
    ("onlineretail", "bsarec"): 4.5,
    ("toys", "bsarec"): 4.0,
    ("beauty", "fmlprec"): 3.0,
    ("sports", "gru4rec"): 3.0,
    ("beauty", "gru4rec"): 2.5,
    ("onlineretail", "gru4rec"): 2.5,
    ("toys", "gru4rec"): 2.0,
}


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
    whole_bucket_trunc: bool = False,
    strict_own_block: bool = False,
) -> dict:
    parts = [dataset, backbone, pooling]
    if train_shuffle:
        parts.append("shuftr")
    if strict_train:
        parts.append("strict")
    if whole_bucket_trunc:
        parts.append("wbt")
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
        "whole_bucket_trunc": whole_bucket_trunc,
        "strict_own_block": strict_own_block,
        "job_id": "__".join(parts),
    }


def build_rev4_jobs(smoke: bool = False) -> List[dict]:
    """Build all 109 Ext-3 Plan-A jobs across R7, R8, R9."""
    jobs: List[dict] = []

    if smoke:
        # 1 fast representative job per block to validate end-to-end training & diagnostics
        jobs.append(_make_job("R7_rev4_m2_shufcanon", "beauty", "gru4rec", "lbsp_canon", 42, train_shuffle=True))
        jobs.append(_make_job("R7_rev4_m2_shufcanon", "onlineretail", "gru4rec", "none", 42, train_shuffle=True))
        jobs.append(_make_job("R8_rev4_m6_samebuild_ml1m", "ml1m", "gru4rec", "lbsp_mean", 42, strict_own_block=True))
        jobs.append(
            _make_job(
                "R9_rev4_m5_m10_fills", "beauty", "gru4rec", "lbsp_mean", 2026,
                hidden_size=64, dropout=0.3, lr=0.0005,
            )
        )
        return jobs

    # ------------------------------------------------------------------
    # Block R7: M2 Cross-Backbone Shuffle+Canon & Plain Shuffle (63 jobs)
    # ------------------------------------------------------------------
    for bb in ("tim4rec", "bsarec", "gru4rec"):
        for ds in ("beauty", "sports", "toys", "onlineretail"):
            for seed in SEEDS_3:
                jobs.append(_make_job("R7_rev4_m2_shufcanon", ds, bb, "lbsp_canon", seed, train_shuffle=True))

    for ds in ("beauty", "sports", "toys"):
        for seed in SEEDS_3:
            jobs.append(_make_job("R7_rev4_m2_shufcanon", ds, "rearec", "lbsp_canon", seed, train_shuffle=True))

    for bb in ("tim4rec", "bsarec", "gru4rec"):
        for ds in ("beauty", "onlineretail"):
            for seed in SEEDS_3:
                jobs.append(_make_job("R7_rev4_m2_shufcanon", ds, bb, "none", seed, train_shuffle=True))

    # ------------------------------------------------------------------
    # Block R8: M6 100% Same-Build ML-1M + M3 5-Seed ML-1M SASRec (30 jobs)
    # strict_own_block=True guarantees zero reuse of PyTorch 2.4 / legacy_42!
    # ------------------------------------------------------------------
    for bb in ("sasrec", "tisasrec", "gru4rec", "bsarec", "ticoserec", "rearec"):
        for seed in SEEDS_3:
            jobs.append(_make_job("R8_rev4_m6_samebuild_ml1m", "ml1m", bb, "lbsp_mean", seed, strict_own_block=True))

    # ML-1M TiSASRec Control (same-build PyTorch 2.5.1 -> 28/28 LMM + Table 8a + Cross-Seed!)
    for seed in SEEDS_3:
        jobs.append(_make_job("R8_rev4_m6_samebuild_ml1m", "ml1m", "tisasrec", "none", seed, strict_own_block=True))

    # 5-seed same-build ML-1M SASRec Control + extra 2 seeds for LBSP-Mean & ID-Canon
    for seed in SEEDS_5:
        jobs.append(_make_job("R8_rev4_m6_samebuild_ml1m", "ml1m", "sasrec", "none", seed, strict_own_block=True))
    for pool in ("lbsp_mean", "lbsp_canon"):
        for seed in SEEDS_EXTRA_2:
            jobs.append(_make_job("R8_rev4_m6_samebuild_ml1m", "ml1m", "sasrec", pool, seed, strict_own_block=True))

    # ------------------------------------------------------------------
    # Block R9: M5 Table 8a 3-Seed Fills + Beauty TiSASRec same-build + M10 (19 jobs)
    # ------------------------------------------------------------------
    for bb in ("fmlprec", "gru4rec"):
        for seed in SEEDS_FILL_2:
            jobs.append(_make_job("R9_rev4_m5_m10_fills", "ml1m", bb, "none", seed, strict_own_block=True))

    for bb in ("tisasrec", "bsarec", "fmlprec", "gru4rec"):
        for seed in SEEDS_FILL_2:
            jobs.append(_make_job("R9_rev4_m5_m10_fills", "beauty", bb, "none", seed, strict_own_block=True))

    for seed in SEEDS_3:
        jobs.append(_make_job("R9_rev4_m5_m10_fills", "beauty", "tisasrec", "lbsp_mean", seed, strict_own_block=True))

    for pool in ("none", "lbsp_mean"):
        for seed in SEEDS_FILL_2:
            jobs.append(
                _make_job(
                    "R9_rev4_m5_m10_fills", "beauty", "gru4rec", pool, seed,
                    hidden_size=64, dropout=0.3, lr=0.0005, strict_own_block=True,
                )
            )

    # Deduplicate preserving order
    seen = set()
    uniq = []
    for j in jobs:
        key = (j["block"], j["job_id"])
        if key not in seen:
            seen.add(key)
            uniq.append(j)
    return uniq


def _is_completed(job: dict, runs_root: Path) -> bool:
    own_dir = runs_root / job["block"] / job["job_id"]
    if (own_dir / "COMPLETED.json").is_file() and (own_dir / "best_model.pt").is_file():
        return True
    if job["strict_own_block"]:
        # NEVER reuse legacy/PyTorch-2.4 or other blocks for R8/R9!
        return False
    # For R7, also check if any other block inside runs_root already completed this exact job_id
    for cand in runs_root.glob(f"*/{job['job_id']}"):
        if (cand / "COMPLETED.json").is_file() and (cand / "best_model.pt").is_file():
            return True
    return False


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
    if job["whole_bucket_trunc"]:
        cmd.append("--whole-bucket-trunc")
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
        tail = "\n".join(lines[-25:])
    return f"{job['block']}/{job['job_id']}", proc.returncode, dt, tail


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
    sorted_jobs = sorted(
        jobs,
        key=lambda j: (
            -_COST_WEIGHT.get((j["dataset"], j["backbone"]), 5.0),
            j["job_id"],
        ),
    )
    print(f"[Ext3 | {wave_name}] Launching {len(sorted_jobs)} jobs (LJF) with workers={workers}...", flush=True)
    tasks = [(j, str(data_root), str(project_root), str(runs_root), allow_cpu, smoke) for j in sorted_jobs]
    t0 = time.perf_counter()
    done = 0
    failures: List[Tuple[str, int]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_one_job, t): t[0] for t in tasks}
        for fut in as_completed(futs):
            jid, rc, dt, tail = fut.result()
            done += 1
            elapsed = (time.perf_counter() - t0) / 60.0
            if rc == 0:
                print(f"[{wave_name} {done:3d}/{len(sorted_jobs)}] OK   {jid} ({dt:.1f}s | {elapsed:.1f}m)", flush=True)
            else:
                print(f"[{wave_name} {done:3d}/{len(sorted_jobs)}] FAIL {jid} rc={rc} ({dt:.1f}s)\n{tail}", flush=True)
                failures.append((jid, rc))
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heavy-workers", type=int, default=6)
    parser.add_argument("--light-workers", type=int, default=8)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    jobs = build_rev4_jobs(smoke=args.smoke)
    pending = []
    skipped = 0
    for j in jobs:
        if _is_completed(j, args.runs_root):
            skipped += 1
        else:
            pending.append(j)

    heavy_jobs = [j for j in pending if j["dataset"] == "ml1m"]
    light_jobs = [j for j in pending if j["dataset"] != "ml1m"]

    by_block = {}
    for j in jobs:
        by_block[j["block"]] = by_block.get(j["block"], 0) + 1
    blk_str = " | ".join(f"{k}={v}" for k, v in sorted(by_block.items()))
    print(
        f"[Ext3] Total={len(jobs)} ({blk_str}) | Already Completed={skipped} | Pending={len(pending)} "
        f"(Wave1_ML1M={len(heavy_jobs)}, Wave2_Light={len(light_jobs)})",
        flush=True,
    )
    if args.dry_run:
        for wname, wjobs in [("Wave1_ML1M", heavy_jobs), ("Wave2_Light", light_jobs)]:
            print(f"  --- {wname} ({len(wjobs)}) ---")
            for j in wjobs:
                print(f"    {j['block']}/{j['job_id']}")
        return

    t_all = time.perf_counter()
    failures: List[Tuple[str, int]] = []
    failures.extend(
        _run_wave("ML1M", heavy_jobs, args.heavy_workers, args.data_root, args.project_root, args.runs_root, args.allow_cpu, args.smoke)
    )
    failures.extend(
        _run_wave("LIGHT", light_jobs, args.light_workers, args.data_root, args.project_root, args.runs_root, args.allow_cpu, args.smoke)
    )

    tot_min = (time.perf_counter() - t_all) / 60.0
    if failures:
        print(f"[Ext3] Finished in {tot_min:.1f} min with {len(failures)} failures: {failures}", flush=True)
        sys.exit(1)
    print(f"[Ext3] ALL Extended Suite II training waves completed cleanly in {tot_min:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
