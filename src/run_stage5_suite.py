"""Stage-5 multi-worker experiment orchestrator addressing all Phase-2 Neurocomputing
mock-review experiments:

  5A_local        (48 models): SASRec & TiM4Rec x {lbsp_canon, lbsp_keep1} x 4 datasets x 3 seeds
                               (completes 4-way Raw / Canon / Keep1 / Mean mechanism disentanglement)
  5A_global       (36 models): SASRec x {absp_canon, absp_keep1, absp_mean} x 4 datasets x 3 seeds
                               (absp_mean auto-skipped per job if checkpoint exists in --extra-runs-roots)
  5B_strict_train (48 models): SASRec & TiM4Rec x {none, lbsp_mean} x strict_cross_bucket_train
                               x 4 datasets x 3 seeds (completes 2x2 train-target alignment)
  5C_refs         (48 models): Reference unpooled/LBSP checkpoints for post-hoc diagnostics:
                               SASRec x {none, lbsp_mean} (24; auto-reused from legacy_42 if on server)
                               + TiM4Rec & BSARec x none (24; auto-reused from --extra-runs-roots if present)
  5D_ml1m_grain   (18 models): SASRec x {lbsp_mean, lbsp_canon} x {60s, 3600s, 86400s} x ml1m x 3 seeds
                               (multi-granularity quantization retraining companion)

Resume-safe via COMPLETED.json and GPU-parallelized via subprocess worker pool.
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

DATASETS = ("ml1m", "beauty", "sports", "toys")
SEEDS = (42, 2026, 3407)
ALL_BLOCKS = ("5A_local", "5A_global", "5B_strict_train", "5C_refs", "5D_ml1m_grain")


def build_stage5_jobs(blocks: List[str], smoke: bool = False) -> List[dict]:
    jobs: List[dict] = []
    ds_list = ("beauty",) if smoke else DATASETS
    seed_list = (42,) if smoke else SEEDS

    if "5A_local" in blocks:
        for ds in ds_list:
            for bb in ("sasrec", "tim4rec"):
                for pool in ("lbsp_canon", "lbsp_keep1"):
                    for seed in seed_list:
                        jobs.append(
                            {
                                "block": "5A_local",
                                "dataset": ds,
                                "backbone": bb,
                                "pooling": pool,
                                "seed": seed,
                                "strict_train": False,
                                "time_grain": 1,
                                "job_id": f"{ds}__{bb}__{pool}__seed{seed}",
                            }
                        )

    if "5A_global" in blocks:
        for ds in ds_list:
            for pool in ("absp_canon", "absp_keep1", "absp_mean"):
                for seed in seed_list:
                    jobs.append(
                        {
                            "block": "5A_global",
                            "dataset": ds,
                            "backbone": "sasrec",
                            "pooling": pool,
                            "seed": seed,
                            "strict_train": False,
                            "time_grain": 1,
                            "job_id": f"{ds}__sasrec__{pool}__seed{seed}",
                        }
                    )
        # In smoke mode (ds_list=('beauty',)), also ensure ml1m absp_mean is covered for whole-bucket test
        if smoke and "ml1m" not in ds_list:
            for seed in seed_list:
                jobs.append(
                    {
                        "block": "5A_global",
                        "dataset": "ml1m",
                        "backbone": "sasrec",
                        "pooling": "absp_mean",
                        "seed": seed,
                        "strict_train": False,
                        "time_grain": 1,
                        "job_id": f"ml1m__sasrec__absp_mean__seed{seed}",
                    }
                )

    if "5B_strict_train" in blocks:
        for ds in ds_list:
            for bb in ("sasrec", "tim4rec"):
                for pool in ("none", "lbsp_mean"):
                    for seed in seed_list:
                        jobs.append(
                            {
                                "block": "5B_strict_train",
                                "dataset": ds,
                                "backbone": bb,
                                "pooling": pool,
                                "seed": seed,
                                "strict_train": True,
                                "time_grain": 1,
                                "job_id": f"{ds}__{bb}__{pool}__stricttrain__seed{seed}",
                            }
                        )

    if "5C_refs" in blocks:
        for ds in ds_list:
            for bb, pool in (
                ("sasrec", "none"),
                ("sasrec", "lbsp_mean"),
                ("tim4rec", "none"),
                ("bsarec", "none"),
            ):
                for seed in seed_list:
                    jobs.append(
                        {
                            "block": "5C_refs",
                            "dataset": ds,
                            "backbone": bb,
                            "pooling": pool,
                            "seed": seed,
                            "strict_train": False,
                            "time_grain": 1,
                            "job_id": f"{ds}__{bb}__{pool}__seed{seed}",
                        }
                    )
        # In smoke mode, also ensure ml1m sasrec none/lbsp_mean exist for ML-1M multigrain & whole-bucket tests
        if smoke and "ml1m" not in ds_list:
            for pool in ("none", "lbsp_mean"):
                for seed in seed_list:
                    jobs.append(
                        {
                            "block": "5C_refs",
                            "dataset": "ml1m",
                            "backbone": "sasrec",
                            "pooling": pool,
                            "seed": seed,
                            "strict_train": False,
                            "time_grain": 1,
                            "job_id": f"ml1m__sasrec__{pool}__seed{seed}",
                        }
                    )

    if "5D_ml1m_grain" in blocks:
        grains = (60,) if smoke else (60, 3600, 86400)
        for g in grains:
            for pool in ("lbsp_mean", "lbsp_canon"):
                for seed in seed_list:
                    jobs.append(
                        {
                            "block": "5D_ml1m_grain",
                            "dataset": "ml1m",
                            "backbone": "sasrec",
                            "pooling": pool,
                            "seed": seed,
                            "strict_train": False,
                            "time_grain": g,
                            "job_id": f"ml1m__sasrec__{pool}__grain{g}s__seed{seed}",
                        }
                    )

    return jobs


def _find_existing_checkpoint(
    job: dict,
    runs_root: Path,
    extra_roots: List[Path],
    legacy_sasrec_pts: Dict[Tuple[str, str, int], Path],
) -> Optional[Tuple[Path, str]]:
    """Return (checkpoint_path, source_tag) if an identical checkpoint already exists."""
    own_done = runs_root / job["block"] / job["job_id"] / "COMPLETED.json"
    own_pt = runs_root / job["block"] / job["job_id"] / "best_model.pt"
    if own_done.is_file() and own_pt.is_file():
        return own_pt, "own_completed"

    # For 5C_refs and absp_mean (standard 1s non-strict training), reuse existing checkpoints if on server!
    if job["strict_train"] or job["time_grain"] != 1:
        return None

    # 1. Check frozen legacy_42 SASRec Control / LBSP checkpoints first
    if job["backbone"] == "sasrec" and job["pooling"] in ("none", "lbsp_mean"):
        leg = legacy_sasrec_pts.get((job["dataset"], job["pooling"], int(job["seed"])))
        if leg is not None and leg.is_file():
            return leg, "legacy_42"

    # 2. Check existing Stage 1-4 runs directories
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
        sys.executable,
        "-u",
        "-m",
        "src.train_eval",
        "--dataset",
        job["dataset"],
        "--backbone",
        job["backbone"],
        "--pooling",
        job["pooling"],
        "--seed",
        str(job["seed"]),
        "--data-root",
        data_root,
        "--project-root",
        project_root,
        "--output-dir",
        str(out_dir),
        "--skip-hash-check",
        "--time-grain",
        str(job["time_grain"]),
    ]
    if job["strict_train"]:
        cmd.append("--strict-cross-bucket-train")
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
        tail = "\n".join(lines[-12:])
    return job["job_id"], proc.returncode, dt, tail


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--blocks",
        default="all",
        help="Comma-separated blocks from 5A_local,5A_global,5B_strict_train,5C_refs,5D_ml1m_grain or 'all'",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument(
        "--extra-runs-roots",
        default="",
        help="Optional comma-separated paths to existing stage runs to reuse 5C_refs/absp_mean .pt checkpoints",
    )
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    blocks = list(ALL_BLOCKS) if args.blocks.strip().lower() == "all" else [
        b.strip() for b in args.blocks.split(",") if b.strip()
    ]
    for b in blocks:
        if b not in ALL_BLOCKS:
            raise ValueError(f"Unknown block '{b}'. Valid: {ALL_BLOCKS}")

    extra_roots = [Path(p.strip()) for p in args.extra_runs_roots.split(",") if p.strip()]
    legacy_dir = args.project_root / "legacy_sasrec_pts"
    legacy_sasrec_pts = discover_legacy_sasrec(args.project_root, args.data_root, legacy_dir)
    jobs = build_stage5_jobs(blocks, smoke=args.smoke)

    pending = []
    skipped = 0
    reused_legacy = 0
    reused_extra = 0
    for j in jobs:
        found = _find_existing_checkpoint(j, args.runs_root, extra_roots, legacy_sasrec_pts)
        if found is not None:
            existing, src_tag = found
            skipped += 1
            if src_tag == "legacy_42":
                reused_legacy += 1
            elif src_tag == "extra_stage_run":
                reused_extra += 1
            # Record pointer in runs_root if reused from an external directory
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
        f"[Stage-5] Total jobs={len(jobs)} | Reused/Completed={skipped} "
        f"(legacy={reused_legacy}, prior_stage={reused_extra}) | Pending={len(pending)} | Workers={args.workers}",
        flush=True,
    )
    if not pending:
        print("[Stage-5] Nothing pending. All jobs completed or reused.", flush=True)
        return

    # Sort heavier ML-1M / TiM4Rec jobs first for optimal tail load balancing across workers
    def priority(j: dict) -> Tuple[int, int, int]:
        ds_w = {"ml1m": 0, "sports": 1, "beauty": 2, "toys": 3}[j["dataset"]]
        bb_w = {"tim4rec": 0, "bsarec": 1, "sasrec": 2}[j["backbone"]]
        st_w = 1 if j["strict_train"] else 0
        return (st_w, bb_w, ds_w)

    pending.sort(key=priority)
    tasks = [
        (j, str(args.data_root), str(args.project_root), str(args.runs_root), args.allow_cpu, args.smoke)
        for j in pending
    ]

    t_start = time.perf_counter()
    done_cnt = 0
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_one_job, t): t[0] for t in tasks}
        for fut in as_completed(futs):
            jid, rc, dt, tail = fut.result()
            done_cnt += 1
            elapsed = (time.perf_counter() - t_start) / 60.0
            if rc == 0:
                print(
                    f"[{done_cnt:3d}/{len(pending)}] OK   {jid} ({dt:.1f}s | total {elapsed:.1f}m)",
                    flush=True,
                )
            else:
                print(
                    f"[{done_cnt:3d}/{len(pending)}] FAIL {jid} rc={rc} ({dt:.1f}s)\n{tail}",
                    flush=True,
                )
                failures.append((jid, rc))

    if failures:
        raise RuntimeError(f"Stage-5 finished with {len(failures)} failed jobs: {failures}")
    print(
        f"[Stage-5] ALL {len(pending)} pending jobs completed cleanly in {(time.perf_counter() - t_start)/60.0:.1f} min!",
        flush=True,
    )


if __name__ == "__main__":
    main()
