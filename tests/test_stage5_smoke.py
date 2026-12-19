"""Stage-5 pre-flight unit tests, bit-exact invariance proofs, and end-to-end CPU smoke suite.

Usage:
  Fast unit + invariance + dataset/legacy checks (~5-10s, runs as AutoDL pre-flight gate):
      python -m tests.test_stage5_smoke --data-root <DATA_ROOT> --fast

  Full end-to-end CPU smoke run (trains all 5 Stage-5 blocks in --smoke mode + runs all 6 diagnostic CSVs):
      python -m tests.test_stage5_smoke --data-root <DATA_ROOT> --smoke-runs-root <TMP_DIR>
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from src.eval_legacy_checkpoints import load_legacy_state_dict
from src.eval_stage5_diagnostics import discover_legacy_sasrec
from src.models import build_model
from src.pooling import canonicalize_and_group
from src.protocol import (
    MAX_LEN,
    FrozenDatasetBundle,
    build_time_matrix_gpu,
    time_features_from_buckets,
)
from src.train_eval import evaluate_panel


def _build_single_tensors(items, buckets, pooling_mode, need_time, max_len=MAX_LEN):
    seq, grp, n_tok, tok_b = canonicalize_and_group(items, buckets, pooling_mode, max_len=max_len)
    seq_t = torch.from_numpy(seq[None, :]).long()
    grp_t = torch.from_numpy(grp[None, :]).long()
    nt_t = torch.tensor([n_tok], dtype=torch.long)
    tm_t = None
    if need_time:
        off, scl = time_features_from_buckets(tok_b[:n_tok].tolist())
        off_arr = np.zeros((1, max_len), dtype=np.int32)
        off_arr[0, : len(off)] = off
        tm_t = build_time_matrix_gpu(
            torch.from_numpy(off_arr).long(),
            torch.tensor([scl], dtype=torch.long),
            nt_t,
        )
    return seq_t, grp_t, nt_t, tm_t


def test_bit_exact_invariance_and_mechanics() -> None:
    print("[Test 1] Bit-exact invariance, token compression, zero-param parity & seen-mask mechanics...", flush=True)
    torch.manual_seed(42)
    num_items = 200
    # 10 events across 4 buckets: B1={10,20,30}, B2={40}, B3={50,60}, B4={70,80,90,100}
    base_items = [30, 10, 20, 40, 60, 50, 90, 70, 100, 80]
    base_buckets = [100, 100, 100, 200, 300, 300, 500, 500, 500, 500]

    # Verify token-count mechanics explicitly
    c_raw = canonicalize_and_group(base_items, base_buckets, "none")
    c_lb_canon = canonicalize_and_group(base_items, base_buckets, "lbsp_canon")
    c_lb_keep1 = canonicalize_and_group(base_items, base_buckets, "lbsp_keep1")
    c_lb_mean = canonicalize_and_group(base_items, base_buckets, "lbsp_mean")
    c_ab_canon = canonicalize_and_group(base_items, base_buckets, "absp_canon")
    c_ab_keep1 = canonicalize_and_group(base_items, base_buckets, "absp_keep1")
    c_ab_mean = canonicalize_and_group(base_items, base_buckets, "absp_mean")

    def kept_items(res):
        seq, grp, _, _ = res
        return seq[grp >= 0].tolist()

    assert c_raw[2] == 10 and kept_items(c_raw) == base_items
    assert c_lb_canon[2] == 10, f"lbsp_canon must keep all 10 tokens, got {c_lb_canon[2]}"
    assert kept_items(c_lb_canon)[-4:] == [70, 80, 90, 100], f"lbsp_canon must canonicalize last bucket: {kept_items(c_lb_canon)}"
    assert kept_items(c_lb_canon)[:6] == base_items[:6], "lbsp_canon must not touch prefix buckets"
    assert c_lb_keep1[2] == 7, f"lbsp_keep1 must compress 4->1 (len 7), got {c_lb_keep1[2]}"
    assert kept_items(c_lb_keep1) == base_items[:6] + [70], f"lbsp_keep1 must retain min-ID item 70, got {kept_items(c_lb_keep1)}"
    assert c_lb_mean[2] == 7, f"lbsp_mean must produce 7 tokens, got {c_lb_mean[2]}"
    assert c_ab_canon[2] == 10 and kept_items(c_ab_canon) == [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert c_ab_keep1[2] == 4 and kept_items(c_ab_keep1) == [10, 40, 50, 70]
    assert c_ab_mean[2] == 4

    # Verify 0 extra parameters for canon & keep1 modes vs none
    for bb in ("sasrec", "tim4rec"):
        p_none = sum(p.numel() for p in build_model(bb, num_items, pooling_mode="none").parameters())
        for pm in ("lbsp_canon", "lbsp_keep1", "lbsp_mean", "absp_canon", "absp_keep1", "absp_mean"):
            p_m = sum(p.numel() for p in build_model(bb, num_items, pooling_mode=pm).parameters())
            assert p_m == p_none, f"Param count mismatch for {bb}+{pm}: {p_m} != {p_none}"

    # Verify bit-exact 0.0 logit difference under last-bucket permutations (SASRec & TiM4Rec)
    rng = np.random.default_rng(12345)
    for bb in ("sasrec", "tim4rec"):
        need_time = bb == "tim4rec"
        for pm in ("lbsp_canon", "lbsp_keep1", "lbsp_mean"):
            torch.manual_seed(77)
            model = build_model(bb, num_items, pooling_mode=pm).eval()
            with torch.no_grad():
                ref_scores = model.score_all(*_build_single_tensors(base_items, base_buckets, pm, need_time))
                for _ in range(8):
                    tail = list(base_items[6:])
                    rng.shuffle(tail)
                    perm_items = base_items[:6] + tail
                    sc = model.score_all(*_build_single_tensors(perm_items, base_buckets, pm, need_time))
                    diff = float((ref_scores - sc).abs().max().item())
                    assert diff == 0.0, f"Bit-exact LB invariance failed for {bb}+{pm}: max_diff={diff}"

    # Verify bit-exact 0.0 logit difference under ALL-bucket permutations (SASRec ABSP modes)
    for pm in ("absp_canon", "absp_keep1", "absp_mean"):
        torch.manual_seed(88)
        model = build_model("sasrec", num_items, pooling_mode=pm).eval()
        with torch.no_grad():
            ref_scores = model.score_all(*_build_single_tensors(base_items, base_buckets, pm, False))
            for _ in range(8):
                b1 = list(base_items[0:3]); rng.shuffle(b1)
                b3 = list(base_items[4:6]); rng.shuffle(b3)
                b4 = list(base_items[6:10]); rng.shuffle(b4)
                perm_items = b1 + [base_items[3]] + b3 + b4
                sc = model.score_all(*_build_single_tensors(perm_items, base_buckets, pm, False))
                diff = float((ref_scores - sc).abs().max().item())
                assert diff == 0.0, f"Bit-exact AB invariance failed for sasrec+{pm}: max_diff={diff}"

    print("  [PASS] All bit-exact invariance (max|Δs| == 0.0), compression, and 0-param checks passed!", flush=True)


def test_dataset_strict_train_quantization_and_legacy(data_root: Path, project_root: Path) -> None:
    print("[Test 2] Strict cross-bucket train counts, seen-mask preservation, ML-1M quantization, and legacy discovery...", flush=True)
    b_beauty = FrozenDatasetBundle("beauty", data_root, project_root, verify_hashes=False)
    td_strict = b_beauty.materialize_train_tensors("none", strict_cross_bucket=True)
    assert td_strict["train_positions_all"] == 138167, f"Unexpected Beauty all train pos: {td_strict['train_positions_all']}"
    assert td_strict["train_positions_used"] == 77818, f"Unexpected Beauty strict train pos: {td_strict['train_positions_used']}"

    # Verify seen_mask under lbsp_keep1 still preserves ALL uncompressed history items (not just the retained 1 item!)
    pt_keep1 = b_beauty.materialize_panel_tensors("original", "lbsp_keep1")
    checked = 0
    for idx, r in enumerate(b_beauty.panels["original"]):
        if r["last_bucket_size"] >= 3:
            expected_seen = set(r["items"]) - {r["target_idx"]}
            actual_seen = set(int(x) for x in pt_keep1["seen_mask"][idx] if int(x) != 0)
            assert actual_seen == expected_seen, f"lbsp_keep1 lost dropped items in seen_mask: {actual_seen} != {expected_seen}"
            assert int(pt_keep1["num_tokens"][idx]) == len(r["items"]) - r["last_bucket_size"] + 1
            checked += 1
            if checked >= 20:
                break
    assert checked >= 20

    # Verify ML-1M day-strict fixed cohort N=323 and monotonic ties 34 -> 66 -> 168 -> 177
    b_ml = FrozenDatasetBundle("ml1m", data_root, project_root, verify_hashes=False)
    orig_ml = b_ml.panels["original"]
    test_raw = list(csv.DictReader((data_root / b_ml.spec["test"]).open(encoding="utf-8-sig", newline="")))
    by_sid = {r["sample_id"]: int(r["target_raw_line"]) for r in test_raw}
    wanted_t = {(r["user_id"], by_sid[r["sample_id"]]) for r in orig_ml}
    tgt_ts = {}
    with (data_root / b_ml.spec["event_source"]).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            k = (row["user_id"], int(row["raw_line"]))
            if k in wanted_t:
                tgt_ts[k] = int(row["time_bucket"])
    cohort_idx = [
        i for i, r in enumerate(orig_ml)
        if (tgt_ts[(r["user_id"], by_sid[r["sample_id"]])] // 86400) > (r["buckets"][-1] // 86400)
    ]
    assert len(cohort_idx) == 323, f"Expected 323 day-strict ML-1M cohort users, got {len(cohort_idx)}"
    expected_ties = {1: 34, 60: 66, 3600: 168, 86400: 177}
    for g, exp_n in expected_ties.items():
        actual_n = sum(
            1 for i in cohort_idx
            if len(orig_ml[i]["buckets"]) >= 2 and (orig_ml[i]["buckets"][-1] // g) == (orig_ml[i]["buckets"][-2] // g)
        )
        assert actual_n == exp_n, f"ML-1M cohort grain={g}s expected {exp_n} tied users, got {actual_n}"

    # Verify legacy SASRec discovery (reuses any real >100KB legacy checkpoints present; gracefully
    # allows 0 on a fresh server where 5C_refs will train matched SASRec refs automatically).
    legacy_dir = project_root / "legacy_sasrec_pts"
    legacy_pts = discover_legacy_sasrec(project_root, data_root, legacy_dir)
    verified_legacy = 0
    for (ds, pool, seed), pt in sorted(legacy_pts.items()):
        if ds != "beauty" or seed != 42:
            continue
        model = build_model("sasrec", b_beauty.num_items, pooling_mode=pool, max_len=MAX_LEN)
        model.load_state_dict(load_legacy_state_dict(pt, "sasrec", torch.device("cpu")), strict=True)
        t_orig = b_beauty.materialize_panel_tensors("original", pool)
        m, _ = evaluate_panel(model, b_beauty.panels["original"], t_orig, b_beauty.idx_to_raw, torch.device("cpu"))
        assert m["tie_audit"]["hr10_unified_vs_top10_mismatches"] == 0, f"Unified tie mismatch on beauty {pool}: {m['tie_audit']}"
        assert m["ndcg10"] > 0.005, f"Unexpectedly tiny Beauty legacy NDCG@10: {m['ndcg10']}"
        verified_legacy += 1

    print(
        f"  [PASS] Beauty strict-train=77,818, lbsp_keep1 seen_mask intact, ML-1M cohort=323 "
        f"(34->66->168->177), discovered {len(legacy_pts)} real legacy SASRec checkpoints "
        f"(verified {verified_legacy} Beauty s42)!",
        flush=True,
    )


def test_end_to_end_cpu_smoke(data_root: Path, project_root: Path, smoke_runs_root: Path) -> None:
    print(f"[Test 3] End-to-end CPU smoke run into {smoke_runs_root} ...", flush=True)
    smoke_runs_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root)

    # 3A: Run Stage-5 orchestrator in --smoke --allow-cpu mode across ALL 5 blocks
    cmd_run = [
        sys.executable, "-u", "-m", "src.run_stage5_suite",
        "--blocks", "all",
        "--workers", "2",
        "--data-root", str(data_root),
        "--project-root", str(project_root),
        "--runs-root", str(smoke_runs_root),
        "--allow-cpu",
        "--smoke",
    ]
    res1 = subprocess.run(cmd_run, env=env)
    assert res1.returncode == 0, f"run_stage5_suite --smoke failed with rc={res1.returncode}"

    # 3B: Run Stage-5 diagnostics & aggregation on the smoke runs + legacy SASRec checkpoints
    cmd_diag = [
        sys.executable, "-u", "-m", "src.eval_stage5_diagnostics",
        "--data-root", str(data_root),
        "--project-root", str(project_root),
        "--runs-root", str(smoke_runs_root),
        "--repeats", "2",
        "--allow-cpu",
    ]
    res2 = subprocess.run(cmd_diag, env=env)
    assert res2.returncode == 0, f"eval_stage5_diagnostics failed with rc={res2.returncode}"

    out_dir = smoke_runs_root / "stage5_results"
    expected_csvs = [
        "stage5_master_summary.csv",
        "stage5_paired_contrasts.csv",
        "stage5_distinct_stability.csv",
        "stage5_whole_bucket_audit.csv",
        "stage5_ml1m_multigrain.csv",
        "stage5_cost_profile.csv",
    ]
    for name in expected_csvs:
        p = out_dir / name
        assert p.is_file(), f"Missing expected diagnostic CSV: {p}"
        rows = list(csv.DictReader(p.open(encoding="utf-8", newline="")))
        assert len(rows) > 0, f"Diagnostic CSV is empty: {p}"
        print(f"    OK {name}: {len(rows)} rows", flush=True)

    # Verify key invariants in the generated diagnostic CSVs
    dist_rows = list(csv.DictReader((out_dir / "stage5_distinct_stability.csv").open(encoding="utf-8")))
    for r in dist_rows:
        assert int(r["tie_hr10_unified_mismatches"]) == 0, f"Tie mismatch in distinct audit: {r}"
        if r["pooling"] in ("lbsp_mean", "lbsp_canon", "lbsp_keep1"):
            assert abs(float(r["distinct_ov_mean"]) - 100.0) < 1e-6, f"LBSP distinct ov != 100%: {r}"
            assert abs(float(r["distinct_hitflip_mean"]) - 0.0) < 1e-6, f"LBSP distinct hf != 0%: {r}"

    wb_rows = list(csv.DictReader((out_dir / "stage5_whole_bucket_audit.csv").open(encoding="utf-8")))
    absp_wb_checked = 0
    for r in wb_rows:
        if r["pooling"] in ("absp_mean", "absp_canon", "absp_keep1"):
            absp_wb_checked += 1
            assert abs(float(r["pretrunc_whole_all_ov"]) - 100.0) < 1e-6, f"Whole-bucket ABSP invariance failed: {r}"
            if r["pretrunc_whole_cut_ov"] != "":
                assert abs(float(r["pretrunc_whole_cut_ov"]) - 100.0) < 1e-6, f"Whole-bucket cut ABSP failed: {r}"
    assert absp_wb_checked >= 4, f"Expected >=4 ABSP whole-bucket audit rows, got {absp_wb_checked}"

    mg_rows = list(csv.DictReader((out_dir / "stage5_ml1m_multigrain.csv").open(encoding="utf-8")))
    mg_60_retrained = [r for r in mg_rows if int(r["grain_seconds"]) == 60 and r["regime"] == "retrained_at_grain"]
    assert len(mg_60_retrained) == 2, f"Expected 2 retrained 60s ML-1M rows, got {len(mg_60_retrained)}"
    for r in mg_60_retrained:
        assert abs(float(r["cohort_distinct_ov"]) - 100.0) < 1e-6, f"Retrained 60s distinct ov != 100%: {r}"
        assert abs(float(r["cohort_distinct_hf"]) - 0.0) < 1e-6, f"Retrained 60s distinct hf != 0%: {r}"

    print("  [PASS] End-to-end CPU smoke suite + all 6 Stage-5 diagnostic CSVs verified 100%!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--fast", action="store_true", help="Run fast unit + invariance + dataset/legacy checks only")
    parser.add_argument("--smoke-runs-root", type=Path, default=None)
    args = parser.parse_args()

    test_bit_exact_invariance_and_mechanics()
    test_dataset_strict_train_quantization_and_legacy(args.data_root, args.project_root)
    if not args.fast:
        if args.smoke_runs_root is not None:
            test_end_to_end_cpu_smoke(args.data_root, args.project_root, args.smoke_runs_root)
        else:
            with tempfile.TemporaryDirectory(prefix="stage5_smoke_") as td:
                test_end_to_end_cpu_smoke(args.data_root, args.project_root, Path(td))
    print("\nALL STAGE-5 PRE-FLIGHT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
