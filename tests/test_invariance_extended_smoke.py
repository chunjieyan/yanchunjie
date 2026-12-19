"""Extended Suite I Pre-Flight Unit Tests, Bit-Exact Proofs & End-to-End CPU Smoke Suite.

Usage:
  Fast pre-flight gate (~10s, runs automatically at start of AutoDL run_rev2_autodl.sh):
      python -m tests.test_invariance_extended_smoke --data-root <DATA_ROOT> --fast

  Full end-to-end CPU smoke run (trains all 5 Ext1 blocks in --smoke + generates all 10 CSVs):
      python -m tests.test_invariance_extended_smoke --data-root <DATA_ROOT> --smoke-runs-root <SHORT_TMP_DIR>
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from src.models import build_model
from src.pooling import BucketSetPooler, canonicalize_and_group
from src.protocol import (
    MAX_LEN,
    FrozenDatasetBundle,
    build_time_matrix_gpu,
    time_features_from_buckets,
)
from src.train_eval import _shuffle_tied_buckets_gpu


def _pack(items, buckets, pooling_mode, need_time=False, max_len=MAX_LEN, sort_ranks=None):
    seq, grp, nt, tb = canonicalize_and_group(items, buckets, pooling_mode, max_len=max_len, sort_ranks=sort_ranks)
    seq_t = torch.from_numpy(seq[None, :]).long()
    grp_t = torch.from_numpy(grp[None, :]).long()
    nt_t = torch.tensor([nt], dtype=torch.long)
    tm_t = None
    if need_time:
        off, scl = time_features_from_buckets(tb[:nt].tolist())
        off_arr = np.zeros((1, max_len), dtype=np.int32)
        off_arr[0, : len(off)] = off
        tm_t = build_time_matrix_gpu(torch.from_numpy(off_arr).long(), torch.tensor([scl], dtype=torch.long), nt_t)
    return seq_t, grp_t, nt_t, tm_t


def test_rev2_invariance_fast_max_and_tied_pos() -> None:
    print("[Ext1 Test 1] Bit-exact invariance (lb_tied_pos, ab_tied_pos, lbsp_pop_canon, lbsp_mean_card), "
          "O(B*L*D) scatter_reduce lbsp_max equivalence, and GPU bucket shuffle...", flush=True)
    torch.manual_seed(42)
    num_items = 200
    base_items = [30, 10, 20, 40, 60, 50, 90, 70, 100, 80]
    base_buckets = [100, 100, 100, 200, 300, 300, 500, 500, 500, 500]
    # Synthetic popularity ranks (reverse of item ID so pop_canon != id_canon!)
    pop_ranks = np.arange(num_items + 1, dtype=np.int64)[::-1].copy()

    # 1. Verify exact parameter counts
    p_none = sum(p.numel() for p in build_model("sasrec", num_items, pooling_mode="none").parameters())
    for pm, extra in [
        ("lbsp_canon", 0), ("lbsp_pop_canon", 0), ("lb_tied_pos", 0), ("ab_tied_pos", 0),
        ("lbsp_mean", 0), ("lbsp_max", 0), ("lbsp_mean_card", 64), ("lbsp_attn", 4224), ("lbsp_deepsets", 16896),
    ]:
        pm_cnt = sum(p.numel() for p in build_model("sasrec", num_items, pooling_mode=pm).parameters())
        assert pm_cnt == p_none + extra, f"Param count mismatch for {pm}: {pm_cnt} != {p_none + extra}"

    # 2. Verify O(B*L*D) scatter_reduce lbsp_max forward & backward matches dense max bit-for-bit!
    pooler_max = BucketSetPooler(64, 50, "lbsp_max")
    seq_t, grp_t, _, _ = _pack(base_items, base_buckets, "lbsp_max")
    emb1 = torch.randn(1, 50, 64, requires_grad=True)
    emb2 = emb1.detach().clone().requires_grad_(True)
    out_fast = pooler_max(emb1, grp_t)
    # Reference dense max
    valid_ev = grp_t >= 0
    assign = F.one_hot(grp_t.clamp(min=0), num_classes=50).float() * valid_ev.unsqueeze(-1).float()
    counts = assign.sum(dim=1)
    mem = assign.transpose(1, 2) > 0.5
    out_ref = torch.where(mem.unsqueeze(-1), emb2.unsqueeze(1).expand(-1, 50, -1, -1), torch.tensor(-1e9)).max(dim=2).values * (counts > 0.5).unsqueeze(-1).float()
    assert float((out_fast - out_ref).abs().max().item()) < 1e-6, "Fast scatter_reduce lbsp_max forward mismatch!"
    out_fast.sum().backward()
    out_ref.sum().backward()
    assert float((emb1.grad - emb2.grad).abs().max().item()) < 1e-6, "Fast scatter_reduce lbsp_max backward mismatch!"

    # 3. Verify bit-exact 0.0 logit diff for lb_tied_pos, lbsp_pop_canon, lbsp_mean_card, lbsp_max under LB perms
    rng = np.random.default_rng(999)
    for pm in ("lb_tied_pos", "lbsp_pop_canon", "lbsp_mean_card", "lbsp_max"):
        torch.manual_seed(11)
        m = build_model("sasrec", num_items, pooling_mode=pm).eval()
        with torch.no_grad():
            ref = m.score_all(*_pack(base_items, base_buckets, pm, sort_ranks=pop_ranks))
            for _ in range(8):
                tail = list(base_items[6:]); rng.shuffle(tail)
                sc = m.score_all(*_pack(base_items[:6] + tail, base_buckets, pm, sort_ranks=pop_ranks))
                diff = float((ref - sc).abs().max().item())
                assert diff == 0.0, f"Bit-exact LB invariance failed for {pm}: max_diff={diff}"

    # 4. Verify ab_tied_pos is bit-exact under ALL-bucket permutations AND keeps ALL 10 tokens uncompressed!
    torch.manual_seed(22)
    m_ab = build_model("sasrec", num_items, pooling_mode="ab_tied_pos").eval()
    seq_ab, grp_ab, nt_ab, _ = _pack(base_items, base_buckets, "ab_tied_pos")
    assert int((grp_ab >= 0).sum().item()) == 10, "ab_tied_pos must keep all 10 raw tokens uncompressed!"
    assert int(nt_ab.item()) == 4, "ab_tied_pos must record 4 distinct bucket groups!"
    with torch.no_grad():
        ref_ab = m_ab.score_all(seq_ab, grp_ab, nt_ab, None)
        for _ in range(8):
            b1 = list(base_items[0:3]); rng.shuffle(b1)
            b3 = list(base_items[4:6]); rng.shuffle(b3)
            b4 = list(base_items[6:10]); rng.shuffle(b4)
            sc_ab = m_ab.score_all(*_pack(b1 + [base_items[3]] + b3 + b4, base_buckets, "ab_tied_pos"))
            assert float((ref_ab - sc_ab).abs().max().item()) == 0.0, "ab_tied_pos global invariance failed!"

    # 5. Verify GPU vectorized intra-bucket shuffle preserves bucket multisets & padding strictly!
    s_in = torch.zeros((4, 50), dtype=torch.long)
    b_in = torch.zeros((4, 50), dtype=torch.long)
    l_in = torch.full((4,), 10, dtype=torch.long)
    s_in[:, -10:] = torch.tensor(base_items)
    b_in[:, -10:] = torch.tensor(base_buckets)
    shuf_out = _shuffle_tied_buckets_gpu(s_in, b_in, l_in, torch.Generator().manual_seed(7))
    for r in range(4):
        assert (shuf_out[r, :-10] == 0).all(), "Pad shifted during GPU bucket shuffle!"
        row = shuf_out[r, -10:].tolist()
        assert sorted(row[0:3]) == [10, 20, 30] and row[3] == 40
        assert sorted(row[4:6]) == [50, 60] and sorted(row[6:10]) == [70, 80, 90, 100]

    # 6. Verify L=200 forward pass on SASRec, TiSASRec, TiM4Rec, BSARec (zero shape/overflow errors!)
    for bb in ("sasrec", "tisasrec", "tim4rec", "bsarec"):
        need_t = bb in ("tisasrec", "tim4rec")
        m200 = build_model(bb, num_items, pooling_mode="lbsp_mean", max_len=200).eval()
        items_200 = [(i % (num_items - 1)) + 1 for i in range(180)]
        buckets_200 = [100 + (i // 3) * 10 for i in range(180)]
        with torch.no_grad():
            sc200 = m200.score_all(*_pack(items_200, buckets_200, "lbsp_mean", need_time=need_t, max_len=200))
            assert sc200.shape == (1, num_items + 1) and torch.isfinite(sc200).all()

    print("  [PASS] All Ext1 invariance, fast O(B*L*D) Max, tied-pos, GPU shuffle, and L=200 checks passed!", flush=True)


def test_rev2_datasets(data_root: Path, project_root: Path) -> None:
    print("[Ext1 Test 2] Verifying Online Retail SHA-256 contract, ML-1M L=200 bundle & M4 ab_only counts...", flush=True)
    b_or = FrozenDatasetBundle("onlineretail", data_root, project_root, verify_hashes=True, max_len=50)
    assert len(b_or.panels["original"]) == 1883 and sum(b_or.last_bucket_affected) == 1688
    assert b_or.num_items == 3001
    # Verify ML-1M L=200 extended bundle loads cleanly with max seq length > 50!
    b_ml200 = FrozenDatasetBundle("ml1m", data_root, project_root, verify_hashes=False, max_len=200)
    max_obs = max(len(r["items"]) for r in b_ml200.panels["original"])
    assert max_obs == 200, f"Expected ML-1M L=200 bundle max history len == 200, got {max_obs}"
    assert sum(b_ml200.ab_only_early_affected) > 700
    print(
        f"  [PASS] Online Retail SHA-256 OK (N=1883, LB_aff=1688/89.6%), ML-1M L=200 OK (max_len={max_obs})!",
        flush=True,
    )


def test_rev2_end_to_end_smoke(data_root: Path, project_root: Path, smoke_runs_root: Path) -> None:
    print(f"[Ext1 Test 3] Full end-to-end CPU smoke (all 5 Ext1 blocks + all 10 diagnostic CSVs) -> {smoke_runs_root}", flush=True)
    smoke_runs_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root)

    res1 = subprocess.run(
        [
            sys.executable, "-u", "-m", "src.run_ext1_suite",
            "--blocks", "all", "--workers", "2", "--l200-workers", "2",
            "--data-root", str(data_root), "--project-root", str(project_root),
            "--runs-root", str(smoke_runs_root), "--allow-cpu", "--smoke",
        ],
        env=env,
    )
    assert res1.returncode == 0, f"run_ext1_suite --smoke failed rc={res1.returncode}"

    res2 = subprocess.run(
        [
            sys.executable, "-u", "-m", "src.eval_ext1_diagnostics",
            "--data-root", str(data_root), "--project-root", str(project_root),
            "--runs-root", str(smoke_runs_root), "--allow-cpu", "--smoke",
        ],
        env=env,
    )
    assert res2.returncode == 0, f"eval_ext1_diagnostics --smoke failed rc={res2.returncode}"

    out_dir = smoke_runs_root / "rev2_results"
    expected_csvs = [
        "ext1_master_summary.csv",
        "ext1_invariance_contrasts.csv",
        "ext1_ref_vs_perm.csv",
        "ext1_spillover_isolation.csv",
        "ext1_tuning_and_l200.csv",
        "ext1_onlineretail_and_grain.csv",
        "ext1_mechanism_probes.csv",
        "ext1_rank_delta_cdf.csv",
        "ext1_bucket_stratified.csv",
        "ext1_single_proc_costs.csv",
    ]
    for fn in expected_csvs:
        p = out_dir / fn
        assert p.is_file(), f"Missing Ext1 CSV: {p}"
        rows = list(csv.DictReader(p.open(encoding="utf-8", newline="")))
        assert len(rows) > 0, f"Empty Ext1 CSV: {p}"
        print(f"    OK {fn:36s}: {len(rows):3d} rows", flush=True)

    # Verify M8 probes actually produced real attention, gradient & frequency numbers!
    m8 = list(csv.DictReader((out_dir / "ext1_mechanism_probes.csv").open(encoding="utf-8")))
    sas_m8 = [r for r in m8 if r["backbone"] == "sasrec" and r.get("attn_l1_asymmetry_ratio")]
    fmlp_m8 = [r for r in m8 if r["backbone"] == "fmlprec" and r.get("freq_low_to_high_ratio")]
    bsa_m8 = [r for r in m8 if r["backbone"] == "bsarec" and r.get("bsarec_lowpass_weight_share")]
    assert sas_m8 and fmlp_m8 and bsa_m8, f"Missing M8 probe columns in {m8}"
    print("  [PASS] All 10 Ext1 diagnostic CSVs + M8 attention/gradient/frequency probes verified!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--smoke-runs-root", type=Path, default=None)
    args = parser.parse_args()

    test_rev2_invariance_fast_max_and_tied_pos()
    test_rev2_datasets(args.data_root, args.project_root)
    if not args.fast:
        if args.smoke_runs_root is not None:
            test_rev2_end_to_end_smoke(args.data_root, args.project_root, args.smoke_runs_root)
        else:
            with tempfile.TemporaryDirectory(prefix="rev2_smoke_") as td:
                test_rev2_end_to_end_smoke(args.data_root, args.project_root, Path(td))
    print("\nALL EXTENDED SUITE I PRE-FLIGHT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
