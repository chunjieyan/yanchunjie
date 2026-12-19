"""Unified GPU-resident trainer and multi-protocol evaluator for sequential recommendation.

Preserves the exact frozen cross-bucket evaluation protocol:
- Batch size 128, Adam(lr=0.001), grad clip 5.0, full-item CrossEntropyLoss
- Hidden size 64, 2 heads, 2 blocks, dropout 0.2, max_len 50
- Min epochs 50, patience 15 on validation NDCG@10, max epochs 200
- Restores best validation checkpoint (reproducing exact validation NDCG@10)
- Evaluates:
    1. Canonical test panel (complete, affected, warm, cold, warm-affected)
    2. Sealed Last-Bucket 5-Permutation panels (perm_seed101..505)
    3. Deterministic All-Bucket 5-Permutation panels (allbucket_seed101..505)
    4. Bucket-size stratified stability (k = 1, 2, 3, 4, 5+)
    5. Automatic exact-invariance assertion for LBSP / ABSP models!
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .models import build_model
from .pooling import (
    POOLING_MODES,
    canonicalize_and_group,
    is_absp_mode,
    is_global_invariant_mode,
    is_lbsp_mode,
    is_local_invariant_mode,
)
from .protocol import (
    MAX_LEN,
    PERMUTATION_SEEDS,
    FrozenDatasetBundle,
    bucket_stratified_stability,
    build_time_matrix_gpu,
    metrics_from_ranks,
    stability_summary,
)


def set_deterministic_seed(seed: int, deterministic: bool = True, allow_tf32: bool = True) -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# GPU-Vectorized TiCoSeRec Time-Interval-Aware Augmentations (IEEE TKDE 2024)
# =============================================================================
def _ticoserec_augment_batch(
    seq: torch.Tensor,
    raw_buckets: torch.Tensor,
    raw_lengths: torch.Tensor,
    mask_token_id: int,
    pooling_mode: str,
    rng_gen: torch.Generator,
    crop_ratio: float = 0.6,
    mask_ratio: float = 0.2,
    reorder_ratio: float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-GPU vectorized time-interval-aware augmentation (TiCoSeRec, IEEE TKDE 2024).

    Zero Python loops and zero GPU->CPU syncs. Randomly selects among:
      0 = Ti-Reorder (permute minimum time-span contiguous segment)
      1 = Ti-Crop    (keep minimum time-span contiguous crop)
      2 = Ti-Mask    (mask items adjacent to largest time-interval jumps)
    """
    B, L = seq.shape
    device = seq.device
    pos_idx = torch.arange(L, device=device).unsqueeze(0)  # [1, L]
    w_grid = pos_idx.expand(B, L)                          # [B, L]
    starts = L - raw_lengths                               # [B]
    valid = w_grid >= starts.unsqueeze(1)                  # [B, L]

    ops = torch.randint(0, 3, (B,), generator=rng_gen, device=device)

    aug_seq = seq.clone()
    aug_buckets = raw_buckets.clone()
    aug_len = raw_lengths.clone()

    # --- Op 2: Ti-Mask (mask items adjacent to largest time gaps) ---
    mask_rows = (ops == 2) & (raw_lengths >= 2)
    dt = (raw_buckets[:, 1:] - raw_buckets[:, :-1]).abs().float()
    left_gap = F.pad(dt, (1, 0), value=0.0)
    right_gap = F.pad(dt, (0, 1), value=0.0)
    valid_left = F.pad(valid[:, :-1], (1, 0), value=False)
    valid_right = F.pad(valid[:, 1:], (0, 1), value=False)
    gap_score = torch.maximum(
        torch.where(valid_left, left_gap, torch.zeros_like(left_gap)),
        torch.where(valid_right, right_gap, torch.zeros_like(right_gap)),
    )
    noise_m = torch.rand((B, L), generator=rng_gen, device=device) * 1e-3
    priority = torch.where(valid, gap_score + noise_m, torch.full_like(gap_score, -1.0))
    order = priority.argsort(dim=1, descending=True)
    rank_in_row = torch.empty_like(order)
    rank_in_row.scatter_(1, order, w_grid)
    n_mask = (raw_lengths.float() * mask_ratio).floor().long().clamp(min=1)
    to_mask = mask_rows.unsqueeze(1) & (rank_in_row < n_mask.unsqueeze(1)) & valid
    aug_seq = torch.where(to_mask, torch.full_like(aug_seq, mask_token_id), aug_seq)

    # --- Op 1: Ti-Crop (minimum time-span contiguous crop, fully vectorized) ---
    crop_rows = (ops == 1) & (raw_lengths >= 3)
    c_len = (raw_lengths.float() * crop_ratio).floor().long().clamp(min=1)
    c_end = (w_grid + c_len.unsqueeze(1) - 1).clamp(max=L - 1)
    c_valid = (w_grid >= starts.unsqueeze(1)) & (w_grid + c_len.unsqueeze(1) <= L)
    c_spans = (raw_buckets.gather(1, c_end) - raw_buckets.gather(1, w_grid)).abs().float()
    c_jitter = torch.rand((B, L), generator=rng_gen, device=device) * 1e-4
    c_score = torch.where(c_valid, c_spans + c_jitter, torch.full_like(c_spans, 1e30))
    c_best_w = c_score.argmin(dim=1)  # [B]

    crop_start_dst = L - c_len  # [B]
    in_crop = w_grid >= crop_start_dst.unsqueeze(1)
    src_idx = (c_best_w.unsqueeze(1) + (w_grid - crop_start_dst.unsqueeze(1))).clamp(0, L - 1)
    cropped_seq = torch.where(in_crop, seq.gather(1, src_idx), torch.zeros_like(seq))
    cropped_bs = torch.where(in_crop, raw_buckets.gather(1, src_idx), torch.zeros_like(raw_buckets))

    crop_mask_2d = crop_rows.unsqueeze(1)
    aug_seq = torch.where(crop_mask_2d, cropped_seq, aug_seq)
    aug_buckets = torch.where(crop_mask_2d, cropped_bs, aug_buckets)
    aug_len = torch.where(crop_rows, c_len, aug_len)

    # --- Op 0: Ti-Reorder (uniform random permutation of min time-span segment, vectorized) ---
    reord_rows = (ops == 0) & (raw_lengths >= 2)
    r_len = torch.minimum(
        (raw_lengths.float() * reorder_ratio).floor().long().clamp(min=2),
        raw_lengths,
    )
    r_end = (w_grid + r_len.unsqueeze(1) - 1).clamp(max=L - 1)
    r_valid = (w_grid >= starts.unsqueeze(1)) & (w_grid + r_len.unsqueeze(1) <= L)
    r_spans = (raw_buckets.gather(1, r_end) - raw_buckets.gather(1, w_grid)).abs().float()
    r_jitter = torch.rand((B, L), generator=rng_gen, device=device) * 1e-4
    r_score = torch.where(r_valid, r_spans + r_jitter, torch.full_like(r_spans, 1e30))
    r_best_w = r_score.argmin(dim=1)  # [B]

    in_seg = (w_grid >= r_best_w.unsqueeze(1)) & (w_grid < (r_best_w + r_len).unsqueeze(1))
    # Keys outside [best_w, best_w + r) keep exact index p; keys inside take random values in [best_w, best_w + r - 1e-3)
    seg_keys = r_best_w.unsqueeze(1).float() + torch.rand(
        (B, L), generator=rng_gen, device=device
    ) * (r_len.unsqueeze(1).float() - 1e-3).clamp(min=1e-4)
    sort_keys = torch.where(in_seg, seg_keys, w_grid.float())
    perm_idx = sort_keys.argsort(dim=1)
    reord_seq = seq.gather(1, perm_idx)
    reord_bs = raw_buckets.gather(1, perm_idx)

    reord_mask_2d = reord_rows.unsqueeze(1)
    aug_seq = torch.where(reord_mask_2d, reord_seq, aug_seq)
    aug_buckets = torch.where(reord_mask_2d, reord_bs, aug_buckets)

    # --- Build matching group_positions & num_tokens purely on GPU ---
    aug_starts = L - aug_len
    aug_valid = w_grid >= aug_starts.unsqueeze(1)
    rel = w_grid - aug_starts.unsqueeze(1)

    if pooling_mode == "none":
        aug_groups = torch.where(aug_valid, rel, torch.full_like(rel, -1))
        return aug_seq, aug_groups, aug_len

    if is_lbsp_mode(pooling_mode):
        last_b = aug_buckets[:, -1:]
        same_last = aug_valid & (aug_buckets == last_b)
        # Contiguous trailing last-bucket mask via reversed cumprod (pure GPU)
        in_last = torch.flip(
            torch.cumprod(torch.flip(same_last.long(), dims=[1]), dim=1), dims=[1]
        ).bool()
        last_k = in_last.sum(dim=1).clamp(min=1)
        prefix_len = aug_len - last_k
        aug_nt = prefix_len + 1
        aug_groups = torch.where(in_last, prefix_len.unsqueeze(1), rel)
        aug_groups = torch.where(aug_valid, aug_groups, torch.full_like(rel, -1))
        return aug_seq, aug_groups, aug_nt

    if is_absp_mode(pooling_mode):
        # Contiguous bucket changes along valid positions (pure GPU)
        prev_b = F.pad(aug_buckets[:, :-1], (1, 0), value=0)
        is_new_bucket = aug_valid & ((w_grid == aug_starts.unsqueeze(1)) | (aug_buckets != prev_b))
        grp_1based = is_new_bucket.long().cumsum(dim=1)
        aug_nt = grp_1based[:, -1].clamp(min=1)
        aug_groups = torch.where(aug_valid, grp_1based - 1, torch.full_like(rel, -1))
        return aug_seq, aug_groups, aug_nt

    raise ValueError(f"Unsupported pooling_mode={pooling_mode}")


# =============================================================================
# Strict Full-Catalog Evaluation (frozen cross-bucket protocol)
# =============================================================================
@torch.no_grad()
def evaluate_val_fast(
    model: torch.nn.Module,
    val_gpu: Dict[str, Optional[torch.Tensor]],
    eval_batch_size: int = 256,
    need_time_features: bool = False,
) -> dict:
    """Bit-exact GPU-resident validation evaluator (zero H2D copy, zero json.dumps).

    Produces identical rank-based metrics (ndcg10, hr10, hr20, recall50, mrr, mrr10, mean_rank)
    to ``evaluate_panel`` while eliminating per-epoch CPU serialization contention across workers.
    """
    model.eval()
    seq_all = val_gpu["seq"]
    grp_all = val_gpu["group_positions"]
    nt_all = val_gpu["num_tokens"]
    tgt_all = val_gpu["targets"]
    seen_all = val_gpu["seen_mask"]
    off_all = val_gpu["token_offsets"]
    scl_all = val_gpu["token_scales"]
    total = int(seq_all.size(0))

    ranks_chunks = []
    for start in range(0, total, eval_batch_size):
        end = min(start + eval_batch_size, total)
        tm_t = (
            build_time_matrix_gpu(off_all[start:end], scl_all[start:end], nt_all[start:end])
            if need_time_features
            else None
        )
        scores = model.score_all(seq_all[start:end], grp_all[start:end], nt_all[start:end], tm_t)
        scores = scores.clone()
        scores[:, 0] = float("-inf")
        scores.scatter_(1, seen_all[start:end], float("-inf"))
        target_scores = scores.gather(1, tgt_all[start:end].unsqueeze(1))
        ranks_chunks.append((scores > target_scores).sum(dim=1) + 1)

    ranks_list = torch.cat(ranks_chunks, dim=0).cpu().tolist()
    return metrics_from_ranks(ranks_list)


@torch.no_grad()
def evaluate_panel(
    model: torch.nn.Module,
    panel_rows: List[dict],
    panel_tensors: Dict[str, np.ndarray],
    idx_to_raw: Dict[int, str],
    device: torch.device,
    eval_batch_size: int = 256,
    need_time_features: bool = False,
) -> Tuple[dict, List[dict]]:
    model.eval()
    total = len(panel_rows)
    seq_all = panel_tensors["seq"]
    grp_all = panel_tensors["group_positions"]
    nt_all = panel_tensors["num_tokens"]
    tgt_all = panel_tensors["targets"]
    seen_all = panel_tensors.get("seen_mask")
    off_all = panel_tensors.get("token_offsets")
    scl_all = panel_tensors.get("token_scales")

    predictions: List[dict] = []
    ranks_list: List[int] = []

    for start in range(0, total, eval_batch_size):
        end = min(start + eval_batch_size, total)
        seq_t = torch.from_numpy(seq_all[start:end]).long().to(device)
        grp_t = torch.from_numpy(grp_all[start:end]).long().to(device)
        nt_t = torch.from_numpy(nt_all[start:end]).long().to(device)
        tgt_t = torch.from_numpy(tgt_all[start:end]).long().to(device)

        tm_t = None
        if need_time_features:
            off_t = torch.from_numpy(off_all[start:end]).long().to(device)
            scl_t = torch.from_numpy(scl_all[start:end]).long().to(device)
            tm_t = build_time_matrix_gpu(off_t, scl_t, nt_t)

        scores = model.score_all(seq_t, grp_t, nt_t, tm_t)

        # Mask padding index 0 and all unique uncompressed visible history items (except target)
        # using a single vectorized GPU scatter (zero per-user Python loop!).
        scores = scores.clone()
        scores[:, 0] = -torch.inf
        batch_rows = panel_rows[start:end]
        if seen_all is not None:
            seen_t = torch.from_numpy(seen_all[start:end]).long().to(device)
            scores.scatter_(1, seen_t, float("-inf"))
        else:
            for i, row in enumerate(batch_rows):
                seen = set(row["items"]) - {row["target_idx"]}
                if seen:
                    scores[i, list(seen)] = -torch.inf

        target_scores = scores.gather(1, tgt_t.unsqueeze(1))
        strict_greater = scores > target_scores
        ranks = (strict_greater.sum(dim=1) + 1).cpu().tolist()
        # Unified deterministic tie-breaking rank (smaller item index wins ties, matching stable descending order)
        n_cols = scores.size(1)
        col_ids = torch.arange(n_cols, device=device).unsqueeze(0)
        tied_eq = (scores == target_scores) & (col_ids != tgt_t.unsqueeze(1))
        tied_before = tied_eq & (col_ids < tgt_t.unsqueeze(1))
        ranks_unified = ((strict_greater | tied_before).sum(dim=1) + 1).cpu().tolist()
        target_tie_counts = tied_eq.sum(dim=1).cpu().tolist()
        top10 = scores.topk(10, dim=1).indices.cpu().tolist()

        for row, rank, r_uni, n_ties, top in zip(batch_rows, ranks, ranks_unified, target_tie_counts, top10):
            if 0 in top or len(set(top)) != 10:
                raise RuntimeError(f"Malformed Top-10 list for {row['sample_id']}")
            seen_src = row.get("seen_mask_items", row["items"])
            seen_excl = set(seen_src) - {row["target_idx"]}
            if set(top) & seen_excl:
                raise RuntimeError(f"Seen-item mask violated in Top-10 for {row['sample_id']}")
            ranks_list.append(int(rank))
            in_top10 = int(row["target_idx"] in top)
            predictions.append(
                {
                    "sample_id": row["sample_id"],
                    "user_id": row["user_id"],
                    "target_item": row["target_item"],
                    "target_idx": row["target_idx"],
                    "rank": int(rank),
                    "rank_unified": int(r_uni),
                    "in_top10": in_top10,
                    "target_score_ties": int(n_ties),
                    "top10_list": top,
                    "top10_item_idx": json.dumps(top),
                    "top10_raw_item_id": json.dumps([idx_to_raw[x] for x in top]),
                }
            )

    summary_m = metrics_from_ranks(ranks_list)
    summary_m["tie_audit"] = {
        "n_users": len(predictions),
        "users_with_target_score_tie": sum(1 for p in predictions if p["target_score_ties"] > 0),
        "rank_strict_vs_unified_diffs": sum(1 for p in predictions if p["rank"] != p["rank_unified"]),
        "hr10_strict_vs_top10_mismatches": sum(
            1 for p in predictions if (p["rank"] <= 10) != bool(p["in_top10"])
        ),
        "hr10_unified_vs_top10_mismatches": sum(
            1 for p in predictions if (p["rank_unified"] <= 10) != bool(p["in_top10"])
        ),
    }
    return summary_m, predictions


def _write_predictions_csv(path: Path, preds: List[dict]) -> None:
    fields = [
        "sample_id",
        "user_id",
        "target_item",
        "target_idx",
        "rank",
        "top10_item_idx",
        "top10_raw_item_id",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(preds)


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _shuffle_tied_buckets_gpu(
    seq: torch.Tensor,
    raw_buckets: torch.Tensor,
    raw_lengths: torch.Tensor,
    rng_gen: torch.Generator,
) -> torch.Tensor:
    """GPU-vectorized uniform intra-bucket random permutation for Shuffle+Canon / Shuffle+LBSP training.

    Permutes items uniformly within every contiguous equal-timestamp bucket while strictly preserving
    left padding and chronological bucket order (zero CPU round-trips).
    """
    B, L = seq.shape
    device = seq.device
    pos = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
    valid = pos >= (L - raw_lengths).unsqueeze(1)
    # Assign sequential integer bucket IDs 1..L within valid events (0 for padding)
    diff_prev = torch.ones((B, L), dtype=torch.bool, device=device)
    diff_prev[:, 1:] = raw_buckets[:, 1:] != raw_buckets[:, :-1]
    is_new = valid & diff_prev
    bucket_id = is_new.cumsum(dim=1) * valid.long()
    noise = torch.rand((B, L), generator=rng_gen, device=device)
    pad_key = pos.float() * 1e-4 - 10.0
    sort_key = torch.where(valid, bucket_id.float() * 2.0 + noise, pad_key)
    order = sort_key.argsort(dim=1)
    return torch.gather(seq, 1, order)


# =============================================================================
# Core Single-Job Runner
# =============================================================================
def run_job(
    dataset_tag: str,
    backbone: str,
    pooling_mode: str,
    seed: int,
    data_root: Path,
    project_root: Path,
    output_dir: Path,
    bundle: Optional[FrozenDatasetBundle] = None,
    batch_size: int = 128,
    eval_batch_size: int = 256,
    lr: float = 0.001,
    min_epochs: int = 50,
    patience: int = 15,
    max_epochs: int = 200,
    hidden_size: int = 64,
    num_heads: int = 2,
    num_blocks: int = 2,
    dropout: float = 0.2,
    max_len: int = MAX_LEN,
    verify_hashes: bool = True,
    allow_cpu: bool = False,
    smoke_mode: bool = False,
    save_all_perm_csvs: bool = True,
    strict_cross_bucket_train: bool = False,
    time_grain: int = 1,
    train_shuffle_buckets: bool = False,
    whole_bucket_trunc: bool = False,
    allow_tf32: bool = True,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError("CUDA not available; pass --allow-cpu only for local smoke testing")

    set_deterministic_seed(seed, deterministic=True, allow_tf32=allow_tf32)
    if bundle is None:
        bundle = FrozenDatasetBundle(
            dataset_tag,
            data_root,
            project_root,
            verify_hashes=verify_hashes,
            max_len=max_len,
            whole_bucket_trunc=whole_bucket_trunc,
        )

    need_time = backbone.lower() in ("tisasrec", "tim4rec")
    is_cl = backbone.lower() == "ticoserec"
    is_reasoning = backbone.lower() == "rearec"
    need_rb = is_cl or train_shuffle_buckets

    t0 = time.perf_counter()
    max_pos = 2048 if smoke_mode else None
    train_data = bundle.materialize_train_tensors(
        pooling_mode=pooling_mode,
        need_time_features=need_time,
        need_raw_buckets=need_rb,
        max_positions=max_pos,
        strict_cross_bucket=strict_cross_bucket_train,
        time_grain=time_grain,
        whole_bucket_trunc=whole_bucket_trunc,
    )

    val_tensors = bundle.materialize_panel_tensors(
        "validation", pooling_mode, need_time_features=need_time, time_grain=time_grain
    )
    eval_panels = (
        ["original"]
        + [f"perm_seed{ps}" for ps in PERMUTATION_SEEDS]
        + [f"allbucket_seed{ps}" for ps in PERMUTATION_SEEDS]
    )
    panel_tensors = {
        name: bundle.materialize_panel_tensors(
            name, pooling_mode, need_time_features=need_time, time_grain=time_grain
        )
        for name in eval_panels
    }
    prep_seconds = time.perf_counter() - t0

    # Move training tensors straight to GPU in compact dtypes (int32/int16: 3x smaller VRAM & faster epoch shuffle!)
    seq_gpu = torch.from_numpy(train_data["seq"]).to(device=device, dtype=torch.int32)
    grp_gpu = torch.from_numpy(train_data["group_positions"]).to(device=device, dtype=torch.int16)
    nt_gpu = torch.from_numpy(train_data["num_tokens"]).to(device=device, dtype=torch.int32)
    tgt_gpu = torch.from_numpy(train_data["targets"]).to(device=device, dtype=torch.int64)
    off_gpu = torch.from_numpy(train_data["token_offsets"]).to(device=device, dtype=torch.int32) if need_time else None
    scl_gpu = torch.from_numpy(train_data["token_scales"]).to(device=device, dtype=torch.int32) if need_time else None
    rb_gpu = torch.from_numpy(train_data["raw_buckets"]).to(device=device, dtype=torch.int64) if need_rb else None
    rl_gpu = torch.from_numpy(train_data["raw_lengths"]).to(device=device, dtype=torch.int32) if need_rb else None

    # Pre-upload validation panel tensors to GPU once (<5 MB) for zero-overhead per-epoch validation
    val_gpu: Dict[str, Optional[torch.Tensor]] = {
        "seq": torch.from_numpy(val_tensors["seq"]).long().to(device),
        "group_positions": torch.from_numpy(val_tensors["group_positions"]).long().to(device),
        "num_tokens": torch.from_numpy(val_tensors["num_tokens"]).long().to(device),
        "targets": torch.from_numpy(val_tensors["targets"]).long().to(device),
        "seen_mask": torch.from_numpy(val_tensors["seen_mask"]).long().to(device),
        "token_offsets": torch.from_numpy(val_tensors["token_offsets"]).long().to(device) if need_time else None,
        "token_scales": torch.from_numpy(val_tensors["token_scales"]).long().to(device) if need_time else None,
    }

    model = build_model(
        backbone=backbone,
        num_items=bundle.num_items,
        pooling_mode=pooling_mode,
        max_len=max_len,
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_blocks=num_blocks,
        dropout=dropout,
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters())

    try:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, fused=(device.type == "cuda"))
    except (TypeError, RuntimeError):
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    perm_gen = torch.Generator(device=device).manual_seed(seed)
    aug_gen = torch.Generator(device=device).manual_seed(seed + 100003)

    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": dataset_tag,
        "dataset_name": bundle.dataset_name,
        "backbone": backbone,
        "pooling_mode": pooling_mode,
        "seed": seed,
        "num_items": bundle.num_items,
        "num_params": num_params,
        "train_positions": int(seq_gpu.size(0)),
        "train_positions_all": int(train_data["train_positions_all"]),
        "train_positions_available": int(train_data["train_positions_available"]),
        "strict_cross_bucket_train": bool(strict_cross_bucket_train),
        "train_shuffle_buckets": bool(train_shuffle_buckets),
        "whole_bucket_trunc": bool(whole_bucket_trunc),
        "allow_tf32": bool(allow_tf32),
        "time_grain": int(time_grain),
        "hyperparameters": {
            "max_len": int(max_len),
            "hidden_size": hidden_size,
            "num_heads": num_heads,
            "num_blocks": num_blocks,
            "dropout": dropout,
            "batch_size": batch_size,
            "eval_batch_size": eval_batch_size,
            "lr": lr,
            "min_epochs": min_epochs,
            "patience": patience,
            "max_epochs": max_epochs,
            "grad_clip": 5.0,
        },
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "prep_seconds": prep_seconds,
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    _write_json_atomic(output_dir / "config.json", config)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    n_train = int(seq_gpu.size(0))
    actual_max_epochs = 2 if smoke_mode else max_epochs
    actual_min_epochs = 1 if smoke_mode else min_epochs

    best_val_ndcg = -math.inf
    best_epoch = 0
    bad_epochs = 0
    ckpt_path = output_dir / "best_model.pt"

    log_fields = [
        "epoch",
        "train_loss",
        "cl_loss",
        "val_ndcg10",
        "val_hr10",
        "val_hr20",
        "val_recall50",
        "val_mrr",
        "val_mrr10",
        "val_mean_rank",
        "epoch_seconds",
        "best_epoch",
        "bad_epochs",
    ]
    train_start = time.perf_counter()

    with (output_dir / "training_log.csv").open("w", encoding="utf-8", newline="") as log_f:
        writer = csv.DictWriter(log_f, fieldnames=log_fields)
        writer.writeheader()

        for epoch in range(1, actual_max_epochs + 1):
            ep_t0 = time.perf_counter()
            model.train()
            order = torch.randperm(n_train, generator=perm_gen, device=device)
            # Permute compact GPU tensors once per epoch -> O(1) contiguous slices in batch loop!
            ep_seq = seq_gpu[order]
            ep_grp = grp_gpu[order]
            ep_nt = nt_gpu[order]
            ep_tgt = tgt_gpu[order]
            ep_off = off_gpu[order] if need_time else None
            ep_scl = scl_gpu[order] if need_time else None
            ep_rb = rb_gpu[order] if need_rb else None
            ep_rl = rl_gpu[order] if need_rb else None

            # Accumulate losses on GPU to avoid per-batch GPU->CPU pipeline stalls!
            loss_sum_gpu = torch.zeros((), dtype=torch.float64, device=device)
            cl_sum_gpu = torch.zeros((), dtype=torch.float64, device=device)
            seen_samples = 0

            for start in range(0, n_train, batch_size):
                end = min(start + batch_size, n_train)
                bs = end - start
                b_seq = ep_seq[start:end].long()
                b_grp = ep_grp[start:end].long()
                b_nt = ep_nt[start:end].long()
                b_tgt = ep_tgt[start:end]
                if train_shuffle_buckets:
                    b_seq = _shuffle_tied_buckets_gpu(b_seq, ep_rb[start:end], ep_rl[start:end].long(), aug_gen)

                b_tm = None
                if need_time:
                    b_tm = build_time_matrix_gpu(ep_off[start:end].long(), ep_scl[start:end].long(), b_nt)

                optimizer.zero_grad(set_to_none=True)
                if is_reasoning:
                    ce_loss, pl_loss, c_loss = model.prl_training_losses(
                        b_seq, b_grp, b_nt, b_tgt, epoch=epoch, rng_gen=aug_gen
                    )
                    loss = ce_loss + model.pl_weight * pl_loss + model.cl_weight * c_loss
                    cl_sum_gpu = cl_sum_gpu + (pl_loss.detach().double() + c_loss.detach().double()) * bs
                else:
                    scores = model.score_all(b_seq, b_grp, b_nt, b_tm)
                    ce_loss = F.cross_entropy(scores[:, 1:], b_tgt - 1)

                    if is_cl:
                        b_rb = ep_rb[start:end]
                        b_rl = ep_rl[start:end].long()
                        s1, g1, nt1 = _ticoserec_augment_batch(
                            b_seq, b_rb, b_rl, model.mask_token_id, pooling_mode, aug_gen
                        )
                        s2, g2, nt2 = _ticoserec_augment_batch(
                            b_seq, b_rb, b_rl, model.mask_token_id, pooling_mode, aug_gen
                        )
                        # Batch both views [2B, L] into a single GPU forward pass (halves kernel launches)
                        z12 = model.encode(
                            torch.cat([s1, s2], dim=0),
                            torch.cat([g1, g2], dim=0),
                            torch.cat([nt1, nt2], dim=0),
                        )
                        z1, z2 = z12.chunk(2, dim=0)
                        c_loss = model.contrastive_loss(z1, z2)
                        loss = ce_loss + model.cl_weight * c_loss
                        cl_sum_gpu = cl_sum_gpu + c_loss.detach().double() * bs
                    else:
                        loss = ce_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

                loss_sum_gpu = loss_sum_gpu + ce_loss.detach().double() * bs
                seen_samples += bs

            del ep_seq, ep_grp, ep_nt, ep_tgt, ep_off, ep_scl, ep_rb, ep_rl

            loss_sum = float(loss_sum_gpu.item())
            cl_sum = float(cl_sum_gpu.item())
            if not math.isfinite(loss_sum) or not math.isfinite(cl_sum):
                raise RuntimeError(f"Nonfinite training loss at epoch {epoch}")

            val_metrics = evaluate_val_fast(
                model,
                val_gpu,
                eval_batch_size=eval_batch_size,
                need_time_features=need_time,
            )

            if val_metrics["ndcg10"] > best_val_ndcg:
                best_val_ndcg = val_metrics["ndcg10"]
                best_epoch = epoch
                bad_epochs = 0
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "epoch": epoch,
                        "seed": seed,
                        "backbone": backbone,
                        "pooling_mode": pooling_mode,
                        "dataset": dataset_tag,
                        "val_ndcg10": best_val_ndcg,
                    },
                    ckpt_path,
                )
            else:
                bad_epochs += 1

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ep_sec = time.perf_counter() - ep_t0

            row = {
                "epoch": epoch,
                "train_loss": loss_sum / seen_samples,
                "cl_loss": cl_sum / seen_samples,
                "val_ndcg10": val_metrics["ndcg10"],
                "val_hr10": val_metrics["hr10"],
                "val_hr20": val_metrics["hr20"],
                "val_recall50": val_metrics["recall50"],
                "val_mrr": val_metrics["mrr"],
                "val_mrr10": val_metrics["mrr10"],
                "val_mean_rank": val_metrics["mean_rank"],
                "epoch_seconds": ep_sec,
                "best_epoch": best_epoch,
                "bad_epochs": bad_epochs,
            }
            writer.writerow(row)
            log_f.flush()

            if epoch == 1 or epoch % 10 == 0 or (epoch >= actual_min_epochs and bad_epochs >= patience):
                print(
                    f"[{dataset_tag}|{backbone}|{pooling_mode}|s{seed}] "
                    f"ep={epoch:03d} loss={row['train_loss']:.4f} "
                    f"val_ndcg10={row['val_ndcg10']:.5f} best={best_val_ndcg:.5f}@{best_epoch} "
                    f"bad={bad_epochs}/{patience} ({ep_sec:.1f}s)",
                    flush=True,
                )

            if epoch >= actual_min_epochs and bad_epochs >= patience:
                break

    total_train_seconds = time.perf_counter() - train_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    # Restore best validation checkpoint & verify exact reproduction
    saved = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    repro_val, _ = evaluate_panel(
        model,
        bundle.panels["validation"],
        val_tensors,
        bundle.idx_to_raw,
        device,
        eval_batch_size=eval_batch_size,
        need_time_features=need_time,
    )
    if abs(repro_val["ndcg10"] - best_val_ndcg) > 1e-10:
        raise RuntimeError(
            f"Best validation checkpoint reproduction drift: {repro_val['ndcg10']} vs {best_val_ndcg}"
        )

    # Evaluate canonical test + Last-Bucket 5-perm + All-Bucket 5-perm
    panel_metrics: Dict[str, dict] = {}
    panel_preds: Dict[str, List[dict]] = {}
    for name in eval_panels:
        m, preds = evaluate_panel(
            model,
            bundle.panels[name],
            panel_tensors[name],
            bundle.idx_to_raw,
            device,
            eval_batch_size=eval_batch_size,
            need_time_features=need_time,
        )
        panel_metrics[name] = m
        panel_preds[name] = preds
        if name == "original" or save_all_perm_csvs:
            _write_predictions_csv(output_dir / f"predictions_{name}.csv", preds)

    # Compute structured population summaries
    n_test = len(bundle.panels["original"])
    all_idx = list(range(n_test))
    lb_aff_idx = [i for i, f in enumerate(bundle.last_bucket_affected) if f]
    ab_aff_idx = [i for i, f in enumerate(bundle.all_bucket_affected) if f]
    ab_only_early_idx = [i for i, f in enumerate(bundle.ab_only_early_affected) if f]
    warm_idx = [i for i, f in enumerate(bundle.warm_mask) if f]
    cold_idx = [i for i, f in enumerate(bundle.warm_mask) if not f]
    warm_lb_aff_idx = [
        i for i in range(n_test) if bundle.warm_mask[i] and bundle.last_bucket_affected[i]
    ]
    pooled_idx = [i for i, r in enumerate(bundle.panels["original"]) if r["last_bucket_size"] >= 2]
    singleton_idx = [i for i, r in enumerate(bundle.panels["original"]) if r["last_bucket_size"] == 1]

    orig_ranks = [p["rank"] for p in panel_preds["original"]]
    populations_accuracy = {
        "complete": metrics_from_ranks(orig_ranks),
        "last_bucket_affected": metrics_from_ranks([orig_ranks[i] for i in lb_aff_idx]),
        "all_bucket_affected": metrics_from_ranks([orig_ranks[i] for i in ab_aff_idx]),
        "warm": metrics_from_ranks([orig_ranks[i] for i in warm_idx]),
        "cold": metrics_from_ranks([orig_ranks[i] for i in cold_idx]),
        "warm_last_bucket_affected": metrics_from_ranks([orig_ranks[i] for i in warm_lb_aff_idx]),
        "pooled_last_bucket": metrics_from_ranks([orig_ranks[i] for i in pooled_idx]),
        "singleton_last_bucket": metrics_from_ranks([orig_ranks[i] for i in singleton_idx]),
    }

    lb_five = [panel_preds[f"perm_seed{ps}"] for ps in PERMUTATION_SEEDS]
    ab_five = [panel_preds[f"allbucket_seed{ps}"] for ps in PERMUTATION_SEEDS]

    # M2 diagnostic: reference (source-row) accuracy vs mean random-permutation accuracy
    perm_complete_ndcgs = [metrics_from_ranks([p["rank"] for p in ps_preds])["ndcg10"] for ps_preds in lb_five]
    perm_aff_ndcgs = [
        metrics_from_ranks([ps_preds[i]["rank"] for i in lb_aff_idx])["ndcg10"] for ps_preds in lb_five
    ]
    ab_perm_complete_ndcgs = [metrics_from_ranks([p["rank"] for p in ps_preds])["ndcg10"] for ps_preds in ab_five]
    ref_vs_perm_audit = {
        "complete_ref_ndcg10": populations_accuracy["complete"]["ndcg10"],
        "complete_lb5perm_mean_ndcg10": float(np.mean(perm_complete_ndcgs)),
        "complete_ab5perm_mean_ndcg10": float(np.mean(ab_perm_complete_ndcgs)),
        "complete_delta_ref_minus_lbperm_e3": (populations_accuracy["complete"]["ndcg10"] - float(np.mean(perm_complete_ndcgs))) * 1000.0,
        "affected_ref_ndcg10": populations_accuracy["last_bucket_affected"]["ndcg10"],
        "affected_lb5perm_mean_ndcg10": float(np.mean(perm_aff_ndcgs)),
        "affected_delta_ref_minus_lbperm_e3": (populations_accuracy["last_bucket_affected"]["ndcg10"] - float(np.mean(perm_aff_ndcgs))) * 1000.0,
    }

    stability_report = {
        "last_bucket_5perm": {
            "complete": stability_summary(lb_five, all_idx),
            "affected": stability_summary(lb_five, lb_aff_idx),
            "warm_affected": stability_summary(lb_five, warm_lb_aff_idx),
            "by_last_bucket_size": bucket_stratified_stability(lb_five, bundle.panels["original"]),
        },
        "all_bucket_5perm": {
            "complete": stability_summary(ab_five, all_idx),
            "last_bucket_affected": stability_summary(ab_five, lb_aff_idx),
            "all_bucket_affected": stability_summary(ab_five, ab_aff_idx),
            "ab_only_early_affected": stability_summary(ab_five, ab_only_early_idx),
        },
    }

    # Exact invariance mathematical assertions!
    if is_local_invariant_mode(pooling_mode):
        ov = stability_report["last_bucket_5perm"]["affected"]["overlap10"]
        hf = stability_report["last_bucket_5perm"]["affected"]["hitflip"]
        if abs(ov - 1.0) > 1e-12 or abs(hf - 0.0) > 1e-12:
            raise RuntimeError(
                f"Local invariance violated for {pooling_mode}! overlap={ov}, hitflip={hf}"
            )
    if is_global_invariant_mode(pooling_mode):
        for scope in ("last_bucket_5perm", "all_bucket_5perm"):
            ov = stability_report[scope]["complete"]["overlap10"]
            hf = stability_report[scope]["complete"]["hitflip"]
            if abs(ov - 1.0) > 1e-12 or abs(hf - 0.0) > 1e-12:
                raise RuntimeError(
                    f"Global invariance violated for {pooling_mode} in {scope}! overlap={ov}, hitflip={hf}"
                )

    summary = {
        "status": "COMPLETED",
        "dataset": dataset_tag,
        "backbone": backbone,
        "pooling_mode": pooling_mode,
        "seed": seed,
        "max_len": int(max_len),
        "hidden_size": int(hidden_size),
        "dropout": float(dropout),
        "lr": float(lr),
        "strict_cross_bucket_train": bool(strict_cross_bucket_train),
        "train_shuffle_buckets": bool(train_shuffle_buckets),
        "whole_bucket_trunc": bool(whole_bucket_trunc),
        "n_boundary_buckets_dropped_test": int(bundle.n_boundary_buckets_dropped_test),
        "allow_tf32": bool(allow_tf32),
        "time_grain": int(time_grain),
        "train_positions_all": int(train_data["train_positions_all"]),
        "train_positions_used": int(seq_gpu.size(0)),
        "train_positions_retained_frac": float(seq_gpu.size(0)) / max(1, int(train_data["train_positions_all"])),
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "best_validation": repro_val,
        "tie_audit_original": panel_metrics["original"].get("tie_audit", {}),
        "ref_vs_perm_audit": ref_vs_perm_audit,
        "accuracy": populations_accuracy,
        "stability": stability_report,
        "runtime": {
            "prep_seconds": prep_seconds,
            "train_seconds": total_train_seconds,
            "mean_epoch_seconds": total_train_seconds / max(1, epoch),
            "peak_vram_mb": peak_vram_mb,
        },
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    _write_json_atomic(output_dir / "metrics.json", summary)
    _write_json_atomic(output_dir / "COMPLETED.json", {"status": "COMPLETED", "best_epoch": best_epoch})

    print(
        f"DONE [{dataset_tag}|{backbone}|{pooling_mode}|L{max_len}|d{hidden_size}|s{seed}] "
        f"test_ndcg10={populations_accuracy['complete']['ndcg10']*1000:.2f}e-3 "
        f"aff_ndcg10={populations_accuracy['last_bucket_affected']['ndcg10']*1000:.2f}e-3 "
        f"LB_ov={stability_report['last_bucket_5perm']['affected']['overlap10']*100:.1f}% "
        f"AB_ov={stability_report['all_bucket_5perm']['all_bucket_affected']['overlap10']*100:.1f}% "
        f"({total_train_seconds:.1f}s)",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["ml1m", "beauty", "sports", "toys", "onlineretail"])
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--pooling", default="none", choices=list(POOLING_MODES))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-save-perm-csvs", action="store_true")
    parser.add_argument("--strict-cross-bucket-train", action="store_true")
    parser.add_argument("--train-shuffle-buckets", action="store_true")
    parser.add_argument("--whole-bucket-trunc", action="store_true")
    parser.add_argument("--no-tf32", action="store_true")
    parser.add_argument("--time-grain", type=int, default=1)
    args = parser.parse_args()

    run_job(
        dataset_tag=args.dataset,
        backbone=args.backbone,
        pooling_mode=args.pooling,
        seed=args.seed,
        data_root=args.data_root,
        project_root=args.project_root,
        output_dir=args.output_dir,
        max_len=args.max_len,
        hidden_size=args.hidden_size,
        dropout=args.dropout,
        lr=args.lr,
        verify_hashes=not args.skip_hash_check,
        allow_cpu=args.allow_cpu,
        smoke_mode=args.smoke,
        save_all_perm_csvs=not args.no_save_perm_csvs,
        strict_cross_bucket_train=args.strict_cross_bucket_train,
        train_shuffle_buckets=args.train_shuffle_buckets,
        whole_bucket_trunc=args.whole_bucket_trunc,
        allow_tf32=not args.no_tf32,
        time_grain=args.time_grain,
    )


if __name__ == "__main__":
    main()
