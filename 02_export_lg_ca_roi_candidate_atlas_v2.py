#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FA-MIL: five-seed ROI candidate atlas (v2; corrected seed-coverage audit) for:
  LG: GASTRIC_202123317_S001
  CA: GASTRIC_202309420_S001

Purpose
-------
1) Validate five-seed patch coordinates and global evidence.
2) Average global_patch_evidence across seeds at each patch.
3) Export WSI overview, fragment layout, and five-seed mean evidence maps.
4) Export H&E ROI candidates with OpenSDPC:
   - LG: context windows from the two dominant fragments, plus small-fragment
         centroid crops for screening of complete gland architecture.
   - CA: component-by-component screening crops, including both high- and
         low-attention large components. No component is automatically
         labelled tumour or non-tumour.
5) Export 512x512 nested detail crops and coordinator-only CSV/JSON audits.

This is a candidate-screening atlas, NOT a blinded pathology package.
A pathologist must decide whether a crop contains a complete gland, tumour,
or non-tumour tissue. Fragment IDs are computational connected components,
not histological annotations.

No model training, checkpoint, source code, manifest, or WSI is modified.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


TARGETS = {
    "LG": "GASTRIC_202123317_S001",
    "CA": "GASTRIC_202309420_S001",
}
EXPECTED_SEEDS = {1, 10, 42, 123, 2026}


def log(msg):
    print(msg, flush=True)


def load_opensdpc(root: Path):
    # The native library search paths should be set in the shell before Python starts.
    package_root = root / "third_party" / "opensdpc-main"
    if package_root.exists():
        sys.path.insert(0, str(package_root))
    try:
        from opensdpc import OpenSdpc
    except Exception as exc:
        raise RuntimeError(
            "Cannot import opensdpc.OpenSdpc. Activate clam_sdpc and set "
            "PYTHONPATH/LD_LIBRARY_PATH as shown in the run instructions. "
            "Do not replace this with OpenSlide for .sdpc files."
        ) from exc
    return OpenSdpc


def to_rgb(image):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    if image.mode == "RGBA":
        bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
        bg.alpha_composite(image)
        return bg.convert("RGB")
    if image.mode == "LA":
        return image.convert("RGBA").convert("RGB")
    return image.convert("RGB")


def save_overview(slide, out_path: Path, level: int):
    thumb = slide.get_thumbnail(level)
    thumb = to_rgb(thumb)
    thumb.save(out_path, quality=95)
    return thumb


def make_coordinate_maps(df, width, height, thumb, out_dir: Path, slide_id: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sx = thumb.width / float(width)
    sy = thumb.height / float(height)

    # One coordinate per patch; mean evidence has already been averaged over seeds.
    x = df["coord_x"].to_numpy(dtype=float) * sx
    y = df["coord_y"].to_numpy(dtype=float) * sy
    frag = df["fragment_id"].to_numpy(dtype=int)
    evidence = df["mean_global_patch_evidence"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(thumb)
    sc = ax.scatter(x, y, c=frag, s=2.0, cmap="tab20", alpha=0.75, linewidths=0)
    ax.set_xlim(0, thumb.width)
    ax.set_ylim(thumb.height, 0)
    ax.set_title(f"{slide_id} | spatially connected components")
    ax.axis("off")
    cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Fragment ID")
    fig.tight_layout()
    fig.savefig(out_dir / f"{slide_id}_fragment_layout.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(thumb)
    # Log scaling is used only for display; exported CSV retains the raw evidence.
    positive = evidence[evidence > 0]
    vmin = max(float(np.quantile(positive, 0.05)) if len(positive) else 1e-12, 1e-12)
    vmax = max(float(np.quantile(positive, 0.995)) if len(positive) else 1e-8, vmin * 1.01)
    sc = ax.scatter(
        x, y, c=np.clip(evidence, vmin, vmax), s=3.0,
        cmap="inferno", alpha=0.85, linewidths=0, vmin=vmin, vmax=vmax
    )
    ax.set_xlim(0, thumb.width)
    ax.set_ylim(thumb.height, 0)
    ax.set_title(f"{slide_id} | five-seed mean global patch evidence")
    ax.axis("off")
    cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Mean global patch evidence (display clipped at 99.5th percentile)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{slide_id}_five_seed_mean_evidence.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def integral_image(a):
    return np.pad(a.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))


def best_window_origins(
    frag_df: pd.DataFrame,
    width: int,
    height: int,
    roi_size: int,
    patch_size: int,
    n_keep: int = 2,
):
    """Find high-evidence, non-overlapping square windows within one fragment."""
    if frag_df.empty:
        return []

    h_cells = max(1, int(math.ceil(roi_size / patch_size)))
    w_cells = h_cells
    grid_h = int(math.ceil(height / patch_size))
    grid_w = int(math.ceil(width / patch_size))

    grid = np.zeros((grid_h, grid_w), dtype=np.float64)
    counts = np.zeros((grid_h, grid_w), dtype=np.int16)

    gx = np.rint(frag_df["coord_x"].to_numpy(dtype=float) / patch_size).astype(int)
    gy = np.rint(frag_df["coord_y"].to_numpy(dtype=float) / patch_size).astype(int)
    vals = frag_df["mean_global_patch_evidence"].to_numpy(dtype=float)

    valid = (gx >= 0) & (gx < grid_w) & (gy >= 0) & (gy < grid_h)
    np.add.at(grid, (gy[valid], gx[valid]), vals[valid])
    np.add.at(counts, (gy[valid], gx[valid]), 1)

    if grid_h < h_cells or grid_w < w_cells:
        return []

    ii = integral_image(grid)
    ci = integral_image(counts.astype(np.float64))
    scores = ii[h_cells:, w_cells:] - ii[:-h_cells, w_cells:] - ii[h_cells:, :-w_cells] + ii[:-h_cells, :-w_cells]
    n_in = ci[h_cells:, w_cells:] - ci[:-h_cells, w_cells:] - ci[h_cells:, :-w_cells] + ci[:-h_cells, :-w_cells]

    # A crop must be fully inside the WSI and contain at least four patches.
    max_y = max(0, (height - roi_size) // patch_size)
    max_x = max(0, (width - roi_size) // patch_size)
    yy, xx = np.indices(scores.shape)
    valid_mask = (yy <= max_y) & (xx <= max_x) & (n_in >= 4)
    scores = np.where(valid_mask, scores, -np.inf)

    selected = []
    while len(selected) < n_keep and np.isfinite(scores).any():
        flat = int(np.nanargmax(scores))
        iy, ix = np.unravel_index(flat, scores.shape)
        x0, y0 = int(ix * patch_size), int(iy * patch_size)
        selected.append((x0, y0, float(scores[iy, ix]), int(n_in[iy, ix])))

        # Suppress overlapping windows (one-patch margin is not imposed).
        y1 = max(0, iy - h_cells + 1)
        y2 = min(scores.shape[0], iy + h_cells)
        x1 = max(0, ix - w_cells + 1)
        x2 = min(scores.shape[1], ix + w_cells)
        scores[y1:y2, x1:x2] = -np.inf

    return selected


def centroid_origin(frag_df, width, height, roi_size, patch_size):
    cx = float(frag_df["coord_x"].median()) + patch_size / 2.0
    cy = float(frag_df["coord_y"].median()) + patch_size / 2.0
    x0 = int(round((cx - roi_size / 2.0) / patch_size) * patch_size)
    y0 = int(round((cy - roi_size / 2.0) / patch_size) * patch_size)
    x0 = max(0, min(x0, max(0, width - roi_size)))
    y0 = max(0, min(y0, max(0, height - roi_size)))
    x0 = (x0 // patch_size) * patch_size
    y0 = (y0 // patch_size) * patch_size
    return x0, y0


def crop_image(slide, x0, y0, size):
    region = slide.read_region((int(x0), int(y0)), 0, (int(size), int(size)))
    return to_rgb(region)


def save_roi_pair(slide, slide_id, label, frag_id, rank, method, x0, y0,
                  context_size, detail_size, out_dir, meta):
    folder = out_dir / "roi_candidates" / label / f"fragment_{int(frag_id):02d}"
    folder.mkdir(parents=True, exist_ok=True)

    context = crop_image(slide, x0, y0, context_size)
    stem = f"{slide_id}_F{int(frag_id):02d}_{method}_R{rank:02d}"
    context_path = folder / f"{stem}_context_{context_size}px.png"
    context.save(context_path)

    # A nested 512px detail crop, centred within the context crop.
    detail = min(detail_size, context_size)
    off = max(0, (context_size - detail) // 2)
    detail_img = context.crop((off, off, off + detail, off + detail))
    detail_path = folder / f"{stem}_detail_{detail}px.png"
    detail_img.save(detail_path)

    record = dict(meta)
    record.update({
        "label_group": label,
        "slide_id": slide_id,
        "fragment_id": int(frag_id),
        "candidate_rank_within_fragment": int(rank),
        "selection_method": method,
        "level0_x": int(x0),
        "level0_y": int(y0),
        "context_size_px": int(context_size),
        "detail_size_px": int(detail),
        "coordinate_unit": "Level-0 pixels",
        "context_image": str(context_path),
        "detail_image": str(detail_path),
    })
    return record


def make_contact_sheet(records, out_path: Path, thumb_size=(360, 360)):
    if not records:
        return
    font = ImageFont.load_default()
    cols = 3
    rows = int(math.ceil(len(records) / cols))
    cell_w, cell_h = thumb_size[0] + 24, thumb_size[1] + 70
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)

    for i, rec in enumerate(records):
        img_path = Path(rec["context_image"])
        img = Image.open(img_path).convert("RGB")
        img.thumbnail(thumb_size)
        x = (i % cols) * cell_w + 12
        y = (i // cols) * cell_h + 8
        sheet.paste(img, (x + (thumb_size[0] - img.width) // 2, y))
        text = (
            f"{rec['label_group']} | F{rec['fragment_id']:02d} | "
            f"{rec['selection_method']}\n"
            f"n={rec['n_patches']}  mean beta={rec['mean_fragment_attention']:.4f}\n"
            f"x={rec['level0_x']} y={rec['level0_y']} size={rec['context_size_px']}"
        )
        draw.multiline_text((x, y + thumb_size[1] + 8), text, fill="black", font=font, spacing=3)

    sheet.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=Path("related_table/mil_manifest.csv"))
    ap.add_argument("--patch-attention-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--patch-size", type=int, default=256)
    ap.add_argument("--lg-context-size", type=int, default=1536)
    ap.add_argument("--ca-context-size", type=int, default=1024)
    ap.add_argument("--detail-size", type=int, default=512)
    ap.add_argument("--lg-top-windows-per-major-fragment", type=int, default=2)
    ap.add_argument("--overview-level", type=int, default=4)
    args = ap.parse_args()

    root = args.root.resolve()
    manifest_path = args.manifest if args.manifest.is_absolute() else root / args.manifest
    patch_csv = args.patch_attention_csv if args.patch_attention_csv.is_absolute() else root / args.patch_attention_csv
    out = args.out if args.out.is_absolute() else root / args.out
    out.mkdir(parents=True, exist_ok=True)

    for p in [manifest_path, patch_csv]:
        if not p.is_file():
            raise FileNotFoundError(p)

    manifest = pd.read_csv(manifest_path, low_memory=False)
    required_manifest = {"slide_id", "label", "split", "path", "patch_count"}
    if not required_manifest.issubset(manifest.columns):
        raise ValueError(f"Manifest missing columns: {sorted(required_manifest - set(manifest.columns))}")

    patch = pd.read_csv(patch_csv, low_memory=False)
    required_patch = {
        "slide_id", "case_id", "seed", "true_class", "predicted_class",
        "patch_index", "coord_x", "coord_y", "fragment_id",
        "patch_attention_within_fragment", "fragment_attention", "global_patch_evidence",
    }
    if not required_patch.issubset(patch.columns):
        raise ValueError(f"Patch CSV missing columns: {sorted(required_patch - set(patch.columns))}")

    OpenSdpc = load_opensdpc(root)
    all_records = []
    report = {
        "purpose": "Five-seed LG/CA ROI candidate screening atlas",
        "targets": TARGETS,
        "expected_seeds": sorted(EXPECTED_SEEDS),
        "coordinate_unit": "Level-0 pixels",
        "patch_size_level0_px": args.patch_size,
        "detail_size_px": args.detail_size,
        "warnings": [
            "Fragment IDs are computational connected components, not histological labels.",
            "Attention is not equivalent to a pathological diagnosis.",
            "Candidate crops require pathologist review; this is not a blinded package.",
            "No MPP or physical magnification is inferred."
        ],
        "slides": {},
    }

    for label, slide_id in TARGETS.items():
        log(f"\n========== {label}: {slide_id} ==========")
        m = manifest.loc[manifest.slide_id.astype(str) == slide_id]
        if len(m) != 1:
            raise ValueError(f"Expected exactly one manifest row for {slide_id}, found {len(m)}")
        mr = m.iloc[0]
        wsi_path = Path(str(mr["path"]))
        if not wsi_path.is_file():
            raise FileNotFoundError(f"WSI not readable at manifest path: {wsi_path}")

        d = patch.loc[patch.slide_id.astype(str) == slide_id].copy()
        if d.empty:
            raise ValueError(f"No patch attention rows for {slide_id}")
        seeds = set(pd.to_numeric(d.seed, errors="raise").astype(int).unique().tolist())
        if seeds != EXPECTED_SEEDS:
            raise ValueError(f"{slide_id}: expected seeds {sorted(EXPECTED_SEEDS)}, found {sorted(seeds)}")

        d["seed"] = pd.to_numeric(d["seed"], errors="raise").astype(int)
        d["patch_index"] = pd.to_numeric(d["patch_index"], errors="raise").astype(int)
        d["coord_x"] = pd.to_numeric(d["coord_x"], errors="raise").astype(int)
        d["coord_y"] = pd.to_numeric(d["coord_y"], errors="raise").astype(int)
        d["fragment_id"] = pd.to_numeric(d["fragment_id"], errors="raise").astype(int)

        # Each patch must appear once per seed and keep the same coordinate and fragment assignment.
        per_seed_counts = d.groupby("seed").size().to_dict()
        expected_patch_count = int(mr["patch_count"])
        if any(v != expected_patch_count for v in per_seed_counts.values()):
            raise ValueError(f"{slide_id}: per-seed patch rows {per_seed_counts} do not match manifest patch_count={expected_patch_count}")
        if d.duplicated(["seed", "patch_index"]).any():
            raise ValueError(f"{slide_id}: duplicate (seed, patch_index) rows")
        coord_check = d.groupby("patch_index").agg(
            nx=("coord_x", "nunique"),
            ny=("coord_y", "nunique"),
            nf=("fragment_id", "nunique"),
            ns=("seed", "nunique"),
        )

        # Coordinates and connected-component membership must be invariant
        # across seeds (nunique == 1), whereas seed coverage must equal five
        # (nunique == len(EXPECTED_SEEDS)). The previous version incorrectly
        # required ns == 1 and therefore rejected valid five-seed records.
        bad_assignment = coord_check.loc[
            (coord_check["nx"] != 1)
            | (coord_check["ny"] != 1)
            | (coord_check["nf"] != 1)
        ]
        bad_seed_coverage = coord_check.loc[
            coord_check["ns"] != len(EXPECTED_SEEDS)
        ]

        if not bad_assignment.empty:
            raise ValueError(
                f"{slide_id}: genuine coordinate/fragment mismatch across seeds; "
                f"affected patch_index count={len(bad_assignment)}; "
                f"examples={bad_assignment.head(10).to_dict('index')}"
            )
        if not bad_seed_coverage.empty:
            raise ValueError(
                f"{slide_id}: incomplete seed coverage; "
                f"affected patch_index count={len(bad_seed_coverage)}; "
                f"expected {len(EXPECTED_SEEDS)} seeds per patch; "
                f"examples={bad_seed_coverage.head(10).to_dict('index')}"
            )

        sums = d.groupby("seed")["global_patch_evidence"].sum()
        if not np.allclose(sums.to_numpy(dtype=float), 1.0, atol=2e-5):
            raise ValueError(f"{slide_id}: global_patch_evidence does not sum to 1 per seed: {sums.to_dict()}")

        # Confirm global evidence = within-fragment patch attention * fragment attention.
        product_error = (
            d["global_patch_evidence"].to_numpy(dtype=float)
            - d["patch_attention_within_fragment"].to_numpy(dtype=float)
            * d["fragment_attention"].to_numpy(dtype=float)
        )
        max_product_error = float(np.max(np.abs(product_error)))
        if max_product_error > 2e-5:
            raise ValueError(f"{slide_id}: global evidence != alpha*beta; max error={max_product_error}")

        # Average patch evidence across five seeds; coordinates and fragment IDs are frozen.
        patch_mean = d.groupby(
            ["patch_index", "coord_x", "coord_y", "fragment_id"], as_index=False
        ).agg(
            mean_global_patch_evidence=("global_patch_evidence", "mean"),
            sd_global_patch_evidence=("global_patch_evidence", "std"),
            mean_patch_attention_alpha=("patch_attention_within_fragment", "mean"),
            mean_fragment_attention_beta=("fragment_attention", "mean"),
        )
        patch_mean["label_group"] = label
        patch_mean["slide_id"] = slide_id

        # Per-fragment five-seed statistics.
        per_seed_frag = d.groupby(["seed", "fragment_id"]).agg(
            n_patches=("patch_index", "nunique"),
            beta=("fragment_attention", "first"),
            alpha_sum=("patch_attention_within_fragment", "sum"),
            evidence_sum=("global_patch_evidence", "sum"),
        ).reset_index()
        frag_stats = per_seed_frag.groupby("fragment_id").agg(
            n_patches=("n_patches", "mean"),
            n_patches_seed_sd=("n_patches", "std"),
            mean_fragment_attention=("beta", "mean"),
            sd_fragment_attention=("beta", "std"),
            mean_alpha_sum=("alpha_sum", "mean"),
            mean_global_evidence_sum=("evidence_sum", "mean"),
        ).reset_index()
        frag_stats["patch_fraction"] = frag_stats["n_patches"] / expected_patch_count

        coords_stats = patch_mean.groupby("fragment_id").agg(
            centroid_x=("coord_x", "median"),
            centroid_y=("coord_y", "median"),
            min_x=("coord_x", "min"), max_x=("coord_x", "max"),
            min_y=("coord_y", "min"), max_y=("coord_y", "max"),
        ).reset_index()
        frag_stats = frag_stats.merge(coords_stats, on="fragment_id", how="left")
        frag_stats["slide_id"] = slide_id
        frag_stats["label_group"] = label
        frag_stats["attention_rank_mean"] = frag_stats["mean_fragment_attention"].rank(
            ascending=False, method="min"
        ).astype(int)

        slide = None
        try:
            log(f"Opening with OpenSDPC: {wsi_path}")
            slide = OpenSdpc(str(wsi_path))
            dims = list(slide.level_dimensions)
            width, height = map(int, dims[0])
            overview_level = min(args.overview_level, len(dims) - 1)
            overview_dir = out / "overview"
            overview_dir.mkdir(parents=True, exist_ok=True)
            overview_path = overview_dir / f"{slide_id}_overview_level{overview_level}.png"
            thumb = save_overview(slide, overview_path, overview_level)

            # Export patch-level averaged data and coordinate maps.
            patch_out = out / "patch_level_mean_attention"
            patch_out.mkdir(parents=True, exist_ok=True)
            patch_mean_path = patch_out / f"{slide_id}_five_seed_patch_mean.csv"
            patch_mean.to_csv(patch_mean_path, index=False)
            frag_stats.to_csv(patch_out / f"{slide_id}_fragment_summary.csv", index=False)
            make_coordinate_maps(patch_mean, width, height, thumb, overview_dir, slide_id)

            # Candidate ROIs.
            candidates = []
            if label == "LG":
                # Two dominant fragments contain nearly all patches; export two
                # evidence windows per dominant fragment plus centroid context.
                major_ids = frag_stats.loc[
                    frag_stats.n_patches >= 1000, "fragment_id"
                ].astype(int).tolist()
                for fid in major_ids:
                    fg = patch_mean.loc[patch_mean.fragment_id == fid].copy()
                    fs = frag_stats.loc[frag_stats.fragment_id == fid].iloc[0]
                    size = args.lg_context_size
                    windows = best_window_origins(
                        fg, width, height, size, args.patch_size,
                        n_keep=args.lg_top_windows_per_major_fragment
                    )
                    rank = 1
                    for x0, y0, score, n_in in windows:
                        meta = {
                            "n_patches": int(fs.n_patches),
                            "patch_fraction": float(fs.patch_fraction),
                            "mean_fragment_attention": float(fs.mean_fragment_attention),
                            "sd_fragment_attention": float(fs.sd_fragment_attention),
                            "local_window_mean_global_evidence_sum": float(score),
                            "patches_in_window": int(n_in),
                        }
                        candidates.append(save_roi_pair(
                            slide, slide_id, label, fid, rank, "mean_evidence_window",
                            x0, y0, size, args.detail_size, out, meta
                        ))
                        rank += 1

                    # Also include a geometrical-centroid crop when it is not
                    # substantially overlapping the evidence windows.
                    cx, cy = centroid_origin(fg, width, height, size, args.patch_size)
                    overlaps = any(
                        abs(cx - wx) < size and abs(cy - wy) < size
                        for wx, wy, _, _ in windows
                    )
                    if not overlaps:
                        meta = {
                            "n_patches": int(fs.n_patches),
                            "patch_fraction": float(fs.patch_fraction),
                            "mean_fragment_attention": float(fs.mean_fragment_attention),
                            "sd_fragment_attention": float(fs.sd_fragment_attention),
                            "local_window_mean_global_evidence_sum": np.nan,
                            "patches_in_window": int(len(fg)),
                        }
                        candidates.append(save_roi_pair(
                            slide, slide_id, label, fid, rank, "fragment_centroid",
                            cx, cy, size, args.detail_size, out, meta
                        ))
                        rank += 1

                # Keep smaller fragments in the screening set; they may contain
                # diagnostically useful tissue even when their attention mass is low.
                minor = frag_stats.loc[
                    (frag_stats.n_patches < 1000) & (frag_stats.n_patches >= 12),
                    "fragment_id"
                ].astype(int).tolist()
                for fid in minor:
                    fg = patch_mean.loc[patch_mean.fragment_id == fid].copy()
                    fs = frag_stats.loc[frag_stats.fragment_id == fid].iloc[0]
                    size = 512 if int(fs.n_patches) < 40 else 1024
                    x0, y0 = centroid_origin(fg, width, height, size, args.patch_size)
                    meta = {
                        "n_patches": int(fs.n_patches),
                        "patch_fraction": float(fs.patch_fraction),
                        "mean_fragment_attention": float(fs.mean_fragment_attention),
                        "sd_fragment_attention": float(fs.sd_fragment_attention),
                        "local_window_mean_global_evidence_sum": np.nan,
                        "patches_in_window": int(len(fg)),
                    }
                    candidates.append(save_roi_pair(
                        slide, slide_id, label, fid, 1, "small_fragment_centroid",
                        x0, y0, size, args.detail_size, out, meta
                    ))

            else:  # CA: screen all components, do not assume which are non-tumour.
                for _, fs in frag_stats.sort_values("fragment_id").iterrows():
                    fid = int(fs.fragment_id)
                    fg = patch_mean.loc[patch_mean.fragment_id == fid].copy()
                    n = int(fs.n_patches)
                    if n >= 1000:
                        size = args.ca_context_size
                        # Candidate A: local region with greatest five-seed mean evidence.
                        windows = best_window_origins(
                            fg, width, height, size, args.patch_size, n_keep=1
                        )
                        if windows:
                            x0, y0, score, n_in = windows[0]
                            meta = {
                                "n_patches": n,
                                "patch_fraction": float(fs.patch_fraction),
                                "mean_fragment_attention": float(fs.mean_fragment_attention),
                                "sd_fragment_attention": float(fs.sd_fragment_attention),
                                "local_window_mean_global_evidence_sum": float(score),
                                "patches_in_window": int(n_in),
                            }
                            candidates.append(save_roi_pair(
                                slide, slide_id, label, fid, 1, "mean_evidence_window",
                                x0, y0, size, args.detail_size, out, meta
                            ))
                        # Candidate B: representative geometric-centroid context.
                        cx, cy = centroid_origin(fg, width, height, size, args.patch_size)
                        meta = {
                            "n_patches": n,
                            "patch_fraction": float(fs.patch_fraction),
                            "mean_fragment_attention": float(fs.mean_fragment_attention),
                            "sd_fragment_attention": float(fs.sd_fragment_attention),
                            "local_window_mean_global_evidence_sum": np.nan,
                            "patches_in_window": int(len(fg)),
                        }
                        candidates.append(save_roi_pair(
                            slide, slide_id, label, fid, 2, "fragment_centroid",
                            cx, cy, size, args.detail_size, out, meta
                        ))
                    elif n >= 100:
                        size = 1024
                        windows = best_window_origins(fg, width, height, size, args.patch_size, n_keep=1)
                        if windows:
                            x0, y0, score, n_in = windows[0]
                            method = "mean_evidence_window"
                        else:
                            x0, y0 = centroid_origin(fg, width, height, size, args.patch_size)
                            score, n_in, method = np.nan, len(fg), "fragment_centroid"
                        meta = {
                            "n_patches": n,
                            "patch_fraction": float(fs.patch_fraction),
                            "mean_fragment_attention": float(fs.mean_fragment_attention),
                            "sd_fragment_attention": float(fs.sd_fragment_attention),
                            "local_window_mean_global_evidence_sum": float(score) if np.isfinite(score) else np.nan,
                            "patches_in_window": int(n_in),
                        }
                        candidates.append(save_roi_pair(
                            slide, slide_id, label, fid, 1, method,
                            x0, y0, size, args.detail_size, out, meta
                        ))
                    else:
                        size = 512
                        x0, y0 = centroid_origin(fg, width, height, size, args.patch_size)
                        meta = {
                            "n_patches": n,
                            "patch_fraction": float(fs.patch_fraction),
                            "mean_fragment_attention": float(fs.mean_fragment_attention),
                            "sd_fragment_attention": float(fs.sd_fragment_attention),
                            "local_window_mean_global_evidence_sum": np.nan,
                            "patches_in_window": int(len(fg)),
                        }
                        candidates.append(save_roi_pair(
                            slide, slide_id, label, fid, 1, "small_fragment_centroid",
                            x0, y0, size, args.detail_size, out, meta
                        ))

            all_records.extend(candidates)
            make_contact_sheet(
                candidates,
                out / "overview" / f"{slide_id}_ROI_candidate_contact_sheet.png"
            )

            report["slides"][slide_id] = {
                "label_group": label,
                "manifest_path": str(wsi_path),
                "patch_count_manifest": expected_patch_count,
                "patch_count_per_seed": {str(k): int(v) for k, v in per_seed_counts.items()},
                "fragment_count": int(frag_stats.shape[0]),
                "level0_dimensions": [width, height],
                "level_dimensions": [[int(x), int(y)] for x, y in dims],
                "overview_level": int(overview_level),
                "overview_image": str(overview_path),
                "max_abs_global_evidence_minus_alpha_beta": max_product_error,
                "global_evidence_sum_per_seed": {str(k): float(v) for k, v in sums.items()},
                "candidate_roi_count": len(candidates),
                "candidate_roi_index_rows": candidates,
            }
            log(
                f"PASS {slide_id}: {expected_patch_count} patches x 5 seeds; "
                f"{frag_stats.shape[0]} fragments; {len(candidates)} ROI candidates"
            )

        finally:
            if slide is not None and hasattr(slide, "close"):
                try:
                    slide.close()
                except Exception:
                    pass

    if all_records:
        pd.DataFrame(all_records).to_csv(out / "roi_candidate_index.csv", index=False)
    report["candidate_roi_count_total"] = len(all_records)
    (out / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    readme = [
        "FA-MIL LG/CA ROI candidate atlas",
        "",
        "This is a coordinator-facing candidate atlas, not a blinded pathology package.",
        "Fragment IDs are computational spatial components, not histological labels.",
        "Attention scores are model evidence weights, not pathological diagnoses.",
        "All coordinates are Level-0 pixel coordinates. No MPP or physical magnification is inferred.",
        "",
        "Priority review:",
        "1) LG: inspect the large context crops from fragments 0 and 2 for a complete gland architecture.",
        "2) CA: inspect all fragment crops. In particular, compare high-attention components (0, 5, 10, 11)",
        "   with low-attention large components (1, 3, 12, 13). Do not label any component non-tumour",
        "   until a pathologist confirms its histology.",
        "",
        "Each context crop has a nested 512px detail crop. Review the context first, then the detail.",
        "Do not use this coordinator-facing folder as a blinded review package without anonymization.",
    ]
    (out / "README_ROI_candidate_atlas.txt").write_text("\n".join(readme), encoding="utf-8")

    log("\nPASS: ROI candidate atlas exported.")
    log(f"Output: {out}")
    log("No model/checkpoint/source-code/manifest/WSI data were modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"FATAL: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise
