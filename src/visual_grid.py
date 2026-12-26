"""Reusable visual grid arrangement generator for Beyond the Labels.

Supports three core arrangements (plus 2-D embedding grid assignment):
  1. 'original'      - Dataset raster order (sorted by metadata.csv / image_id)
  2. 'random'        - Reproducibly shuffled order (seeded RNG)
  3. 'similarity_nn' - Greedy nearest-neighbour cosine chain from a query image
  4. 'similarity_2d' - Optimal 2-D grid assignment from PCA-2 / UMAP-2 coordinates

All functions work purely on saved feature arrays and metadata indices.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from src.similarity import cosine_similarity_to_all

ArrangementKey = Literal["original", "random", "similarity_nn", "similarity_2d"]


def select_balanced_sample(
    metadata_df: pd.DataFrame,
    total_n: int = 100,
    allowed_categories: List[str] | None = None,
    random_seed: int = 42,
) -> np.ndarray:
    """Select a reproducible, category-balanced subset of row indices."""
    if allowed_categories:
        pool_df = metadata_df[metadata_df["category"].isin(allowed_categories)]
    else:
        pool_df = metadata_df

    categories = sorted(pool_df["category"].unique())
    if not categories:
        raise ValueError("No images match the requested category filter.")

    base = total_n // len(categories)
    rem = total_n % len(categories)
    chosen: List[int] = []
    rng = np.random.default_rng(random_seed)

    for ci, cat in enumerate(categories):
        cat_idx = pool_df.index[pool_df["category"] == cat].to_numpy()
        take = min(base + (1 if ci < rem else 0), len(cat_idx))
        if take > 0:
            chosen.extend(rng.choice(cat_idx, size=take, replace=False).tolist())

    # If filtering left fewer than total_n due to small category, fill from remainder
    if len(chosen) < min(total_n, len(pool_df)):
        remaining = np.setdiff1d(pool_df.index.to_numpy(), np.array(chosen, dtype=int))
        extra = rng.choice(remaining, size=min(total_n - len(chosen), len(remaining)), replace=False)
        chosen.extend(extra.tolist())

    return np.sort(np.array(chosen, dtype=int))


def arrange_indices(
    subset_indices: np.ndarray,
    method: ArrangementKey,
    features_normed: np.ndarray,
    coords_2d: np.ndarray | None = None,
    query_row_index: int | None = None,
    random_seed: int = 42,
) -> np.ndarray:
    """Return subset_indices reordered into a grid sequence of the same length."""
    idx = np.array(subset_indices, dtype=int)
    n = len(idx)
    if n <= 1:
        return idx

    if method == "original":
        return np.sort(idx)

    if method == "random":
        rng = np.random.default_rng(random_seed)
        return rng.permutation(idx)

    if method == "similarity_nn":
        # Greedy nearest-neighbour chain in cosine space
        X = features_normed[idx]
        sim_mat = X @ X.T
        np.fill_diagonal(sim_mat, -np.inf)

        if query_row_index is not None and query_row_index in idx:
            start_pos = int(np.where(idx == query_row_index)[0][0])
        else:
            start_pos = 0

        visited = np.zeros(n, dtype=bool)
        order = [start_pos]
        visited[start_pos] = True

        for _ in range(n - 1):
            cur = order[-1]
            row_sims = sim_mat[cur].copy()
            row_sims[visited] = -np.inf
            nxt = int(np.argmax(row_sims))
            order.append(nxt)
            visited[nxt] = True
        return idx[order]

    if method == "similarity_2d":
        if coords_2d is None:
            raise ValueError("coords_2d must be provided when method='similarity_2d'.")
        rows = int(np.floor(np.sqrt(n)))
        cols = int(np.ceil(n / rows))
        if rows * cols != n:
            raise ValueError(
                f"similarity_2d expects a rectangular count; got n={n} (nearest {rows}x{cols}={rows*cols})."
            )
        pts = coords_2d[idx].astype(np.float64)
        # Normalize 2-D coordinates cleanly into [0, 1] x [0, 1]
        p_min = pts.min(axis=0)
        p_span = np.maximum(pts.max(axis=0) - p_min, 1e-8)
        pts_01 = (pts - p_min) / p_span

        # Target regular grid cell centers in [0, 1] x [0, 1]
        gy, gx = np.meshgrid(
            np.linspace(0.0, 1.0, rows),
            np.linspace(0.0, 1.0, cols),
            indexing="ij",
        )
        grid_pts = np.column_stack([gx.ravel(), gy.ravel()])

        # Optimal 1-to-1 assignment minimizing total squared Euclidean displacement
        cost = np.sum((grid_pts[:, None, :] - pts_01[None, :, :]) ** 2, axis=2)
        _, col_ind = linear_sum_assignment(cost)
        return idx[col_ind]

    raise ValueError(f"Unknown arrangement method: {method!r}")


def compute_grid_smoothness(
    ordered_indices: np.ndarray,
    rows: int,
    cols: int,
    features_normed: np.ndarray,
    metadata_df: pd.DataFrame,
) -> Dict[str, float]:
    """Measure average cosine similarity & same-category rate of adjacent grid cells."""
    grid = np.array(ordered_indices[: rows * cols], dtype=int).reshape(rows, cols)
    cats = metadata_df["category"].to_numpy()

    pair_sims: List[float] = []
    pair_same: List[float] = []

    # Horizontal adjacencies
    for r in range(rows):
        for c in range(cols - 1):
            a, b = grid[r, c], grid[r, c + 1]
            pair_sims.append(float(np.dot(features_normed[a], features_normed[b])))
            pair_same.append(float(cats[a] == cats[b]))

    # Vertical adjacencies
    for r in range(rows - 1):
        for c in range(cols):
            a, b = grid[r, c], grid[r + 1, c]
            pair_sims.append(float(np.dot(features_normed[a], features_normed[b])))
            pair_same.append(float(cats[a] == cats[b]))

    return {
        "mean_adjacent_cosine": round(float(np.mean(pair_sims)), 4),
        "same_category_neighbor_pct": round(float(np.mean(pair_same) * 100.0), 2),
        "num_adjacent_pairs": len(pair_sims),
    }


def render_grid_mosaic(
    ordered_indices: np.ndarray,
    rows: int,
    cols: int,
    metadata_df: pd.DataFrame,
    project_root: str | Path,
    tile_size: int = 64,
    pad: int = 3,
    query_row_index: int | None = None,
    highlight_indices: List[int] | None = None,
    bg_color: Tuple[int, int, int] = (245, 246, 248),
) -> Image.Image:
    """Render a crisp PIL mosaic grid with optional query/top-K highlight borders."""
    root = Path(project_root)
    width = cols * tile_size + (cols + 1) * pad
    height = rows * tile_size + (rows + 1) * pad
    canvas = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(canvas)

    hl_set = set(highlight_indices or [])
    total = min(len(ordered_indices), rows * cols)

    for pos in range(total):
        r = pos // cols
        c = pos % cols
        ridx = int(ordered_indices[pos])
        img_path = root / metadata_df.iloc[ridx]["image_path"]
        with Image.open(img_path) as im:
            tile = im.convert("RGB")
            if tile.size != (tile_size, tile_size):
                tile = tile.resize((tile_size, tile_size), Image.Resampling.BILINEAR)

        x0 = pad + c * (tile_size + pad)
        y0 = pad + r * (tile_size + pad)
        canvas.paste(tile, (x0, y0))

        # Highlight query (blue) and similar neighbours (orange/gold)
        if query_row_index is not None and ridx == query_row_index:
            draw.rectangle([x0 - 2, y0 - 2, x0 + tile_size + 1, y0 + tile_size + 1], outline=(30, 110, 235), width=3)
        elif ridx in hl_set:
            draw.rectangle([x0 - 2, y0 - 2, x0 + tile_size + 1, y0 + tile_size + 1], outline=(255, 130, 20), width=3)

    return canvas


def build_grid_metadata_table(
    ordered_indices: np.ndarray,
    rows: int,
    cols: int,
    metadata_df: pd.DataFrame,
    features_normed: np.ndarray,
    query_row_index: int | None = None,
) -> pd.DataFrame:
    """Return a clean table of grid positions, IDs, categories, and similarity to query."""
    total = min(len(ordered_indices), rows * cols)
    idx = np.array(ordered_indices[:total], dtype=int)
    tbl = metadata_df.iloc[idx][["image_id", "category", "filename"]].copy().reset_index(drop=True)
    tbl.insert(0, "row_index", idx)
    tbl.insert(0, "grid_col", [p % cols for p in range(total)])
    tbl.insert(0, "grid_row", [p // cols for p in range(total)])

    if query_row_index is not None:
        sims = cosine_similarity_to_all(features_normed[query_row_index], features_normed[idx])
        tbl["sim_to_query"] = np.round(sims, 4)
        tbl["is_query"] = idx == query_row_index
    return tbl
