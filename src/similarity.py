"""Reusable similarity search and category analysis utilities.

Loads the locked metadata and pre-extracted feature arrays saved in Phases 1 & 4
without recomputing any features. Supports both cosine similarity (primary) and
Euclidean distance (alternative) across Colour Histogram, HOG, and ResNet50.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Tuple

import numpy as np
import pandas as pd

FeatureKey = Literal["color", "hog", "resnet50"]
MetricKey = Literal["cosine", "euclidean"]

FEATURE_FILES: Dict[str, str] = {
    "color": "color_histograms.npy",
    "hog": "hog_features.npy",
    "resnet50": "resnet50_embeddings.npy",
}

FEATURE_LABELS: Dict[str, str] = {
    "color": "HSV Colour Histogram (96-D)",
    "hog": "HOG (1,764-D)",
    "resnet50": "ResNet50 (2,048-D)",
}


def l2_normalize_matrix(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize every row of a 2-D float32 matrix to unit norm."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return (X / norms).astype(np.float32)


def cosine_similarity_to_all(
    query_vec: np.ndarray,
    gallery_normed: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute exact cosine similarity between one query vector and all gallery rows.

    Uses Similarity(A, B) = (A . B) / (||A|| * ||B||). Assumes gallery_normed rows
    are already L2-normalized to unit length for fast dot-product retrieval.
    """
    q_norm = max(float(np.linalg.norm(query_vec)), eps)
    q_unit = (query_vec / q_norm).astype(np.float32)
    return np.clip(gallery_normed @ q_unit, -1.0, 1.0)


def euclidean_distance_to_all(query_vec: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """Compute exact Euclidean distance between one query vector and all gallery rows."""
    diff = gallery - query_vec.astype(np.float32)
    return np.sqrt(np.sum(diff * diff, axis=1))


def load_project_assets(
    project_root: str | Path,
    normalize_for_cosine: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, int]]:
    """Load locked metadata.csv, feature_image_ids.npy check, and all 3 feature arrays."""
    root = Path(project_root)
    processed = root / "data" / "processed"
    meta_path = processed / "metadata.csv"
    ids_path = processed / "feature_image_ids.npy"

    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Missing metadata file: {meta_path}. Run notebooks/01_dataset_understanding.ipynb first."
        )
    if not ids_path.is_file():
        raise FileNotFoundError(
            f"Missing feature ID index: {ids_path}. Run notebooks/04_feature_extraction.ipynb first."
        )

    metadata_df = pd.read_csv(meta_path, keep_default_na=False)
    saved_ids = np.load(ids_path, allow_pickle=False)
    if len(saved_ids) != len(metadata_df) or not (saved_ids == metadata_df["image_id"].to_numpy(dtype=str)).all():
        raise ValueError("Row count or image_id order mismatch between metadata.csv and feature_image_ids.npy.")

    features: Dict[str, np.ndarray] = {}
    for key, fname in FEATURE_FILES.items():
        fpath = processed / fname
        if not fpath.is_file():
            raise FileNotFoundError(
                f"Missing saved feature array: {fpath}. Run notebooks/04_feature_extraction.ipynb first."
            )
        arr = np.load(fpath).astype(np.float32)
        if arr.shape[0] != len(metadata_df):
            raise ValueError(f"{fname} has {arr.shape[0]} rows, expected {len(metadata_df)}.")
        features[key] = l2_normalize_matrix(arr) if normalize_for_cosine else arr

    id_to_idx = {img_id: idx for idx, img_id in enumerate(metadata_df["image_id"])}
    return metadata_df, features, id_to_idx


def retrieve_top_k(
    query_idx: int,
    metadata_df: pd.DataFrame,
    feature_matrix: np.ndarray,
    top_k: int = 10,
    metric: MetricKey = "cosine",
    matrix_is_l2_normalized: bool = True,
    allowed_categories: List[str] | None = None,
) -> pd.DataFrame:
    """Retrieve the top-k most visually similar images, strictly excluding query_idx.

    For cosine similarity, higher score = more similar (range [-1, 1]).
    For Euclidean distance, lower distance = more similar (range [0, +inf)).
    """
    n_total = feature_matrix.shape[0]
    if not (0 <= query_idx < n_total):
        raise IndexError(f"query_idx {query_idx} out of range [0, {n_total - 1}]")

    if top_k <= 0:
        return pd.DataFrame(
            columns=["rank", "image_id", "image_path", "filename", "category", "score", "metric", "row_index", "same_category"]
        )

    query_vec = feature_matrix[query_idx]

    if metric == "cosine":
        gallery = feature_matrix if matrix_is_l2_normalized else l2_normalize_matrix(feature_matrix)
        scores = cosine_similarity_to_all(query_vec, gallery)
        # Mask self-match
        scores[query_idx] = -np.inf
        if allowed_categories is not None:
            cat_mask = metadata_df["category"].isin(allowed_categories).to_numpy()
            scores[~cat_mask] = -np.inf
        k = min(top_k, int(np.isfinite(scores).sum()))
        if k == 0:
            return pd.DataFrame(
                columns=["rank", "image_id", "image_path", "filename", "category", "score", "metric", "row_index", "same_category"]
            )
        top_indices = np.argpartition(scores, -k)[-k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        metric_values = scores[top_indices]
    elif metric == "euclidean":
        dists = euclidean_distance_to_all(query_vec, feature_matrix)
        dists[query_idx] = np.inf
        if allowed_categories is not None:
            cat_mask = metadata_df["category"].isin(allowed_categories).to_numpy()
            dists[~cat_mask] = np.inf
        k = min(top_k, int(np.isfinite(dists).sum()))
        if k == 0:
            return pd.DataFrame(
                columns=["rank", "image_id", "image_path", "filename", "category", "score", "metric", "row_index", "same_category"]
            )
        top_indices = np.argpartition(dists, k - 1)[:k]
        top_indices = top_indices[np.argsort(dists[top_indices])]
        metric_values = dists[top_indices]
    else:
        raise ValueError(f"Unsupported metric: {metric!r}. Choose 'cosine' or 'euclidean'.")

    query_cat = metadata_df.iloc[query_idx]["category"]
    result = metadata_df.iloc[top_indices][["image_id", "image_path", "filename", "category"]].copy()
    result.insert(0, "rank", np.arange(1, len(top_indices) + 1))
    result["score"] = metric_values.astype(np.float64)
    result["metric"] = metric
    result["row_index"] = top_indices
    result["same_category"] = result["category"] == query_cat
    return result.reset_index(drop=True)


def compute_category_similarity_matrix(
    metadata_df: pd.DataFrame,
    feature_matrix_normed: np.ndarray,
    samples_per_category: int = 200,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute category-level mean cosine similarity matrix using stratified sampling.

    Strictly excludes self-matches (diagonal entries) for within-category averages.
    Returns (mean_matrix_df, std_matrix_df).
    """
    categories = sorted(metadata_df["category"].unique())
    sample_indices_by_cat: Dict[str, np.ndarray] = {}
    for ci, cat in enumerate(categories):
        cat_rows = metadata_df.index[metadata_df["category"] == cat].to_numpy()
        rng = np.random.default_rng(random_seed + ci)
        chosen = rng.choice(cat_rows, size=min(samples_per_category, len(cat_rows)), replace=False)
        sample_indices_by_cat[cat] = chosen

    n_c = len(categories)
    mean_mat = np.zeros((n_c, n_c), dtype=np.float64)
    std_mat = np.zeros((n_c, n_c), dtype=np.float64)

    for i, cat_a in enumerate(categories):
        XA = feature_matrix_normed[sample_indices_by_cat[cat_a]]
        for j in range(i, n_c):
            cat_b = categories[j]
            XB = feature_matrix_normed[sample_indices_by_cat[cat_b]]
            sim_block = XA @ XB.T
            if i == j:
                # Exclude self-matches on the diagonal
                tri_u = sim_block[np.triu_indices(sim_block.shape[0], k=1)]
                m_val, s_val = float(tri_u.mean()), float(tri_u.std())
            else:
                m_val, s_val = float(sim_block.mean()), float(sim_block.std())
            mean_mat[i, j] = mean_mat[j, i] = m_val
            std_mat[i, j] = std_mat[j, i] = s_val

    return (
        pd.DataFrame(mean_mat, index=categories, columns=categories),
        pd.DataFrame(std_mat, index=categories, columns=categories),
    )
