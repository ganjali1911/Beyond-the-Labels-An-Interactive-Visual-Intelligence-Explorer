"""Application 1: Native Python Visual Explorer (app/main.py).

Provides the core reusable backend class (`VisualExplorer`) and a clean CLI
supporting dataset inspection, similarity search, 3-method comparison, and
visual grid mosaic generation, reusing saved Phase 1 to 7 data with zero
feature re-extraction.

Examples:
    python app/main.py --summary
    python app/main.py --search --query-id EUROSAT_20302 --feature resnet50 --top-k 10
    python app/main.py --compare --query-id EUROSAT_10448 --top-k 5
    python app/main.py --grid --arrangement similarity_2d --grid-size 8 --out outputs/phase8_cli_grid.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.similarity import (
    FEATURE_LABELS,
    FeatureKey,
    MetricKey,
    l2_normalize_matrix,
    load_project_assets,
    retrieve_top_k,
)
from src.visual_grid import (
    ArrangementKey,
    arrange_indices,
    compute_grid_smoothness,
    render_grid_mosaic,
    select_balanced_sample,
)


class VisualExplorer:
    """Shared data, similarity, and visual-grid engine for all three apps."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = Path(project_root)
        self.processed_dir = self.project_root / "data" / "processed"

        # Load metadata and feature arrays from disk ONCE (avoids double disk I/O at startup)
        self.metadata_df, self.features_raw, self.id_to_idx = load_project_assets(
            self.project_root, normalize_for_cosine=False
        )
        self.features_norm: Dict[str, np.ndarray] = {
            k: l2_normalize_matrix(arr) for k, arr in self.features_raw.items()
        }
        self.categories: List[str] = sorted(self.metadata_df["category"].unique())

        # Optional cached clustering / 2-D embedding coordinates from Phase 6
        pca2_path = self.processed_dir / "resnet50_pca2.npy"
        km_path = self.processed_dir / "kmeans_labels_k10.npy"
        umap_path = self.processed_dir / "umap_sample_5000.csv"

        self.pca2_all: Optional[np.ndarray] = np.load(pca2_path) if pca2_path.is_file() else None
        self.kmeans_labels: Optional[np.ndarray] = np.load(km_path) if km_path.is_file() else None

        if umap_path.is_file():
            self.umap_df: Optional[pd.DataFrame] = pd.read_csv(umap_path)
            self.umap_pool_indices = self.umap_df["row_index"].to_numpy(dtype=int)
            self.umap2_all = np.full((len(self.metadata_df), 2), np.nan, dtype=np.float32)
            self.umap2_all[self.umap_pool_indices] = self.umap_df[["umap_x", "umap_y"]].to_numpy(dtype=np.float32)
        else:
            self.umap_df = None
            self.umap_pool_indices = np.arange(len(self.metadata_df), dtype=int)
            self.umap2_all = None

    def get_summary(self) -> Dict[str, object]:
        """Return dataset & loaded asset summary."""
        return {
            "total_images": len(self.metadata_df),
            "num_categories": len(self.categories),
            "category_counts": self.metadata_df["category"].value_counts().sort_index().to_dict(),
            "features_loaded": {k: list(v.shape) for k, v in self.features_norm.items()},
            "has_kmeans_k10": self.kmeans_labels is not None,
            "has_umap_5000": self.umap_df is not None,
        }

    def filter_image_ids(self, category: Optional[str] = None, limit: int = 200) -> List[str]:
        """Return image IDs filtered optionally by category."""
        df = self.metadata_df if not category or category == "All Categories" else self.metadata_df[self.metadata_df["category"] == category]
        return df["image_id"].head(limit).tolist()

    def get_image_path(self, image_id: str) -> Path:
        """Resolve full image path from an image_id."""
        idx = self.id_to_idx[image_id]
        return self.project_root / self.metadata_df.iloc[idx]["image_path"]

    def get_image_info(self, image_id: str) -> Dict[str, object]:
        """Return metadata & cluster info for a single image_id."""
        idx = self.id_to_idx[image_id]
        row = self.metadata_df.iloc[idx]
        info = {
            "row_index": int(idx),
            "image_id": row["image_id"],
            "category": row["category"],
            "filename": row["filename"],
            "image_path": row["image_path"],
            "dimensions": f"{row['width']}x{row['height']} {row['mode']}",
        }
        if self.kmeans_labels is not None:
            info["kmeans_cluster"] = int(self.kmeans_labels[idx])
        return info

    def search_similar(
        self,
        query_id: str,
        feature: FeatureKey = "resnet50",
        top_k: int = 10,
        metric: MetricKey = "cosine",
        target_categories: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Run nearest-neighbour retrieval, strictly excluding the query image itself."""
        if query_id not in self.id_to_idx:
            raise KeyError(f"Unknown image_id: {query_id}")
        q_idx = self.id_to_idx[query_id]
        if metric == "cosine":
            mat = self.features_norm[feature]
            is_normed = True
        else:
            mat = self.features_raw[feature]
            is_normed = False
        allowed = target_categories if target_categories else None
        return retrieve_top_k(
            query_idx=q_idx,
            metadata_df=self.metadata_df,
            feature_matrix=mat,
            top_k=top_k,
            metric=metric,
            matrix_is_l2_normalized=is_normed,
            allowed_categories=allowed,
        )

    def compare_three_methods(
        self,
        query_id: str,
        top_k: int = 10,
        metric: MetricKey = "cosine",
    ) -> Dict[str, pd.DataFrame]:
        """Return top-K retrieval tables for Colour, HOG, and ResNet50 on one query."""
        return {
            m: self.search_similar(query_id, feature=m, top_k=top_k, metric=metric)
            for m in ["color", "hog", "resnet50"]
        }

    def generate_visual_grid(
        self,
        arrangement: ArrangementKey = "similarity_2d",
        feature: FeatureKey = "resnet50",
        grid_size: int = 8,
        categories: Optional[List[str]] = None,
        query_id: Optional[str] = None,
        highlight_k: int = 8,
        random_seed: int = 42,
        tile_size: int = 64,
    ) -> Tuple[Image.Image, Dict[str, float], pd.DataFrame]:
        """Build a PIL visual mosaic, smoothness metrics, and per-cell table."""
        total_n = grid_size * grid_size
        use_umap = arrangement == "similarity_2d" and self.umap2_all is not None
        pool_meta = self.metadata_df.iloc[self.umap_pool_indices] if use_umap else self.metadata_df
        subset = select_balanced_sample(
            pool_meta, total_n=total_n, allowed_categories=categories, random_seed=random_seed
        )

        # Anchor query inside subset if provided & valid; otherwise pick first image
        q_row_idx: Optional[int] = None
        if query_id and query_id in self.id_to_idx:
            cand = self.id_to_idx[query_id]
            if cand in subset:
                q_row_idx = cand
        if q_row_idx is None:
            q_row_idx = int(subset[0])

        coords = self.umap2_all if use_umap else self.pca2_all
        f_mat = self.features_norm[feature]
        ordered = arrange_indices(
            subset_indices=subset,
            method=arrangement,
            features_normed=f_mat,
            coords_2d=coords,
            query_row_index=q_row_idx,
            random_seed=random_seed,
        )

        # Highlight top-K neighbours inside the grid
        hl_indices: List[int] = []
        if highlight_k > 0:
            sub_meta = self.metadata_df.iloc[subset].reset_index(drop=True)
            q_pos = int(np.where(subset == q_row_idx)[0][0])
            topk = retrieve_top_k(
                q_pos, sub_meta, f_mat[subset], top_k=min(highlight_k, len(subset) - 1), metric="cosine"
            )
            hl_indices = subset[topk["row_index"].to_numpy()].tolist()

        mosaic = render_grid_mosaic(
            ordered_indices=ordered,
            rows=grid_size,
            cols=grid_size,
            metadata_df=self.metadata_df,
            project_root=self.project_root,
            tile_size=tile_size,
            pad=3,
            query_row_index=q_row_idx,
            highlight_indices=hl_indices,
        )
        smoothness = compute_grid_smoothness(ordered, grid_size, grid_size, f_mat, self.metadata_df)
        grid_tbl = self.metadata_df.iloc[ordered][["image_id", "category", "filename"]].reset_index(drop=True)
        grid_tbl.insert(0, "grid_col", [p % grid_size for p in range(len(ordered))])
        grid_tbl.insert(0, "grid_row", [p // grid_size for p in range(len(ordered))])
        return mosaic, smoothness, grid_tbl


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Beyond the Labels: Native Python Explorer")
    parser.add_argument("--summary", action="store_true", help="Print dataset & loaded feature summary")
    parser.add_argument("--search", action="store_true", help="Run top-K similarity search")
    parser.add_argument("--compare", action="store_true", help="Compare all 3 feature methods on one query")
    parser.add_argument("--grid", action="store_true", help="Generate and save a visual grid mosaic PNG")
    parser.add_argument("--query-id", type=str, default="EUROSAT_20302", help="Query image_id (e.g. EUROSAT_20302)")
    parser.add_argument("--feature", type=str, choices=["color", "hog", "resnet50"], default="resnet50")
    parser.add_argument("--metric", type=str, choices=["cosine", "euclidean"], default="cosine")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--category", type=str, default=None, help="Optional target category filter")
    parser.add_argument(
        "--arrangement",
        type=str,
        choices=["original", "random", "similarity_nn", "similarity_2d"],
        default="similarity_2d",
    )
    parser.add_argument("--grid-size", type=int, default=8, help="Grid width & height (e.g. 8 -> 8x8=64 tiles)")
    parser.add_argument("--out", type=str, default="outputs/phase8_cli_grid.png", help="Output PNG path for --grid")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    # Validate CLI arguments early with friendly messages
    query_id = args.query_id.strip().upper()
    if args.top_k < 1:
        raise SystemExit("Error: --top-k must be at least 1.")
    if not (2 <= args.grid_size <= 20):
        raise SystemExit("Error: --grid-size must be between 2 and 20.")

    try:
        explorer = VisualExplorer()
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Setup error: {exc}")

    if not any([args.summary, args.search, args.compare, args.grid]):
        args.summary = True

    if args.summary:
        s = explorer.get_summary()
        print("=== Beyond the Labels: Loaded Project Assets ===")
        print(f"Total images     : {s['total_images']:,} across {s['num_categories']} categories")
        print(f"Feature arrays   : {s['features_loaded']}")
        print(f"K-Means k=10     : {s['has_kmeans_k10']} | UMAP 5,000 cache: {s['has_umap_5000']}")
        print("Category counts  :", s["category_counts"])

    if args.search or args.compare:
        if query_id not in explorer.id_to_idx:
            raise SystemExit(f"Error: Unknown query image_id '{args.query_id}'. Try e.g. EUROSAT_20302.")
        q_info = explorer.get_image_info(query_id)

    if args.search:
        allowed = [args.category] if args.category else None
        if allowed and args.category not in explorer.categories:
            raise SystemExit(f"Error: Unknown category '{args.category}'. Valid options: {', '.join(explorer.categories)}")
        res = explorer.search_similar(
            query_id, feature=args.feature, top_k=args.top_k, metric=args.metric, target_categories=allowed
        )
        print(f"\n=== Top-{args.top_k} ({FEATURE_LABELS[args.feature]}, {args.metric}) for {q_info['image_id']} ({q_info['category']}) ===")
        print(res[["rank", "image_id", "category", "score", "same_category"]].to_string(index=False))
        n_cross = int((~res["same_category"]).sum())
        print(f"Cross-category matches: {n_cross}/{len(res)} ({n_cross / max(len(res), 1) * 100:.1f}%)")

    if args.compare:
        print(f"\n=== 3-Method Side-by-Side Comparison for {q_info['image_id']} ({q_info['category']}) ===")
        tables = explorer.compare_three_methods(query_id, top_k=args.top_k, metric=args.metric)
        for m, df in tables.items():
            cross = int((~df["same_category"]).sum())
            print(f"\n[{FEATURE_LABELS[m]}] Cross-category: {cross}/{len(df)}")
            print(df[["rank", "image_id", "category", "score", "same_category"]].to_string(index=False))

    if args.grid:
        cats = [args.category] if args.category else None
        if cats and args.category not in explorer.categories:
            raise SystemExit(f"Error: Unknown category '{args.category}'. Valid options: {', '.join(explorer.categories)}")
        mosaic, sm, grid_tbl = explorer.generate_visual_grid(
            arrangement=args.arrangement,
            feature=args.feature,
            grid_size=args.grid_size,
            categories=cats,
            query_id=query_id,
            random_seed=args.seed,
        )
        out_path = PROJECT_ROOT / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mosaic.save(out_path)
        print(f"\nSaved {args.grid_size}x{args.grid_size} '{args.arrangement}' grid to {out_path.relative_to(PROJECT_ROOT).as_posix()}")
        if query_id not in set(grid_tbl["image_id"]):
            print(f"Note: '{query_id}' was not in the sampled {args.grid_size}x{args.grid_size} subset, so the first tile was used as anchor.")
        print(f"Smoothness -> adj_cosine={sm['mean_adjacent_cosine']:.4f}, same_label_neighbors={sm['same_category_neighbor_pct']:.2f}%")


if __name__ == "__main__":
    main()
