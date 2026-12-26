"""Application 2: Interactive Gradio Explorer (app/app_gradio.py).

Reuses the shared `VisualExplorer` backend from `app/main.py` and saved
Phase 1-7 metadata, features, clusters, and UMAP coordinates with zero
feature re-extraction.

Run:
    python app/app_gradio.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import VisualExplorer
from src.similarity import FEATURE_LABELS

# Load shared assets once at startup
EXPLORER = VisualExplorer(PROJECT_ROOT)
ALL_CATS = ["All Categories"] + EXPLORER.categories


def _load_pil(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _browse_gallery(category: str, count: int, seed: int) -> Tuple[List[Tuple[Image.Image, str]], str]:
    pool = (
        EXPLORER.metadata_df
        if category == "All Categories"
        else EXPLORER.metadata_df[EXPLORER.metadata_df["category"] == category]
    )
    n = min(int(count), len(pool))
    sample_df = pool.sample(n=n, random_state=int(seed))
    items = []
    for _, row in sample_df.iterrows():
        img = _load_pil(PROJECT_ROOT / row["image_path"])
        items.append((img, f"{row['image_id']} | {row['category']}"))
    return items, f"Showing {n} random images from '{category}' (total available: {len(pool):,}). Click any tile or copy its ID into Similarity Search."


def _pick_random_id(category: str) -> str:
    pool = (
        EXPLORER.metadata_df
        if category == "All Categories"
        else EXPLORER.metadata_df[EXPLORER.metadata_df["category"] == category]
    )
    return str(pool.sample(n=1, random_state=random.randint(0, 10_000_000)).iloc[0]["image_id"])


def _run_search(
    query_id: str,
    feature: str,
    metric: str,
    top_k: int,
    target_category: str,
) -> Tuple[Optional[Image.Image], str, List[Tuple[Image.Image, str]], pd.DataFrame]:
    qid = (query_id or "").strip().upper()
    if qid not in EXPLORER.id_to_idx:
        empty_df = pd.DataFrame(columns=["rank", "image_id", "category", "score", "match_type"])
        return None, f"Error: Unknown image_id '{query_id}'. Try e.g. EUROSAT_20302.", [], empty_df

    q_info = EXPLORER.get_image_info(qid)
    q_img = _load_pil(EXPLORER.get_image_path(qid))
    allowed = None if target_category == "All Categories" else [target_category]

    res = EXPLORER.search_similar(
        query_id=qid,
        feature=feature,
        top_k=int(top_k),
        metric=metric,
        target_categories=allowed,
    )

    gallery_items = []
    for _, row in res.iterrows():
        im = _load_pil(PROJECT_ROOT / row["image_path"])
        tag = "SAME" if row["same_category"] else "CROSS"
        cap = f"#{int(row['rank'])} ({tag}) | {row['score']:.3f} | {row['category']} | {row['image_id']}"
        gallery_items.append((im, cap))

    n_cross = int((~res["same_category"]).sum())
    cluster_txt = f" | K-Means Cluster: {q_info['kmeans_cluster']}" if "kmeans_cluster" in q_info else ""
    summary = (
        f"**Query:** `{q_info['image_id']}` | **Category:** `{q_info['category']}`{cluster_txt}  \n"
        f"**Method:** {FEATURE_LABELS[feature]} ({metric}) | "
        f"**Cross-category matches:** `{n_cross}/{len(res)}` ({n_cross / max(len(res), 1) * 100:.1f}%)"
    )

    table = res[["rank", "image_id", "category", "score", "same_category"]].copy()
    table["score"] = table["score"].round(4)
    table["match_type"] = table["same_category"].map({True: "Same", False: "Cross-Category"})
    table = table.drop(columns=["same_category"])
    return q_img, summary, gallery_items, table


def _run_compare(query_id: str, top_k: int) -> Tuple[Optional[Image.Image], str, list, list, list]:
    qid = (query_id or "").strip().upper()
    if qid not in EXPLORER.id_to_idx:
        return None, f"Error: Unknown image_id '{query_id}'.", [], [], []

    q_info = EXPLORER.get_image_info(qid)
    q_img = _load_pil(EXPLORER.get_image_path(qid))
    tables = EXPLORER.compare_three_methods(qid, top_k=int(top_k), metric="cosine")

    galleries = {}
    stats_parts = []
    for m in ["color", "hog", "resnet50"]:
        df = tables[m]
        cross = int((~df["same_category"]).sum())
        stats_parts.append(f"**{m.upper()}** cross: `{cross}/{len(df)}`")
        galleries[m] = [
            (
                _load_pil(PROJECT_ROOT / r["image_path"]),
                f"#{int(r['rank'])} | {r['score']:.3f} | {r['category']}",
            )
            for _, r in df.iterrows()
        ]

    summary = f"**Query:** `{qid}` (`{q_info['category']}`) | " + " | ".join(stats_parts)
    return q_img, summary, galleries["color"], galleries["hog"], galleries["resnet50"]


def _build_grid(
    arrangement: str,
    feature: str,
    grid_size: int,
    cat_filter: List[str],
    query_id: str,
    highlight_k: int,
    seed: int,
) -> Tuple[Image.Image, str, pd.DataFrame]:
    cats = cat_filter if cat_filter else None
    qid = (query_id or "").strip().upper() or None
    mosaic, sm, tbl = EXPLORER.generate_visual_grid(
        arrangement=arrangement,
        feature=feature,
        grid_size=int(grid_size),
        categories=cats,
        query_id=qid,
        highlight_k=int(highlight_k),
        random_seed=int(seed),
        tile_size=64,
    )
    note = ""
    if qid and qid not in set(tbl["image_id"]):
        note = f" *(Note: `{qid}` was not in the sampled grid, so the first tile was used as anchor.)*"
    info = (
        f"**Arrangement:** `{arrangement}` | **Features:** {FEATURE_LABELS[feature]} | "
        f"**Adjacent Cosine Smoothness:** `{sm['mean_adjacent_cosine']:.4f}` | "
        f"**Same-Category Neighbours:** `{sm['same_category_neighbor_pct']:.1f}%` "
        f"(Blue border = query anchor, Orange = top-{int(highlight_k)} neighbours inside grid){note}"
    )
    return mosaic, info, tbl.head(40)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Beyond the Labels: Satellite Visual Explorer") as demo:
        gr.Markdown(
            "# Beyond the Labels: Satellite Visual Intelligence Explorer\n"
            "Discover **hidden visual similarities** across **27,000 EuroSAT RGB** satellite images "
            "using pre-extracted **HSV Colour**, **HOG**, and **ResNet50** features."
        )

        with gr.Tab("1. Dataset Gallery"):
            with gr.Row():
                g_cat = gr.Dropdown(choices=ALL_CATS, value="All Categories", label="Category Filter")
                g_count = gr.Slider(minimum=6, maximum=36, value=18, step=6, label="Images to Show")
                g_seed = gr.Number(value=42, precision=0, label="Random Seed")
                g_btn = gr.Button("Refresh Gallery", variant="primary")
            g_status = gr.Markdown()
            g_gallery = gr.Gallery(label="EuroSAT Sample Gallery", columns=6, height="auto")
            g_btn.click(_browse_gallery, inputs=[g_cat, g_count, g_seed], outputs=[g_gallery, g_status])
            demo.load(_browse_gallery, inputs=[g_cat, g_count, g_seed], outputs=[g_gallery, g_status])

        with gr.Tab("2. Similarity Search"):
            with gr.Row():
                s_qid = gr.Textbox(value="EUROSAT_20302", label="Query image_id")
                s_rand_cat = gr.Dropdown(choices=ALL_CATS, value="Residential", label="Random Pick Category")
                s_rand_btn = gr.Button("Random Query")
            with gr.Row():
                s_feat = gr.Dropdown(
                    choices=[
                        ("ResNet50 (2,048-D)", "resnet50"),
                        ("HSV Colour Histogram (96-D)", "color"),
                        ("HOG (1,764-D)", "hog"),
                    ],
                    value="resnet50",
                    label="Feature Representation",
                )
                s_metric = gr.Radio(choices=["cosine", "euclidean"], value="cosine", label="Similarity Metric")
                s_topk = gr.Slider(minimum=5, maximum=20, value=10, step=1, label="Top-K Results")
                s_target_cat = gr.Dropdown(choices=ALL_CATS, value="All Categories", label="Filter Neighbour Category")
                s_btn = gr.Button("Search Similar Images", variant="primary")
            with gr.Row():
                with gr.Column(scale=1):
                    s_qimg = gr.Image(label="Query Image", type="pil", height=200)
                with gr.Column(scale=3):
                    s_summary = gr.Markdown()
                    s_gallery = gr.Gallery(label="Top Similar Images", columns=5, height="auto")
            s_table = gr.Dataframe(label="Similarity Scores Table", interactive=False)

            s_rand_btn.click(_pick_random_id, inputs=[s_rand_cat], outputs=[s_qid]).then(
                _run_search, inputs=[s_qid, s_feat, s_metric, s_topk, s_target_cat], outputs=[s_qimg, s_summary, s_gallery, s_table]
            )
            s_btn.click(_run_search, inputs=[s_qid, s_feat, s_metric, s_topk, s_target_cat], outputs=[s_qimg, s_summary, s_gallery, s_table])

        with gr.Tab("3. Compare 3 Methods"):
            with gr.Row():
                c_qid = gr.Textbox(value="EUROSAT_10448", label="Query image_id (try EUROSAT_10448 Highway or EUROSAT_17448 PermanentCrop)")
                c_topk = gr.Slider(minimum=4, maximum=10, value=6, step=1, label="Top-K per Method")
                c_btn = gr.Button("Compare Colour vs HOG vs ResNet50", variant="primary")
            with gr.Row():
                c_qimg = gr.Image(label="Query Image", type="pil", height=160)
                c_summary = gr.Markdown()
            c_col = gr.Gallery(label="HSV Colour Histogram (96-D)", columns=6, height="auto")
            c_hog = gr.Gallery(label="HOG (1,764-D)", columns=6, height="auto")
            c_rn = gr.Gallery(label="ResNet50 (2,048-D)", columns=6, height="auto")
            c_btn.click(_run_compare, inputs=[c_qid, c_topk], outputs=[c_qimg, c_summary, c_col, c_hog, c_rn])

        with gr.Tab("4. Visual Grid Arrangements"):
            with gr.Row():
                v_arr = gr.Dropdown(
                    choices=[
                        ("Original / Raster Order", "original"),
                        ("Random Order", "random"),
                        ("Similarity (Greedy NN Chain)", "similarity_nn"),
                        ("Similarity (2-D UMAP Optimal Grid)", "similarity_2d"),
                    ],
                    value="similarity_2d",
                    label="Grid Arrangement",
                )
                v_feat = gr.Dropdown(
                    choices=[("ResNet50", "resnet50"), ("HSV Colour", "color"), ("HOG", "hog")],
                    value="resnet50",
                    label="Feature Space",
                )
                v_size = gr.Slider(minimum=4, maximum=10, value=8, step=1, label="Grid Size (N x N)")
                v_hl = gr.Slider(minimum=0, maximum=12, value=8, step=1, label="Highlight Top-K")
                v_seed = gr.Number(value=42, precision=0, label="Seed")
            with gr.Row():
                v_cats = gr.CheckboxGroup(choices=EXPLORER.categories, value=[], label="Category Filter (leave empty = All 10)")
                v_qid = gr.Textbox(value="", label="Optional Anchor Query ID")
                v_btn = gr.Button("Generate Grid", variant="primary")
            v_info = gr.Markdown()
            v_img = gr.Image(label="Visual Grid Mosaic", type="pil")
            v_tbl = gr.Dataframe(label="Grid Positions (first 40 cells)", interactive=False)
            v_btn.click(_build_grid, inputs=[v_arr, v_feat, v_size, v_cats, v_qid, v_hl, v_seed], outputs=[v_img, v_info, v_tbl])

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(inbrowser=False, share=False)
