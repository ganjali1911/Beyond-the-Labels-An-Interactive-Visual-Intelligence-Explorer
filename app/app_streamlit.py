"""Application 3: Streamlit Dashboard Explorer (app/app_streamlit.py).

Dashboard-style interactive interface reusing the shared `VisualExplorer`
backend from `app/main.py` and saved Phase 1 to 7 data arrays, with zero
feature re-extraction inside the app.

Run:
    streamlit run app/app_streamlit.py
"""
from __future__ import annotations

import io
import random
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import VisualExplorer
from src.similarity import FEATURE_LABELS


st.set_page_config(
    page_title="Beyond the Labels: Satellite Explorer",
    page_icon="🛰️",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading saved metadata and 27,000-image feature arrays...")
def get_explorer() -> VisualExplorer:
    return VisualExplorer(PROJECT_ROOT)


def load_pil(rel_path: str) -> Image.Image:
    with Image.open(PROJECT_ROOT / rel_path) as im:
        return im.convert("RGB")


try:
    explorer = get_explorer()
except (FileNotFoundError, ValueError) as exc:
    st.error(f"Could not load project data: {exc}")
    st.stop()

st.title("Beyond the Labels: Interactive Visual Intelligence Explorer")
st.caption(
    "Discover hidden visual similarities between **27,000 EuroSAT RGB** satellite images "
    "across **10 land-use/land-cover categories**, powered by pre-extracted HSV Colour, HOG, and ResNet50 features."
)

# Sidebar overview metrics
with st.sidebar:
    st.header("Dataset Summary")
    s = explorer.get_summary()
    st.metric("Total Images", f"{s['total_images']:,}")
    st.metric("Categories", s["num_categories"])
    st.markdown("**Saved Features Loaded:**")
    for k, shp in s["features_loaded"].items():
        st.text(f"• {k}: {shp[0]:,} × {shp[1]:,}")
    st.markdown("---")
    st.info(
        "Tip: Visual similarity reflects satellite pixel patterns at ~10 m/pixel, "
        "not socioeconomic conditions."
    )

tab_overview, tab_search, tab_compare, tab_grid = st.tabs(
    ["1. Overview & Gallery", "2. Similarity Search", "3. Compare 3 Methods", "4. Visual Grid Explorer"]
)

# --- Tab 1: Overview & Gallery ---
with tab_overview:
    col_a, col_b = st.columns([1, 2])
    with col_a:
        cat_choice = st.selectbox("Filter category", ["All Categories"] + explorer.categories, key="ov_cat")
        n_show = st.slider("Number of sample tiles", 6, 30, 12, step=6, key="ov_n")
        ov_seed = st.number_input("Random seed", value=42, step=1, key="ov_seed")
    with col_b:
        counts_df = (
            explorer.metadata_df["category"]
            .value_counts()
            .sort_index()
            .rename_axis("Category")
            .reset_index(name="Images")
        )
        st.bar_chart(counts_df.set_index("Category"), height=220)

    pool = (
        explorer.metadata_df
        if cat_choice == "All Categories"
        else explorer.metadata_df[explorer.metadata_df["category"] == cat_choice]
    )
    sample_df = pool.sample(n=min(n_show, len(pool)), random_state=int(ov_seed))
    cols = st.columns(6)
    for i, (_, row) in enumerate(sample_df.iterrows()):
        with cols[i % 6]:
            st.image(load_pil(row["image_path"]), caption=f"{row['image_id']}\n{row['category']}", width="stretch")

# --- Tab 2: Similarity Search ---
with tab_search:
    c1, c2, c3, c4 = st.columns([2, 1.5, 1, 1.5])
    with c1:
        default_qid = st.session_state.get("search_qid", "EUROSAT_20302")
        query_id = st.text_input("Query image_id", value=default_qid).strip().upper()
    with c2:
        rand_cat = st.selectbox("Random pick from", ["All Categories"] + explorer.categories, index=8, key="s_rcat")
        if st.button("Pick Random Query"):
            rpool = (
                explorer.metadata_df
                if rand_cat == "All Categories"
                else explorer.metadata_df[explorer.metadata_df["category"] == rand_cat]
            )
            query_id = str(rpool.sample(n=1, random_state=random.randint(0, 10_000_000)).iloc[0]["image_id"])
            st.session_state["search_qid"] = query_id
            st.rerun()
    with c3:
        metric = st.radio("Metric", ["cosine", "euclidean"], horizontal=True)
    with c4:
        feature = st.selectbox(
            "Feature Representation",
            ["resnet50", "color", "hog"],
            format_func=lambda k: FEATURE_LABELS[k],
        )

    c5, c6 = st.columns([1, 2])
    with c5:
        top_k = st.slider("Top-K similar images", 5, 20, 10)
    with c6:
        target_cat = st.selectbox("Restrict retrieved category", ["All Categories"] + explorer.categories, key="s_tcat")

    if query_id not in explorer.id_to_idx:
        st.error(f"Unknown `image_id`: `{query_id}`. Example valid ID: `EUROSAT_20302`.")
    else:
        q_info = explorer.get_image_info(query_id)
        allowed = None if target_cat == "All Categories" else [target_cat]
        res = explorer.search_similar(query_id, feature=feature, top_k=top_k, metric=metric, target_categories=allowed)
        n_cross = int((~res["same_category"]).sum())

        q_col, info_col = st.columns([1, 3])
        with q_col:
            st.image(load_pil(q_info["image_path"]), caption=f"QUERY: {q_info['image_id']} ({q_info['category']})", width=200)
        with info_col:
            m1, m2, m3 = st.columns(3)
            m1.metric("Query Category", q_info["category"])
            m2.metric("Cross-Category Hits", f"{n_cross}/{len(res)} ({n_cross/max(len(res),1)*100:.0f}%)")
            if "kmeans_cluster" in q_info:
                m3.metric("K-Means Cluster (k=10)", f"Cluster {q_info['kmeans_cluster']}")

        st.subheader(f"Top-{len(res)} Visually Similar Images ({FEATURE_LABELS[feature]}, {metric})")
        r_cols = st.columns(5)
        for i, (_, row) in enumerate(res.iterrows()):
            tag = "SAME" if row["same_category"] else "CROSS"
            with r_cols[i % 5]:
                st.image(
                    load_pil(row["image_path"]),
                    caption=f"#{int(row['rank'])} [{tag}] {row['score']:.3f}\n{row['category']} | {row['image_id']}",
                    width="stretch",
                )

        tbl = res[["rank", "image_id", "category", "score", "same_category"]].copy()
        tbl["score"] = tbl["score"].round(4)
        tbl["match_type"] = tbl["same_category"].map({True: "Same", False: "Cross-Category"})
        st.dataframe(tbl.drop(columns=["same_category"]), width="stretch", hide_index=True)

# --- Tab 3: Compare 3 Methods ---
with tab_compare:
    cc1, cc2 = st.columns([2, 1])
    with cc1:
        cmp_qid = st.text_input("Query image_id for comparison", value="EUROSAT_10448").strip().upper()
    with cc2:
        cmp_k = st.slider("Top-K per method", 4, 10, 5, key="cmp_k")

    if cmp_qid not in explorer.id_to_idx:
        st.error(f"Unknown `image_id`: `{cmp_qid}`.")
    else:
        qi = explorer.get_image_info(cmp_qid)
        st.image(load_pil(qi["image_path"]), caption=f"QUERY: {cmp_qid} ({qi['category']})", width=160)
        tables = explorer.compare_three_methods(cmp_qid, top_k=cmp_k, metric="cosine")
        for m in ["color", "hog", "resnet50"]:
            df_m = tables[m]
            cross = int((~df_m["same_category"]).sum())
            st.markdown(f"**{FEATURE_LABELS[m]}** (Cross-category: `{cross}/{len(df_m)}`)")
            mcols = st.columns(cmp_k)
            for j, (_, row) in enumerate(df_m.iterrows()):
                tag = "SAME" if row["same_category"] else "CROSS"
                with mcols[j]:
                    st.image(
                        load_pil(row["image_path"]),
                        caption=f"#{int(row['rank'])} {row['score']:.3f} [{tag}]\n{row['category']}",
                        width="stretch",
                    )

# --- Tab 4: Visual Grid Explorer ---
with tab_grid:
    gc1, gc2, gc3, gc4 = st.columns(4)
    with gc1:
        arrangement = st.selectbox(
            "Arrangement",
            ["similarity_2d", "similarity_nn", "original", "random"],
            format_func=lambda k: {
                "original": "Original / Raster Order",
                "random": "Random Order",
                "similarity_nn": "Similarity (Greedy NN Chain)",
                "similarity_2d": "Similarity (2-D UMAP Optimal Grid)",
            }[k],
        )
    with gc2:
        g_feat = st.selectbox("Feature Space", ["resnet50", "color", "hog"], key="g_feat")
    with gc3:
        g_size = st.slider("Grid Size (N × N)", 4, 10, 8)
    with gc4:
        g_hl = st.slider("Highlight Top-K", 0, 12, 8)

    gf1, gf2, gf3 = st.columns([2, 1, 1])
    with gf1:
        g_cats = st.multiselect("Category filter (empty = All 10)", explorer.categories, default=[])
    with gf2:
        g_qid = st.text_input("Anchor query ID (optional)", value="").strip().upper() or None
    with gf3:
        g_seed = st.number_input("Grid seed", value=42, step=1, key="g_seed")

    mosaic, sm, grid_tbl = explorer.generate_visual_grid(
        arrangement=arrangement,
        feature=g_feat,
        grid_size=g_size,
        categories=g_cats or None,
        query_id=g_qid,
        highlight_k=g_hl,
        random_seed=int(g_seed),
        tile_size=64,
    )
    sm1, sm2, sm3 = st.columns(3)
    sm1.metric("Adjacent Cosine Smoothness", f"{sm['mean_adjacent_cosine']:.4f}")
    sm2.metric("Same-Category Neighbours", f"{sm['same_category_neighbor_pct']:.1f}%")
    sm3.metric("Adjacent Pairs Evaluated", sm["num_adjacent_pairs"])

    if g_qid and g_qid not in set(grid_tbl["image_id"]):
        st.info(f"`{g_qid}` was not inside this sampled {g_size}×{g_size} grid, so the first tile was used as anchor.")

    st.image(mosaic, caption="Blue border = anchor query | Orange border = top-K similar tiles inside grid", width="content")

    buf = io.BytesIO()
    mosaic.save(buf, format="PNG")
    st.download_button("Download Grid PNG", data=buf.getvalue(), file_name=f"beyond_labels_{arrangement}_{g_size}x{g_size}.png", mime="image/png")
    with st.expander("View Grid Cell Coordinates Table"):
        st.dataframe(grid_tbl, width="stretch", hide_index=True)
