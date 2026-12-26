# Beyond the Labels: An Interactive Visual Intelligence Explorer for Discovering Hidden Similarities Between Satellite Landscapes

**Project Report** <br>
**Dataset:** EuroSAT RGB (`27,000` Sentinel-2 satellite images, `10` land-use categories)  <br>
**Demo Video:** https://youtu.be/j9jnLXC7V2M

---

## 1. Introduction and Motivation

When people work with satellite datasets like EuroSAT, the usual goal is classification: train a model to label each tile as `Forest`, `Highway`, or `Residential`, and check the accuracy. That is useful for mapping, but fixed labels can hide how the images actually look.

From about 10 metres per pixel overhead, real landscapes rarely stay inside neat borders. A residential edge can share gray geometric texture with an industrial yard. A highway tile mostly shows the fields or trees around the road. Dark forest canopy can look very close to deep open water. In **Beyond the Labels**, I took a different approach. Instead of training a classifier to enforce category names, I built an interactive visual explorer to measure similarity across colour, edges, and deep features, and see where landscapes overlap beyond their original labels.

---

## 2. Research Question and Objectives

**Main Research Question:**  
Can visual intelligence discover hidden similarities between satellite images belonging to different land-use categories, beyond their original dataset labels?

**Supporting Objectives:**
1. Validate and inspect all 27,000 EuroSAT RGB images so downstream similarity results are reliable.
2. Compare three different feature methods: HSV colour histograms, HOG (edge structure), and pretrained ResNet50 embeddings.
3. Build nearest-neighbour similarity search (excluding self-matches) and compare results side by side.
4. Run unsupervised clustering (PCA, UMAP, K-Means, and Ward hierarchical) without labels to see whether natural groups match or break original categories.
5. Create reusable visual grids and three working tools (CLI, Gradio, and Streamlit) for hands-on exploration.
6. Build an honest, blinded human-versus-AI similarity evaluation kit without making up ratings.

---

## 3. Dataset Description

This project uses **EuroSAT RGB** (Helber et al., 2019), stored untouched inside `EuroSAT_RGB_data/`: **27,000 JPEG images** (`87.59 MB`), each **`64 × 64` pixels** in 3-channel **RGB**, across 10 land-use categories:

| Category | Count | Category | Count |
|---|---:|---|---:|
| `AnnualCrop` | 3,000 (11.1%) | `Pasture` | 2,000 (7.4%) |
| `Forest` | 3,000 (11.1%) | `PermanentCrop` | 2,500 (9.3%) |
| `HerbaceousVegetation` | 3,000 (11.1%) | `Residential` | 3,000 (11.1%) |
| `Highway` | 2,500 (9.3%) | `River` | 2,500 (9.3%) |
| `Industrial` | 2,500 (9.3%) | `SeaLake` | 3,000 (11.1%) |

In Phase 1, a two-step Pillow check (header verification plus full pixel decoding) confirmed **27,000/27,000 valid images**, `0` corrupted files, and `0` exact duplicates (checked with both raw byte SHA-256 and decoded pixel SHA-256). Every image received a locked ID from `EUROSAT_00001` to `EUROSAT_27000` in `data/processed/metadata.csv`. Because `Pasture` has fewer images, category-level similarity comparisons used equal stratified samples (`200/class`). In Phase 2, JPEG file size hinted at visual complexity (`SeaLake` averaged `1.63 KB` while `Industrial` averaged `4.47 KB`). `AnnualCrop` showed the widest colour and tone diversity (`2.425`), while `Forest` was the most uniform (`0.585`). Ten hazy gray `SeaLake` tiles had `0%` chromatic pixels (`S < 0.10`), so their Hue was left undefined (`NaN`).

---

## 4. Methodology and Implementation

All shared code lives in `src/` so notebooks and apps stay consistent without repeating work.

- **Preprocessing (`src/preprocessing.py`):** Images load through Pillow in RGB to avoid OpenCV swapping red and blue channels. I used **no augmentations**, so visual similarity stays true to the original images. Each method gets the format it needs: `64 × 64` RGB for galleries, OpenCV HSV for colour histograms, `64 × 64` grayscale `float32 [0, 1]` for HOG, and bilinearly resized `224 × 224` ImageNet-normalized tensors for ResNet50. Resizing from `64 × 64` to `224 × 224` **adds no new detail** (`outputs/phase3_upscaling_demo.png`). ImageNet-normalized EuroSAT samples averaged `R = -0.605, G = -0.321, B = +0.016`, showing a clear shift compared to everyday photos.
- **Feature Extraction (`src/features.py`):** On my CPU-only laptop (`7.79 GB` RAM), I extracted all features **once** and saved them in the exact `metadata.csv` order (`402.52 MB` total, `0` NaN/Inf/zero rows):
  - **HSV Colour Histograms (`96-D`, `2.6s`):** 32 bins each for Hue, Saturation, and Value (`cv2.calcHist`), L1 per channel then L2-normalized (`norm = 1.000`). Focuses only on colour and tone.
  - **HOG (`1,764-D`, `26.1s`):** `scikit-image` (`9` orientations, `8×8` cell, `2×2` block, `L2-Hys`, `norm = 7.000` from $\sqrt{49}$ blocks). Captures local edges, roads, and field strips.
  - **ResNet50 (`2,048-D`, `31.0 min`):** Frozen pretrained `IMAGENET1K_V2` (`model.fc = nn.Identity()`, `eval()`, `batch=32`, `threads=8`, 10% checkpoints; norms `7.63` to `20.71`, `49.89%` zeros). Captures deeper textures and patterns.
- **Similarity and Clustering (`src/similarity.py`, Phase 6):** The main metric is **cosine similarity**, $\frac{A \cdot B}{\|A\|\|B\|}$, with query self-matches strictly masked out. On `EUROSAT_20302`, colour and HOG gave identical `10/10` rankings under cosine and Euclidean distance because their vector norms are constant. Variable-norm ResNet50 diverged (`6/10` overlap), which shows why cosine similarity fits CNN vectors better. Clustering ran **strictly without labels**: PCA (`50` PCs keep `71.33%` of variance), K-Means (`k=5` to `15` sweep plus a `k=10` comparison), UMAP (`5,000` stratified tiles), and Ward hierarchical clustering (`1,000` tiles).

---

## 5. Visual Exploration and Applications

**`src/visual_grid.py`** arranges balanced or category-filtered image sets into three main layouts (plus `PCA-2D`): **Original / Raster** (alphabetical by label), **Random** (`seed=42`), and **Similarity-Based** (greedy nearest-neighbour chain or Hungarian 2-D optimal assignment from `UMAP-2` coordinates). Blue borders mark the query tile, and orange borders highlight its top-K neighbours inside the grid.

One shared backend (`VisualExplorer` in `app/main.py`) powers **three tested, locally runnable apps** with zero feature re-extraction:
- **Native Python CLI (`app/main.py`):** Supports `--summary`, `--search`, `--compare`, and `--grid` PNG export.
- **Gradio Web App (`app/app_gradio.py`):** 4 tabs (Dataset Gallery, Similarity Search, Compare 3 Methods, Visual Grid Arrangements).
- **Streamlit Dashboard (`app/app_streamlit.py`):** 4-tab dashboard with sidebar KPIs, cached loading, scores table, and downloadable grid PNGs. CLIP embeddings and public cloud hosting are left as optional future steps.

---

## 6. Experiments and Findings

In **`notebooks/08_experiments_and_findings.ipynb`**, I ran five experiments using saved real outputs. Across **1,000 stratified queries** (`100/class`) searched against all **27,000** images:

| Representation | Top-1 Same | Top-1 Cross | Top-10 Cross | Best Cross > Own Class Mean | Within vs. Between Gap | K-Means Purity (`k=10`) | NMI |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HSV Colour (96-D)** | 79.2% | 20.8% | 28.71% | 100.0% | 0.1465 | 37.19% | 0.2537 |
| **HOG (1,764-D)** | 40.5% | 59.5% | 64.80% | 96.5% | 0.0276 | 43.78% | 0.3534 |
| **ResNet50 (2,048-D)** | **90.8%** | **9.2%** | **12.80%** | **99.6%** | **0.2131** | **69.96%** | **0.6074** |

![Comparing HSV Colour, HOG, and ResNet50 Representations](outputs/phase9_exp1_feature_comparison.png)

- **Feature Comparison (Exp. 1):** ResNet50 gave the strongest category consistency and cluster purity, though CPU extraction took about 715 times longer than colour histograms. Pairwise mean Top-10 **Jaccard overlap** was very low: `0.0024` (`color` and `hog`), `0.0039` (`hog` and `resnet50`), and `0.0347` (`color` and `resnet50`). Each method picks almost completely different neighbours.
- **Cross-Category Similarity (Exp. 2):** Nearly every image (**`99.6%`** ResNet50, **`100.0%`** Colour, **`96.5%`** HOG) had a match from a different category that was closer than its own category's average similarity. At the category level (`200/class`), ResNet50's closest cross-category pairs were `Forest` and `SeaLake` (`0.4800`), `Forest` and `HerbaceousVegetation` (`0.4552`), `HerbaceousVegetation` and `Residential` (`0.4475`), and `Pasture` and `River` (`0.4334`). Under HSV colour, `Industrial` and `Residential` came first (`0.6077`).
- **Clustering vs. Labels (Exp. 3):** Best K-Means silhouette appeared at **`k = 6` (`0.1626`)**, not `k = 10` (`0.1489`). Ward hierarchical clustering (`n = 1,000`) achieved `72.70%` purity (`ARI=0.5428`, `NMI=0.6585`), echoing the same groupings.
- **Human vs. AI Similarity (Exp. 4, pending real ratings):** To avoid inventing human scores, I built a blinded 20-pair contact sheet (`outputs/phase9_exp4_human_eval_pairs.png`), a `1 to 5` rubric, a blank CSV (`outputs/phase9_exp4_human_eval_sheet.csv`), and a separate machine answer key. Status: **`0/20` ratings entered**. Spearman rank correlation runs automatically once real ratings are added.
- **Visual Grid Comparison (Exp. 5):** On a balanced `10 × 10` grid (`180` touching pairs), **`Similarity UMAP-2D`** beat every other layout on all four metrics: ResNet50 adjacent cosine **`0.5643`** (vs. `0.3381` Random), Colour **`0.4714`** (vs. `0.3139`), HOG **`0.7195`** (vs. `0.6962`), and same-label neighbours **`55.0%`** (vs. `6.7%` Random and `50.0%` Original Raster).

![Top Cross-Category ResNet50 Pairs](outputs/phase5_hidden_cross_category_pairs.png)

---

## 7. Reflection and Learning Outcomes

### What did you discover?
Visual similarity regularly crosses EuroSAT's ten labels. Strong ResNet50 cross-category Top-1 matches included **`Forest (EUROSAT_05792)` and `SeaLake (EUROSAT_26738)` (`cos = 0.943`)**, **`PermanentCrop (EUROSAT_16340)` and `HerbaceousVegetation (EUROSAT_08646)` (`0.919`)**, **`Pasture (EUROSAT_15277)` and `Forest (EUROSAT_03078)` (`0.909`)**, and **`Residential (EUROSAT_19853)` and `Industrial (EUROSAT_13604)` (`0.874`)**. Without labels, K-Means split **`SeaLake`** into two very pure clusters: deep navy ocean (**Cluster 5**, `1,648` tiles, `99.1%` pure) and turquoise coastal water (**Cluster 9**, `987` tiles, `96.9%` pure). It also split **`HerbaceousVegetation`** into dry tan scrub versus dark lush greenery, and absorbed **`Highway`** entirely into mixed corridor clusters (highest entropy: `2.005` bits). `Industrial` stayed the most cohesive (`0.375` bits, `94.9%` in Cluster 8).

![UMAP Unsupervised Clusters vs Original Labels](outputs/phase6_umap_clusters_vs_labels.png)

### What changed when you visualised the data differently?
Switching **feature representations** completely changed what counted as a match. On `EUROSAT_10448` (`Highway`, `outputs/phase5_comparison_highway.png`), HSV colour retrieved **7 `Industrial`** tiles simply because of shared cool blue-gray tones. ResNet50 traced sweeping road curves instead. Similarly, `Residential` and `Industrial` looked close in RGB histograms (`0.9261`), yet adding contrast separated them clearly (`Industrial` RMS contrast was `41.65` compared to `20.72` for `Residential`).

Switching **grid arrangements** changed how quickly patterns stood out. In Random order, the same 100 images looked messy, and a query's top-10 matches scattered into different corners. Original Raster order kept tiles locked inside alphabetical label rows. Moving to the **2-D UMAP optimal grid** brought out smooth landscape gradients right away: crops blending into bright industrial yards, corridors flowing into dark forests, and deep water meeting dry scrub.

![Same 100 Images Under Different Grid Arrangements](outputs/phase7_grid_arrangements_comparison.png)

### What surprised you?
- **`Forest` averages more blue than green:** Mean RGB was `(39.4, 64.5, 76.0)`, giving a dominant chromatic hue of `196.9°` (Blue). That cool tint explains why both colour metrics and ResNet50 pulled dark forests close to water.
- **HOG's flat-surface quirk:** Smooth tiles (`Forest`, `SeaLake`, and uniform `Residential`) produced weak, evenly spread gradient histograms that scored artificially high cosine similarity across unrelated labels (`64.8%` cross-category top-10 rate).
- **Tiny boat wakes as major outliers:** Four of the top 8 centroid outliers (`outputs/phase6_unusual_outliers.png`) were flat `SeaLake` tiles with tiny bright specks or wakes. That was enough to pull them toward `Forest` or `River` clusters.

### What did you learn?
I learnt that reliable visual intelligence depends as much on careful validation, stable IDs, and memory-safe coding as on neural networks. Inspecting real images, errors, and outliers taught me never to trust a single similarity number without checking *why* two patches matched. Sharing one backend across CLI, Gradio, and Streamlit also showed how much cleaner a project becomes when features are saved once and code is modular.

---

## 8. Limitations and Future Improvements

- **Low spatial resolution (`64 × 64`):** Narrow roads and small roofs blur at about 10 metres per pixel. Higher-resolution or multispectral Sentinel-2 bands would help reduce ambiguity.
- **Colour cast and domain shift:** Correcting EuroSAT's blue tint and testing satellite-pretrained or **CLIP** embeddings would likely separate vegetation from water better than ImageNet ResNet50.
- **Metric and layout limits:** K-Means prefers round clusters, UMAP distorts global spacing, and raw HOG struggles on flat low-contrast surfaces. Combining HOG with local contrast variance could help.
- **Pending human study:** Experiment 4 is ready, with `0/20` human ratings entered so far. Collecting real ratings from classmates is the next step to test human and AI agreement honestly.
- **Scope boundary:** Visual similarity reflects pixel appearance only. This project makes no claims about income, inequality, development, or socioeconomic conditions.

---

## 9. AI Usage Disclosure

I used an AI assistant (Antigravity / Google DeepMind) as a coding and mentoring partner to help organise the project phases, draft modular Python files and notebooks, fix technical and layout issues (sandboxed Jupyter profile paths, overlapping subplot titles, and Streamlit `use_container_width` warnings), and simplify the documentation. Every notebook (`01` to `08`) was executed cleanly on my local EuroSAT RGB dataset, generated figures were checked visually, saved arrays and `image_id` alignments were verified with assertions, all three apps were tested, and no results, statistics, or human ratings were made up. Final decisions, human evaluation, and video recording remain my own work.

---

## References
1. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification. *IEEE JSTARS*, 12(7), 2217-2226.
2. Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *CVPR*, 886-893.
3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*, 770-778.
4. McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for dimension reduction. *arXiv:1802.03426*.
5. Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly*, 2(1-2), 83-97.
