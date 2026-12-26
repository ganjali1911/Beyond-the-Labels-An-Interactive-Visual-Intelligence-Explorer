# Beyond the Labels: An Interactive Visual Intelligence Explorer for Discovering Hidden Similarities Between Satellite Landscapes

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/Dataset-EuroSAT%20RGB%20(27%2C000)-green.svg)](https://github.com/phelber/EuroSAT)
[![Apps](https://img.shields.io/badge/Apps-CLI%20%7C%20Gradio%20%7C%20Streamlit-orange.svg)](#how-to-run-the-three-applications)

This is an interactive Data Science and Computer Vision project built on the **EuroSAT RGB** satellite image dataset. Instead of training a classifier to put every image into one fixed category, this project looks for **hidden visual similarities** across categories. It compares colour, edge structure, and deep visual features, and lets you explore the results through three working applications.

> **Author:** Anjali Gupta <br>
> **Demo Video (YouTube):** https://youtu.be/j9jnLXC7V2M <br>
> **Project Report:** Read [report.md](report.md), which is the single project report (about 3 to 4 pages).

---

## 1. Motivation and Research Question

Most satellite image projects treat land cover as a simple labelling problem: take an image, predict one of ten names, and check the accuracy. In real life, landscapes seen from space at roughly 10 metres per pixel do not always fit neatly into one label. A residential neighbourhood can share gray geometric patterns with an industrial area. A highway image mostly shows the fields or trees around the road. A dark forest can even look almost identical to deep open water.

**Main Research Question:**  
Can visual intelligence discover hidden similarities between satellite images belonging to different land-use categories, beyond their original dataset labels?

**Supporting Questions:**
1. Which land-use categories look the most similar to each other?
2. Do images from different categories sometimes look closer than images from the same category?
3. How do colour histograms, HOG (edges and shapes), and ResNet50 (deep features) change what counts as similar?
4. Can unsupervised clustering reveal visual groups that differ from the original dataset labels?
5. How do human visual judgements compare with machine-generated similarity rankings?

---

## 2. Dataset Description and Download Instructions

This project uses the **EuroSAT RGB** dataset (Helber et al., 2019). It contains **27,000 Sentinel-2 satellite images** (`64 × 64` pixels, JPEG, 3-channel RGB, `87.59 MB` total on disk) spread across **10 land-use and land-cover categories**:

| Category | Images | Share | Category | Images | Share |
|---|---:|---:|---|---:|---:|
| `AnnualCrop` | 3,000 | 11.11% | `Pasture` | 2,000 | 7.41% |
| `Forest` | 3,000 | 11.11% | `PermanentCrop` | 2,500 | 9.26% |
| `HerbaceousVegetation` | 3,000 | 11.11% | `Residential` | 3,000 | 11.11% |
| `Highway` | 2,500 | 9.26% | `River` | 2,500 | 9.26% |
| `Industrial` | 2,500 | 9.26% | `SeaLake` | 3,000 | 11.11% |

**Verified Data Checks (Phase 1):** All 27,000 images are readable and valid. There are `0` corrupted files, `0` byte-level SHA-256 duplicates, and `0` decoded pixel-level duplicates. Every file is a `64 × 64` RGB JPEG.

**How to Download (original images are not stored in this repository):**
1. Download **EuroSAT RGB** from the official repository: https://github.com/phelber/EuroSAT (Helber et al., 2019).
2. Unzip the 10 category folders (`AnnualCrop` to `SeaLake`) into a folder named `EuroSAT_RGB_data/` directly inside the project root.
3. Run the notebooks in order (`01` to `08`) if you want to recreate all processed features and outputs from scratch.

---

## 3. Project Folder Structure

```text
visai_mini_project/
├── EuroSAT_RGB_data/              # Original EuroSAT RGB dataset (excluded via .gitignore)
├── data/
│   └── processed/                 # metadata.csv, eda_image_stats.csv, UMAP cache, *.npy (gitignored)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py           # Shared RGB loading, HSV, HOG grayscale and ResNet50 prep
│   ├── features.py                # HSV histogram, HOG, and ResNet50 feature extractors
│   ├── similarity.py              # Cosine/Euclidean retrieval and category similarity matrices
│   └── visual_grid.py             # Original, Random, NN Chain and 2-D Hungarian grids
├── notebooks/
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_image_preprocessing.ipynb
│   ├── 04_feature_extraction.ipynb
│   ├── 05_similarity_analysis.ipynb
│   ├── 06_clustering_and_pattern_discovery.ipynb
│   ├── 07_visual_grid_generator.ipynb
│   └── 08_experiments_and_findings.ipynb
├── app/
│   ├── main.py                    # Native Python CLI and shared VisualExplorer backend
│   ├── app_gradio.py              # 4-tab Gradio web explorer
│   └── app_streamlit.py           # 4-tab Streamlit dashboard explorer
├── outputs/                       # Generated charts, galleries, CSV tables and JSON summaries
├── docs/
│   └── DEMO_VIDEO_SCRIPT.md       # Companion markdown demo script
├── report.md                      # The sole project report (about 3 to 4 pages)
├── VIDEO_CREATION_PLAN.docx       # Step-by-step 3-minute video recording plan
├── requirements.txt               # Python package versions used in this project
├── .gitignore
└── README.md
```

---

## 4. Technologies and Libraries

- **Core:** Python `3.12.2`, NumPy `2.5.5`, Pandas `3.1.2`, SciPy `1.18.1`
- **Image Processing and Vision:** Pillow `13.0.0`, OpenCV `5.1.0.95`, scikit-image `0.26.0`, PyTorch `2.16.0+cpu`, torchvision `0.29.2+cpu`
- **Clustering and Analysis:** scikit-learn `1.10.0`, umap-learn `0.6.1`
- **Visualisation and Notebooks:** Matplotlib `3.11.2`, Seaborn `0.13.2`, Jupyter `1.1.1`
- **Applications:** Gradio `6.34.0`, Streamlit `1.69.0`
- **Documentation:** python-docx `1.2.0` (used to generate `VIDEO_CREATION_PLAN.docx`)

---

## 5. How the Pipeline Works

### Preprocessing (`src/preprocessing.py`, Phase 3)
Every image is opened with Pillow in **RGB** format (`uint8`). This avoids OpenCV swapping the red and blue channels. I also checked that every image has 3 channels and deliberately skipped all augmentations (such as flips, crops, or colour jitter) so similarity scores reflect the original images:
- **Gallery view:** `64 × 64` RGB (no resize needed).
- **Colour histogram input:** OpenCV HSV (`H: 0 to 179`, `S/V: 0 to 255`).
- **HOG input:** `64 × 64` grayscale `float32` scaled between `0` and `1`.
- **ResNet50 input:** Bilinear resize to `224 × 224`, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), `CHW` layout. Resizing from `64 × 64` to `224 × 224` fits ResNet50's input size, but it does **not** add new visual detail.

### Three Feature Representations (`src/features.py`, Phase 4)
Features are extracted **once** for all 27,000 images, saved as `.npy` files in the exact same order as `metadata.csv` (`feature_image_ids.npy`), and loaded directly by every app without recomputing them:

| Method | What It Captures | Dimensions | Disk Size | CPU Extract Time | L2 Norm Range |
|---|---|---:|---:|---:|---|
| **HSV Colour Histogram** | Colour, saturation and brightness (`32 H + 32 S + 32 V` bins, per-channel L1 then L2 norm) | `96` | `9.89 MB` | `2.6s` | `[1.000, 1.000]` |
| **HOG (`L2-Hys`)** | Local edges, field strips, roads and building outlines (`9` orientations, `8×8` cell, `2×2` block) | `1,764` | `181.69 MB` | `26.1s` | `[7.000, 7.000]` |
| **ResNet50 (`IMAGENET1K_V2`)** | Deep textures and spatial patterns (final classification layer removed; `eval()` and `inference_mode()`) | `2,048` | `210.94 MB` | `31.0 min` | `[7.632, 20.714]` |

### Similarity Calculation (`src/similarity.py`, Phase 5)
- **Primary metric, Cosine Similarity:** `(A · B) / (||A|| × ||B||)`. Higher means more similar. On L2-normalized rows, this runs as a fast matrix dot product.
- **Alternative metric, Euclidean Distance:** Straight-line distance between vectors. Lower means more similar. Because colour (`norm=1.0`) and HOG (`norm=7.0`) have constant lengths, cosine and Euclidean give the exact same rankings. On ResNet50 (where norms range from `7.63` to `20.71`), rankings can differ (`6/10` overlap on `EUROSAT_20302`).
- **Excluding self-matches:** Every query image is masked out from its own search results, and diagonal self-pairs are left out of within-category averages.

### Clustering and Pattern Discovery (`06_clustering_and_pattern_discovery.ipynb`, Phase 6)
All clustering ran **without original category labels**. Labels were only added afterward to interpret the groups:
- **PCA** on all 27,000 images (`50` ResNet50 components keep `71.33%` of the variance).
- **K-Means** (`k=5` to `15` sweep, plus a `k=10` comparison across colour, HOG, and ResNet50).
- **UMAP** (`5,000` stratified images, `n_neighbors=15`, `min_dist=0.1`) to map local neighbourhoods in 2-D.
- **Hierarchical Ward Clustering** (`1,000` stratified images) with a truncated dendrogram.

### Visual Grid Arrangements (`src/visual_grid.py`, Phase 7)
The grid generator can arrange any balanced or category-filtered image set in **three main ways** (plus PCA-2D):
1. **Original / Raster Order:** Sorted strictly by dataset order and category label.
2. **Random Order:** Shuffled with a fixed seed (`seed=42`).
3. **Similarity-Based Order:** Either a **Greedy Nearest-Neighbour Chain** starting from a chosen query, or an **Optimal 2-D Embedding Grid** using the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) on `UMAP-2` or `PCA-2` coordinates. Similar images sit right next to each other horizontally and vertically.

---

## 6. Setup and Installation

```powershell
# 1. Clone the repository and open the folder
git clone <YOUR_GITHUB_REPO_URL>
cd visai_mini_project

# 2. Create and activate a virtual environment (Python 3.12 recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies (extra-index-url is needed for CPU-only PyTorch wheels)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

> **Note:** Large `data/processed/*.npy` files (about `402 MB`) are ignored by Git. After placing the EuroSAT RGB folders in `EuroSAT_RGB_data/`, run notebooks `01` to `04` once before opening the apps. Phase 4 caches pretrained ResNet50 weights in `.cache/torch/` and saves 10% checkpoint chunks so CPU extraction can resume safely if interrupted.

---

## 7. How to Run the Three Applications

All three apps live in `app/`, reuse the shared `VisualExplorer` backend from `app/main.py`, and are **tested and working** without running feature extraction again:

### 1. Native Python CLI (`app/main.py`)
```powershell
python app/main.py --summary
python app/main.py --search --query-id EUROSAT_20302 --feature resnet50 --top-k 10
python app/main.py --compare --query-id EUROSAT_10448 --top-k 5
python app/main.py --grid --arrangement similarity_2d --grid-size 8 --out outputs/my_grid.png
```
**Status:** Tested and verified. Prints the dataset summary, ranked matches, cross-category counts, and exports grid PNGs.

### 2. Gradio Web Application (`app/app_gradio.py`)
```powershell
python app/app_gradio.py
```
**Status:** Tested and verified. Includes 4 tabs: Dataset Gallery, Similarity Search, Compare 3 Methods, and Visual Grid Arrangements. Opens locally at `http://127.0.0.1:7860`.

### 3. Streamlit Dashboard (`app/app_streamlit.py`)
```powershell
streamlit run app/app_streamlit.py
```
**Status:** Tested and verified (`0` exceptions, `0` deprecation warnings). Includes 4 tabs: Overview and Gallery, Similarity Search, Compare 3 Methods, and Visual Grid Explorer with PNG download. Opens locally at `http://localhost:8501`.

---

## 8. Key Visual Examples and Findings

### Hidden Cross-Category Pairs Found by ResNet50
![Top Cross-Category ResNet50 Pairs](outputs/phase5_hidden_cross_category_pairs.png)

Even with ResNet50, images from different labels can look very close. Examples include `Forest (EUROSAT_05792)` and `SeaLake (EUROSAT_26738)` (`cos = 0.943`), `PermanentCrop (EUROSAT_16340)` and `HerbaceousVegetation (EUROSAT_08646)` (`0.919`), and `Residential (EUROSAT_19853)` and `Industrial (EUROSAT_13604)` (`0.874`).

### Side-by-Side Comparison Across Colour, HOG and ResNet50
![3-Method Similarity Comparison on Highway](outputs/phase5_comparison_highway.png)

On `EUROSAT_10448` (`Highway`), HSV colour pulled `7/10` `Industrial` images because they share cool blue-gray tones. ResNet50 focused on the sweeping road curves instead. Across `1,000` stratified queries searched against all `27,000` images:

| Method | Top-1 Same | Top-1 Cross | Top-10 Cross | Best Cross > Own Class Mean | K-Means Purity (`k=10`) |
|---|---:|---:|---:|---:|---:|
| HSV Colour (96-D) | 79.2% | 20.8% | 28.71% | 100.0% | 37.19% |
| HOG (1,764-D) | 40.5% | 59.5% | 64.80% | 96.5% | 43.78% |
| ResNet50 (2,048-D) | **90.8%** | **9.2%** | **12.80%** | **99.6%** | **69.96%** |

Agreement between the three methods was very low. Mean Top-10 **Jaccard overlap** was `0.0024` (`color` and `hog`), `0.0039` (`hog` and `resnet50`), and `0.0347` (`color` and `resnet50`).

### Unsupervised Clusters vs. Original Labels (UMAP)
![UMAP Clusters vs Original Labels](outputs/phase6_umap_clusters_vs_labels.png)

- Peak K-Means silhouette occurs at **`k = 6` (`0.1626`)**, not `k = 10` (`0.1489`).
- Without labels, K-Means splits **`SeaLake`** into deep navy ocean (`99.1%` pure) and turquoise coastal water (`96.9%` pure). It also splits **`HerbaceousVegetation`** into dry tan scrub and dark lush vegetation.
- **`Highway`** disappears as its own cluster (`2.005` bits entropy) because roads blend with surrounding fields, pastures, and rivers.

### Visual Grid Arrangements (Same 100 Images)
![Grid Arrangements Comparison](outputs/phase7_grid_arrangements_comparison.png)

| Arrangement | ResNet50 Adj. Cos | HSV Colour Adj. Cos | HOG Adj. Cos | Same-Label Neighbours |
|---|---:|---:|---:|---:|
| Original / Raster | 0.4577 | 0.3939 | 0.7178 | 50.00% |
| Random (`seed=42`) | 0.3381 | 0.3139 | 0.6962 | 6.67% |
| Similarity NN Chain | 0.5115 | 0.4239 | 0.7150 | 33.33% |
| **Similarity UMAP-2D** | **0.5643** | **0.4714** | **0.7195** | **55.00%** |

---

## 9. Limitations and Future Improvements

- **Resolution and Colour Cast:** `64 × 64` patches (~10 m/pixel) blur fine details, and EuroSAT RGB has a cool blue tint (`Forest` averages more blue than green). Multispectral Sentinel-2 bands or white-balance correction could help separate dark vegetation from water.
- **HOG Smooth-Surface Issue:** Flat regions produce weak, evenly spread HOG orientation vectors that match unrelated classes at high cosine scores. Combining HOG with local contrast variance would help reduce false matches.
- **ImageNet Domain Shift:** ResNet50 was trained on everyday photos rather than overhead satellite imagery. Adding optional **CLIP** or satellite-pretrained embeddings would be a useful next step.
- **Human Evaluation Pending:** Experiment 4 includes a blinded 20-pair rating sheet (`outputs/phase9_exp4_human_eval_pairs.png` and `outputs/phase9_exp4_human_eval_sheet.csv`), currently `0/20` filled. Collecting real ratings from classmates will allow honest Spearman rank correlation analysis.
- **Scope Boundary:** Visual similarity reflects surface pixels only. This project makes **no claims** about income, inequality, urban development, or other socioeconomic conditions.

---

## 10. AI Usage Disclosure
AI tools were used only for limited assistance with identifying and resolving a few coding errors and maintaining consistent formatting across Markdown (.md) files. All core work, implementation, analysis, and project decisions were carried out independently.


---

## References
- Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IEEE JSTARS, 12(7), 2217-2226.
- Dalal, N., & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection.* CVPR.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- McInnes, L., Healy, J., & Melville, J. (2018). *UMAP: Uniform Manifold Approximation and Projection.* arXiv:1802.03426.
