# Comparative Distance-Metric Analysis of Trip-Log Route and Duration Features for Travel-Pattern Grouping

A complete Python-based Machine Learning project that analyses real-world GPS trajectory data from the Microsoft GeoLife dataset. The project extracts route, duration, and stop-frequency features from GPS trips, compares three distance metrics (Euclidean, DTW, Cosine), groups trips using hierarchical clustering, and presents results through an interactive Streamlit dashboard.

---
Website Link -- https://gps-based-travel-pattern-analysis-system-jvtjitapelkyjvp2iwraj.streamlit.app/

## Table of Contents

1. [Project Introduction](#1-project-introduction)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Dataset Description](#4-dataset-description)
5. [Technologies Used](#5-technologies-used)
6. [Project Architecture](#6-project-architecture)
7. [Data Preprocessing](#7-data-preprocessing)
8. [Feature Extraction](#8-feature-extraction)
9. [Distance Metrics Explained](#9-distance-metrics-explained)
10. [Clustering Methodology](#10-clustering-methodology)
11. [Evaluation Metrics](#11-evaluation-metrics)
12. [Experimental Results](#12-experimental-results)
13. [Dashboard Features](#13-dashboard-features)
14. [Installation Instructions](#14-installation-instructions)
15. [How to Run the ML Pipeline](#15-how-to-run-the-ml-pipeline)
16. [How to Launch the Dashboard](#16-how-to-launch-the-dashboard)
17. [Limitations and Future Scope](#17-limitations-and-future-scope)

---

## 1. Project Introduction

GPS trajectory data records how people move through space and time. When we have thousands of such trajectories, we can ask: *which trips are similar?* Answering this question requires a way to measure the **distance** (or dissimilarity) between trips — and different mathematical distance functions can produce very different groupings.

This project systematically compares three distance metrics — Euclidean Distance, Dynamic Time Warping (DTW), and Cosine Distance — to determine which is most effective at grouping similar GPS travel patterns together.

---

## 2. Problem Statement

**Research Question:** *Which distance metric — Euclidean, DTW, or Cosine — is more effective for grouping similar travel patterns based on GPS route, duration, and stop-frequency information?*

GPS trajectories vary in length (number of points), duration, speed, and geographic extent. A good distance metric must handle these variations while capturing genuine similarity between trips.

---

## 3. Objectives

| # | Objective |
|---|-----------|
| 1 | Extract route, duration, and stop-frequency features from real GeoLife GPS data |
| 2 | Implement and compare Euclidean Distance, DTW, and Cosine Distance |
| 3 | Group similar trips using Agglomerative Hierarchical Clustering |
| 4 | Evaluate cluster quality using Silhouette Score, ARI (where labels exist), and NMI |
| 5 | Present results through an interactive Streamlit dashboard |

---

## 4. Dataset Description

### Microsoft GeoLife GPS Trajectories

| Property | Detail |
|----------|--------|
| **Source** | Microsoft Research Asia |
| **Download** | https://www.microsoft.com/en-us/download/details.aspx?id=52367 |
| **Size** | ~298 MB (compressed), ~1.7 GB extracted |
| **Users** | 182 users |
| **Trajectories** | 17,621 trajectory files |
| **GPS Points** | 24,876,978 points |
| **Period** | April 2007 – August 2012 |
| **Format** | `.plt` files (plain-text CSV with 6-line header) |
| **Labels** | 73 of 182 users have transportation-mode labels (walk, bus, car, bike, etc.) |

### PLT File Format

Each `.plt` file has exactly **6 header lines** (always skip them), followed by one GPS record per line:

```
Latitude, Longitude, 0, Altitude(feet), DaysSince1899, Date, Time
```

**Example:**
```
39.906631,116.385564,0,492,39745.1864583333,2008-10-23,04:28:30
```

### Label File Format (labels.txt — only 73 users)

```
Start Time              End Time                Transportation Mode
2008/10/23 02:53:04     2008/10/23 11:11:12     walk
2008/10/23 11:11:12     2008/10/23 23:08:12     bus
```

> **Important:** Labels are time-interval annotations, NOT direct trip labels. They require careful joining to individual trajectories.

---

## 5. Technologies Used

| Category | Library | Purpose |
|----------|---------|---------|
| Data Processing | `pandas`, `numpy` | DataFrames, numerical computing |
| Geospatial | `geopy` | Coordinate validation |
| Distance Metrics | `scipy`, `tslearn` | Euclidean, Cosine, DTW |
| Machine Learning | `scikit-learn` | Clustering, evaluation metrics |
| Visualisation | `matplotlib`, `seaborn`, `plotly` | Charts and figures |
| GPS Map | `folium`, `streamlit-folium` | Interactive route maps |
| Dashboard | `streamlit` | Web application |
| Configuration | `pyyaml` | Settings management |
| Testing | `pytest` | Unit tests |
| Notebooks | `jupyter` | Exploration notebooks |

---

## 6. Project Architecture

```
INT-396PROJ/
│
├── config/
│   └── settings.yaml           ← Central configuration (thresholds, paths)
│
├── data/
│   ├── raw/                    ← GeoLife dataset (NOT in git — download separately)
│   │   └── Data/000-181/Trajectory/*.plt
│   └── processed/              ← Cleaned CSVs generated by scripts
│
├── scripts/
│   ├── phase1_explore.py       ← Dataset inspection & loading
│   ├── phase2_preprocess.py    ← Cleaning & feature extraction
│   ├── phase3_distances.py     ← Euclidean, DTW, Cosine matrix computation
│   ├── phase4_clustering.py    ← Hierarchical clustering
│   ├── phase5_evaluation.py    ← ARI, NMI, Silhouette evaluation
│   └── phase6_experiments.py   ← Comparative experiments
│
├── src/
│   ├── config_loader.py        ← Loads settings.yaml
│   ├── data_loader.py          ← Reads .plt files, builds DataFrames
│   ├── preprocessing.py        ← GPS cleaning, outlier removal
│   ├── feature_extraction.py   ← Route / duration / stop features
│   ├── distance_metrics.py     ← Euclidean, Cosine, DTW implementations
│   ├── clustering.py           ← Agglomerative clustering wrapper
│   └── evaluation.py           ← Cluster quality metrics
│
├── dashboard/
│   ├── app.py                  ← Main Streamlit app
│   └── components/             ← Page modules
│
├── results/
│   ├── figures/                ← Saved PNG plots
│   ├── tables/                 ← CSV result tables
│   └── models/                 ← Saved cluster assignments
│
├── tests/
│   ├── test_phase1.py          ← Data loading & cleaning tests
│   ├── test_phase2.py          ← Feature extraction tests
│   ├── test_phase3.py          ← Distance metric tests
│   ├── test_phase4.py          ← Clustering tests
│   └── test_phase5.py          ← Evaluation metric tests
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_extraction.ipynb
│   ├── 04_distance_metrics.ipynb
│   ├── 05_clustering_and_evaluation.ipynb
│   └── 06_experimental_analysis.ipynb
│
├── conftest.py                 ← pytest path configuration
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 7. Data Preprocessing

The raw GeoLife data requires careful cleaning before analysis. All cleaning thresholds are defined in `config/settings.yaml`.

### Cleaning Steps (in order)

| Step | What it removes | Why |
|------|----------------|-----|
| NaT timestamps | GPS points with no valid time | Cannot sort or compute duration |
| Null coordinates | Rows with missing lat/lon | Cannot compute distances |
| Out-of-range values | lat ∉ [−90, 90], lon ∉ [−180, 180], alt ∉ [−500, 9000] m | Sensor errors / file corruption |
| Duplicate records | Same trip + same timestamp | Double-recorded GPS pings |
| Speed jumps | Consecutive points implying speed > 300 m/s | GPS satellite "teleportation" artefacts |
| Short trajectories | Trips with < 10 GPS points | Too sparse for meaningful feature extraction |

### Speed Jump Detection

For each consecutive pair of GPS points, we compute:

```
speed (m/s) = haversine_distance(p1, p2) / time_delta(p1, p2)
```

If `speed > 300 m/s` (configurable), the **later** point is flagged as a jump and removed. This threshold (≈1,080 km/h) is generous enough to include commercial aircraft but filters out satellite position glitches.

---

## 8. Feature Extraction

Three feature groups are extracted per trip.

### Route Features
| Feature | Description |
|---------|-------------|
| `start_lat`, `start_lon` | First GPS point coordinates |
| `end_lat`, `end_lon` | Last GPS point coordinates |
| `total_distance_m` | Sum of Haversine distances between consecutive points |
| `num_points` | Number of GPS recordings |
| `coordinate_sequence` | Ordered [(lat, lon)] list (used for DTW) |

### Duration Features
| Feature | Description |
|---------|-------------|
| `start_time`, `end_time` | Trajectory start and end timestamps |
| `duration_s` | Total trip duration in seconds |
| `avg_interval_s` | Mean time between consecutive GPS points |
| `avg_speed_ms` | `total_distance_m / duration_s` |
| `max_speed_ms` | Maximum instantaneous speed (after outlier removal) |

### Stop-Frequency Features

A **stop** is detected when a device stays within a spatial radius for a minimum time:

| Parameter | Default | Configured in |
|-----------|---------|--------------|
| Spatial radius | 50 m | `config/settings.yaml → stops.spatial_radius_m` |
| Minimum stop duration | 60 s | `stops.min_stop_duration_s` |
| Maximum gap allowed | 300 s | `stops.max_gap_s` |

| Feature | Description |
|---------|-------------|
| `num_stops` | Count of detected stop events |
| `avg_stop_duration_s` | Mean duration of stop events |
| `total_stop_duration_s` | Sum of all stop durations |
| `stops_per_hour` | `num_stops / (duration_s / 3600)` |

> **Limitation:** Stop detection is sensitive to GPS sampling rate. Sparse trajectories (1 point per minute) may miss short stops. This is documented and acknowledged in the experimental results.

---

## 9. Distance Metrics Explained

### A. Euclidean Distance

**What it uses:** A fixed-length numeric vector of 12 features (route + duration + stop features), scaled with `StandardScaler`.

**Formula:**
$$d_{Euclidean}(A, B) = \sqrt{\sum_{i=1}^{n} (a_i - b_i)^2}$$

**When it works well:** When trips have comparable feature scales and the numeric summary captures the similarity you care about.

**Limitation:** Collapses the entire trip into a single vector — loses all temporal/spatial ordering information.

---

### B. Cosine Distance

**What it uses:** Same 12-feature vector as Euclidean.

**Formula:**
$$d_{Cosine}(A, B) = 1 - \frac{A \cdot B}{\|A\| \cdot \|B\|}$$

**When it works well:** When you care more about the *direction* (shape/proportion) of features rather than their absolute scale — for example, two trips that are proportionally similar but one is twice as long.

**Limitation:** Treats zero vectors as undefined; insensitive to magnitude differences.

---

### C. Dynamic Time Warping (DTW)

**What it uses:** Ordered sequence of GPS coordinates resampled to a fixed length (default 50 points) using linear interpolation. This preserves the spatial *path* of the journey.

**How DTW works:** Unlike point-to-point Euclidean alignment, DTW finds the *optimal alignment* between two sequences by allowing time-warping — stretching or compressing portions of one sequence to match the other. This means two trips that follow the same route but at different speeds will still be recognised as similar.

```
Sequence A: p1 → p2 → p3 → p4 → p5
Sequence B: q1 → q2 ─────── q3 → q4

DTW aligns: p3 ↔ q2, p4 ↔ q2, p5 ↔ q3  (q2 is reused)
```

**When it works well:** When trips follow the same geographic path but vary in duration or GPS sampling density.

**Limitation:** More computationally expensive than Euclidean/Cosine. Resampling introduces approximation.

---

## 10. Clustering Methodology

**Algorithm:** Agglomerative Hierarchical Clustering (`sklearn.cluster.AgglomerativeClustering`)

**Why hierarchical?** It accepts a **precomputed distance matrix** directly, so we can plug in any of our three custom distance matrices without restriction. K-Means requires Euclidean space and cannot use DTW distances.

**Linkage:** `average` linkage (UPGMA) — computes the mean distance between all pairs of points in two clusters. Avoids the chaining problem of single linkage and the sensitivity of complete linkage to outliers.

**Number of clusters:** Default = 3. Also tested: 2, 4, 5, 6, 7, 8 (see Phase 6 experiments).

---

## 11. Evaluation Metrics

### Silhouette Score (primary — always computed)
Measures how similar each point is to its own cluster compared to other clusters. Range: [−1, +1]. Higher is better.

> Does NOT require ground-truth labels.

### Adjusted Rand Index (ARI) — where labels are available
Measures agreement between clustering and ground-truth labels, corrected for chance. Range: [−1, +1]; 0 = random, 1 = perfect.

### Normalised Mutual Information (NMI) — where labels are available
Measures the mutual information between clustering and ground-truth labels, normalised to [0, 1].

> **Important note:** GeoLife transportation-mode labels (walk, bus, car, etc.) are only available for 73 of 182 users, and they are time-interval labels, not direct trip-purpose labels. This project uses them to compute ARI/NMI only where a reliable join is possible. Where labels are unavailable, only the Silhouette Score is reported.

---

## 12. Experimental Results

The comparative experiment was conducted across 99 real-world GPS trajectories from the Microsoft GeoLife dataset. Three distance matrices were calculated and clustered using Agglomerative Hierarchical Clustering with average linkage.

### Baseline Comparison ($k = 3$ Clusters)

| Metric | Representation | Number of Clusters ($k$) | Silhouette Score | ARI | NMI | Academic Finding |
|:---|:---|:---:|:---:|:---:|:---:|:---|
| **Dynamic Time Warping (DTW)** | Resampled $(50 \times 2)$ Coordinate Trajectories | **3** | **0.7190** | *N/A* | *N/A* | **Superior separation.** Aligns ordered geographic paths directly without distorting spatial curves. |
| **Euclidean Distance** | Standardized 12-dim Feature Vector | **3** | **0.4827** | *N/A* | *N/A* | Moderate separation. Compresses entire routes into scalar summaries; sensitive to duration outliers. |
| **Cosine Distance** | Standardized 12-dim Feature Vector | **3** | **0.4249** | *N/A* | *N/A* | Lowest separation on scalar vectors; sensitive only to directional ratios rather than spatial extent. |

*Note on Ground Truth*: GeoLife raw data does not provide semantic trip-purpose labels (such as leisure vs. business vs. pilgrimage). In accordance with academic research integrity, ARI and NMI are documented as *N/A* rather than fabricated.

### Cluster Sweep Across $k \in [2..8]$

| Number of Clusters ($k$) | Euclidean Silhouette | Cosine Silhouette | DTW Silhouette | Optimal Metric |
|:---:|:---:|:---:|:---:|:---:|
| **2** | 0.5848 | 0.4120 | **0.6392** | **DTW** |
| **3** | 0.4827 | 0.4249 | **0.7190** | **DTW** |
| **4** | 0.4698 | 0.4948 | **0.7147** | **DTW** |
| **5** | 0.4515 | 0.5062 | **0.7205** | **DTW** |
| **6** | 0.3912 | 0.4873 | **0.6761** | **DTW** |
| **7** | 0.3681 | 0.4657 | **0.6469** | **DTW** |
| **8** | 0.3217 | 0.4640 | **0.6331** | **DTW** |

---

## 13. Dashboard Features

### Page 1 — Overview
KPI cards: total trips, total distance, average duration, average stops, users. Dataset information panel.

### Page 2 — GPS Route Map
Interactive Folium map showing 10–20 selected routes at a time (compact, town-level view). Start/end markers, stop locations, route colour by cluster or user.

### Page 3 — Trip Clustering
Cluster distribution charts, per-cluster trip counts, cluster comparison.

### Page 4 — Distance Metric Comparison
Side-by-side Silhouette, ARI, NMI scores. Distance matrix heatmaps. Bar chart comparison.

### Page 5 — Results & Downloads
Final comparison table. Downloadable CSVs for processed data, cluster assignments, and metric results.

---

## 14. Installation Instructions

### Prerequisites
- Python 3.12.x
- pip (comes with Python)
- Git (optional, for version control)

### Step 1 — Clone or navigate to the project

```bash
cd C:\Users\HP\Desktop\INT-396PROJ
```

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Download the GeoLife dataset

1. Go to: https://www.microsoft.com/en-us/download/details.aspx?id=52367
2. Download `GeoLifeGPSTrajectories1.3.zip` (~298 MB)
3. Extract so the structure is:
   ```
   data/raw/Data/000/Trajectory/
   data/raw/Data/001/Trajectory/
   ...
   data/raw/Data/181/Trajectory/
   ```

---

## 15. How to Run the ML Pipeline

Run phases in order. Each phase saves its outputs for the next phase.

```bash
# Phase 1 — Dataset inspection and loading
python scripts/phase1_explore.py

# Phase 2 — Preprocessing and feature extraction
python scripts/phase2_preprocess.py

# Phase 3 — Distance matrix computation
python scripts/phase3_distances.py

# Phase 4 — Clustering
python scripts/phase4_clustering.py

# Phase 5 — Evaluation and comparison
python scripts/phase5_evaluation.py

# Phase 6 — Experiments (optional — runs all above with variations)
python scripts/phase6_experiments.py
```

### Run all tests

```bash
pytest tests/ -v
```

### Run tests with coverage

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## 16. How to Launch the Dashboard

> Run the ML pipeline at least through Phase 5 before launching the dashboard.

```bash
streamlit run dashboard/app.py
```

The dashboard opens at: `http://localhost:8501`

---

## 17. Limitations and Future Scope

### Current Limitations

| Limitation | Impact |
|------------|--------|
| GeoLife labels cover only 73/182 users | ARI/NMI only computed for labelled subset |
| Labels are time-interval annotations | Joining to trips introduces approximation |
| DTW computed on resampled 50-point sequences | Long routes lose detail |
| Stop detection is threshold-sensitive | Different thresholds produce different stop counts |
| Data is from 2007–2012 (Beijing-centric) | May not generalise to other cities or eras |

### Future Scope

- Use `dtaidistance` for faster DTW with pruning (LB_Keogh)
- Try DBSCAN clustering (no need to specify k)
- Apply deep trajectory embeddings (e.g. t2vec, TrajCL)
- Build a live GPS import tool for personalised trip analysis
- Extend to multi-city comparisons

---

## Acknowledgements

**Dataset:** Zheng, Yu, et al. "GeoLife: A Collaborative Social Networking Service among User, Location and Trajectory." IEEE Data Engineering Bulletin, 2010.

**Project developed as part of:** College ML project — INT-396
