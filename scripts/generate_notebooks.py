"""
scripts/generate_notebooks.py
=============================
Generates the 6 college presentation Jupyter notebooks under notebooks/.
"""

import json
from pathlib import Path

notebook_specs = [
    (
        "01_data_exploration.ipynb",
        [
            "# 01 - Data Loading & Exploration\n\nInspects the Microsoft GeoLife GPS Trajectories dataset (.plt format), header parsing, and spatial coverage.",
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()))\n\nimport pandas as pd\nfrom src.config_loader import PATHS\nfrom src.data_loader import scan_dataset, list_users, load_trajectories\n\nprint('Scanning dataset at:', PATHS['raw_data'])",
            "summary = scan_dataset(PATHS['raw_data'])\nprint(f\"Users: {summary['n_users']}, Files: {summary['n_traj_files']}, Users with labels: {summary['n_labeled_users']}\")",
            "# Load first 2 users\ndf_sample = load_trajectories(PATHS['raw_data'], user_ids=['000', '001'], max_per_user=5)\nprint('Sample GPS Points:')\ndf_sample.head()",
        ],
    ),
    (
        "02_preprocessing.ipynb",
        [
            "# 02 - GPS Data Cleaning & Preprocessing\n\nRemoves GPS jumps (>300 m/s), invalid coordinates, timestamps, duplicates, and short trajectories.",
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()))\n\nimport pandas as pd\nfrom src.config_loader import PATHS\nfrom src.data_loader import load_trajectories\nfrom src.preprocessing import clean_gps_dataframe, get_cleaning_report",
            "raw_df = load_trajectories(PATHS['raw_data'], user_ids=['000'], max_per_user=10)\ncleaned_df = clean_gps_dataframe(raw_df)\nreport = get_cleaning_report(raw_df, cleaned_df)\nprint('Cleaning Report:', report)",
            "cleaned_df.describe()",
        ],
    ),
    (
        "03_feature_extraction.ipynb",
        [
            "# 03 - Feature Extraction (Route, Duration, Stops)\n\nExtracts route distance, duration, speeds, stops, and resampled trajectories.",
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()))\n\nimport pandas as pd\nfrom src.config_loader import PATHS\nfrom src.feature_extraction import extract_features_from_dataframe",
            "gps_df = pd.read_csv(PATHS['processed_data'] / 'gps_subset.csv')\nfeatures_df = extract_features_from_dataframe(gps_df)\nprint('Extracted Features:')\nfeatures_df[['trip_id', 'total_distance_m', 'duration_s', 'avg_speed_ms', 'num_stops']].head()",
        ],
    ),
    (
        "04_distance_metrics.ipynb",
        [
            "# 04 - Distance Metric Analysis (Euclidean, DTW, Cosine)\n\nComputes and validates pairwise distance matrices across feature vectors and trajectories.",
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()))\n\nimport numpy as np\nimport pandas as pd\nfrom src.config_loader import PATHS\nfrom src.distance_metrics import compute_euclidean_distance_matrix, compute_cosine_distance_matrix, compute_dtw_distance_matrix",
            "features_df = pd.read_csv(PATHS['processed_data'] / 'trip_features.csv')\ntrajectories = np.load(PATHS['processed_data'] / 'trip_trajectories_resampled.npy')\n\nd_euc, _ = compute_euclidean_distance_matrix(features_df)\nd_cos, _ = compute_cosine_distance_matrix(features_df)\nd_dtw = compute_dtw_distance_matrix(trajectories)\nprint('Euclidean mean:', d_euc.mean(), 'Cosine mean:', d_cos.mean(), 'DTW mean:', d_dtw.mean())",
        ],
    ),
    (
        "05_clustering_and_evaluation.ipynb",
        [
            "# 05 - Clustering & Evaluation\n\nAgglomerative Hierarchical Clustering with precomputed distance matrices and Silhouette evaluation.",
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()))\n\nimport numpy as np\nimport pandas as pd\nfrom src.config_loader import PATHS\nfrom src.clustering import run_clustering_across_metrics\nfrom src.evaluation import evaluate_distance_metrics",
            "matrices = {\n    'Euclidean': np.load(PATHS['models'] / 'dist_euclidean.npy'),\n    'Cosine': np.load(PATHS['models'] / 'dist_cosine.npy'),\n    'DTW': np.load(PATHS['models'] / 'dist_dtw.npy'),\n}\nclusters = run_clustering_across_metrics(matrices, n_clusters=3)\neval_df = evaluate_distance_metrics(matrices, clusters)\nprint('Baseline Evaluation (k=3):')\neval_df",
        ],
    ),
    (
        "06_experimental_analysis.ipynb",
        [
            "# 06 - Experimental Analysis & Comparative Sweeps\n\nAnalyzes clustering performance across k in [2..8] and summarizes why DTW is superior.",
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()))\n\nimport pandas as pd\nfrom src.config_loader import PATHS\n\nsweep_df = pd.read_csv(PATHS['tables'] / 'metric_comparison_sweep.csv')\nprint('Cluster Sweeps (k=2..8):')\nsweep_df",
        ],
    ),
]

nb_dir = Path("notebooks")
nb_dir.mkdir(parents=True, exist_ok=True)

for fname, cells in notebook_specs:
    nb = {
        "cells": [
            {
                "cell_type": "markdown" if i == 0 else "code",
                "metadata": {},
                "source": [line + "\n" for line in cell.split("\n")],
                "execution_count": None,
                "outputs": [],
            }
            for i, cell in enumerate(cells)
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.5"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    with open(nb_dir / fname, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

print(f"Generated {len(notebook_specs)} Jupyter notebooks in {nb_dir}")
