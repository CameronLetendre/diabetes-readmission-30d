# Predicting Hospital Readmission Within 30 Days

This project uses hospital records to predict whether a patient with diabetes
will return to the hospital in less than 30 days. It explores the data, prepares
it for analysis, and compares four models: logistic regression, random forest,
XGBoost, and a dense neural network. Records from the same patient are kept
together when splitting the data for training and testing. The models are also
retrained with features from each patient's earlier stays, and SHAP values
explain what drives the tree models' predictions. PCA and UMAP compress the
data, and clustering looks for patient subgroups and tests whether they improve
the tree models.

The data comes from the UCI
[Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
dataset.

## Setup

You need Python installed. Open a terminal in the main project folder and create
an environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Or on macOS / Linux:

```bash
source .venv/bin/activate
```

Install the required packages and Jupyter Notebook:

```bash
python -m pip install -r requirements.txt notebook
```

## Run the project

Download the data from the main project folder. You need internet access for the
first download. Later runs reuse the files in `data/raw/`.

```bash
python scripts/data.py
```

Start Jupyter from the `notebooks/` folder so the notebooks can find their files:

```bash
cd notebooks
python -m notebook
```

Open each notebook in this order and run all its cells from top to bottom:

1. `01_eda.ipynb` — explore the data and make charts. It also checks that
   sorting by `encounter_id` puts each patient's stays in time order.
2. `02_preprocessing.ipynb` — clean and prepare the data, then build and check
   the features from each patient's earlier stays.
3. `03_baseline_logreg.ipynb` — train and evaluate logistic regression.
4. `04_tree_models.ipynb` — train and evaluate random forest and XGBoost, then
   retrain both with the patient-history features added.
5. `05_comparison.ipynb` — compare the models and review the results, including
   the models with and without the patient-history features.
6. `06_imbalance_threshold.ipynb` — test resampling (including SMOTE) against
   class weights and choose a decision threshold.
7. `07_dim_reduction.ipynb` — compress the features with PCA, map the stays in
   2D with UMAP, and save the reduced data for clustering.
8. `08_clustering.ipynb` — cluster the reduced data from 07 with k-means,
   hierarchical clustering and DBSCAN, describe each cluster, and test the
   cluster label as a tree-model feature.
9. `09_neural_network.ipynb` — train and evaluate a dense neural network, with
   and without the patient-history features, and save its test predictions.
10. `10_shap.ipynb` — explain the random forest and XGBoost predictions with
    SHAP values and compare them with permutation importance.

Run notebooks 03 and 04 before 05, 06, 08 and 10 because they load the models
that 03 and 04 save. Run 07 before 08: 08 reads the reduced data that 07 saves.
Run 09 before 05 too: 05 reads the network's saved predictions. Notebook 04 may
take 10 minutes or more because it tunes each tree model twice, with and without
the patient-history features.

Keep the `scripts/` folder with the notebooks: they use its shared code. Saved
models go in `models/`, charts and result tables go in `reports/figures/`, and
the written report is in `reports/`.
