# Predicting Fetal Wellbeing (CTU-CHB)

Machine learning on intrapartum CTG recordings to detect fetal hypoxia (cord pH < 7.20), using the public
[CTU-CHB Intrapartum Cardiotocography Database](https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/) (552 recordings of fetal heart rate and uterine contractions, 4 Hz, up to 90 minutes before delivery).

## Notebooks

Run them in order. Each one is self-contained, except that notebooks 5–7 read `features_last30.csv`, which notebook 4 creates.

| Notebook | What it does |
|---|---|
| `01_data_exploration.ipynb` | Variables in the dataset, example normal vs. hypoxic traces, pH distribution and class imbalance, recording methods, correlation of clinical variables with pH |
| `02_signal_missingness.ipynb` | How much signal is missing, how it differs for hypoxic vs. normal and ultrasound vs. scalp electrode, effect of a 10% missingness cutoff |
| `03_feature_definitions.ipynb` | Rule-based segmentation of baseline, variability, accelerations, decelerations and contractions, plus a feature vector per time window |
| `04_classification.ipynb` | Logistic regression on last-30-minute features, 5-fold cross-validation, ROC with bootstrap confidence intervals, operating points, class imbalance, clinical variables, signal quality cutoff, prediction 15/30/60 minutes before delivery |
| `05_subgroup_analysis.ipynb` | Model performance and risk scores across demographic and clinical subgroups |
| `06_feature_importance.ipynb` | SHAP feature importance, and the explanation of one false positive and one false negative |
| `07_risk_score_over_time.ipynb` | Risk score updated every minute with a sliding 30-minute window, with SHAP contributions over time |

## Helper code

- `ctu_utils.py`: loads the clinical information (`.hea` files) and signals (`.dat` files), and finds and fills short signal gaps (< 10 s).
- `ctg_features.py`: the segmentation algorithm (`segment`) and feature extraction for a time window (`compute_features`).

## Setup

Tested with Python 3.9.13 and these package versions:

```
pip install numpy==2.0.2 pandas==2.3.3 scipy==1.13.1 scikit-learn==1.6.1 matplotlib==3.9.4 shap==0.49.1 jupyter
```

The dataset must be in the folder `ctu-chb-intrapartum-cardiotocography-database-1.0.0/` next to the notebooks.

Note: in conda environments where `numpy`/`scipy` were installed with pip but `scikit-learn` with conda, the kernel can crash when fitting the logistic regression in notebook 4. Use a clean environment if that happens.

## Main results

- 32.1% of recordings are hypoxic at pH < 7.20 (7.2% at pH < 7.05).
- With CTG features from the last 30 minutes, the AUC is 0.72 (95% CI 0.68–0.77). It drops to about 0.58–0.64 when predicting 15–60 minutes before delivery.
- Adding clinical variables or a signal quality cutoff does not improve performance.
- The most important feature is the standard deviation of the fetal heart rate. Errors are often caused by noisy ultrasound signal or by a worsening that only happens in the last few minutes.
