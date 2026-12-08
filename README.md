# Smart Room Occupancy Detection

A university machine learning project that predicts whether an office is **unoccupied (0)** or **occupied (1)** using five environmental measurements. The official notebook is [Occupancy_Detection_Experiment_3_Stratified.ipynb](Occupancy_Detection_Experiment_3_Stratified.ipynb). The Streamlit demo uses its fitted KNN classifier and scaler.

## Data and exploration

The three original UCI files in `data/` provide **20,560 readings**. The target was derived from time-stamped photographs. There are no exact duplicate records. The notebook checks data quality and explores training values with descriptive statistics, class counts, histograms, boxplots and a correlation heatmap.

**Attribution** — Luis Candanedo (2016), *Occupancy Detection*, UCI Machine Learning Repository. The original data files are distributed under CC BY 4.0. [Dataset DOI](https://doi.org/10.24432/C5X01N) · [Dataset license](https://creativecommons.org/licenses/by/4.0/)

| Input | Measurement |
|---|---|
| `Temperature` | Air temperature (°C) |
| `Humidity` | Relative humidity (%) |
| `Light` | Illuminance (lux) |
| `CO2` | Carbon dioxide concentration (ppm) |
| `HumidityRatio` | Water vapor per unit dry air (kg/kg) |

## Method and model comparison

The combined data is split in two stratified steps with seed 42. Timestamps and row identifiers are excluded from model inputs.

| Subset | Rows | Empty | Occupied |
|---|---:|---:|---:|
| Training (70%) | 14,392 | 11,067 | 3,325 |
| Validation (15%) | 3,084 | 2,371 | 713 |
| Test (15%) | 3,084 | 2,372 | 712 |

StandardScaler is fitted on training rows for Logistic Regression, KNN and SVM. Decision Tree and Random Forest use unscaled features. The notebook compares the original five classifier configurations with validation accuracy.

| Model | Training accuracy | Validation accuracy |
|---|---:|---:|
| Logistic Regression | 98.80% | 98.77% |
| **KNN** | **99.25%** | **99.03%** |
| SVM | 98.87% | 98.83% |
| Decision Tree | 100.00% | 98.96% |
| Random Forest | 99.06% | 98.99% |

The Decision Tree has the largest training-to-validation gap, at 1.04 percentage points. **KNN with 11 neighbors** had the highest validation accuracy. The notebook refits KNN and a fresh scaler on the combined training and validation rows (17,476 readings) before predicting the test set. Test scores do not determine the winner.

## Final test results

| Accuracy | Occupied precision | Occupied recall | Occupied F1 |
|---:|---:|---:|---:|
| **99.06%** | 97.50% | 98.46% | 97.97% |

| Actual / Predicted | Unoccupied | Occupied |
|---|---:|---:|
| Unoccupied | 2,354 | 18 |
| Occupied | 11 | 701 |

The model missed 11 occupied readings and flagged 18 empty readings as occupied. See [validation metrics](validation_metrics.csv) and [test metrics](test_metrics.csv) for exact values.

## Installation and usage

Use Python 3.15 with the dependencies pinned in `requirements.txt`. From the repository root:

```bash
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python -m pip install -r requirements.txt
python -m notebook Occupancy_Detection_Experiment_3_Stratified.ipynb
python -m streamlit run app.py
```

The app works with the shipped artifacts before any notebook run. Enter readings in **Single Prediction** to see the label and occupied probability, upload `sample_inputs.csv` in **Batch Prediction**, compare metrics in **Model Performance**, or run a labelled example in **Test Cases**. For Streamlit hosting, use `app.py` as the entry point and include the active artifacts and data files.

To reproduce the artifacts, run all notebook cells. The notebook writes six `exp3_stratified_*` files. Publish them under the active filenames by copying each file with the prefix removed. The prefixed files are local regeneration outputs and are ignored by Git.

## Repository layout

```text
app.py
Occupancy_Detection_Experiment_3_Stratified.ipynb
data/                               # three original UCI files
model.joblib, scaler.joblib         # active inference artifacts
validation_metrics.csv, test_metrics.csv
test_cases.csv, sample_inputs.csv
README.md, requirements.txt, .gitignore
```



## Uses and limitations

The project demonstrates how sensor readings can inform occupancy dashboards and studies of room usage, lighting and ventilation. These results describe an exploratory benchmark in one office. Random splitting can put temporally correlated readings from the same visit in different subsets and make performance look better than it would on future days. The original data files were also evaluated in earlier experiments. New labelled rooms or recording periods are needed to assess real-world performance.

