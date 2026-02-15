# Smart Workout Tracking using Machine Learning

End-to-end Python project to:
- process raw accelerometer and gyroscope CSV files,
- engineer time/frequency features,
- train an exercise classifier,
- count exercise repetitions.

## Project structure

```text
data/
  raw/        # input files (already provided)
  interim/    # generated intermediate datasets
models/       # trained model artifact
reports/      # metrics, score tables, confusion matrix
scripts/      # executable pipeline scripts
src/smart_workout/
  ingest.py
  outliers.py
  features.py
  train.py
  repetitions.py
```

## Setup

```bash
python -m pip install -r requirements.txt
```

## Run complete pipeline

```bash
python scripts/run_pipeline.py
```

## Run dashboard

```bash
streamlit run dashboard/app.py
```

## Run stage-by-stage

```bash
python scripts/01_make_dataset.py
python scripts/02_remove_outliers.py
python scripts/03_build_features.py
python scripts/04_train_model.py
python scripts/05_count_repetitions.py
```

## Outputs

- `data/interim/01_data_processed.pkl`
- `data/interim/02_outliers_removed_chauvenets.pkl`
- `data/interim/03_data_features.pkl`
- `models/exercise_classifier.joblib`
- `reports/model_scores.csv`
- `reports/model_metrics.json`
- `reports/confusion_matrix.png`
- `reports/rep_count_report.csv`
- `reports/rep_count_metrics.json`
- `reports/rep_tuning_results.csv`
