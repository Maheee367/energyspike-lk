# EnergySpike LK

### Explainable Household Electricity Consumption Surge Prediction Using Classical Ensemble Learning and End-to-End MLOps

## Project Overview

EnergySpike LK is a machine learning project designed to predict the risk of unusual increases in monthly residential electricity consumption in Sri Lanka.

The project investigates whether advanced classical ensemble learning techniques can identify household electricity consumption surges using historical consumption patterns and household-level characteristics.

## Objectives

- Develop a Sri Lanka-specific supervised machine learning dataset.
- Investigate historical electricity consumption patterns.
- Compare conventional machine learning baselines with advanced ensemble models.
- Evaluate predictive performance using time-aware validation.
- Explain model predictions using explainable AI techniques.
- Develop and publicly deploy a user-input prediction application.
- Implement a reproducible machine learning lifecycle using MLOps practices.

## Dataset

The project uses the Residential Electricity Consumption Dataset for Sri Lanka (RECON-SL), released by LIRNEasia with electricity consumption data from Lanka Electricity Company (LECO).

Original dataset: https://zenodo.org/records/15023048

The processed EnergySpike LK dataset will be published following data validation, feature engineering, privacy assessment and temporal leakage checks.

## Proposed Technology Stack

- Python 3.12
- uv
- Pandas and NumPy
- Scikit-learn
- CatBoost, LightGBM and XGBoost
- SHAP
- DVC and DagsHub
- MLflow
- FastAPI
- Docker
- GitHub Actions
- Microsoft Azure

## Project Status

Under development.

## Academic Context

Individual Machine Learning coursework — CM3720, University of Moratuwa.

## Reproducibility

Install the project environment using:

```bash
uv sync
```

## Acknowledgements

The original dataset creators and research organizations are acknowledged for making the RECON-SL dataset available for research.

Full dataset attribution, methodology, evaluation results and deployment instructions will be added as the project progresses.
