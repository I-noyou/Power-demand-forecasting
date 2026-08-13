# ⚡ Power Demand Forecasting

### Power Demand Forecasting for NTPC Korba Beneficiary States

An industrial-oriented, multi-state electricity demand forecasting and
analytics platform designed to analyze historical power demand and
generate future demand forecasts through machine learning and
time-series forecasting.

> **⚠️ DEMO DATA DISCLAIMER**
>
> The current version of this project uses **demo/synthetic data for
> development and demonstration**. It does **not** represent actual NTPC
> operational measurements, confidential NTPC data, or verified
> operational forecasts.

------------------------------------------------------------------------

## 📌 Overview

Electricity demand changes continuously because of factors such as time
of day, day of week, seasonality, holidays, weather, and historical
consumption patterns.

This project provides a complete forecasting workflow:

``` text
Historical Demand Data
        ↓
Data Validation & Cleaning
        ↓
Feature Engineering
        ↓
Time-Series / ML Models
        ↓
Model Evaluation
        ↓
Forecast Generation
        ↓
FastAPI Forecasting Service
        ↓
Interactive Dashboard
```

The platform is designed to support state-level forecasting and can be
extended when reliable real-world datasets become available.

------------------------------------------------------------------------

## 🎯 Objectives

-   Forecast future electricity demand.
-   Support configurable state-level forecasting.
-   Analyze hourly, daily, weekly, and seasonal demand patterns.
-   Compare multiple forecasting approaches.
-   Evaluate models using time-series validation.
-   Provide an interactive dashboard for technical and non-technical
    users.
-   Expose forecasting functionality through a REST API.
-   Provide data-quality and model information.
-   Maintain reproducible model artifacts and configuration.
-   Provide a foundation for future MLOps and production deployment.

------------------------------------------------------------------------

## ✨ Key Features

### 📈 Demand Forecasting

-   Historical demand visualization.
-   Short-term forecasting.
-   Configurable forecast horizons.
-   State-level forecasting.
-   Peak and minimum demand analysis.
-   Forecast trend visualization.
-   Prediction intervals where supported by the model.

### 🤖 Machine Learning

The architecture supports comparison of multiple forecasting approaches,
including:

-   Naive baseline
-   Seasonal Naive
-   Moving Average
-   Linear Regression
-   Random Forest
-   XGBoost
-   LightGBM where available
-   ARIMA/SARIMA where configured
-   LSTM where the dataset size and project configuration support it

The final model is selected using actual evaluation results rather than
assuming that a more complex model is automatically better.

### 📊 Analytics Dashboard

The dashboard provides:

-   Executive / non-technical overview
-   Demand forecast
-   State comparison
-   Demand patterns
-   Model performance
-   Explainability
-   Data quality
-   System/model information

### 🔌 FastAPI

The backend provides a REST API for:

-   health checks
-   states
-   historical demand
-   forecasts
-   model information
-   metrics
-   data-quality information

### 🛡 Data Quality

The pipeline can check for:

-   missing timestamps
-   duplicate records
-   invalid demand values
-   negative demand
-   abnormal values
-   inconsistent sampling intervals
-   missing feature values
-   timestamp issues

------------------------------------------------------------------------

## 🧠 Forecasting Methodology

### Time-Series Features

Depending on the available dataset, the system can generate:

**Calendar features**

-   hour
-   day
-   day of week
-   week
-   month
-   quarter
-   year
-   weekend
-   working day
-   holiday indicators

**Lag features**

-   lag 1
-   lag 6
-   lag 12
-   lag 24
-   lag 48
-   lag 72
-   lag 168

**Rolling features**

-   rolling mean
-   rolling standard deviation
-   rolling minimum
-   rolling maximum

The exact features used by the active model should be inspected from the
project configuration and training artifacts.

### Leakage Prevention

Forecasting features must use only information that would have been
available at prediction time.

The evaluation is designed around chronological/time-series validation
rather than relying on a random train/test split as the primary
forecasting evaluation.

------------------------------------------------------------------------

## 📏 Model Evaluation

The project supports evaluation using:

-   MAE
-   RMSE
-   MAPE
-   sMAPE
-   WAPE

Metrics should be calculated from actual evaluation data.

> **Important:** Accuracy values shown in the application must not be
> interpreted as real NTPC operational performance while the project is
> using demo/synthetic data.

------------------------------------------------------------------------

## 🏗️ Architecture

``` text
                    ┌─────────────────────┐
                    │   Demand Data       │
                    └──────────┬──────────┘
                               ↓
                    ┌─────────────────────┐
                    │ Data Validation     │
                    │ & Cleaning          │
                    └──────────┬──────────┘
                               ↓
                    ┌─────────────────────┐
                    │ Feature Engineering │
                    └──────────┬──────────┘
                               ↓
                    ┌─────────────────────┐
                    │ Forecasting Models  │
                    └──────────┬──────────┘
                               ↓
                    ┌─────────────────────┐
                    │ Model Evaluation    │
                    └──────────┬──────────┘
                               ↓
                    ┌─────────────────────┐
                    │ Forecast Service    │
                    └───────┬─────┬───────┘
                            ↓     ↓
                    ┌──────────┐ ┌─────────────┐
                    │ FastAPI  │ │ Streamlit   │
                    │ Backend  │ │ Dashboard   │
                    └──────────┘ └─────────────┘
```

------------------------------------------------------------------------

## 📁 Suggested Project Structure

``` text
power-demand-forecasting/
│
├── app/
│   ├── api/
│   ├── core/
│   ├── schemas/
│   └── services/
│
├── dashboard/
│   └── ...
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   ├── forecasting/
│   └── monitoring/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── models/
│   ├── trained/
│   └── metadata/
│
├── tests/
│
├── notebooks/
│
├── configs/
│
├── scripts/
│
├── docs/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
└── README.md
```

> The actual repository structure may differ depending on the
> implementation. The README should be kept synchronized with the final
> codebase.

------------------------------------------------------------------------

## 💻 Technology Stack

### Programming

-   Python

### Data & Machine Learning

-   Pandas
-   NumPy
-   Scikit-learn
-   XGBoost
-   LightGBM where configured
-   Statsmodels
-   TensorFlow/Keras where LSTM is configured

### Backend

-   FastAPI
-   Uvicorn
-   Pydantic

### Dashboard

-   Streamlit
-   Plotly

### Testing & Code Quality

-   Pytest
-   Ruff

### Deployment / DevOps

-   Docker
-   Docker Compose
-   GitHub Actions where configured

------------------------------------------------------------------------

## 🚀 Getting Started

### 1. Clone the repository

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd power-demand-forecasting
```

### 2. Create a virtual environment

Windows:

``` powershell
python -m venv .venv
.venv\Scripts\activate
```

Linux/macOS:

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

If the repository uses `pyproject.toml`, follow the project's configured
installation method.

------------------------------------------------------------------------

## ▶️ Run the FastAPI Backend

Use the actual FastAPI entry point configured in the repository.

A common configuration is:

``` bash
uvicorn app.main:app --reload
```

The API is normally available at:

``` text
http://127.0.0.1:8000
```

Swagger documentation:

``` text
http://127.0.0.1:8000/docs
```

------------------------------------------------------------------------

## 📊 Run the Dashboard

Use the actual Streamlit entry point in the repository.

Example:

``` bash
streamlit run dashboard/app.py
```

The dashboard is normally available at:

``` text
http://localhost:8501
```

------------------------------------------------------------------------

## 🔌 API

The project can expose endpoints such as:

``` text
GET  /health
GET  /api/v1/states
GET  /api/v1/history
GET  /api/v1/models
GET  /api/v1/metrics
GET  /api/v1/data-quality
GET  /api/v1/model-info
```

A forecast endpoint is also available when enabled by the current
implementation.

Always use `/docs` as the source of truth for the currently implemented
API.

------------------------------------------------------------------------

## 🖥️ Dashboard

### Executive View

Designed for non-technical users.

It focuses on:

-   current demand
-   expected peak
-   expected minimum
-   demand trend
-   forecast
-   state comparison
-   key insights
-   data/forecast health

Technical ML terminology is kept out of the primary executive
experience.

### Technical View

Designed for ML/data users.

It can expose:

-   model metrics
-   model comparison
-   feature importance
-   explainability
-   residual analysis
-   data quality
-   model metadata

------------------------------------------------------------------------

## 🧪 Testing

Run the test suite:

``` bash
pytest -v
```

Run Ruff:

``` bash
ruff check .
```

If formatting checks are configured:

``` bash
ruff format --check .
```

The project should be considered verified only after the tests are
actually executed successfully.

------------------------------------------------------------------------

## 🐳 Docker

If Docker is configured:

``` bash
docker build -t power-demand-forecasting .
```

For Docker Compose:

``` bash
docker compose config
```

Then:

``` bash
docker compose up --build
```

Docker support depends on the final repository configuration.

------------------------------------------------------------------------

## 📦 Data

The project is designed so that demo data can later be replaced by
reliable real-world or public data.

Expected conceptual schema:

``` text
timestamp
state
demand_mw
```

Optional fields may include:

``` text
temperature
humidity
rainfall
wind_speed
holiday
working_day
```

The actual schema depends on the dataset supplied to the project.

------------------------------------------------------------------------

## ⚠️ Data & Domain Disclaimer

This project is an **engineering and forecasting prototype**.

The current demo dataset is not actual NTPC operational data.

The project does not claim:

-   access to confidential NTPC data
-   official NTPC forecasting capability
-   official beneficiary-state operational limits
-   real-time NTPC grid status
-   operational recommendations for power-system control

Any state list, threshold, forecast, or metric must be verified against
authoritative data before being used for real operational
decision-making.

------------------------------------------------------------------------

## 🔐 Security

Do not commit:

-   API keys
-   passwords
-   cloud credentials
-   private datasets
-   `.env` files containing secrets

Use `.env.example` to document required environment variables.

------------------------------------------------------------------------

## 🔮 Future Improvements

Potential future improvements include:

-   integration with verified public electricity-demand datasets
-   real-time data ingestion
-   weather API integration
-   probabilistic forecasting
-   conformal prediction
-   advanced deep-learning forecasting
-   model registry
-   MLflow integration
-   automated retraining
-   drift monitoring
-   cloud deployment
-   role-based access control
-   alert/notification integration
-   database-backed historical data
-   production-grade observability

------------------------------------------------------------------------

## 📚 Project Status

**Current status: Demo / Development**

The forecasting platform and dashboard are being developed as an
industry-oriented portfolio/research project.

Before production deployment, the system requires:

-   verified real-world data
-   domain validation
-   operational thresholds
-   security review
-   performance testing
-   infrastructure validation
-   monitoring
-   deployment approval

------------------------------------------------------------------------

## 👨‍💻 Author

**Lokesh Kumar Sahu**

B.Tech --- Computer Science & Engineering

Interests: - Machine Learning - Data Science - Backend Development -
Cloud - Cybersecurity

------------------------------------------------------------------------

## ⭐ Disclaimer

This repository is intended for educational, research, portfolio, and
demonstration purposes.

**DEMO DATA --- NOT ACTUAL NTPC OPERATIONAL DATA**
