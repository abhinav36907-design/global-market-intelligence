# Global Market Intelligence & Portfolio Management System

An end-to-end financial market intelligence platform combining machine learning, portfolio analytics, volatility forecasting and quantitative risk management.

## Overview

The Global Market Intelligence System analyzes historical financial market data across global equities, ETFs and gold. It uses machine learning and quantitative finance techniques to identify market regimes, forecast volatility, evaluate portfolio strategies and measure portfolio risk.

The platform combines a Streamlit dashboard, FastAPI backend and PostgreSQL database hosted on Neon.

## Key Features

### 1. Global Market Analysis
- Historical price analysis across 14 financial assets.
- Asset performance and annualized return metrics.
- Correlation analysis and market comparisons.
- Historical market trends and visualization.

### 2. Market Regime Detection
- Unsupervised market regime classification using K-Means clustering.
- Market momentum and volatility-based feature engineering.
- Regime distribution analysis.
- Regime transition probability analysis.

### 3. Volatility Forecasting
- XGBoost-based volatility forecasting.
- Forward 21-trading-day realized volatility analysis.
- Baseline model comparison.
- Feature importance analysis.

### 4. Portfolio Intelligence
- Portfolio strategy comparison.
- Historical portfolio backtesting.
- Portfolio wealth and performance analysis.
- CAGR, annualized volatility and Sharpe ratio evaluation.
- Portfolio concentration analysis.

### 5. Risk Analytics
- Historical Value at Risk (VaR).
- Conditional Value at Risk (CVaR).
- Parametric VaR.
- Rolling volatility analysis.
- Historical stress testing.
- Component risk contribution.
- VaR backtesting.

### 6. Historical Market Explorer
- Select a historical date and inspect the latest available trading session on or before it.
- Reconstruct 12 market features using price observations available up to the selected date.
- Refit an expanding-history StandardScaler and K-Means model using only data available through that date.
- Review asset momentum, volatility, drawdown and an equal-weight reference portfolio.
- Historical regime output is an in-sample classification, not a forward prediction.

### 7. Asset-Level Research
- Asset-level performance and risk comparison.
- Annualized returns and volatility.
- Daily mean return.
- Historical asset price visualization in the Research & Analytics workspace.

## Supported Assets

The system tracks 14 assets:

| Category | Assets |
|---|---|
| US Equities | AAPL, MSFT, NVDA, AMZN, GOOGL |
| International Equities | ASML, TSM, BABA |
| ETFs | SPY, QQQ, EFA, EEM |
| Gold | GLD, IAU |

## System Architecture

```text
                    USER
                   /    \
                  v      v
        STREAMLIT DASHBOARD       FASTAPI BACKEND
        (Community Cloud)             (Render)
                 |                  /       \
                 v                 v         v
        PROCESSED CSV DATA   NEON POSTGRESQL  PROCESSED CSV DATA
        (repository files)     (market and      (research and
                               asset records)   model outputs)
```

**Architecture note:** The Streamlit dashboard currently loads its processed analytical datasets directly from the repository. The FastAPI backend independently provides API services and connects to Neon PostgreSQL. Direct Streamlit-to-FastAPI integration is not currently implemented.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Visualization | Plotly, Matplotlib |
| Backend | FastAPI, Uvicorn |
| Database | PostgreSQL, Neon |
| Frontend | Streamlit |
| Containerization | Docker, Docker Compose |
| Version Control | Git, GitHub |
| Deployment | Render, Streamlit Community Cloud |

## Project Structure

```text
global-market-intelligence/
│
├── api/
│   ├── database/
│   ├── routes/
│   ├── main.py
│   └── requirements.txt
│
├── dashboard/
│   ├── components/
│   ├── utils/
│   ├── app.py
│   └── requirements.txt
│
├── data/
│   └── processed/
│
├── src/
│
├── tests/
│
├── config/
│
├── .github/
│   └── workflows/
│
├── docker-compose.yml
├── requirements.txt
├── .dockerignore
└── README.md
```

## Deployment

**Live Dashboard:**
https://global-market-intelligence-finance.streamlit.app/

**Backend API:**
https://global-market-intelligence-nxc1.onrender.com/

**API Documentation:**
https://global-market-intelligence-nxc1.onrender.com/docs

**GitHub Repository:**
https://github.com/abhinav36907-design/global-market-intelligence

## Local Installation

### Prerequisites
- Python 3.13
- Git
- Docker Desktop (optional for containerized execution)
- PostgreSQL database connection

### 1. Clone the repository

```bash
git clone https://github.com/abhinav36907-design/global-market-intelligence.git

cd global-market-intelligence
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure and initialize the database

Create a local `.env` file and configure:

```env
DATABASE_URL=postgresql+psycopg://USERNAME:PASSWORD@HOST/DATABASE?sslmode=require
```

Use your own PostgreSQL credentials. Never commit `.env` files or database passwords to GitHub. For a new or empty database, create the schema and load the project's 14 asset records and historical closing prices from the repository root:

```bash
python -m api.database.init_db
python -m api.database.seed_assets
python -m api.database.load_market_data
```

The asset seeding and market-price import are safe to rerun: asset metadata is upserted and existing date/ticker price records are left unchanged.

### 5. Run the FastAPI backend

```bash
uvicorn api.main:app --reload
```

Open:

```text
http://localhost:8000/docs
```

### 6. Run the Streamlit dashboard

In a separate terminal:

```bash
streamlit run dashboard/app.py
```

Open:

```text
http://localhost:8501
```

The dashboard requires the processed CSV datasets included in the repository. Its dashboard-specific dependencies are listed in `dashboard/requirements.txt`.

### Reproducing the main analytical outputs

Run these commands from the repository root when you intentionally want to regenerate the saved datasets and model outputs. They overwrite the corresponding generated files:

```bash
python -m src.models.prepare_volatility_dataset
python -m src.models.prepare_volatility_validation
python -m src.models.train_volatility_model
python -m src.portfolio.backtest_portfolios
python -m src.risk.portfolio_risk_analysis
python -m src.risk.var_backtest
```

The volatility pipeline uses a 21-trading-day target and a chronological cutoff of 31 January 2025. The saved XGBoost model is available in portable JSON format with a separate metadata file; the `.pkl` bundle is retained for Python compatibility. The portfolio backtest generates `monthly_portfolio_weights.csv`, which is required by the portfolio-weights API endpoint.

### Run automated quality checks

```bash
pytest -q
python -m compileall -q api dashboard src tests test_config.py test_db_connection.py
```

The automated suite checks processed-data integrity, dashboard chart construction, historical point-in-time calculations, and API routes using an in-process test database. Live-server endpoint checks are skipped by default. To run them, start FastAPI in one terminal and run this in another:

```powershell
$env:RUN_LIVE_API_TESTS="1"
pytest -q tests/test_api_endpoints.py
```

The PostgreSQL connectivity test is skipped unless `DATABASE_URL` is configured.

### Optional Docker Compose deployment

Copy `.env.docker.example` to `.env.docker`, then replace the placeholder values with a strong local PostgreSQL password. Do not commit `.env.docker`. Start the services from the repository root:

```bash
cp .env.docker.example .env.docker
docker compose up --build
```

Compose waits for PostgreSQL to become healthy, then runs a one-shot database initialization service. That service creates the tables, seeds the 14 asset records and imports the historical market-price CSV before the API starts. The dashboard starts independently and reads processed CSV files directly; it does not call the API.

The dashboard is available at `http://localhost:8501` and the API at `http://localhost:8000/docs`.

## Data and Limitations

- The dashboard analyzes historical market data; it is not a live trading system.
- Historical performance and backtest results do not guarantee future performance.
- Volatility forecasts are model estimates. The existing XGBoost model forecasts forward 21-trading-day realized volatility; it is not a five-day forecast.
- The Historical Market Explorer refits its own two-cluster model on the available history through the selected date. Its regime label is an in-sample historical classification.
- Historical portfolio metrics in the explorer use an equal-weight daily-rebalanced reference proxy, not the custom allocation configured elsewhere in the dashboard.
