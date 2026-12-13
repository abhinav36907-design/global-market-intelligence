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

### 6. Individual Asset Intelligence
- Asset-level performance analysis.
- Annualized returns and volatility.
- Daily mean return.
- Historical asset price visualization.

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
                   |
                   v
        STREAMLIT DASHBOARD
        (Community Cloud)
                   |
          Historical CSV Data
                   |
                   v
          PROCESSED DATASETS
                   |
                   |
          FASTAPI BACKEND
              (Render)
                   |
                   v
          NEON POSTGRESQL
             DATABASE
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

### 4. Configure database connection

Create a local `.env` file and configure:

```env
DATABASE_URL=postgresql+psycopg://USERNAME:PASSWORD@HOST/DATABASE?sslmode=require
```

Use your own PostgreSQL credentials. Never commit `.env` files or database passwords to GitHub.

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

The dashboard requires the processed CSV datasets included in the repository.

## Data and Limitations

- The dashboard analyzes historical market data; it is not a live trading system.
- Historical performance and backtest results do not guarantee future performance.
- Volatility forecasts are model estimates
