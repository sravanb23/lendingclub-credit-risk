# LendingClub Credit Risk Modeling Suite

A end-to-end credit risk framework built on the publicly available LendingClub loan dataset,
covering the full expected-loss stack and extending into risk strategy, portfolio monitoring,
and risk-adjusted pricing — mirroring the workflow of a production credit risk team.

---

## Project Structure

```
lendingclub-credit-risk/
│
├── data/
│   ├── raw/              # Original downloaded CSVs (gitignored)
│   ├── processed/        # Cleaned & feature-engineered parquet files
│   └── external/         # Macro data, FRED series, etc.
│
├── notebooks/
│   ├── 01_eda/           # Data ingestion, cleaning, vintage setup
│   ├── 02_scorecard/     # WoE/IV binning & scorecard development
│   ├── 03_pd_model/      # PD models (logistic, XGBoost, calibration)
│   ├── 04_lgd_ead/       # LGD regression, EAD / CCF modeling
│   ├── 05_expected_loss/ # EL roll-up, RAROC, risk-adjusted pricing
│   ├── 06_strategy/      # Cut-off optimization, A/B / champion-challenger
│   └── 07_monitoring/    # KPI dashboards, vintage curves, stress testing
│
├── src/
│   ├── features/         # Feature engineering pipelines
│   ├── models/           # Model classes & training wrappers
│   ├── strategy/         # Decisioning & threshold logic
│   └── utils/            # Shared helpers (plotting, metrics, IO)
│
├── outputs/
│   ├── figures/          # Saved charts
│   ├── reports/          # HTML / PDF summaries
│   └── models/           # Serialised model artefacts (.pkl / MLflow)
│
├── tests/                # pytest unit tests
├── docs/                 # Methodology writeups
├── requirements.txt
├── .env.example
└── README.md
```

---

## Phases

| # | Phase | Key Deliverables |
|---|-------|-----------------|
| 1 | **EDA & Data Prep** | Clean dataset, feature taxonomy, vintage cohort table |
| 2 | **Credit Scorecard** | WoE/IV analysis, scorecard points, Gini / KS / PSI |
| 3 | **PD Model** | Logistic + XGBoost PD, calibration plots, out-of-time validation |
| 4 | **LGD & EAD** | Beta regression for recovery rate, CCF estimation |
| 5 | **Expected Loss** | EL = PD × LGD × EAD, segment-level EL table, RAROC pricing |
| 6 | **Strategy & A/B** | Cut-off sweep, approval rate vs loss trade-off, hypothesis testing |
| 7 | **Portfolio Monitoring** | Vintage curves, KPI dashboard (Dash/Plotly), stress scenarios |

---

## Data

Download from Kaggle:
```bash
kaggle datasets download -d wordsforthewise/lending-club -p data/raw --unzip
```
Or manually from: https://www.kaggle.com/datasets/wordsforthewise/lending-club

---

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

---

## Key Metrics Tracked

- **Discrimination**: Gini coefficient, KS statistic, AUC-ROC
- **Calibration**: Brier score, reliability diagrams, Expected Calibration Error
- **Stability**: PSI (Population Stability Index) over time
- **Business**: Approval rate, expected loss rate, RAROC, net yield

---

## Tech Stack

`Python` · `pandas` · `scikit-learn` · `XGBoost` · `optbinning` · `statsmodels` · `Plotly/Dash` · `MLflow`
