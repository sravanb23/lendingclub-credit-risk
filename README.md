# LendingClub Credit Risk Framework

An end-to-end credit risk modelling framework built on the publicly available LendingClub dataset, covering the full expected loss stack through to portfolio strategy and monitoring.

---

## Overview

The project is structured around the workflow of a production credit risk function — starting from data integrity and feature governance, through PD/LGD/EAD modelling, and ending with strategy decisioning and ongoing portfolio surveillance.

Two modelling decisions are treated explicitly that are often glossed over in academic treatments of this dataset:

**Feature governance:** LendingClub's `grade`, `sub_grade`, and `int_rate` are outputs of their internal pricing engine, not application inputs. Using them in a PD model produces a system that reads back LC's own risk judgment rather than learning from raw credit signals. All models here are trained exclusively on features available at origination.

**Sample selection bias:** The accepted loans dataset represents roughly 10–15% of all applicants. Training on it directly estimates P(default | accepted) rather than P(default | applied). The reject inference phase addresses this by building an acceptance propensity model on the combined accepted/rejected population and applying inverse probability weights to PD training.

---

## Structure

```
notebooks/
  01_eda/                 Data ingestion, feature taxonomy, EDA
  01b_reject_inference/   Propensity model, IPW weight computation
  02_scorecard/           WoE/IV binning, scorecard development
  03_pd_model/            PD — logistic baseline, XGBoost, calibration, OOT validation
  04_lgd_ead/             Two-stage LGD model, EAD
  05_expected_loss/       EL roll-up, RAROC, minimum required yield
  06_strategy/            Cut-off optimisation, champion/challenger, A/B testing
  07_monitoring/          Vintage curves, PSI, KPI dashboard

src/utils/metrics.py      Shared evaluation utilities (Gini, KS, PSI, calibration)
```

---

## Methodology Notes

**PD model** is validated out-of-time on 2016–2018 vintages after training on 2007–2015. Random hold-out validation is treated as a sanity check only — OOT is the performance number that matters. Calibration is applied post-fit using isotonic regression so that predicted probabilities are meaningful as inputs to EL calculations.

**LGD** uses a two-stage approach. The distribution of recovery rates is heavily bimodal — a large fraction of defaults recover nothing, while those that do recover show a continuous distribution. A single regression on this structure performs poorly. Stage 1 models P(recovery > 0), Stage 2 models the conditional recovery rate via log-odds transformation.

**EAD** is treated as loan amount for this term loan product — a documented conservative assumption consistent with industry practice for fixed-rate personal loans.

**Expected Loss** is disaggregated by internally-derived risk bands (not LC grades) and crossed with loan purpose to produce a segment-level EL table. Minimum required yield is derived from a RAROC pricing framework with explicit assumptions on cost of funds, OpEx, and equity charge.

**Strategy** is framed around the approval rate vs. expected loss trade-off curve, with optimal cut-off selection via expected value maximisation rather than arbitrary threshold choice. The A/B testing framework includes power analysis, sample size estimation, and a two-proportion z-test for evaluating strategy changes.

**Monitoring** tracks PSI on both scores and input features, plots vintage curves with predicted vs. actual default rate overlays, and surfaces early warning flags when calibration drift or score instability exceeds defined thresholds.

---

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Download data
kaggle datasets download -d wordsforthewise/lending-club -p data/raw --unzip

jupyter lab
```

---

## Stack

Python · pandas · scikit-learn · XGBoost · optbinning · statsmodels · SHAP · Plotly/Dash · MLflow
