"""
LendingClub Credit Portfolio Monitoring Dashboard
Run: python app.py
Open: http://localhost:8050
"""
import sys, warnings, joblib
warnings.filterwarnings("ignore")
sys.path.insert(0, "../..")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path
from sklearn.metrics import roc_auc_score

import dash
from dash import dcc, html, Input, Output, dash_table

# ── Paths ─────────────────────────────────────────────────────────────
BASE       = Path(__file__).resolve().parent.parent.parent
PROC_DIR   = BASE / "data" / "processed"
MODEL_DIR  = BASE / "outputs" / "models"

# ── Load data ─────────────────────────────────────────────────────────
df = pd.read_parquet(PROC_DIR / "loans_clean.parquet")
xgb_arts  = joblib.load(MODEL_DIR / "xgb_pd.pkl")
xgb_model = xgb_arts["model"]
imputer   = xgb_arts["imputer"]

PD_FEATURES = [
    "fico_mid", "dti", "annual_inc", "loan_amnt", "int_rate",
    "revol_util", "open_acc", "inq_last_6mths", "delinq_2yrs",
    "emp_length_n", "grade_n", "term_months",
    "revol_bal", "total_acc", "pub_rec",
]
avail = [f for f in PD_FEATURES if f in df.columns]
X_imp = imputer.transform(df[avail])
df["pd_hat"] = xgb_model.predict_proba(X_imp)[:, 1]

grade_map = {i: g for i, g in enumerate("ABCDEFG", 1)}
df["grade"] = df["grade_n"].map(grade_map)

vintage_tbl = pd.read_parquet(PROC_DIR / "vintage_table.parquet")

# ── Pre-compute monthly KPIs ──────────────────────────────────────────
monthly = (
    df.groupby(["vintage_year", "vintage_month"])
    .agg(
        n_loans      = ("loan_amnt", "count"),
        total_vol_M  = ("loan_amnt", lambda x: x.sum() / 1e6),
        default_rate = ("is_default", "mean"),
        avg_pd_hat   = ("pd_hat", "mean"),
        avg_int_rate = ("int_rate", "mean"),
        avg_fico     = ("fico_mid", "mean"),
    )
    .reset_index()
)
monthly["period"] = pd.to_datetime(
    monthly["vintage_year"].astype(str) + "-" + monthly["vintage_month"].astype(str).str.zfill(2)
).dt.strftime("%Y-%m")
monthly = monthly.dropna(subset=["period"]).sort_values("period")

YEARS = sorted(df["vintage_year"].dropna().unique().astype(int).tolist())
GRADES = [g for g in "ABCDEFG" if g in df["grade"].unique()]

# ── App layout ────────────────────────────────────────────────────────
app = dash.Dash(__name__, title="LC Credit Dashboard")
app.layout = html.Div([
    html.H1("LendingClub Credit Portfolio Monitor",
            style={"fontFamily": "Arial", "color": "#1a1a2e", "marginBottom": "10px"}),

    # ── Filter bar ────────────────────────────────────────────────────
    html.Div([
        html.Div([
            html.Label("Vintage Year Range"),
            dcc.RangeSlider(
                id="year-slider",
                min=min(YEARS), max=max(YEARS),
                value=[min(YEARS), max(YEARS)],
                marks={y: str(y) for y in YEARS if y % 2 == 0},
                step=1, tooltip={"placement": "bottom"},
            )
        ], style={"width": "55%", "display": "inline-block", "paddingRight": "20px"}),

        html.Div([
            html.Label("Grade Filter"),
            dcc.Dropdown(
                id="grade-dropdown",
                options=[{"label": f"Grade {g}", "value": g} for g in GRADES],
                value=GRADES, multi=True,
            ),
        ], style={"width": "40%", "display": "inline-block"}),
    ], style={"backgroundColor": "#f8f9fa", "padding": "15px",
              "borderRadius": "8px", "marginBottom": "15px"}),

    # ── KPI Cards ─────────────────────────────────────────────────────
    html.Div(id="kpi-cards", style={"marginBottom": "15px"}),

    # ── Charts row 1 ──────────────────────────────────────────────────
    html.Div([
        html.Div(dcc.Graph(id="vol-dr-chart"), style={"width": "60%", "display": "inline-block"}),
        html.Div(dcc.Graph(id="grade-mix-chart"), style={"width": "40%", "display": "inline-block"}),
    ]),

    # ── Charts row 2 ──────────────────────────────────────────────────
    html.Div([
        html.Div(dcc.Graph(id="pd-dist-chart"), style={"width": "50%", "display": "inline-block"}),
        html.Div(dcc.Graph(id="gini-chart"),    style={"width": "50%", "display": "inline-block"}),
    ]),

], style={"fontFamily": "Arial", "padding": "20px", "maxWidth": "1400px", "margin": "auto"})


# ── Callbacks ─────────────────────────────────────────────────────────
@app.callback(
    Output("kpi-cards", "children"),
    Output("vol-dr-chart", "figure"),
    Output("grade-mix-chart", "figure"),
    Output("pd-dist-chart", "figure"),
    Output("gini-chart", "figure"),
    Input("year-slider", "value"),
    Input("grade-dropdown", "value"),
)
def update_dashboard(year_range, selected_grades):
    yr_lo, yr_hi = year_range
    mask = (
        (df["vintage_year"] >= yr_lo) &
        (df["vintage_year"] <= yr_hi) &
        (df["grade"].isin(selected_grades or GRADES))
    )
    filt = df[mask]

    # ── KPI cards ─────────────────────────────────────────────────────
    kpis = [
        ("Total Loans",       f"{len(filt):,}"),
        ("Originations",      f"${filt['loan_amnt'].sum()/1e9:.2f}B"),
        ("Default Rate",      f"{filt['is_default'].mean():.2%}"),
        ("Avg PD (model)",    f"{filt['pd_hat'].mean():.2%}"),
        ("Avg Interest Rate", f"{filt['int_rate'].mean():.2f}%"),
        ("Avg FICO",          f"{filt['fico_mid'].mean():.0f}"),
    ]
    card_style = {
        "display": "inline-block", "width": "15%", "textAlign": "center",
        "backgroundColor": "#e8f4fd", "borderRadius": "8px",
        "padding": "10px", "marginRight": "8px",
    }
    cards = html.Div([
        html.Div([
            html.Div(v, style={"fontSize": "22px", "fontWeight": "bold", "color": "#1565C0"}),
            html.Div(k, style={"fontSize": "11px", "color": "#555"}),
        ], style=card_style)
        for k, v in kpis
    ])

    # ── Volume & Default Rate chart ────────────────────────────────────
    m_filt = monthly[
        (monthly["vintage_year"] >= yr_lo) & (monthly["vintage_year"] <= yr_hi)
    ]
    vol_fig = make_subplots(specs=[[{"secondary_y": True}]])
    vol_fig.add_trace(go.Bar(x=m_filt["period"], y=m_filt["total_vol_M"],
                             name="Volume ($M)", marker_color="steelblue",
                             opacity=0.7), secondary_y=False)
    vol_fig.add_trace(go.Scatter(x=m_filt["period"], y=m_filt["default_rate"] * 100,
                                 name="Default Rate", line=dict(color="crimson", width=2),
                                 mode="lines"), secondary_y=True)
    vol_fig.update_layout(title="Monthly Volume & Default Rate", template="plotly_white",
                          height=350, legend=dict(x=0.01, y=0.99))
    vol_fig.update_yaxes(title_text="Volume ($M)", secondary_y=False)
    vol_fig.update_yaxes(title_text="Default Rate (%)", secondary_y=True)

    # ── Grade mix ─────────────────────────────────────────────────────
    gm = filt.groupby("grade")["loan_amnt"].sum().reindex(GRADES).fillna(0)
    grade_fig = go.Figure(go.Pie(
        labels=gm.index, values=gm.values,
        hole=0.4, marker_colors=px.colors.qualitative.Set2,
    ))
    grade_fig.update_layout(title="Grade Mix", height=350, template="plotly_white")

    # ── PD score distribution ─────────────────────────────────────────
    pd_fig = go.Figure()
    pd_fig.add_trace(go.Histogram(
        x=filt.loc[filt["is_default"] == 0, "pd_hat"],
        name="Good", opacity=0.6, nbinsx=50,
        histnorm="probability density", marker_color="steelblue",
    ))
    pd_fig.add_trace(go.Histogram(
        x=filt.loc[filt["is_default"] == 1, "pd_hat"],
        name="Default", opacity=0.6, nbinsx=50,
        histnorm="probability density", marker_color="crimson",
    ))
    pd_fig.update_layout(
        barmode="overlay", title="PD Score Distribution by Outcome",
        xaxis_title="Predicted PD", yaxis_title="Density",
        template="plotly_white", height=350,
    )

    # ── Gini by year ──────────────────────────────────────────────────
    gini_rows = []
    for yr, grp in filt.groupby("vintage_year"):
        g = grp.dropna(subset=["pd_hat", "is_default"])
        if g["is_default"].nunique() < 2 or len(g) < 200:
            continue
        auc = roc_auc_score(g["is_default"], g["pd_hat"])
        gini_rows.append({"year": int(yr), "gini": (2 * auc - 1) * 100})
    gini_df = pd.DataFrame(gini_rows).sort_values("year")

    gini_fig = go.Figure(go.Scatter(
        x=gini_df["year"].astype(str), y=gini_df["gini"],
        mode="lines+markers", marker=dict(size=8),
        line=dict(color="steelblue", width=2), name="Gini",
    ))
    gini_fig.add_hline(y=40, line_dash="dash", line_color="darkorange",
                       annotation_text="Min Acceptable")
    gini_fig.update_layout(
        title="Model Gini by Vintage Year",
        xaxis_title="Vintage Year", yaxis_title="Gini (%)",
        template="plotly_white", height=350,
    )

    return cards, vol_fig, grade_fig, pd_fig, gini_fig


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=8050)