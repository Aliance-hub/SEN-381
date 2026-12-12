import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "RTC_CLeaned_Data.csv")

df = pd.read_csv(CSV_PATH)
df["deaths_per_crash"] = np.where(df["total_cases"] > 0, df["killed"] / df["total_cases"], np.nan)

period_order = sorted(df["period"].unique(), key=lambda x: (int(x[:4]), int(x[5])))
period_rank = {p: i for i, p in enumerate(period_order)}
df["t"] = df["period"].map(period_rank)

STATES = sorted(df["state"].unique())
PERIODS = period_order
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]

# Precompute RQ5 Ridge model on chronological panel data
df_m = df.sort_values(["state", "t"]).reset_index(drop=True)
df_m["lag1_killed"] = df_m.groupby("state")["killed"].shift(1)
df_m["lag4_killed"] = df_m.groupby("state")["killed"].shift(4)
model_df = df_m.dropna(subset=["lag1_killed", "lag4_killed"]).copy()

train_df = model_df[model_df["year"] <= 2024]
test_df = model_df[model_df["year"] >= 2025]

X_train = pd.get_dummies(train_df[["state", "quarter", "lag1_killed", "lag4_killed"]], drop_first=False)
X_test = pd.get_dummies(test_df[["state", "quarter", "lag1_killed", "lag4_killed"]], drop_first=False)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train, train_df["killed"])
test_df = test_df.copy()
test_df["predicted_killed"] = np.clip(ridge_model.predict(X_test), 0, None)

mae_val = mean_absolute_error(test_df["killed"], test_df["predicted_killed"])
rmse_val = root_mean_squared_error(test_df["killed"], test_df["predicted_killed"])
r2_val = r2_score(test_df["killed"], test_df["predicted_killed"])

# Overall headline stats
total_crashes = int(df["total_cases"].sum())
total_killed = int(df["killed"].sum())
state_totals = df.groupby("state", as_index=False).agg(cases=("total_cases", "sum"), killed=("killed", "sum"))
top5_killed = state_totals.sort_values("killed", ascending=False).head(5)
top5_share = top5_killed["killed"].sum() / total_killed * 100

BG = "#F4F6F9"
CARD_BG = "#FFFFFF"
ACCENT = "#1E3A5F"
ACCENT_2 = "#D95D39"
TEXT = "#1A202C"
MUTED = "#4A5568"


def style_fig(fig, title=""):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=ACCENT)),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT, size=12),
        margin=dict(l=45, r=25, t=45, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E0")
    fig.update_yaxes(showgrid=True, gridcolor="#EDF2F7", linecolor="#CBD5E0")
    return fig


def kpi_card(label, value, sub):
    return html.Div(
        [
            html.Div(value, style={"fontSize": "26px", "fontWeight": "700", "color": ACCENT}),
            html.Div(label, style={"fontSize": "13px", "fontWeight": "600", "color": TEXT, "marginTop": "4px"}),
            html.Div(sub, style={"fontSize": "12px", "color": MUTED, "marginTop": "2px"}),
        ],
        style={
            "backgroundColor": CARD_BG,
            "borderRadius": "10px",
            "padding": "16px 18px",
            "boxShadow": "0 1px 4px rgba(0,0,0,0.06)",
            "flex": "1",
            "minWidth": "190px",
            "borderTop": f"4px solid {ACCENT}",
        },
    )


def rq_card(rq_label, finding_text, graph_id):
    return html.Div(
        [
            html.Div(rq_label, style={"fontSize": "12px", "fontWeight": "700", "color": ACCENT_2, "letterSpacing": "0.5px"}),
            html.Div(
                finding_text,
                style={
                    "backgroundColor": "#EDF2F7",
                    "borderLeft": f"4px solid {ACCENT}",
                    "padding": "10px 14px",
                    "borderRadius": "6px",
                    "fontSize": "14px",
                    "fontWeight": "600",
                    "color": TEXT,
                    "margin": "8px 0 12px 0",
                },
            ),
            dcc.Graph(id=graph_id, config={"displayModeBar": False}),
        ],
        style={
            "backgroundColor": CARD_BG,
            "borderRadius": "10px",
            "padding": "20px",
            "boxShadow": "0 1px 4px rgba(0,0,0,0.06)",
            "marginBottom": "20px",
        },
    )


app = Dash(__name__, title="Nigeria Road Traffic Crash Monitor (Q1 2020 - Q1 2026)")
server = app.server

app.layout = html.Div(
    [
        html.Div(
            [
                html.H1("Nigeria Road Traffic Crash & Casualty Monitor", style={"margin": "0", "fontSize": "26px", "color": "#FFFFFF"}),
                html.P(
                    "NBS / FRSC Quarterly State Data (Q1 2020 - Q1 2026) | SEN 381 Data Science Project",
                    style={"margin": "6px 0 0 0", "fontSize": "14px", "color": "#E2E8F0"},
                ),
            ],
            style={"backgroundColor": ACCENT, "padding": "24px 32px", "borderRadius": "12px", "marginBottom": "20px"},
        ),
        html.Div(
            [
                kpi_card("Total Crashes", f"{total_crashes:,}", "Q1 2020 - Q1 2026 (37 states)"),
                kpi_card("Total Killed", f"{total_killed:,}", "Reported fatalities across period"),
                kpi_card("Top 5 Death Share", f"{top5_share:.1f}%", "Kaduna, Ogun, Niger, Oyo, Bauchi"),
                kpi_card("RQ5 Holdout R2", f"{r2_val:.2f}", f"MAE: {mae_val:.1f} deaths/state-qtr"),
            ],
            style={"display": "flex", "gap": "16px", "flexWrap": "wrap", "marginBottom": "20px"},
        ),
        html.Div(
            [
                html.Div(
                    [
                        html.Label("Filter Periods", style={"fontWeight": "600", "fontSize": "13px", "display": "block", "marginBottom": "6px"}),
                        dcc.Dropdown(
                            options=[{"label": p, "value": p} for p in PERIODS],
                            value=PERIODS,
                            multi=True,
                            id="period-filter",
                        ),
                    ],
                    style={"flex": "2", "minWidth": "260px"},
                ),
                html.Div(
                    [
                        html.Label("Filter Quarters", style={"fontWeight": "600", "fontSize": "13px", "display": "block", "marginBottom": "6px"}),
                        dcc.Checklist(
                            options=[{"label": f" {q}", "value": q} for q in QUARTERS],
                            value=QUARTERS,
                            inline=True,
                            id="quarter-filter",
                        ),
                    ],
                    style={"flex": "1", "minWidth": "200px"},
                ),
                html.Div(
                    [
                        html.Label("Top N States (RQ1 & RQ3)", style={"fontWeight": "600", "fontSize": "13px", "display": "block", "marginBottom": "6px"}),
                        dcc.Slider(min=5, max=15, step=1, value=10, marks={5: "5", 10: "10", 15: "15"}, id="top-n-slider"),
                    ],
                    style={"flex": "1", "minWidth": "180px"},
                ),
            ],
            style={
                "backgroundColor": CARD_BG,
                "padding": "16px 20px",
                "borderRadius": "10px",
                "boxShadow": "0 1px 4px rgba(0,0,0,0.06)",
                "display": "flex",
                "gap": "20px",
                "flexWrap": "wrap",
                "alignItems": "center",
                "marginBottom": "22px",
            },
        ),
        rq_card(
            "RQ1: STATE CONCENTRATION & TOP-FIVE SHARE",
            "Kaduna (3,721 deaths), Ogun (2,409), Niger (2,351), Oyo (1,804), and Bauchi (1,722) lead fatalities, accounting for 33.9% of all 35,373 national deaths.",
            "rq1-chart",
        ),
        rq_card(
            "RQ2: FESTIVE-SEASON QUARTERS (Q4) VS. OTHER QUARTERS",
            "Q4 averages 3,057 crashes and 1,564 deaths per quarter—higher than Q2 (2,758 crashes; 1,301 deaths) and Q3 (2,694 crashes; 1,194 deaths), while Q1 averages 2,975 crashes and 1,574 deaths.",
            "rq2-chart",
        ),
        rq_card(
            "RQ3: CRASH LETHALITY (DEATHS PER CRASH) BY STATE AND OVER TIME",
            "Katsina (0.95 deaths/crash), Sokoto (0.87), Kano (0.86), and Zamfara (0.86) record the highest lethality; national deaths per crash climbed from 0.47 in 2020 to 0.57 in 2024 before easing to 0.51 in 2025.",
            "rq3-chart",
        ),
        rq_card(
            "RQ4: LOCKDOWN QUARTER (2020 Q2) VS. SURROUNDING QUARTERS",
            "In 2020 Q2, crashes dropped to 2,080 and deaths to 855—down 39.1% and 48.6% from 2020 Q1 (3,416 crashes; 1,665 deaths), before rebounding to 3,066 crashes and 1,236 deaths in 2020 Q3.",
            "rq4-chart",
        ),
        rq_card(
            "RQ5: PREDICTING QUARTERLY DEATHS PER STATE (RIDGE REGRESSION)",
            f"A Ridge model using state, quarter, and lagged deaths (t-1 and t-4) achieves R2 = {r2_val:.2f} (MAE = {mae_val:.1f}, RMSE = {rmse_val:.1f}) on the 2025 Q1 - 2026 Q1 holdout set.",
            "rq5-chart",
        ),
        html.Div(
            [
                html.H3("Methodological Caveats & Data Notes", style={"marginTop": "0", "fontSize": "16px", "color": ACCENT}),
                html.Ul(
                    [
                        html.Li("Covers reported crashes only, understating true road traffic casualties."),
                        html.Li("Q1 2020 is derived (37 rows flagged is_derived=True), and the dataset includes flagged outliers (56 rows) and inconsistencies (6 rows)."),
                        html.Li("2020 Q2 reflects COVID-19 movement restrictions; 2026 includes Q1 only."),
                    ],
                    style={"marginBottom": "0", "fontSize": "13px", "color": MUTED, "lineHeight": "1.6"},
                ),
            ],
            style={"backgroundColor": CARD_BG, "padding": "18px 22px", "borderRadius": "10px", "boxShadow": "0 1px 4px rgba(0,0,0,0.06)"},
        ),
    ],
    style={"backgroundColor": BG, "minHeight": "100vh", "padding": "24px", "fontFamily": "Segoe UI, Arial, sans-serif"},
)


@app.callback(
    Output("rq1-chart", "figure"),
    Output("rq2-chart", "figure"),
    Output("rq3-chart", "figure"),
    Output("rq4-chart", "figure"),
    Output("rq5-chart", "figure"),
    Input("period-filter", "value"),
    Input("quarter-filter", "value"),
    Input("top-n-slider", "value"),
)
def update_charts(periods, quarters, top_n):
    sel = df[df["period"].isin(periods or PERIODS) & df["quarter"].isin(quarters or QUARTERS)]
    if sel.empty:
        sel = df.copy()

    # RQ1
    s_agg = (
        sel.groupby("state", as_index=False)
        .agg(killed=("killed", "sum"), total_cases=("total_cases", "sum"))
        .sort_values("killed", ascending=False)
        .head(top_n)
    )
    fig1 = px.bar(
        s_agg.sort_values("killed", ascending=True),
        x="killed",
        y="state",
        orientation="h",
        labels={"killed": "Total Killed", "state": "State"},
        color_discrete_sequence=[ACCENT],
    )
    style_fig(fig1, f"Top {top_n} States by Recorded Deaths")

    # RQ2
    q_agg = (
        sel.groupby(["period", "quarter"], as_index=False)
        .agg(total_cases=("total_cases", "sum"), killed=("killed", "sum"))
        .groupby("quarter", as_index=False)
        .agg(avg_cases=("total_cases", "mean"), avg_killed=("killed", "mean"))
    )
    q_agg["quarter"] = pd.Categorical(q_agg["quarter"], categories=QUARTERS, ordered=True)
    q_agg = q_agg.sort_values("quarter")
    q_melt = q_agg.melt(id_vars="quarter", value_vars=["avg_cases", "avg_killed"], var_name="Metric", value_name="Avg per Quarter")
    q_melt["Metric"] = q_melt["Metric"].map({"avg_cases": "Avg Crashes / Quarter", "avg_killed": "Avg Killed / Quarter"})
    fig2 = px.bar(
        q_melt,
        x="quarter",
        y="Avg per Quarter",
        color="Metric",
        barmode="group",
        color_discrete_sequence=[ACCENT, ACCENT_2],
        labels={"quarter": "Quarter", "Avg per Quarter": "Average Count"},
    )
    style_fig(fig2, "Average Quarterly Crashes and Deaths by Quarter (Q4 = Festive)")

    # RQ3
    l_agg = (
        sel.groupby("state", as_index=False)
        .agg(cases=("total_cases", "sum"), killed=("killed", "sum"))
    )
    l_agg["deaths_per_crash"] = np.where(l_agg["cases"] > 0, l_agg["killed"] / l_agg["cases"], 0)
    l_top = l_agg.sort_values("deaths_per_crash", ascending=False).head(top_n).sort_values("deaths_per_crash", ascending=True)
    fig3 = px.bar(
        l_top,
        x="deaths_per_crash",
        y="state",
        orientation="h",
        labels={"deaths_per_crash": "Deaths per Crash (Killed / Cases)", "state": "State"},
        color_discrete_sequence=[ACCENT_2],
    )
    style_fig(fig3, f"Top {top_n} States by Crash Lethality (Deaths per Crash)")

    # RQ4
    lock_periods = [p for p in ["2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1"] if p in (periods or PERIODS)]
    if not lock_periods:
        lock_periods = ["2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1"]
    w_agg = df[df["period"].isin(lock_periods)].groupby("period", as_index=False).agg(crashes=("total_cases", "sum"), killed=("killed", "sum"))
    w_agg["period"] = pd.Categorical(w_agg["period"], categories=lock_periods, ordered=True)
    w_agg = w_agg.sort_values("period")
    w_melt = w_agg.melt(id_vars="period", value_vars=["crashes", "killed"], var_name="Metric", value_name="Count")
    fig4 = px.line(
        w_melt,
        x="period",
        y="Count",
        color="Metric",
        markers=True,
        color_discrete_sequence=[ACCENT, ACCENT_2],
        labels={"period": "Period", "Count": "Reported Count"},
    )
    style_fig(fig4, "Lockdown Window (2020 Q2) Compared with Surrounding Quarters")

    # RQ5
    t_agg = (
        test_df[test_df["period"].isin(periods or PERIODS) & test_df["quarter"].isin(quarters or QUARTERS)]
        .groupby("period", as_index=False)
        .agg(actual_killed=("killed", "sum"), predicted_killed=("predicted_killed", "sum"))
    )
    if t_agg.empty:
        t_agg = test_df.groupby("period", as_index=False).agg(actual_killed=("killed", "sum"), predicted_killed=("predicted_killed", "sum"))
    t_agg["period"] = pd.Categorical(t_agg["period"], categories=sorted(t_agg["period"].unique(), key=lambda x: (int(x[:4]), int(x[5]))), ordered=True)
    t_agg = t_agg.sort_values("period")
    t_melt = t_agg.melt(id_vars="period", value_vars=["actual_killed", "predicted_killed"], var_name="Series", value_name="Deaths")
    t_melt["Series"] = t_melt["Series"].map({"actual_killed": "Actual Killed", "predicted_killed": "Ridge Predicted Killed"})
    fig5 = px.bar(
        t_melt,
        x="period",
        y="Deaths",
        color="Series",
        barmode="group",
        color_discrete_sequence=[ACCENT, "#2B8A78"],
        labels={"period": "Holdout Period", "Deaths": "Deaths"},
    )
    style_fig(fig5, "RQ5 Holdout Evaluation: Actual vs. Ridge Predicted Deaths")

    return fig1, fig2, fig3, fig4, fig5


if __name__ == "__main__":
    app.run(debug=True, port=8050)
