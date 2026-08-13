"""Interactive energy analytics dashboard backed by the FastAPI service."""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

API_BASE_URL = os.getenv("POWER_FORECAST_API_URL", "http://localhost:8000").rstrip("/")
DEMO_LABEL = "DEMO DATA - NOT ACTUAL NTPC OPERATIONAL DATA"
PAGE_NAMES = [
    "Executive Overview",
    "Demand Forecast",
    "State Comparison",
    "Demand Patterns",
    "Weather vs Demand",
    "Model Performance",
    "Model Explainability",
    "Data Quality",
    "System & Model Information",
]
HORIZONS = {"6 hours": 6, "24 hours": 24, "48 hours": 48, "7 days": 168, "30 days": 720}
EXECUTIVE_HORIZONS = {"Next 24 Hours": 24, "Next 48 Hours": 48, "Next 7 Days": 168}
NAVIGATION_GROUPS = [
    "⚡ Executive Overview",
    "📊 Forecast Analysis",
    "🔬 Technical / ML View",
    "🛠 Data & System",
]
FORECAST_ANALYSIS_PAGES = ["Demand Forecast", "State Comparison", "Demand Patterns", "Weather vs Demand"]
TECHNICAL_PAGES = ["Model Performance", "Model Explainability"]
SYSTEM_PAGES = ["Data Quality", "System & Model Information"]

st.set_page_config(page_title="Power Demand Analytics", page_icon="⚡", layout="wide")


@st.cache_data(ttl=60, show_spinner=False)
def api_get(path: str, params_key: tuple[tuple[str, str], ...] = ()) -> dict[str, Any]:
    """Cache read-only service calls while keeping model logic out of the UI."""
    response = httpx.get(f"{API_BASE_URL}{path}", params=dict(params_key), timeout=30)
    response.raise_for_status()
    return response.json()


def api_frame(path: str, params: dict[str, str] | None = None, key: str = "records") -> pd.DataFrame:
    payload = api_get(path, tuple(sorted((params or {}).items())))
    frame = pd.DataFrame(payload.get(key, []))
    if "timestamp" in frame:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def as_csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def mw(value: float | int | None) -> str:
    return "N/A" if value is None or pd.isna(value) else f"{value:,.0f} MW"


def percent(value: float | int | None) -> str:
    return "N/A" if value is None or pd.isna(value) else f"{value * 100:.2f}%"


def latest_model_by_state(models: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for model in models:
        state = model.get("state")
        if state and (state not in result or model["training_date"] > result[state]["training_date"]):
            result[state] = model
    return result


def demand_chart(history: pd.DataFrame, forecast: pd.DataFrame, title: str) -> go.Figure:
    figure = go.Figure()
    if not history.empty:
        figure.add_trace(
            go.Scatter(
                x=history["timestamp"], y=history["demand_mw"], name="Historical demand",
                line=dict(color="#163A5F", width=2),
                hovertemplate="%{x|%d %b %Y %H:%M}<br>Actual: %{y:,.1f} MW<extra></extra>",
            )
        )
    if not forecast.empty:
        if {"lower_mw", "upper_mw"}.issubset(forecast.columns):
            figure.add_trace(go.Scatter(x=forecast["timestamp"], y=forecast["upper_mw"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
            figure.add_trace(
                go.Scatter(x=forecast["timestamp"], y=forecast["lower_mw"], name="Empirical interval", fill="tonexty",
                           fillcolor="rgba(19, 118, 194, 0.16)", line=dict(width=0),
                           hovertemplate="%{x|%d %b %Y %H:%M}<br>Lower: %{y:,.1f} MW<extra></extra>"),
            )
        figure.add_trace(
            go.Scatter(
                x=forecast["timestamp"], y=forecast["forecast_mw"], name="Forecast",
                line=dict(color="#00A676", width=3, dash="dot"),
                hovertemplate="%{x|%d %b %Y %H:%M}<br>Forecast: %{y:,.1f} MW<extra></extra>",
            )
        )
    figure.update_layout(title=title, template="plotly_white", height=470, hovermode="x unified", yaxis_title="Demand (MW)", xaxis_title="Timestamp", legend_title="Series")
    return figure


def forecast_for(state: str, horizon: int) -> pd.DataFrame:
    payload = api_get(f"/api/v1/forecast/{state}", (("horizon_hours", str(horizon)),))
    forecast = pd.DataFrame(payload["forecasts"])
    forecast["timestamp"] = pd.to_datetime(forecast["timestamp"])
    return forecast


def show_download(frame: pd.DataFrame, label: str, filename: str) -> None:
    st.download_button(label, as_csv(frame), file_name=filename, mime="text/csv", use_container_width=True)


def executive_thresholds() -> dict[str, float]:
    return {
        "normal_quantile": float(os.getenv("EXEC_NORMAL_QUANTILE", "0.90")),
        "watch_quantile": float(os.getenv("EXEC_WATCH_QUANTILE", "0.95")),
        "high_quantile": float(os.getenv("EXEC_HIGH_QUANTILE", "0.99")),
        "watch_upper_multiplier": float(os.getenv("EXEC_WATCH_UPPER_MULTIPLIER", "1.00")),
        "high_upper_multiplier": float(os.getenv("EXEC_HIGH_UPPER_MULTIPLIER", "1.05")),
        "watch_lower_multiplier": float(os.getenv("EXEC_WATCH_LOWER_MULTIPLIER", "0.90")),
        "min_points": float(os.getenv("EXEC_MIN_POINTS", "168")),
    }


def _trend_delta(forecast: pd.DataFrame, state_history: pd.DataFrame, horizon: int) -> float | None:
    if forecast.empty or state_history.empty:
        return None
    comparable = state_history.sort_values("timestamp").tail(max(1, horizon))
    baseline = comparable["demand_mw"].mean()
    expected = forecast["forecast_mw"].mean()
    if baseline == 0 or pd.isna(baseline):
        return None
    return float((expected - baseline) / baseline)


def _situation_status(state_history: pd.DataFrame, forecast: pd.DataFrame) -> tuple[str, str, str]:
    config = executive_thresholds()
    minimum_points = int(config["min_points"])
    if state_history["demand_mw"].dropna().shape[0] < minimum_points or forecast.empty:
        return (
            "⚪ INSUFFICIENT DATA",
            "Not enough reliable observations are available to calculate demand status.",
            "secondary",
        )
    baseline = state_history["demand_mw"].dropna()
    expected_peak = float(forecast["forecast_mw"].max())
    expected_minimum = float(forecast["forecast_mw"].min())
    watch_upper = float(baseline.quantile(config["watch_quantile"])) * config["watch_upper_multiplier"]
    high_upper = float(baseline.quantile(config["high_quantile"])) * config["high_upper_multiplier"]
    watch_lower = float(baseline.quantile(1 - config["normal_quantile"])) * config["watch_lower_multiplier"]
    if expected_peak >= high_upper:
        return (
            "🔴 HIGH DEMAND",
            "Forecasted demand is significantly above the recent historical range.",
            "error",
        )
    if expected_peak >= watch_upper or expected_minimum <= watch_lower:
        return (
            "🟡 WATCH",
            "Forecasted demand is moving outside the usual recent range and deserves attention.",
            "warning",
        )
    return (
        "🟢 NORMAL",
        "Forecasted demand is within the expected recent range for the selected state.",
        "success",
    )


def _friendly_factor(raw: str) -> str:
    mapping = {
        "lag_1": "Recent demand",
        "lag_24": "Previous-day demand",
        "lag_168": "Previous-week demand",
        "hour": "Time of day",
        "day_of_week": "Day of week",
        "is_weekend": "Weekend vs weekday",
        "rolling_mean_24": "Recent daily trend",
        "rolling_mean_168": "Recent weekly trend",
        "daily_trend": "Day-over-day change",
        "weekly_trend": "Week-over-week change",
        "temperature_c": "Temperature",
        "humidity_pct": "Humidity",
    }
    return mapping.get(raw, raw.replace("_", " ").title())


def _render_status(message_type: str, message: str) -> None:
    if message_type == "success":
        st.success(message)
    elif message_type == "warning":
        st.warning(message)
    elif message_type == "error":
        st.error(message)
    else:
        st.info(message)


def executive_page(
    history: pd.DataFrame,
    state: str,
    horizon: int,
    model: dict[str, Any],
    states: list[str],
    quality: dict[str, Any],
    model_payload: dict[str, Any],
) -> None:
    st.header("⚡ Executive Overview")
    state_history = history[history["state"] == state].copy()
    if state_history.empty:
        st.warning("Demand data is currently unavailable.")
        return
    try:
        forecast = forecast_for(state, horizon)
        forecast_available = True
    except httpx.HTTPError:
        forecast = pd.DataFrame()
        forecast_available = False

    latest = state_history.sort_values("timestamp").iloc[-1]
    expected_peak = float(forecast["forecast_mw"].max()) if not forecast.empty else None
    expected_minimum = float(forecast["forecast_mw"].min()) if not forecast.empty else None
    trend = _trend_delta(forecast, state_history, horizon)
    trend_text = "N/A" if trend is None else f"{'↗' if trend >= 0 else '↘'} {trend * 100:+.1f}%"

    cards = st.columns(4)
    cards[0].metric("Current Demand", mw(float(latest["demand_mw"])), "Latest available demand")
    cards[1].metric("Expected Peak", mw(expected_peak), "Expected peak in selected forecast period")
    cards[2].metric("Expected Minimum", mw(expected_minimum), "Expected minimum in selected forecast period")
    cards[3].metric("Demand Trend", trend_text, "Expected change vs comparable recent period")

    status_label, status_message, message_type = _situation_status(state_history, forecast)
    st.subheader("Power Situation")
    st.write(f"**{status_label}**")
    _render_status(message_type, status_message)

    st.subheader("What is expected?")
    if forecast_available:
        st.plotly_chart(
            demand_chart(state_history, forecast, f"{state}: historical demand and next {horizon} hours"),
            use_container_width=True,
        )
        if {"lower_mw", "upper_mw"}.issubset(forecast.columns):
            st.caption("The shaded area shows the expected demand range for the selected forecast period.")
        else:
            st.info("Forecast range unavailable for this model.")
    else:
        st.warning(
            "A forecast cannot currently be generated because sufficient historical data is unavailable."
        )

    st.subheader("🔍 Key Insights")
    insights: list[str] = []
    if trend is not None:
        direction = "increase" if trend > 0 else "decrease"
        insights.append(
            f"Demand is expected to {direction} during the selected forecast period ({trend * 100:+.1f}%)."
        )
    if forecast_available and not forecast.empty:
        peak_row = forecast.loc[forecast["forecast_mw"].idxmax()]
        peak_hour = int(pd.to_datetime(peak_row["timestamp"]).hour)
        if 17 <= peak_hour <= 22:
            period = "evening"
        elif 6 <= peak_hour < 12:
            period = "morning"
        elif 12 <= peak_hour < 17:
            period = "afternoon"
        else:
            period = "night"
        insights.append(f"Highest expected demand occurs during the {period} hours.")
    recent_avg = float(state_history.sort_values("timestamp").tail(24)["demand_mw"].mean())
    if recent_avg > 0:
        deviation = (float(latest["demand_mw"]) - recent_avg) / recent_avg
        if abs(deviation) >= 0.03:
            relation = "higher" if deviation > 0 else "lower"
            insights.append(f"Current demand is {abs(deviation) * 100:.1f}% {relation} than the recent average.")
    insights.append(status_message)
    for item in insights:
        st.write(f"- {item}")

    st.subheader("Why is demand changing?")
    importance = model.get("feature_importance", {})
    if importance:
        top_features = list(importance)[:4]
        readable = [f"**{_friendly_factor(name)}**" for name in top_features]
        st.write(
            "These factors are most important to the forecast and are associated with the expected demand pattern: "
            + ", ".join(readable)
            + "."
        )
        with st.expander("Technical Details"):
            details = pd.DataFrame(
                [{"feature": key, "importance": value} for key, value in importance.items()]
            )
            st.dataframe(details, use_container_width=True, hide_index=True)
    else:
        st.info("Model explanation details are currently unavailable for the selected state.")

    st.subheader("🗺 State-wise Demand")
    compare_metric = st.radio(
        "Compare states by",
        ["Current Demand", "Expected Peak", "Average Demand"],
        horizontal=True,
    )
    state_rows: list[dict[str, Any]] = []
    for current_state in states:
        state_data = history[history["state"] == current_state].sort_values("timestamp")
        if state_data.empty:
            state_rows.append({"State": current_state, "Current Demand": None, "Expected Peak": None, "Average Demand": None})
            continue
        row: dict[str, Any] = {
            "State": current_state,
            "Current Demand": float(state_data["demand_mw"].iloc[-1]),
            "Average Demand": float(state_data["demand_mw"].mean()),
            "Expected Peak": None,
        }
        try:
            state_forecast = forecast_for(current_state, horizon)
            if not state_forecast.empty:
                row["Expected Peak"] = float(state_forecast["forecast_mw"].max())
        except httpx.HTTPError:
            row["Expected Peak"] = None
        state_rows.append(row)
    state_frame = pd.DataFrame(state_rows)
    if state_frame.empty:
        st.info("No state comparison data is available.")
    else:
        chart_frame = state_frame.dropna(subset=[compare_metric])
        if chart_frame.empty:
            st.info("No data available for the selected comparison measure.")
        else:
            st.plotly_chart(
                px.bar(
                    chart_frame,
                    x="State",
                    y=compare_metric,
                    labels={compare_metric: "Demand (MW)"},
                    title=f"State comparison by {compare_metric.lower()}",
                    text=compare_metric,
                ),
                use_container_width=True,
            )

    st.subheader("⚡ Expected Peak Demand")
    if forecast_available and not forecast.empty:
        peak_row = forecast.loc[forecast["forecast_mw"].idxmax()]
        st.markdown(f"**{mw(float(peak_row['forecast_mw']))}**")
        peak_time = pd.to_datetime(peak_row["timestamp"])
        st.write(f"Expected around {peak_time:%I:%M %p} on {peak_time:%d %b %Y} for {state}.")
        if status_label in {"🔴 HIGH DEMAND", "🟡 WATCH"}:
            st.warning("High-demand period may require closer monitoring.")
    else:
        st.info("Forecast peak is unavailable because forecast output is unavailable.")

    st.subheader("Demand Pattern (Simple)")
    hourly = state_history.assign(hour=state_history["timestamp"].dt.hour).groupby("hour", as_index=False)[
        "demand_mw"
    ].mean()
    if not hourly.empty:
        st.plotly_chart(
            px.line(
                hourly,
                x="hour",
                y="demand_mw",
                markers=True,
                title="Average demand by hour",
                labels={"hour": "Hour of day", "demand_mw": "Demand (MW)"},
            ),
            use_container_width=True,
        )
        peak_hour = int(hourly.loc[hourly["demand_mw"].idxmax(), "hour"])
        st.write(f"Demand is usually highest around {peak_hour:02d}:00.")
    weekly = state_history.assign(weekday=state_history["timestamp"].dt.day_name()).groupby(
        "weekday", as_index=False
    )["demand_mw"].mean()
    if not weekly.empty:
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        weekly["weekday"] = pd.Categorical(weekly["weekday"], order, ordered=True)
        weekly = weekly.sort_values("weekday")
        st.plotly_chart(
            px.bar(
                weekly,
                x="weekday",
                y="demand_mw",
                title="Weekly demand pattern",
                labels={"weekday": "Day", "demand_mw": "Demand (MW)"},
            ),
            use_container_width=True,
        )

    st.subheader("System Status")
    data_rows = int(state_history.shape[0])
    if data_rows == 0:
        data_status = "🔴 Unavailable"
    elif data_rows < 72:
        data_status = "🟡 Limited"
    else:
        data_status = "🟢 Good"
    forecast_status = "🟢 Available" if forecast_available else "🔴 Unavailable"
    issue_count = int(quality.get("error_count", 0)) + int(quality.get("abnormal_spikes", 0)) + int(
        quality.get("abnormal_drops", 0)
    )
    if issue_count == 0:
        quality_status = "🟢 Good"
    elif issue_count < 10:
        quality_status = "🟡 Needs Attention"
    else:
        quality_status = "🔴 Poor"
    cols = st.columns(3)
    cols[0].metric("Data Availability", data_status)
    cols[1].metric("Forecast Availability", forecast_status)
    cols[2].metric("Data Quality", quality_status)

    st.subheader("Last Updated")
    data_timestamp = state_history["timestamp"].max() if not state_history.empty else None
    forecast_timestamp = None
    if forecast_available and "forecast_generated_at" in forecast and not forecast.empty:
        generated = pd.to_datetime(forecast["forecast_generated_at"], errors="coerce").dropna()
        if not generated.empty:
            forecast_timestamp = generated.max()
    st.write(
        "**Data last updated:** "
        + (f"{data_timestamp:%d %b %Y %H:%M %Z}" if pd.notna(data_timestamp) else "Timestamp unavailable")
    )
    st.write(
        "**Forecast generated:** "
        + (
            f"{forecast_timestamp:%d %b %Y %H:%M %Z}"
            if forecast_timestamp is not None and pd.notna(forecast_timestamp)
            else "Timestamp unavailable"
        )
    )

    with st.expander("Forecast Accuracy"):
        evaluation = model.get("evaluation_metrics", {})
        wape = evaluation.get("wape")
        if wape is None or pd.isna(wape):
            st.write("Forecast performance summary is currently unavailable.")
        else:
            summary = "Good" if float(wape) < 0.12 else ("Moderate" if float(wape) < 0.20 else "Needs Attention")
            st.write(f"Forecast performance: **{summary}**")
            st.write("Technical details")
            st.write(f"MAE: {evaluation.get('mae', 'N/A')}")
            st.write(f"RMSE: {evaluation.get('rmse', 'N/A')}")
            st.write(f"MAPE: {evaluation.get('mape', 'N/A')}")
            st.write(f"sMAPE: {evaluation.get('smape', 'N/A')}")
            st.write(f"WAPE: {evaluation.get('wape', 'N/A')}")

    classification_sources = [str(model_payload.get("dataset_classification", ""))]
    if "data_classification" in history:
        classification_sources.extend(history["data_classification"].dropna().astype(str).unique().tolist())
    classification = " ".join(classification_sources).upper()
    if "DEMO" in classification or "SYNTHETIC" in classification:
        st.warning(
            "Demo Data: This dashboard currently uses synthetic/demo data for demonstration and development. "
            "It does not represent actual NTPC operational measurements."
        )
    elif classification.strip():
        st.info(f"Data source: {model_payload.get('dataset_classification', 'Source information available in metadata.')}" )


def forecast_page(history: pd.DataFrame, state: str, horizon: int, model: dict[str, Any]) -> None:
    st.header("Demand Forecast")
    state_history = history[history["state"] == state]
    if state_history.empty:
        st.warning("No historical data matches the selected filters.")
        return
    try:
        forecast = forecast_for(state, horizon)
    except httpx.HTTPError as exc:
        st.error(f"No sufficient historical data is available to generate this forecast: {exc}")
        return
    st.plotly_chart(demand_chart(state_history, forecast, f"{state}: next {horizon} hours"), use_container_width=True)
    if {"lower_mw", "upper_mw"}.issubset(forecast.columns):
        st.info("Prediction interval uses the model artifact's empirical residual quantile.")
    else:
        st.warning("Prediction interval unavailable for this model.")
    left, right = st.columns(2)
    with left:
        st.dataframe(forecast, use_container_width=True, hide_index=True)
    with right:
        st.write("Active model", model.get("model_version", "Unavailable"))
        show_download(forecast, "Download forecast CSV", f"forecast_{state}_{horizon}h.csv")


def comparison_page(history: pd.DataFrame, selected_states: list[str], horizon: int, active_models: dict[str, dict[str, Any]]) -> None:
    st.header("State Comparison")
    if not selected_states:
        st.warning("Select at least one state in the sidebar.")
        return
    selected_history = history[history["state"].isin(selected_states)]
    rows: list[dict[str, Any]] = []
    forecast_rows: list[pd.DataFrame] = []
    with st.spinner("Retrieving state forecasts..."):
        for item in selected_states:
            state_history = selected_history[selected_history["state"] == item]
            try:
                forecast = forecast_for(item, horizon)
                forecast_rows.append(forecast)
                rows.append({"State": item, "Current Demand": state_history["demand_mw"].iloc[-1] if not state_history.empty else None, "Forecast Peak": forecast["forecast_mw"].max(), "Average Demand": state_history["demand_mw"].mean(), "Model": active_models.get(item, {}).get("model_name", "Unavailable")})
            except httpx.HTTPError:
                rows.append({"State": item, "Current Demand": None, "Forecast Peak": None, "Average Demand": state_history["demand_mw"].mean(), "Model": "Forecast unavailable"})
    summary = pd.DataFrame(rows)
    if summary.empty:
        st.warning("No comparison data is available.")
        return
    current = summary.dropna(subset=["Current Demand"])
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.bar(current, x="State", y="Current Demand", title="Current demand by state", labels={"Current Demand": "Demand (MW)"}), use_container_width=True)
    with col2:
        st.plotly_chart(px.bar(summary, x="State", y="Forecast Peak", title="Forecast peak by state", labels={"Forecast Peak": "Demand (MW)"}), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.bar(summary, x="State", y="Average Demand", title="Average demand by state", labels={"Average Demand": "Demand (MW)"}), use_container_width=True)
    with col2:
        contribution = summary.dropna(subset=["Current Demand"]).copy()
        if not contribution.empty and contribution["Current Demand"].sum() > 0:
            st.plotly_chart(px.pie(contribution, names="State", values="Current Demand", title="State contribution %"), use_container_width=True)
    if forecast_rows:
        combined = pd.concat(forecast_rows, ignore_index=True)
        st.plotly_chart(px.line(combined, x="timestamp", y="forecast_mw", color="state", title="Forecast by state", labels={"forecast_mw": "Forecast demand (MW)"}), use_container_width=True)
    st.dataframe(summary, use_container_width=True, hide_index=True, column_config={"Current Demand": st.column_config.NumberColumn(format="%.1f MW"), "Forecast Peak": st.column_config.NumberColumn(format="%.1f MW"), "Average Demand": st.column_config.NumberColumn(format="%.1f MW")})


def patterns_page(history: pd.DataFrame, state: str) -> None:
    st.header("Demand Patterns")
    data = history[history["state"] == state].copy()
    if data.empty:
        st.warning("No demand data matches the selected filters.")
        return
    data["hour"] = data["timestamp"].dt.hour
    data["weekday"] = data["timestamp"].dt.day_name()
    data["month"] = data["timestamp"].dt.month_name().str[:3]
    first, second, third = st.columns(3)
    with first:
        st.plotly_chart(px.line(data.groupby("hour", as_index=False)["demand_mw"].mean(), x="hour", y="demand_mw", markers=True, title="Average hourly demand", labels={"demand_mw": "Demand (MW)"}), use_container_width=True)
    with second:
        ordering = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        weekly = data.groupby("weekday", as_index=False)["demand_mw"].mean()
        weekly["weekday"] = pd.Categorical(weekly["weekday"], ordering, ordered=True)
        weekly = weekly.sort_values("weekday")
        st.plotly_chart(px.bar(weekly, x="weekday", y="demand_mw", title="Average weekly demand", labels={"demand_mw": "Demand (MW)"}), use_container_width=True)
    with third:
        monthly = data.groupby("month", as_index=False)["demand_mw"].mean()
        st.plotly_chart(px.bar(monthly, x="month", y="demand_mw", title="Average monthly demand", labels={"demand_mw": "Demand (MW)"}), use_container_width=True)
    data["date"] = data["timestamp"].dt.date
    heatmap = data.pivot_table(index="date", columns="hour", values="demand_mw", aggfunc="mean")
    st.plotly_chart(px.imshow(heatmap, aspect="auto", color_continuous_scale="YlGnBu", labels={"x": "Hour", "y": "Date", "color": "Demand (MW)"}, title="Demand heatmap"), use_container_width=True)
    show_download(data.drop(columns=["hour", "weekday", "month", "date"]), "Download filtered demand CSV", f"demand_{state}.csv")


def weather_page(history: pd.DataFrame, state: str) -> None:
    st.header("Weather vs Demand")
    data = history[history["state"] == state].copy()
    weather = {"temperature_c": "Temperature (C)", "humidity_pct": "Humidity (%)", "rainfall_mm": "Rainfall (mm)", "wind_speed_kmh": "Wind speed (km/h)"}
    available = {column: label for column, label in weather.items() if column in data and data[column].notna().any()}
    if not available:
        st.info("Weather data is not available in the current dataset.")
        return
    for column, label in available.items():
        correlation = data[[column, "demand_mw"]].corr(numeric_only=True).iloc[0, 1]
        chart = px.scatter(data, x=column, y="demand_mw", trendline=None, title=f"{label} vs demand (correlation: {correlation:.3f})", labels={column: label, "demand_mw": "Demand (MW)"}, hover_data=["timestamp"])
        st.plotly_chart(chart, use_container_width=True)
    st.caption("Correlation is calculated from the available data and does not imply causation.")


def performance_page(metrics: pd.DataFrame, state: str) -> None:
    st.header("Model Performance")
    data = metrics[(metrics["state"] == state) & (metrics["split"] == "validation")].copy()
    if data.empty:
        st.warning("No evaluation metrics are available for the selected state.")
        return
    display = data[["model", "mae", "rmse", "mape", "smape", "wape"]].sort_values("wape")
    st.dataframe(display, use_container_width=True, hide_index=True)
    show_download(display, "Download model metrics CSV", f"metrics_{state}.csv")
    left, middle, right = st.columns(3)
    for container, metric, title in [(left, "mae", "MAE comparison"), (middle, "rmse", "RMSE comparison"), (right, "mape", "MAPE comparison")]:
        with container:
            st.plotly_chart(px.bar(data, x="model", y=metric, title=title, labels={metric: metric.upper()}), use_container_width=True)
    st.subheader("Actual vs Predicted and residual analysis")
    st.info("Point-level chronological test predictions and residuals were not persisted by the current training pipeline. Aggregate, actual test metrics above are available; this dashboard does not reconstruct or fabricate point-level results.")


def explainability_page(model: dict[str, Any]) -> None:
    st.header("Model Explainability")
    importance = model.get("feature_importance", {})
    if not importance:
        st.info("No actual feature importance is available for the active model.")
        return
    data = pd.DataFrame(list(importance.items()), columns=["feature", "importance"]).sort_values("importance", ascending=False).head(15)
    st.plotly_chart(px.bar(data.sort_values("importance"), x="importance", y="feature", orientation="h", title="Model feature importance", labels={"importance": "Model importance", "feature": "Feature"}), use_container_width=True)
    st.subheader("What Drives Demand?")
    st.write("The active model's most influential available features are: " + ", ".join(data["feature"].head(5).tolist()) + ".")
    st.caption("These are model-derived importances, not SHAP values or causal explanations.")


def quality_page(history: pd.DataFrame, quality: dict[str, Any]) -> None:
    st.header("Data Quality")
    date_range = "N/A" if history.empty else f"{history.timestamp.min():%d %b %Y} - {history.timestamp.max():%d %b %Y}"
    missing_values = int(history.isna().sum().sum()) if not history.empty else 0
    issue_count = int(quality.get("error_count", 0)) + int(quality.get("abnormal_spikes", 0)) + int(quality.get("abnormal_drops", 0))
    status = "GOOD" if issue_count == 0 else ("WARNING" if issue_count < 10 else "CRITICAL")
    st.markdown(f"### Status: :{'green' if status == 'GOOD' else 'orange' if status == 'WARNING' else 'red'}[{status}]")
    cards = st.columns(4)
    cards[0].metric("Total records", f"{quality.get('row_count', 0):,}")
    cards[1].metric("Date range", date_range)
    cards[2].metric("States", len(quality.get("states", [])))
    cards[3].metric("Missing values", f"{missing_values:,}")
    cards = st.columns(4)
    cards[0].metric("Duplicate records", quality.get("duplicate_timestamps", 0))
    cards[1].metric("Missing timestamps", quality.get("missing_timestamps", 0))
    cards[2].metric("Negative demand", quality.get("negative_demand_values", 0))
    cards[3].metric("Detected outliers", quality.get("abnormal_spikes", 0) + quality.get("abnormal_drops", 0))
    if not history.empty:
        differences = history.sort_values(["state", "timestamp"]).groupby("state")["timestamp"].diff().dropna()
        frequency = differences.mode().iloc[0] if not differences.empty else pd.Timedelta(0)
        st.caption(f"Observed modal sampling interval: {frequency}")
    st.json(quality, expanded=False)


def system_page(model: dict[str, Any], horizon: int) -> None:
    st.header("System & Model Information")
    if not model:
        st.warning("No model metadata is available.")
        return
    info = {
        "Model name": model.get("model_name"), "Model version": model.get("model_version"),
        "Training date": model.get("training_date"), "Dataset version": model.get("dataset_version"),
        "Feature version": model.get("feature_version"), "Training period": model.get("training_period"),
        "Test period": model.get("test_period"), "Selected forecast horizon": f"{horizon} hours",
        "Python/project version": "Project 0.1.0",
    }
    normalized = {
        key: (json.dumps(value, ensure_ascii=True) if isinstance(value, (dict, list)) else value)
        for key, value in info.items()
    }
    st.dataframe(pd.DataFrame(normalized.items(), columns=["Field", "Value"]), use_container_width=True, hide_index=True)
    with st.expander("Model configuration and metadata"):
        st.json(model)


def main() -> None:
    st.markdown("<style>.block-container {padding-top: 1.3rem;} [data-testid='stMetricValue'] {font-size: 1.45rem;}</style>", unsafe_allow_html=True)
    st.title("Power Demand Forecasting")
    st.caption("NTPC Korba Beneficiary States | " + DEMO_LABEL)
    try:
        states = api_get("/api/v1/states")["states"]
        history = api_frame("/api/v1/history")
        model_payload = api_get("/api/v1/model-info")
        quality = api_get("/api/v1/data-quality")
        metrics = api_frame("/api/v1/metrics", key="comparison")
    except httpx.HTTPError as exc:
        st.error(f"The forecasting service is unavailable: {exc}")
        st.stop()
    if history.empty or not states:
        st.warning("No data is available. Run the data pipeline and training workflow first.")
        st.stop()
    active_models = latest_model_by_state(model_payload.get("models", []))
    with st.sidebar:
        st.header("Audience & Controls")
        audience_view = st.radio("Dashboard View", NAVIGATION_GROUPS, index=0, key="audience_view")
        if audience_view == "⚡ Executive Overview":
            page = "Executive Overview"
        elif audience_view == "📊 Forecast Analysis":
            page = st.radio("Analysis pages", FORECAST_ANALYSIS_PAGES, key="analysis_pages")
        elif audience_view == "🔬 Technical / ML View":
            page = st.radio("Technical pages", TECHNICAL_PAGES, key="technical_pages")
        else:
            page = st.radio("Data & system pages", SYSTEM_PAGES, key="system_pages")
        state = st.selectbox("State", states)
        selected_states = st.multiselect("Comparison states", states, default=states)
        if audience_view == "⚡ Executive Overview":
            executive_labels = list(EXECUTIVE_HORIZONS)
            horizon_label = st.selectbox("Forecast period", executive_labels, index=0)
            horizon = EXECUTIVE_HORIZONS[horizon_label]
        else:
            labels = list(HORIZONS)
            horizon_label = st.selectbox("Forecast horizon", labels, index=1)
            horizon = HORIZONS[horizon_label]
        min_date, max_date = history["timestamp"].dt.date.min(), history["timestamp"].dt.date.max()
        selected_dates = st.date_input("Historical date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
        model_version = active_models.get(state, {}).get("model_version", "No active model")
        st.selectbox("Model (active service artifact)", [model_version], disabled=True, help="The API serves the most recently trained model artifact for each configured state.")
        st.caption("Filters affect historical charts. Forecasts are generated from the latest available history.")
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
        history = history[(history["timestamp"].dt.date >= start_date) & (history["timestamp"].dt.date <= end_date)]
    page_map: dict[str, Callable[..., None]] = {
        "Executive Overview": executive_page,
        "Demand Forecast": forecast_page,
        "State Comparison": comparison_page,
        "Demand Patterns": patterns_page,
        "Weather vs Demand": weather_page,
        "Model Performance": performance_page,
        "Model Explainability": explainability_page,
        "Data Quality": quality_page,
        "System & Model Information": system_page,
    }
    model = active_models.get(state, {})
    if page == "Executive Overview":
        page_map[page](history, state, horizon, model, states, quality, model_payload)
    elif page == "Demand Forecast":
        page_map[page](history, state, horizon, model)
    elif page == "State Comparison":
        page_map[page](history, selected_states, horizon, active_models)
    elif page in {"Demand Patterns", "Weather vs Demand"}:
        page_map[page](history, state)
    elif page == "Model Performance":
        page_map[page](metrics, state)
    elif page == "Model Explainability":
        page_map[page](model)
    elif page == "Data Quality":
        page_map[page](history, quality)
    else:
        page_map[page](model, horizon)


if __name__ == "__main__":
    main()
