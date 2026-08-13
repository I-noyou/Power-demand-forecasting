# Architecture

The platform separates canonical data ingestion, leakage-safe forecasting logic, a service/artifact layer, FastAPI, and the Streamlit presentation layer.

```text
CSV source -> validation/cleaning -> features -> train/evaluate -> immutable artifacts
                                                           -> FastAPI -> Streamlit
```

`data/raw/demo_hourly_demand.csv` is generated locally for demonstration and is not NTPC data. Replace it with a canonical CSV containing `timestamp`, `state`, and `demand_mw`; timestamp values must be timezone aware.

Forecast intervals are empirical absolute-residual quantiles from the chronological test holdout. They are useful operational uncertainty bands, not formal statistical confidence intervals.
