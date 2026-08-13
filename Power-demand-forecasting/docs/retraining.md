# Retraining and Promotion

Run `python scripts/train.py` after validating new data. It writes a new timestamped model version and never overwrites an existing artifact. A deployment workflow should compare candidate WAPE with the currently promoted model and promote only when configured business criteria improve. External alert delivery is intentionally disabled; `src.monitoring.alerts` exposes the decision interface.
