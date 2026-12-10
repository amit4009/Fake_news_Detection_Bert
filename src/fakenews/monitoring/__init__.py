"""Monitoring: Prometheus metrics, the prediction/feedback log and drift checks.

``metrics``, ``store`` and ``features`` run inside the API (no training stack). ``drift`` needs
scikit-learn and runs offline in scripts/drift_report.py.
"""
