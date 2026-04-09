import numpy as np

from hcpv.engine.metrics import summarize_quality_metrics


def test_metrics_keys_exist():
    metrics = summarize_quality_metrics(np.array([1, 2, 3]), np.array([1, 2, 3]))
    assert set(metrics) == {"srcc", "plcc", "krcc", "rmse"}
