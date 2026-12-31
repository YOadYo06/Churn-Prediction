from prometheus_client import Counter, Histogram

LATENCY = Histogram("prediction_seconds", "Time to answer one online prediction",
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1, 2))  # 0.2 = the target
PREDICTIONS = Counter("predictions_total", "Online predictions", ["will_churn"])