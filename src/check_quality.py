
import json
import math

from src.config import REPORTS_DIR

report = json.loads(
    (REPORTS_DIR / "evaluation/model_evaluation.json").read_text()
)

metrics = report["metrics"]

thresholds = {
    "test_f1": 0.70,
    "test_precision": 0.80,
    "test_recall": 0.60,
    "test_roc_auc": 0.90
}

failures = []

for metric, threshold in thresholds.items():

    actual = metrics[metric]

    if math.isfinite(actual) and actual >= threshold:
        print(f"PASS: {metric} = {actual:.4f}")
    else:
        failures.append(metric)
        print(f"FAIL: {metric} = {actual:.4f}")

if not (
    metrics["test_accuracy"] >
    metrics["majority_baseline_accuracy"]
):
    failures.append("accuracy_baseline")

if failures:
    raise SystemExit(f"Quality gate failed: {failures}")

print("Model quality gate passed")
