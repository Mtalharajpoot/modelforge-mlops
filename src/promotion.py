import math

MIN_GAIN = 0.005
MAX_F1_DROP = 0.01
REQUIRED_METRICS = ["validation_accuracy", "validation_macro_f1"]
REQUIRED_CHECKS = {
    "class_map_match": "class mapping matches",
    "dataset_match": "dataset fingerprint matches",
    "split_match": "validation split / evaluation code matches",
    "checkpoint_loads": "checkpoint loads",
    "smoke_test_passed": "inference smoke test passes",
}


def _valid(x):
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(x))


def decide(champion, candidate, checks=None,
           min_gain=MIN_GAIN, max_f1_drop=MAX_F1_DROP):
    """Deterministic promotion decision. Returns a dict with decision and reasons."""
    reasons = []

    # 1. metrics maujood aur valid hon
    for name, m in (("champion", champion), ("candidate", candidate)):
        if not isinstance(m, dict):
            reasons.append(f"{name} metrics missing")
            continue
        for k in REQUIRED_METRICS:
            if not _valid(m.get(k)):
                reasons.append(f"{name} {k} is missing or NaN")
    if reasons:
        return _result("REJECT", reasons, None, None, min_gain, max_f1_drop)

    # 2. compatibility + smoke checks
    checks = checks or {}
    for key, text in REQUIRED_CHECKS.items():
        if checks.get(key) is not True:
            reasons.append(f"check failed: {text}")

    # 3. accuracy aur macro-F1 rules
    gain = candidate["validation_accuracy"] - champion["validation_accuracy"]
    f1_change = candidate["validation_macro_f1"] - champion["validation_macro_f1"]
    eps = 1e-9
    if gain < min_gain - eps:
        if abs(gain) <= eps:
            reasons.append("validation accuracy tie (no improvement)")
        elif gain < 0:
            reasons.append("validation accuracy is worse than champion")
        else:
            reasons.append(f"accuracy gain {gain:.4f} is below required {min_gain}")
    if f1_change < -max_f1_drop - eps:
        reasons.append(f"macro-F1 dropped by {-f1_change:.4f} (guardrail {max_f1_drop})")

    decision = "REJECT" if reasons else "PROMOTE"
    if decision == "PROMOTE":
        reasons = ["accuracy gain and macro-F1 guardrail passed; all checks passed"]
    return _result(decision, reasons, gain, f1_change, min_gain, max_f1_drop)


def _result(decision, reasons, gain, f1_change, min_gain, max_f1_drop):
    return {
        "decision": decision,
        "status": "promoted" if decision == "PROMOTE" else "rejected",
        "reasons": reasons,
        "accuracy_gain": gain,
        "macro_f1_change": f1_change,
        "thresholds": {"min_accuracy_gain": min_gain, "max_macro_f1_drop": max_f1_drop},
    }