# NOTE: Is file ke saare numbers SYNTHETIC hain (sirf logic test karne ke liye).
# Ye asli training results nahi hain.
from src.promotion import decide

ALL_OK = {k: True for k in ["class_map_match", "dataset_match", "split_match",
                            "checkpoint_loads", "smoke_test_passed"]}


def m(acc, f1):
    return {"validation_accuracy": acc, "validation_macro_f1": f1}


def test_improved_is_promoted():
    r = decide(m(0.82, 0.82), m(0.84, 0.82), ALL_OK)
    assert r["decision"] == "PROMOTE"


def test_tie_is_rejected():
    r = decide(m(0.82, 0.82), m(0.82, 0.82), ALL_OK)
    assert r["decision"] == "REJECT"


def test_worse_is_rejected():
    r = decide(m(0.82, 0.82), m(0.80, 0.80), ALL_OK)
    assert r["decision"] == "REJECT"


def test_small_gain_below_threshold_rejected():
    r = decide(m(0.82, 0.82), m(0.8240, 0.82), ALL_OK)   # gain 0.004 < 0.005
    assert r["decision"] == "REJECT"


def test_exact_threshold_gain_promoted():
    r = decide(m(0.820, 0.82), m(0.825, 0.82), ALL_OK)   # gain 0.005
    assert r["decision"] == "PROMOTE"


def test_f1_regression_rejected():
    r = decide(m(0.82, 0.82), m(0.85, 0.80), ALL_OK)     # f1 drop 0.02
    assert r["decision"] == "REJECT"
    assert any("macro-F1" in x for x in r["reasons"])


def test_missing_metric_rejected():
    r = decide(m(0.82, 0.82), {"validation_accuracy": 0.9}, ALL_OK)
    assert r["decision"] == "REJECT"


def test_nan_metric_rejected():
    r = decide(m(0.82, 0.82), m(float("nan"), 0.9), ALL_OK)
    assert r["decision"] == "REJECT"


def test_checkpoint_failure_rejected():
    checks = dict(ALL_OK, checkpoint_loads=False)
    r = decide(m(0.82, 0.82), m(0.90, 0.90), checks)
    assert r["decision"] == "REJECT"


def test_class_map_mismatch_rejected():
    checks = dict(ALL_OK, class_map_match=False)
    r = decide(m(0.82, 0.82), m(0.90, 0.90), checks)
    assert r["decision"] == "REJECT"


def test_missing_checks_rejected():
    r = decide(m(0.82, 0.82), m(0.90, 0.90), None)
    assert r["decision"] == "REJECT"