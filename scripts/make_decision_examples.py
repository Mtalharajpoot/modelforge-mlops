import sys, json, shutil
from pathlib import Path
sys.path.insert(0, ".")
from src.promotion import decide

out = Path("outputs/decision_examples")
out.mkdir(parents=True, exist_ok=True)

ALL_OK = {k: True for k in ["class_map_match", "dataset_match", "split_match",
                            "checkpoint_loads", "smoke_test_passed"]}

# SYNTHETIC numbers, sirf PASS path dikhane ke liye (asli training results nahi)
champ = {"validation_accuracy": 0.82, "validation_macro_f1": 0.82}
cand = {"validation_accuracy": 0.84, "validation_macro_f1": 0.82}

res = decide(champ, cand, ALL_OK)
assert res["decision"] == "PROMOTE", res
res.update({
    "synthetic": True,
    "note": ("SYNTHETIC EXAMPLE FOR DEMONSTRATION ONLY. These metrics are made up to show the PASS path of the "
             "promotion gate. They are NOT real training results and no model was promoted."),
    "champion_validation_accuracy": champ["validation_accuracy"],
    "candidate_validation_accuracy": cand["validation_accuracy"],
    "champion_validation_macro_f1": champ["validation_macro_f1"],
    "candidate_validation_macro_f1": cand["validation_macro_f1"],
    "checks": ALL_OK,
})
json.dump(res, open(out / "PASS_synthetic_example.json", "w"), indent=2)

# asli REJECT run ka decision copy
src = Path("outputs/promotion_decision.json")
if src.exists():
    shutil.copy(src, out / "REJECT_real_run.json")

print("PASS example (synthetic):", res["decision"], "| gain", round(res["accuracy_gain"], 4))
print("Files:", sorted(p.name for p in out.iterdir()))