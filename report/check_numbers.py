"""Check every number reported in overleaf/main.tex against the project artifacts.

Run from the project root: python report/check_numbers.py
Each check formats a value read from an artifact exactly as the report prints it and
asserts that this text occurs in main.tex. Nothing here is typed in by hand except the
formatting and the artifact keys.
"""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = (ROOT / "report" / "overleaf" / "main.tex").read_text(encoding="utf-8")
FLAT = re.sub(r"\s+", " ", TEX)


def load(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


audit = load("reports/data_audit.json")
exp = load("reports/experiments.json")
test = load("reports/test_evaluation.json")
meta = load("models/model_metadata.json")
coll = (ROOT / "reports" / "collinearity.md").read_text(encoding="utf-8")
figs = load("report/figure_numbers.json")
model_json = load("web/public/data/model.json")

f3 = lambda v: f"{v:.3f}"  # noqa: E731
pct = lambda v: f"{100 * v:.1f}\\%"  # noqa: E731
n = lambda v: f"{v:,}"  # noqa: E731
failures = []
acc = lambda cm: (cm["tn"] + cm["tp"]) / sum(cm.values())  # noqa: E731


def expect(label, text):
    if re.sub(r"\s+", " ", text) not in FLAT:
        failures.append(f"{label}: '{text}' not found")


C = exp["candidates"]
sel, base, maj = test["selected"], test["baseline_3feature"], test["majority_baseline"]

# Section 1: dataset and target
expect("rows", n(audit["shape"]["rows"]))
expect("churners", n(audit["target"]["churn_yes"]))
expect("churn rate", pct(meta["split"]["train_churn_rate"]))

# Section 4: audit
btc = audit["blank_total_charges"]
expect("blank TotalCharges", f"because {btc['n']} values were blank")
expect("no-internet rows", n(audit["structural_redundancy"]["no_internet_rows"]))

# Section 5: EDA (training split)
expect("m2m rate", pct(figs["Contract"]["Month-to-month"]["rate"]))
expect("one-year rate", pct(figs["Contract"]["One year"]["rate"]))
expect("two-year rate", pct(figs["Contract"]["Two year"]["rate"]))
expect("tenure 0-12", pct(figs["tenure_group"]["0-12"]["rate"]))
expect("tenure 49+", pct(figs["tenure_group"]["49+"]["rate"]))
expect("train rows", n(figs["train_rows"]))

# Section 7: split
expect("test rows", n(meta["split"]["test_rows"]))
expect("seed", f"seed {meta['split']['seed']}")

# Section 8 / Table 1A: validation (OOF)
for key in ("logreg_3feature", "logreg_full", "random_forest", "gradient_boosting"):
    c = C[key]
    o = c["oof"]
    sd = c["per_fold"]["f1_at_threshold"]["std"]
    row = (f"{f3(c['threshold'])} & {f3(acc(o['confusion_matrix']))} & {f3(o['precision'])} & {f3(o['recall'])} & {f3(o['f1'])} $\\pm$ {f3(sd)} & "
           f"{f3(o['roc_auc'])} & {f3(o['average_precision'])} & {f3(o['top_recall'])} & {f3(c['oof_ece'])}")
    expect(f"table A {key}", row)
f = figs["threshold"]
expect("table A final", f"{f3(meta['threshold'])} & {f3(acc(f['oof_confusion_matrix']))} & {f3(f['oof_precision'])} & {f3(f['oof_recall'])} & "
       f"{f3(f['oof_f1'])} & {f3(f['oof_roc_auc'])} & {f3(f['oof_average_precision'])}")
expect("majority OOF top-20", f3(exp["majority_baseline"]["top_recall"]))
expect("RF prose", f"{f3(C['random_forest']['oof']['f1'])} $\\pm$ {f3(C['random_forest']['per_fold']['f1_at_threshold']['std'])}")
expect("GB ECE prose", f3(C["gradient_boosting"]["oof_ece"]))
expect("chosen C", f"C = {meta['penalty_refinement']['chosen_C']}")
expect("non-zero weights", f"{meta['non_zero_weights']} with non-zero weights")
expect("encoded inputs", f"{len(model_json['coef'])} encoded inputs")
expect("threshold prose", f"risk $\\geq$ {f3(meta['threshold'])}")
expect("OOF max F1 prose", f"peaking at {f3(f['oof_f1'])}")
expect("OOF share flagged (Fig. 2 caption)", f"({pct(f['oof_share_flagged'])} at that threshold)")

# Table 1B and test prose
expect("table B final", f"{f3(sel['threshold'])} & {f3(acc(sel['confusion_matrix']))} & {f3(sel['precision'])} & {f3(sel['recall'])} & {f3(sel['f1'])} & "
       f"{f3(sel['roc_auc'])} & {f3(sel['average_precision'])} & {f3(sel['top_recall'])} & {f3(test['calibration']['ece'])}")
expect("table B baseline", f"{f3(base['threshold'])} & {f3(acc(base['confusion_matrix']))} & {f3(base['precision'])} & {f3(base['recall'])} & {f3(base['f1'])} & "
       f"{f3(base['roc_auc'])} & {f3(base['average_precision'])} & {f3(base['top_recall'])}")
expect("table A majority", f"Majority class & -- & {f3(acc(exp['majority_baseline']['confusion_matrix']))} & 0.000")
expect("table B majority acc", f"Majority class & -- & {f3(acc(maj['confusion_matrix']))} & 0.000")
# Accuracy is verified in the table rows above rather than repeated in the prose.
expect("table B majority", f"{f3(maj['roc_auc'])} & {f3(maj['average_precision'])} & {f3(maj['top_recall'])}")
cm = sel["confusion_matrix"]
expect("flagged", f"flagged {n(sel['n_flagged'])} customers: {cm['tp']} churners and {cm['fp']} non-churners")
expect("missed", f"missing {cm['fn']} churners")
expect("top k", f"({sel['top_k']} customers) reaches {pct(sel['top_recall'])}")
expect("test F1/AUC", f"F1 {f3(sel['f1'])} and ROC-AUC {f3(sel['roc_auc'])}")
gain = test["acceptance_criteria"]["f1_gain_over_3feature_ge_0.03"]
ci = test["bootstrap_95ci"]["f1_gain_over_baseline"]
expect("gain", f"+{f3(gain['value'])} (95\\% bootstrap interval $-{f3(-ci[0])}$ to $+{f3(ci[1])}$)")
assert not gain["met"] and test["acceptance_criteria"]["test_f1_ge_0.60"]["met"] and test["acceptance_criteria"]["test_roc_auc_ge_0.83"]["met"]
prev = test["test_set_use"]["previous"]
expect("previous versions", f"(F1 {f3(prev[0]['selected']['f1'])} and {f3(prev[1]['selected']['f1'])})")
assert test["test_set_use"]["times_test_split_evaluated_including_this"] == 3

# Section 9: duplicate-profile sensitivity
sens = test["sensitivity_novel_profiles_only"]
assert abs(sens["selected"]["f1"] - sel["f1"]) < 0.001
expect("thirteen", "Thirteen test")
assert sens["n_excluded"] == 13

# Section 3 / 10: test count and API batch limit
import subprocess, sys  # noqa: E401,E402
collected = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT,
                           capture_output=True, text=True).stdout
n_tests = sum(int(x) for x in re.findall(r"^tests/\S+\.py: (\d+)$", collected, flags=re.M))
expect("pytest count", f"{n_tests} pytest tests")
sys.path.insert(0, str(ROOT))
from app.main import MAX_BATCH  # noqa: E402
expect("API batch cap", f"caps a batch at {n(MAX_BATCH)} customers")

# Section 12: grid sizes
sizes = [C[k]["grid"]["n_configurations"] for k in ("logreg_3feature", "logreg_full", "random_forest", "gradient_boosting")]
expect("configs", f"{n(sum(sizes) * 5)} pipelines ({sum(sizes)}")

# Collinearity: services explain 99.9% of MonthlyCharges variance
r2 = float(re.search(r"R² of MonthlyCharges from the service dummies: ([0-9]+\.[0-9]+)", coll).group(1))
assert math.isclose(round(100 * r2, 1), 99.9), r2

print("checked against artifacts;", "FAILURES:" if failures else "all present.")
for line in failures:
    print("  -", line)
raise SystemExit(1 if failures else 0)
