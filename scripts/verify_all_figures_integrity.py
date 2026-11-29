import sys
sys.path.insert(0, "src")
from pathlib import Path
import json
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

from chess_error_prediction.schemas import ALL_FEATURES
from chess_error_prediction.features.feature_spec import FeatureSpec

ROOT = Path(".")
tables_dir = ROOT / "reports" / "tables"
models_dir = ROOT / "artifacts" / "models"
runs_dir = ROOT / "artifacts" / "runs"
splits_dir = ROOT / "data" / "splits"
figures_dir = ROOT / "reports" / "figures"
scripts_dir = ROOT / "scripts"


def fmt_comma(val: float, decimals: int = 4) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


test_df = pd.read_csv(splits_dir / "test.csv")
train_df = pd.read_csv(splits_dir / "train.csv")
val_df = pd.read_csv(splits_dir / "val.csv")

y_test = test_df["is_error"].values
X_test_b = test_df[ALL_FEATURES].astype(np.float32)

with open(models_dir / "model_metadata.json", encoding="utf-8") as f:
    meta = json.load(f)
with open(runs_dir / "main_run.json", encoding="utf-8") as f:
    main_run = json.load(f)

table2 = pd.read_csv(tables_dir / "table2_main_experiment_results.csv")
table1 = pd.read_csv(tables_dir / "table1_dataset_characteristics.csv")

# Load canonical model.json
clf_b = xgb.XGBClassifier()
clf_b.load_model(str(models_dir / "model.json"))
xgb_prob_b = clf_b.predict_proba(X_test_b)[:, 1]

# Direct metrics rounded identically to compute_classification_metrics (4 decimals)
auc_xgb = round(float(roc_auc_score(y_test, xgb_prob_b)), 4)
pr_xgb = round(float(average_precision_score(y_test, xgb_prob_b)), 4)
brier_xgb = round(float(brier_score_loss(y_test, xgb_prob_b)), 4)
logloss_xgb = round(float(log_loss(y_test, xgb_prob_b)), 4)

# Verify source plotting scripts match Russian localization & bug fixes
stage9_src = (scripts_dir / "run_stage9_main_experiment.py").read_text(encoding="utf-8")
fig3_src = (scripts_dir / "generate_figure3_paired.py").read_text(encoding="utf-8")

assert "prec_lr, rec_lr, _ = precision_recall_curve(y_test, lr_prob)" in stage9_src, "PR curve axes bug (LR)"
assert "prec_xgb, rec_xgb, _ = precision_recall_curve(y_test, xgb_prob)" in stage9_src, "PR curve axes bug (XGB)"
assert "ax.set_xlim([-0.02, 1.02])" in stage9_src and "ax.set_ylim([-0.02, 1.02])" in stage9_src, "Figure 1 axis limits mismatch"
assert "Figure 1:" not in stage9_src and "Figure 2:" not in stage9_src and "Figure 3:" not in fig3_src, "Embedded Figure title still present"
assert "Средняя прогнозируемая вероятность" in stage9_src and "Фактическая доля ошибок" in stage9_src, "Figure 1 labels not localized"
assert "ROC-кривые" in stage9_src and "PR-кривые" in stage9_src, "Figure 2 panel titles not localized"
assert "(а) Основная модель" in fig3_src and "(б) Расширенная модель" in fig3_src, "Figure 3 Cyrillic (а)/(б) titles missing"
assert "Важность признака (средний Gain)" in fig3_src, "Figure 3 X-axis label not localized"
assert "FuncFormatter" in stage9_src and '.replace(".", ",")' in fig3_src, "Comma decimal formatter missing"

for fig_name in [
    "figure1_calibration_diagram.png",
    "figure2_roc_pr_curves.png",
    "figure3_feature_importance.png",
]:
    assert (figures_dir / fig_name).is_file(), f"Missing figure: {fig_name}"

print("=" * 80)
print("AUDIT: РИСУНОК 1 — КАЛИБРОВОЧНАЯ ДИАГРАММА (figure1_calibration_diagram.png)")
print("=" * 80)
print(f"Тестовая выборка: {test_df['game_id'].nunique()} партий, {len(test_df)} позиций (пределы осей [-0,02; 1,02], заголовок в Word)")
assert test_df["game_id"].nunique() == 75, "Games count mismatch"
assert len(test_df) == 5046, "Positions count mismatch"

lr_brier_meta = round(float(meta["metrics_test"]["logistic_regression"]["brier_score"]), 4)
xgb_brier_meta = round(float(meta["metrics_test"]["xgboost"]["brier_score"]), 4)
iso_brier_meta = round(float(meta["metrics_test"]["xgboost_isotonic"]["brier_score"]), 4)

lr_brier_t2 = round(float(table2.loc[table2["model"] == "LogisticRegression", "brier_score"].values[0]), 4)
xgb_brier_t2 = round(float(table2.loc[table2["variant"] == "Raw Probabilities", "brier_score"].values[0]), 4)
iso_brier_t2 = round(float(table2.loc[table2["variant"] == "Isotonic Calibrated", "brier_score"].values[0]), 4)

print("Значения в легенде Рис. 1 (округление до 4 знаков, десятичный разделитель — запятая):")
print(f"  - Логистическая регрессия: Brier = {fmt_comma(lr_brier_meta)} (Таблица 2: {lr_brier_t2:.4f})")
print(f"  - XGBoost (исходная):      Brier = {fmt_comma(xgb_brier_meta)} (Таблица 2: {xgb_brier_t2:.4f}, расчёт: {brier_xgb:.4f})")
print(f"  - XGBoost (изотоническая): Brier = {fmt_comma(iso_brier_meta)} (Таблица 2: {iso_brier_t2:.4f})")

assert lr_brier_meta == lr_brier_t2, "LR Brier mismatch between metadata and Table 2"
assert xgb_brier_meta == xgb_brier_t2 == brier_xgb, "XGB Raw Brier mismatch"
assert iso_brier_meta == iso_brier_t2 == round(float(main_run["metrics_test"]["xgboost_isotonic"]["brier_score"]), 4), "XGB Isotonic Brier mismatch"

print("\n" + "=" * 80)
print("AUDIT: РИСУНОК 2 — ROC- И PR-КРИВЫЕ (figure2_roc_pr_curves.png)")
print("=" * 80)
print("Панель 1 — «ROC-кривые»:")
lr_auc_meta = round(float(meta["metrics_test"]["logistic_regression"]["roc_auc"]), 4)
xgb_auc_meta = round(float(meta["metrics_test"]["xgboost"]["roc_auc"]), 4)
lr_auc_t2 = round(float(table2.loc[table2["model"] == "LogisticRegression", "roc_auc"].values[0]), 4)
xgb_auc_t2 = round(float(table2.loc[table2["variant"] == "Raw Probabilities", "roc_auc"].values[0]), 4)
print(f"  - Логистическая регрессия: AUC = {fmt_comma(lr_auc_meta)} (Таблица 2: {lr_auc_t2:.4f})")
print(f"  - XGBoost:                 AUC = {fmt_comma(xgb_auc_meta)} (Таблица 2: {xgb_auc_t2:.4f}, расчёт: {auc_xgb:.4f})")
assert lr_auc_meta == lr_auc_t2, "LR ROC-AUC mismatch"
assert xgb_auc_meta == xgb_auc_t2 == auc_xgb, "XGB ROC-AUC mismatch"

print("Панель 2 — «PR-кривые» (X = Полнота (Recall), Y = Точность (Precision)):")
lr_pr_meta = round(float(meta["metrics_test"]["logistic_regression"]["pr_auc"]), 4)
xgb_pr_meta = round(float(meta["metrics_test"]["xgboost"]["pr_auc"]), 4)
lr_pr_t2 = round(float(table2.loc[table2["model"] == "LogisticRegression", "pr_auc"].values[0]), 4)
xgb_pr_t2 = round(float(table2.loc[table2["variant"] == "Raw Probabilities", "pr_auc"].values[0]), 4)
base_rate = float(y_test.mean())
t1_test_rate = float(table1.loc[table1["split"].str.startswith("Test"), "blunder_rate_pct"].values[0])
print(f"  - Случайный прогноз:       {fmt_comma(base_rate * 100, 1)} % ({base_rate:.4f}; Таблица 1 Test: {t1_test_rate:.2f}%)")
print(f"  - Логистическая регрессия: PR-AUC = {fmt_comma(lr_pr_meta)} (Таблица 2: {lr_pr_t2:.4f})")
print(f"  - XGBoost:                 PR-AUC = {fmt_comma(xgb_pr_meta)} (Таблица 2: {xgb_pr_t2:.4f}, расчёт: {pr_xgb:.4f})")
assert lr_pr_meta == lr_pr_t2, "LR PR-AUC mismatch"
assert xgb_pr_meta == xgb_pr_t2 == pr_xgb, "XGB PR-AUC mismatch"
assert round(base_rate * 100, 2) == t1_test_rate, "Baseline blunder rate mismatch"

print("\n" + "=" * 80)
print("AUDIT: РИСУНОК 3 — ВАЖНОСТЬ ПРИЗНАКОВ GAIN (figure3_feature_importance.png)")
print("=" * 80)
spec = FeatureSpec()
feat_b = spec.variant_b_features
feat_c = spec.variant_c_features
assert len(feat_b) == 16 and len(feat_c) == 18, "Feature count mismatch"
assert "gain_b.get(f, 0.0)" in fig3_src and "gain_c.get(f, 0.0)" in fig3_src, "Figure 3 must include zero-gain features"

gain_b = clf_b.get_booster().get_score(importance_type="gain")
sorted_b = sorted([(f, gain_b.get(f, 0.0)) for f in feat_b], key=lambda x: x[1], reverse=True)
zero_b = [f for f, s in sorted_b if s == 0.0]
print(f"Панель (а) Основная модель (Вариант Б, {len(sorted_b)} признаков; Gain=0,0: {zero_b}) — Топ-5:")
for i, (name, score) in enumerate(sorted_b[:5], 1):
    print(f"  {i}. {name:<22}: Gain = {fmt_comma(score, 2)} (на столбце: {fmt_comma(score, 1)})")

clf_c = xgb.XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=1.0, eval_metric="logloss", early_stopping_rounds=30, random_state=42,
    tree_method="hist", device="cpu",
)
clf_c.fit(
    train_df[feat_c].astype(np.float32),
    train_df["is_error"].values,
    eval_set=[(val_df[feat_c].astype(np.float32), val_df["is_error"].values)],
    verbose=False,
)
gain_c = clf_c.get_booster().get_score(importance_type="gain")
sorted_c = sorted([(f, gain_c.get(f, 0.0)) for f in feat_c], key=lambda x: x[1], reverse=True)
zero_c = [f for f, s in sorted_c if s == 0.0]
print(f"\nПанель (б) Расширенная модель (Вариант В, {len(sorted_c)} признаков с часами; Gain=0,0: {zero_c}) — Топ-5:")
for i, (name, score) in enumerate(sorted_c[:5], 1):
    print(f"  {i}. {name:<22}: Gain = {fmt_comma(score, 2)} (на столбце: {fmt_comma(score, 1)})")

print("\n" + "=" * 80)
print("ALL MATHEMATICAL, LOCALIZATION, AND FORMATTING CHECKS PASSED (100% MATCH).")
print("=" * 80)
