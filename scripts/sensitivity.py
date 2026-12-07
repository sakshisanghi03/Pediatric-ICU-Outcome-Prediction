"""Reproduce the fixed-configuration development-fold comparisons in Table S11."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


def prepare_cohort(directory, cohort_path):
    cohort = pd.read_csv(cohort_path)
    stays = pd.read_csv(directory / "ICUSTAYS.csv")
    admissions = pd.read_csv(directory / "ADMISSIONS.csv")
    codes = pd.read_csv(directory / "D_ICD_DIAGNOSES.csv")
    lookup = codes.drop_duplicates("ICD10_CODE_CN").set_index("ICD10_CODE_CN").ICD10_CODE
    chapters = {
        "A": "Infectious", "B": "Infectious", "C": "Neoplasms", "D": "Blood/Immune",
        "E": "Endocrine/Metabolic", "F": "Mental", "G": "Nervous system", "H": "Eye/Ear",
        "I": "Circulatory", "J": "Respiratory", "K": "Digestive", "L": "Skin",
        "M": "Musculoskeletal", "N": "Genitourinary", "O": "Pregnancy", "P": "Perinatal",
        "Q": "Congenital", "R": "Symptoms", "S": "Injury", "T": "Injury",
        **dict.fromkeys("VWXY", "External cause"),
    }
    standardized = admissions.ICD10_CODE_CN.map(lookup)
    admissions["admission_category"] = (
        standardized.str[0].map(chapters).fillna("Other").where(standardized.notna(), "Unknown")
    )
    cohort = cohort.merge(admissions[["HADM_ID", "admission_category"]], validate="many_to_one")
    cohort = cohort.merge(stays[["ICUSTAY_ID", "INTIME"]], validate="one_to_one")
    assert len(cohort) == 5994 and (cohort.admission_category == cohort.ICD_CATEGORY).sum() == 5942
    for item in ITEMS:
        cohort[f"{item}_range"] = cohort[f"{item}_max"] - cohort[f"{item}_min"]
        cohort[f"{item}_available"] = cohort[f"{item}_mean"].notna().astype(int)
    return cohort, stays


def linked_vitals(directory, stays):
    records = pd.read_csv(directory / "SURGERY_VITAL_SIGNS.csv")
    assert len(records) == 1216011, "Use the original top-level surgical table."
    records = records.merge(stays[["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "INTIME"]],
                            on=["SUBJECT_ID", "HADM_ID"])
    delta = pd.to_datetime(records.INTIME) - pd.to_datetime(records.MONITORTIME)
    records = (records.assign(delta=delta)[delta.between(pd.Timedelta(0), pd.Timedelta(hours=6))]
               .sort_values(["ROW_ID", "delta"]).drop_duplicates("ROW_ID"))
    assert len(records) == 972163
    return records


def corrected_pressures(directory, cohort, stays):
    records = linked_vitals(directory, stays)
    summary = records.groupby("ITEMID").VALUE.agg(["size", "min", "median", "max"])
    summary["negative"] = records.VALUE.lt(0).groupby(records.ITEMID).sum()
    print(summary)
    corrected = cohort.copy()
    for item in ["SV3", "SV4"]:
        item_rows = records[records.ITEMID == item]
        original = item_rows.groupby("ICUSTAY_ID").VALUE.agg(STATS)
        cleaned = item_rows[item_rows.VALUE >= 0].groupby("ICUSTAY_ID").VALUE.agg(STATS)
        for stat in STATS:
            column = f"{item}_{stat}"
            np.testing.assert_allclose(cohort[column], cohort.ICUSTAY_ID.map(original[stat]),
                                       equal_nan=True)
            corrected[column] = cohort.ICUSTAY_ID.map(cleaned[stat])
        corrected[f"{item}_range"] = corrected[f"{item}_max"] - corrected[f"{item}_min"]
    return corrected


def evaluate(cohort, corrected, outcome):
    mortality = outcome == "mortality"
    if mortality:
        rows = cohort.sort_values(["SUBJECT_ID", "HADM_ID", "INTIME"]).drop_duplicates(
            ["SUBJECT_ID", "HADM_ID"]).index
        cohort, corrected = cohort.loc[rows], corrected.loc[rows]
        target = cohort.HOSPITAL_EXPIRE_FLAG
        train, _ = train_test_split(np.arange(len(target)), test_size=0.2,
                                    stratify=target, random_state=42)
    else:
        target = cohort.LONG_ICU_STAY
        grouped = StratifiedGroupKFold(5, shuffle=True, random_state=42)
        train, _ = next(grouped.split(cohort, target, groups=cohort.SUBJECT_ID))

    cohort, corrected, target = cohort.iloc[train], corrected.iloc[train], target.iloc[train]
    if mortality:
        folds = list(StratifiedKFold(3, shuffle=True, random_state=42).split(cohort, target))
        estimator = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                                  subsample=1.0, colsample_bytree=0.8, random_state=42,
                                  scale_pos_weight=(target == 0).sum() / target.sum(),
                                  eval_metric="logloss", n_jobs=3)
        numeric = [f"{item}_{stat}" for stat in STATS for item in ITEMS]
    else:
        folds = list(grouped.split(cohort, target, groups=cohort.SUBJECT_ID))
        estimator = RandomForestClassifier(n_estimators=500, max_depth=20, min_samples_leaf=5,
                                           max_features="sqrt", class_weight="balanced",
                                           random_state=42, n_jobs=4)
        numeric = [f"{item}_{stat}" for item in ITEMS for stat in STATS]
    numeric += [f"{item}_range" for item in ITEMS]
    experiments = [("original", cohort, numeric, "ICD_CATEGORY"),
                   ("physiology", cohort, numeric, None),
                   ("admission", cohort, numeric, "admission_category"),
                   ("corrected pressures", corrected, numeric, "ICD_CATEGORY")]
    if not mortality:
        experiments.extend([
            ("physiology with corrected pressures", corrected, numeric, None),
            ("availability", cohort, [f"{item}_available" for item in ITEMS], None),
            ("means and medians", cohort, [c for c in numeric if c.endswith(("_mean", "_median"))], None)])
    for name, features, columns, diagnosis in experiments:
        transforms = [("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), columns)]
        if diagnosis:
            transforms.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(handle_unknown="ignore", sparse_output=False)), [diagnosis]))
        predictions = np.full(len(target), np.nan)
        for fit, validation in folds:
            assert set(cohort.SUBJECT_ID.iloc[fit]).isdisjoint(cohort.SUBJECT_ID.iloc[validation])
            pipeline = make_pipeline(ColumnTransformer(transforms), clone(estimator))
            pipeline.fit(features.iloc[fit], target.iloc[fit])
            predictions[validation] = pipeline.predict_proba(features.iloc[validation])[:, 1]
        assert np.isfinite(predictions).all()
        print(outcome, name, f"ROC-AUC {roc_auc_score(target, predictions):.4f}",
              f"AP {average_precision_score(target, predictions):.4f}", flush=True)


ITEMS = [f"SV{i}" for i in range(1, 8)]
STATS = ["mean", "min", "max", "median"]
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pic_directory", type=Path, help="Top-level extracted CSV directory")
    parser.add_argument("cohort_csv", type=Path, help="Analytical cohort produced by notebook 02")
    args = parser.parse_args()
    cohort, stays = prepare_cohort(args.pic_directory, args.cohort_csv)
    corrected = corrected_pressures(args.pic_directory, cohort, stays)
    for outcome in ["mortality", "LOS"]:
        evaluate(cohort, corrected, outcome)
