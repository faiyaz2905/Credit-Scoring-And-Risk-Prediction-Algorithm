# -*- coding: utf-8 -*-
"""
CreditScope - Credit Risk Prediction Pipeline
Handles raw OR cleaned CSV input, preprocesses, and runs ensemble predictions.
"""

import os
import sys
import io
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# Force UTF-8 output on Windows
if sys.platform == "win32":
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ARTIFACTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "artifacts2")
)

# The 192 features all models expect (in order)
EXPECTED_FEATURES = [
    'NAME_CONTRACT_TYPE', 'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY',
    'CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY',
    'AMT_GOODS_PRICE', 'NAME_TYPE_SUITE', 'NAME_INCOME_TYPE',
    'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE',
    'REGION_POPULATION_RELATIVE', 'DAYS_BIRTH', 'DAYS_EMPLOYED',
    'DAYS_REGISTRATION', 'DAYS_ID_PUBLISH', 'FLAG_MOBIL', 'FLAG_EMP_PHONE',
    'FLAG_WORK_PHONE', 'FLAG_CONT_MOBILE', 'FLAG_PHONE', 'FLAG_EMAIL',
    'OCCUPATION_TYPE', 'CNT_FAM_MEMBERS', 'REGION_RATING_CLIENT',
    'REGION_RATING_CLIENT_W_CITY', 'WEEKDAY_APPR_PROCESS_START',
    'HOUR_APPR_PROCESS_START', 'REG_REGION_NOT_LIVE_REGION',
    'REG_REGION_NOT_WORK_REGION', 'LIVE_REGION_NOT_WORK_REGION',
    'REG_CITY_NOT_LIVE_CITY', 'REG_CITY_NOT_WORK_CITY',
    'LIVE_CITY_NOT_WORK_CITY', 'ORGANIZATION_TYPE', 'EXT_SOURCE_1',
    'EXT_SOURCE_2', 'EXT_SOURCE_3', 'APARTMENTS_AVG', 'BASEMENTAREA_AVG',
    'YEARS_BEGINEXPLUATATION_AVG', 'ELEVATORS_AVG', 'ENTRANCES_AVG',
    'FLOORSMAX_AVG', 'LANDAREA_AVG', 'LIVINGAREA_AVG', 'NONLIVINGAREA_AVG',
    'HOUSETYPE_MODE', 'TOTALAREA_MODE', 'WALLSMATERIAL_MODE',
    'EMERGENCYSTATE_MODE', 'OBS_30_CNT_SOCIAL_CIRCLE',
    'DEF_30_CNT_SOCIAL_CIRCLE', 'OBS_60_CNT_SOCIAL_CIRCLE',
    'DEF_60_CNT_SOCIAL_CIRCLE', 'DAYS_LAST_PHONE_CHANGE',
    'FLAG_DOCUMENT_3', 'FLAG_DOCUMENT_5', 'FLAG_DOCUMENT_6',
    'FLAG_DOCUMENT_8', 'AMT_REQ_CREDIT_BUREAU_HOUR',
    'AMT_REQ_CREDIT_BUREAU_DAY', 'AMT_REQ_CREDIT_BUREAU_WEEK',
    'AMT_REQ_CREDIT_BUREAU_MON', 'AMT_REQ_CREDIT_BUREAU_QRT',
    'AMT_REQ_CREDIT_BUREAU_YEAR',
    # Bureau aggregations
    'BUREAU_DAYS_CREDIT_MIN', 'BUREAU_DAYS_CREDIT_MAX',
    'BUREAU_DAYS_CREDIT_MEAN', 'BUREAU_DAYS_CREDIT_SIZE',
    'BUREAU_CREDIT_DAY_OVERDUE_MIN', 'BUREAU_CREDIT_DAY_OVERDUE_MAX',
    'BUREAU_CREDIT_DAY_OVERDUE_MEAN', 'BUREAU_DAYS_CREDIT_ENDDATE_MIN',
    'BUREAU_DAYS_CREDIT_ENDDATE_MAX', 'BUREAU_DAYS_CREDIT_ENDDATE_MEAN',
    'BUREAU_DAYS_ENDDATE_FACT_MIN', 'BUREAU_DAYS_ENDDATE_FACT_MAX',
    'BUREAU_DAYS_ENDDATE_FACT_MEAN', 'BUREAU_AMT_CREDIT_MAX_OVERDUE_MIN',
    'BUREAU_AMT_CREDIT_MAX_OVERDUE_MAX', 'BUREAU_AMT_CREDIT_MAX_OVERDUE_MEAN',
    'BUREAU_CNT_CREDIT_PROLONG_MIN', 'BUREAU_CNT_CREDIT_PROLONG_MAX',
    'BUREAU_CNT_CREDIT_PROLONG_MEAN', 'BUREAU_AMT_CREDIT_SUM_MIN',
    'BUREAU_AMT_CREDIT_SUM_MAX', 'BUREAU_AMT_CREDIT_SUM_MEAN',
    'BUREAU_AMT_CREDIT_SUM_DEBT_MIN', 'BUREAU_AMT_CREDIT_SUM_DEBT_MAX',
    'BUREAU_AMT_CREDIT_SUM_DEBT_MEAN', 'BUREAU_AMT_CREDIT_SUM_LIMIT_MIN',
    'BUREAU_AMT_CREDIT_SUM_LIMIT_MAX', 'BUREAU_AMT_CREDIT_SUM_LIMIT_MEAN',
    'BUREAU_AMT_CREDIT_SUM_OVERDUE_MIN', 'BUREAU_AMT_CREDIT_SUM_OVERDUE_MAX',
    'BUREAU_AMT_CREDIT_SUM_OVERDUE_MEAN', 'BUREAU_DAYS_CREDIT_UPDATE_MIN',
    'BUREAU_DAYS_CREDIT_UPDATE_MAX', 'BUREAU_DAYS_CREDIT_UPDATE_MEAN',
    # Previous application aggregations
    'PREV_AMT_ANNUITY_MIN', 'PREV_AMT_ANNUITY_MAX',
    'PREV_AMT_ANNUITY_MEAN', 'PREV_AMT_ANNUITY_SIZE',
    'PREV_AMT_APPLICATION_MIN', 'PREV_AMT_APPLICATION_MAX',
    'PREV_AMT_APPLICATION_MEAN', 'PREV_AMT_CREDIT_MIN',
    'PREV_AMT_CREDIT_MAX', 'PREV_AMT_CREDIT_MEAN',
    'PREV_AMT_DOWN_PAYMENT_MIN', 'PREV_AMT_DOWN_PAYMENT_MAX',
    'PREV_AMT_DOWN_PAYMENT_MEAN', 'PREV_AMT_GOODS_PRICE_MIN',
    'PREV_AMT_GOODS_PRICE_MAX', 'PREV_AMT_GOODS_PRICE_MEAN',
    'PREV_HOUR_APPR_PROCESS_START_MIN', 'PREV_HOUR_APPR_PROCESS_START_MAX',
    'PREV_HOUR_APPR_PROCESS_START_MEAN', 'PREV_NFLAG_LAST_APPL_IN_DAY_MIN',
    'PREV_NFLAG_LAST_APPL_IN_DAY_MAX', 'PREV_NFLAG_LAST_APPL_IN_DAY_MEAN',
    'PREV_RATE_DOWN_PAYMENT_MIN', 'PREV_RATE_DOWN_PAYMENT_MAX',
    'PREV_RATE_DOWN_PAYMENT_MEAN', 'PREV_DAYS_DECISION_MIN',
    'PREV_DAYS_DECISION_MAX', 'PREV_DAYS_DECISION_MEAN',
    'PREV_SELLERPLACE_AREA_MIN', 'PREV_SELLERPLACE_AREA_MAX',
    'PREV_SELLERPLACE_AREA_MEAN', 'PREV_CNT_PAYMENT_MIN',
    'PREV_CNT_PAYMENT_MAX', 'PREV_CNT_PAYMENT_MEAN',
    'PREV_DAYS_FIRST_DRAWING_MIN', 'PREV_DAYS_FIRST_DRAWING_MAX',
    'PREV_DAYS_FIRST_DRAWING_MEAN', 'PREV_DAYS_FIRST_DUE_MIN',
    'PREV_DAYS_FIRST_DUE_MAX', 'PREV_DAYS_FIRST_DUE_MEAN',
    'PREV_DAYS_LAST_DUE_1ST_VERSION_MIN',
    'PREV_DAYS_LAST_DUE_1ST_VERSION_MAX',
    'PREV_DAYS_LAST_DUE_1ST_VERSION_MEAN', 'PREV_DAYS_LAST_DUE_MIN',
    'PREV_DAYS_LAST_DUE_MAX', 'PREV_DAYS_LAST_DUE_MEAN',
    'PREV_DAYS_TERMINATION_MIN', 'PREV_DAYS_TERMINATION_MAX',
    'PREV_DAYS_TERMINATION_MEAN', 'PREV_NFLAG_INSURED_ON_APPROVAL_MIN',
    'PREV_NFLAG_INSURED_ON_APPROVAL_MAX',
    'PREV_NFLAG_INSURED_ON_APPROVAL_MEAN',
    # POS balance aggregations
    'POS_MONTHS_BALANCE_MIN', 'POS_MONTHS_BALANCE_MAX',
    'POS_MONTHS_BALANCE_MEAN', 'POS_MONTHS_BALANCE_SIZE',
    'POS_CNT_INSTALMENT_MIN', 'POS_CNT_INSTALMENT_MAX',
    'POS_CNT_INSTALMENT_MEAN', 'POS_CNT_INSTALMENT_FUTURE_MIN',
    'POS_CNT_INSTALMENT_FUTURE_MAX', 'POS_CNT_INSTALMENT_FUTURE_MEAN',
    'POS_SK_DPD_MIN', 'POS_SK_DPD_MAX', 'POS_SK_DPD_MEAN',
    'POS_SK_DPD_DEF_MIN', 'POS_SK_DPD_DEF_MAX', 'POS_SK_DPD_DEF_MEAN',
    # Installment aggregations
    'INS_NUM_INSTALMENT_VERSION_MIN', 'INS_NUM_INSTALMENT_VERSION_MAX',
    'INS_NUM_INSTALMENT_VERSION_MEAN', 'INS_NUM_INSTALMENT_VERSION_SIZE',
    'INS_NUM_INSTALMENT_NUMBER_MIN', 'INS_NUM_INSTALMENT_NUMBER_MAX',
    'INS_NUM_INSTALMENT_NUMBER_MEAN', 'INS_DAYS_INSTALMENT_MIN',
    'INS_DAYS_INSTALMENT_MAX', 'INS_DAYS_INSTALMENT_MEAN',
    'INS_DAYS_ENTRY_PAYMENT_MIN', 'INS_DAYS_ENTRY_PAYMENT_MAX',
    'INS_DAYS_ENTRY_PAYMENT_MEAN', 'INS_AMT_INSTALMENT_MIN',
    'INS_AMT_INSTALMENT_MAX', 'INS_AMT_INSTALMENT_MEAN',
    'INS_AMT_PAYMENT_MIN', 'INS_AMT_PAYMENT_MAX', 'INS_AMT_PAYMENT_MEAN',
    # Anomaly features
    'ANOMALY_SCORE', 'ANOMALY_FLAG',
]

# Categorical columns that need label encoding
CATEGORICAL_COLS = [
    'NAME_CONTRACT_TYPE', 'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY',
    'NAME_TYPE_SUITE', 'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE',
    'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE',
    'WEEKDAY_APPR_PROCESS_START', 'ORGANIZATION_TYPE',
    'HOUSETYPE_MODE', 'WALLSMATERIAL_MODE', 'EMERGENCYSTATE_MODE',
]


def _safe_load(filename):
    path = os.path.join(ARTIFACTS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Not found: {path}")
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class CreditRiskPipeline:

    WEIGHTS = {"lgbm_tuned": 0.45, "catboost": 0.40, "lr": 0.15}

    def __init__(self):
        self.models_loaded = False
        self.lr_pipe = None
        self.lr_threshold = 0.5
        self.lgbm_tuned_model = None
        self.lgbm_tuned_threshold = 0.5
        self.cat_model = None
        self.cat_threshold = 0.5
        self.cat_feature_indices = []
        self.anom_pre = None
        self.iso_forest = None

    # ------------------------------------------------------------------
    def load_models(self):
        if self.models_loaded:
            return
        print("[LOAD] Artifacts dir:", ARTIFACTS_DIR)

        try:
            lr_payload = _safe_load("lr_pipeline.joblib")
            self.lr_pipe = lr_payload["pipeline"]
            self.lr_threshold = lr_payload["threshold"]
            print("  [OK] Logistic Regression (threshold={:.4f})".format(self.lr_threshold))
        except FileNotFoundError:
            print("  [SKIP] Logistic Regression")

        try:
            lgbm_t = _safe_load("lgbm_tuned_payload.joblib")
            self.lgbm_tuned_model = lgbm_t["model"]
            self.lgbm_tuned_threshold = lgbm_t["threshold"]
            print("  [OK] LightGBM Tuned (threshold={:.4f})".format(self.lgbm_tuned_threshold))
        except FileNotFoundError:
            print("  [SKIP] LightGBM Tuned")

        try:
            cat_payload = _safe_load("catboost_payload.joblib")
            self.cat_model = cat_payload["model"]
            self.cat_threshold = cat_payload["threshold"]
            self.cat_feature_indices = cat_payload.get("cat_feature_indices", [])
            print("  [OK] CatBoost (threshold={:.4f})".format(self.cat_threshold))
        except FileNotFoundError:
            print("  [SKIP] CatBoost")

        try:
            self.anom_pre = _safe_load("anom_numeric_preprocess.joblib")
            self.iso_forest = _safe_load("isolation_forest.joblib")
            print("  [OK] Anomaly detector")
        except FileNotFoundError:
            print("  [SKIP] Anomaly detector")

        self.models_loaded = True
        print("[LOAD] Done.\n")

    # ------------------------------------------------------------------
    # Preprocessing: handle raw OR cleaned data
    # ------------------------------------------------------------------
    def _preprocess(self, df):
        """
        Takes raw or cleaned input and returns a DataFrame with exactly
        the 192 features the models expect, all numeric.
        """
        X = df.copy()

        # Drop non-feature columns
        for col in ["SK_ID_CURR", "TARGET", "index", "level_0"]:
            if col in X.columns:
                X = X.drop(columns=[col])

        # --- Label-encode any string/object columns ---
        for col in CATEGORICAL_COLS:
            if col in X.columns and X[col].dtype == "object":
                le = LabelEncoder()
                X[col] = X[col].fillna("Unknown").astype(str)
                X[col] = le.fit_transform(X[col])

        # Handle any other remaining object columns
        for col in X.select_dtypes(include=["object", "category"]).columns:
            le = LabelEncoder()
            X[col] = X[col].fillna("Unknown").astype(str)
            X[col] = le.fit_transform(X[col])

        # --- Add missing engineered features as 0 ---
        for feat in EXPECTED_FEATURES:
            if feat not in X.columns:
                X[feat] = 0

        # --- Select and order to match the expected 192 features ---
        X = X[EXPECTED_FEATURES]

        # --- Fill remaining NaN with 0 ---
        X = X.fillna(0)

        # Ensure all columns are numeric
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

        return X

    # ------------------------------------------------------------------
    # Anomaly detection
    # ------------------------------------------------------------------
    def _detect_anomalies(self, X):
        if self.anom_pre is None or self.iso_forest is None:
            return np.zeros(len(X)), ["N/A"] * len(X)

        try:
            cols = [c for c in self.anom_pre.feature_names_in_ if c in X.columns]
            X_anom = X[cols].copy().fillna(0)
            X_t = self.anom_pre.transform(X_anom)
            scores = self.iso_forest.decision_function(X_t)
            preds = self.iso_forest.predict(X_t)
            reasons = [
                "Unusual financial profile" if p == -1 else "Normal"
                for p in preds
            ]
            return scores, reasons
        except Exception as e:
            print(f"  [WARN] Anomaly detection failed: {e}")
            return np.zeros(len(X)), ["N/A"] * len(X)



    # ------------------------------------------------------------------
    # Credit score + risk category
    # ------------------------------------------------------------------
    @staticmethod
    def _probability_to_credit_score(prob, low=100, high=600):
        return np.round(low + (1 - prob) * (high - low)).astype(int)

    @staticmethod
    def _get_risk_category(prob):
        cats = []
        for p in prob:
            if p < 0.10:
                cats.append("Low Risk")
            elif p < 0.25:
                cats.append("Medium Risk")
            elif p < 0.50:
                cats.append("High Risk")
            else:
                cats.append("Very High Risk")
        return cats

    # ------------------------------------------------------------------
    # Main prediction entry point
    # ------------------------------------------------------------------
    def predict(self, df):
        self.load_models()
        print("[PREDICT] Input: {} rows, {} columns".format(len(df), len(df.columns)))

        # Save IDs
        ids = df["SK_ID_CURR"].values if "SK_ID_CURR" in df.columns else np.arange(len(df))

        # Preprocess: clean + align to 192 features
        X = self._preprocess(df)
        print("[PREDICT] After preprocessing: {} features".format(len(X.columns)))

        # Anomaly detection
        anomaly_scores, anomaly_reasons = self._detect_anomalies(X)

        # --- Ensemble predictions ---
        probas = []
        weights = []

        # LightGBM Tuned (0.45)
        if self.lgbm_tuned_model is not None:
            try:
                p = self.lgbm_tuned_model.predict_proba(X)[:, 1]
                probas.append(p)
                weights.append(self.WEIGHTS["lgbm_tuned"])
                print("  LightGBM Tuned: OK")
            except Exception as e:
                print(f"  LightGBM Tuned: FAILED - {e}")

        # CatBoost (0.40)
        if self.cat_model is not None:
            try:
                p = self.cat_model.predict_proba(X)[:, 1]
                probas.append(p)
                weights.append(self.WEIGHTS["catboost"])
                print("  CatBoost: OK")
            except Exception as e:
                print(f"  CatBoost: FAILED - {e}")

        # Logistic Regression (0.15)
        if self.lr_pipe is not None:
            try:
                p = self.lr_pipe.predict_proba(X)[:, 1]
                probas.append(p)
                weights.append(self.WEIGHTS["lr"])
                print("  LR: OK")
            except Exception as e:
                print(f"  LR: FAILED - {e}")

        if not probas:
            raise RuntimeError("No models could generate predictions!")

        # Weighted ensemble
        weights = np.array(weights)
        weights = weights / weights.sum()
        ensemble_prob = np.zeros(len(X))
        for p, w in zip(probas, weights):
            ensemble_prob += w * p

        # --- Build results ---
        credit_scores = self._probability_to_credit_score(ensemble_prob)
        risk_categories = self._get_risk_category(ensemble_prob)


        thresholds = []
        if self.lgbm_tuned_model is not None:
            thresholds.append(self.lgbm_tuned_threshold)
        if self.cat_model is not None:
            thresholds.append(self.cat_threshold)
        if self.lr_pipe is not None:
            thresholds.append(self.lr_threshold)
        avg_threshold = float(np.mean(thresholds)) if thresholds else 0.5

        results = pd.DataFrame({
            "SK_ID_CURR": ids,
            "Probability_of_Default": np.round(ensemble_prob, 4),
            "Credit_Score": credit_scores,
            "Risk_Category": risk_categories,
            "Anomaly_Score": np.round(anomaly_scores, 4),
            "Anomaly_Reason": anomaly_reasons,

            "Prediction": (ensemble_prob >= avg_threshold).astype(int),
        })

        results = results.sort_values("Probability_of_Default", ascending=False)
        results = results.reset_index(drop=True)
        print("[PREDICT] Done. {} rows scored.\n".format(len(results)))
        return results
