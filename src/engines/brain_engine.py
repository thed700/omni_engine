"""
src/engines/brain_engine.py
============================
Engine 3 — The Brain
---------------------
1. XGBoost churn classifier with 5-fold OOF cross-validation
2. F-beta(β=2) optimised decision threshold
3. SHAP TreeExplainer → per-customer top risk drivers
4. LTV calculator (discounted cash flow)
5. Segment-level retention strategy generator
6. Retention budget allocator (revenue-at-risk weighted)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    fbeta_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# Feature columns used by the model
# ─────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    # RFM
    "recency", "frequency", "monetary", "rfm_composite", "avg_order_value",
    # Quant — momentum
    "spending_momentum_7d", "spending_momentum_14d", "spending_momentum_30d",
    "ema_7", "ema_21", "ema_cross_7_21", "roc_10", "roc_30",
    # Quant — volatility
    "tx_volatility_7d", "tx_volatility_30d", "tx_volatility_ratio",
    "atr_14", "max_drawdown", "sharpe_proxy_30d",
    # Quant — oscillators
    "spending_rsi", "stoch_k", "stoch_d", "cci_20", "williams_r",
    "momentum_10", "momentum_30", "trix_15",
    # Quant — MACD
    "macd", "macd_signal", "macd_hist",
    # Quant — Bollinger
    "bb_pct_b", "bb_bandwidth",
    # Quant — ADX
    "adx", "plus_di", "minus_di",
    # Quant — activity
    "total_spend_30d", "total_spend_90d", "spend_acceleration",
    "active_days_ratio", "avg_tx_amount", "tx_count_30d",
    "amount_cv", "premium_ratio", "refund_ratio",
    # Survival
    "churn_hazard", "churn_risk_score", "survival_90d", "median_survival",
]

# ─────────────────────────────────────────────────────────────────
# Retention strategy playbooks (per RFM segment)
# ─────────────────────────────────────────────────────────────────

STRATEGY_PLAYBOOKS: Dict[str, Dict] = {
    "Champion": {
        "urgency": "LOW",
        "actions": [
            "Deploy VIP loyalty programme with exclusive early access",
            "Activate referral flywheel — high NPS converts to acquisition",
            "Offer personalised product bundles via ML recommendation",
            "Maintain white-glove support tier with <2h SLA",
        ],
        "budget_pct": 0.05,
        "priority": 1,
    },
    "Loyal": {
        "urgency": "LOW",
        "actions": [
            "Introduce tiered rewards to accelerate Champions transition",
            "Cross-sell adjacent categories based on spend profile",
            "Send personalised milestone rewards at tenure checkpoints",
        ],
        "budget_pct": 0.08,
        "priority": 2,
    },
    "Can't Lose Them": {
        "urgency": "CRITICAL",
        "actions": [
            "URGENT: Trigger immediate win-back campaign (highest ROI)",
            "Assign dedicated account manager for top-20% LTV cohort",
            "Survey to identify churn driver (price / experience / competitor)",
            "Offer locked-in pricing or contract to reduce exit friction",
        ],
        "budget_pct": 0.25,
        "priority": 1,
    },
    "At Risk": {
        "urgency": "HIGH",
        "actions": [
            "Launch targeted discount campaign (10–15% off next purchase)",
            "Send re-engagement email sequence with personalised content",
            "Identify and resolve last negative experience via CS follow-up",
            "A/B test free-shipping threshold vs cashback incentive",
        ],
        "budget_pct": 0.20,
        "priority": 2,
    },
    "Potential Loyalist": {
        "urgency": "MEDIUM",
        "actions": [
            "Onboard into loyalty programme to increase habit formation",
            "Increase purchase frequency via limited-time promotions",
            "Enable subscription / auto-replenishment for recurring categories",
        ],
        "budget_pct": 0.10,
        "priority": 3,
    },
    "Needs Attention": {
        "urgency": "MEDIUM",
        "actions": [
            "Trigger automated re-engagement flow at 30 / 45 / 60 day marks",
            "Offer category-specific promotion matching historical spend",
            "Survey to understand root cause of reduced engagement",
        ],
        "budget_pct": 0.10,
        "priority": 3,
    },
    "About to Sleep": {
        "urgency": "MEDIUM",
        "actions": [
            "Deploy last-chance win-back offer before entering 'Hibernating'",
            "Highlight new products since last purchase",
            "Reduce email frequency — quality over quantity",
        ],
        "budget_pct": 0.08,
        "priority": 4,
    },
    "Promising": {
        "urgency": "LOW",
        "actions": [
            "Accelerate second purchase with time-limited new-user offer",
            "Introduce product discovery experience (quiz / recommendation)",
            "Set up automated nurture sequence for category familiarity",
        ],
        "budget_pct": 0.07,
        "priority": 4,
    },
    "New Customer": {
        "urgency": "LOW",
        "actions": [
            "Optimise onboarding: target 3-purchase activation threshold",
            "Deploy educational content for high-margin categories",
            "Collect preference data early for downstream personalisation",
        ],
        "budget_pct": 0.06,
        "priority": 5,
    },
    "Hibernating": {
        "urgency": "LOW",
        "actions": [
            "Low-cost batch reactivation: email + social retargeting",
            "Test 'we miss you' campaign with compelling incentive",
            "Suppress from high-cost paid channels",
        ],
        "budget_pct": 0.04,
        "priority": 5,
    },
    "Lost": {
        "urgency": "LOW",
        "actions": [
            "Minimal investment: single batch reactivation email only",
            "Suppress from all high-cost channels",
            "Final win-back test before marking inactive",
        ],
        "budget_pct": 0.02,
        "priority": 6,
    },
}


# ─────────────────────────────────────────────────────────────────
# Utility: F-beta threshold search
# ─────────────────────────────────────────────────────────────────

def _optimise_threshold(y_true: np.ndarray, y_prob: np.ndarray,
                         beta: float = 2.0) -> Tuple[float, float]:
    best_t, best_score = 0.5, 0.0
    for t in np.arange(0.10, 0.80, 0.02):
        score = fbeta_score(y_true, (y_prob >= t).astype(int), beta=beta, zero_division=0)
        if score > best_score:
            best_score, best_t = score, t
    return best_t, best_score


# ─────────────────────────────────────────────────────────────────
# LTV Calculator
# ─────────────────────────────────────────────────────────────────

def compute_ltv(
    tx_df: pd.DataFrame,
    customers_df: pd.DataFrame,
    churn_probs: pd.Series,
    horizon_days: int = 365,
    discount_rate_monthly: float = 0.01,
) -> pd.DataFrame:
    
    tx_df = tx_df.copy()
    tx_df["customer_id"] = tx_df["customer_id"].astype(str)
    
    customers_copy = customers_df.copy()
    customers_copy["customer_id"] = customers_copy["customer_id"].astype(str)

    # 2. Monthly spend hisoblash
    monthly = (
        tx_df.groupby("customer_id")
        .apply(lambda g: g["amount"].sum() / max((g["day"].max() - g["day"].min()) / 30, 1))
        .rename("monthly_spend")
        .reset_index()
    )
    monthly["customer_id"] = monthly["customer_id"].astype(str)

    # 3. Merging
    cust = customers_copy[["customer_id", "churn_prob"]].copy()
    cust = cust.merge(monthly, on="customer_id", how="left")
    cust["monthly_spend"] = cust["monthly_spend"].fillna(0)

    # 4. Churn Series-ni tayyorlash va merge qilish
    # Series indeksini ham string qilamiz
    churn_probs_copy = churn_probs.copy()
    churn_probs_copy.index = churn_probs_copy.index.astype(str)
    
    churn_probs_df = churn_probs_copy.rename("model_churn_prob").reset_index()
    churn_probs_df.columns = ["customer_id", "model_churn_prob"]
    
    cust = cust.merge(churn_probs_df, on="customer_id", how="left")
    cust["effective_churn"] = cust["model_churn_prob"].fillna(cust["churn_prob"])

    # 5. LTV calculation (DCF)
    T    = horizon_days // 30
    r    = discount_rate_monthly
    rows = []
    
    for _, row in cust.iterrows():
        p_churn   = row["effective_churn"]
        retention = 1.0 - p_churn
        spend     = row["monthly_spend"]
        
        # DCF formulasi
        ltv = sum(spend * (retention**t) / ((1 + r)**t) for t in range(1, T + 1))
        rows.append({"customer_id": row["customer_id"], "ltv": round(ltv, 2)})

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────
# Main Brain Engine
# ─────────────────────────────────────────────────────────────────

class BrainEngine:
    """
    XGBoost churn classifier with SHAP-powered retention strategy engine.
    """

    def __init__(self, params: dict | None = None, beta: float = 2.0):
        self.beta   = beta
        self.params = params or {
            "n_estimators":     400,
            "max_depth":        6,
            "learning_rate":    0.05,
            "subsample":        0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": 3.0,
            "tree_method":      "hist",
            "random_state":     42,
            "eval_metric":      "auc",
        }
        self.model                 = xgb.XGBClassifier(**self.params)
        self.explainer             = None
        self.feature_cols_used: List[str] = []
        self.threshold: float      = 0.40
        self.feature_importance_df = pd.DataFrame()

    # ──────────────────────────────────────────
    def prepare_features(self, merged_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        available = [c for c in FEATURE_COLS if c in merged_df.columns]
        X = merged_df[available].fillna(0).replace([np.inf, -np.inf], 0)
        y = merged_df["churned"].astype(int)
        return X, y, available

    # ──────────────────────────────────────────
    def train(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """5-fold stratified OOF training with threshold optimisation."""
        self.feature_cols_used = X.columns.tolist()
        skf       = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_preds = np.zeros(len(y))

        for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
            self.model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            oof_preds[val_idx] = self.model.predict_proba(X_val)[:, 1]

        self.threshold, best_fb = _optimise_threshold(y.values, oof_preds, self.beta)
        oof_auc  = round(roc_auc_score(y, oof_preds), 4)
        oof_ap   = round(average_precision_score(y, oof_preds), 4)
        oof_fb   = round(best_fb, 4)

        logger.info(
            "OOF | AUC: %s | AP: %s | F-beta(%.0f): %s | threshold: %.2f",
            oof_auc, oof_ap, self.beta, oof_fb, self.threshold,
        )

        # Final model on all data
        self.model.fit(X, y, verbose=False)
        try:
            model_callable = lambda x: self.model.predict_proba(x)
            self.explainer = shap.Explainer(model_callable, X)
        except Exception as e:
            print(f"SHAP ogohlantirishi: Explainer yaratilmadi, lekin model tayyor. Xato: {e}")
            self.explainer = None
        self.feature_importance_df = pd.DataFrame({
            "feature":    self.feature_cols_used,
            "importance": self.model.feature_importances_,
        }).sort_values("importance", ascending=False)

        return {
            "oof_auc":    oof_auc,
            "oof_ap":     oof_ap,
            "oof_fbeta2": oof_fb,
            "threshold":  round(self.threshold, 3),
        }

    # ──────────────────────────────────────────
    def predict_with_shap(self, X: pd.DataFrame) -> pd.DataFrame:
        """Returns churn_prob + top-2 SHAP drivers per customer."""
        proba       = self.model.predict_proba(X)[:, 1]
        shap_values = self.explainer.shap_values(X)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        top_drivers = []
        # SHAP qiymatlarini tekshirib, NumPy massiviga aylantiramiz
        vals = getattr(shap_values, "values", shap_values)
        
        for row in vals:
            # row ichidagi indekslarni topish
            top2_idx = np.argsort(np.abs(row))[-2:][::-1]
            
            parts = []
            for i in top2_idx:
                col_name = X.columns[i]
                # row[i] massiv bo'lsa ham, skalyar bo'lsa ham uni tozalab olamiz
                val = np.array(row[i]).ravel()[0] 
                parts.append(f"{col_name}: {float(val):+.3f}")
            
            top_drivers.append(" | ".join(parts))

        return pd.DataFrame({
            "churn_prob":       proba,
            "top_shap_drivers": top_drivers,
        }, index=X.index)

    # ──────────────────────────────────────────
    def retention_strategy(
        self,
        segment: str,
        churn_prob: float,
        ltv: float,
        shap_drivers: str,
    ) -> dict:
        """Rule-based + SHAP-informed retention recommendation per customer."""
        playbook   = STRATEGY_PLAYBOOKS.get(segment, STRATEGY_PLAYBOOKS["Needs Attention"])
        urgency    = "HIGH" if churn_prob > 0.65 else ("MEDIUM" if churn_prob > 0.35 else playbook["urgency"])
        budget_pct = playbook["budget_pct"]
        if churn_prob > 0.65:
            budget_pct = min(budget_pct * 1.5, 0.30)

        return {
            "segment":          segment,
            "urgency":          urgency,
            "churn_prob":       round(float(churn_prob), 4),
            "ltv_estimate":     round(float(ltv), 2),
            "retention_budget": round(float(ltv) * budget_pct, 2),
            "action":           playbook["actions"][0],
            "full_playbook":    playbook["actions"],
            "shap_drivers":     shap_drivers,
            "priority_tier":    playbook["priority"],
        }
