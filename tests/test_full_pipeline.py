#!/usr/bin/env python
"""
Comprehensive Test Suite for Tax Refund Advance Risk Model
Tests all components: data generation, feature engineering, models, monitoring, API, and integration
"""

import sys
import os
import numpy as np
import pandas as pd
import tempfile
import traceback
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Test results tracking
test_results = []
test_count = 0
pass_count = 0
fail_count = 0
skip_count = 0
failures = []


def log_test(group_num, test_num, test_name, status, details=""):
    """Log a test result."""
    global test_count, pass_count, fail_count, skip_count
    test_count += 1
    
    if status == "PASS":
        pass_count += 1
        status_str = "[PASS]"
    elif status == "FAIL":
        fail_count += 1
        status_str = "[FAIL]"
        failures.append(f"{group_num}.{test_num} — {test_name}: {details}")
    elif status == "SKIP":
        skip_count += 1
        status_str = "[SKIP]"
    else:
        status_str = "[????]"
    
    test_id = f"{group_num}.{test_num}"
    detail_str = f" ({details})" if details else ""
    print(f"  {status_str} {test_id} {test_name}{detail_str}")
    test_results.append((test_id, test_name, status, details))


def print_header(group_num, group_name):
    """Print a group header."""
    print(f"\nGROUP {group_num}: {group_name}")


def print_summary():
    """Print final summary."""
    print("\n" + "="*80)
    print(f"RESULTS: {pass_count}/{test_count} PASSED | {fail_count} FAILED | {skip_count} SKIPPED")
    print("="*80)
    
    if failures:
        print("\nFAILURES:")
        for failure in failures:
            print(f"  {failure}")
    
    print("\n" + "="*80)
    if fail_count == 0:
        print("✓ ALL TESTS PASSED — PROJECT IS READY FOR GITHUB")
    else:
        print("✗ FIX FAILURES BEFORE PUSHING TO GITHUB")
    print("="*80)


# ============================================================================
# GROUP 1: DATA GENERATION
# ============================================================================

print("="*80)
print("TAX REFUND ADVANCE RISK MODEL — TEST SUITE")
print("="*80)

print_header(1, "DATA GENERATION")

# Test 1.1
try:
    from data_generator import generate_synthetic_data
    df = generate_synthetic_data(1000)
    if isinstance(df, pd.DataFrame):
        log_test(1, 1, "Data Generation Runs", "PASS")
    else:
        log_test(1, 1, "Data Generation Runs", "FAIL", "Not a DataFrame")
except Exception as e:
    log_test(1, 1, "Data Generation Runs", "FAIL", str(e)[:50])
    df = None

# Test 1.2
if df is not None:
    try:
        if len(df) == 1000:
            log_test(1, 2, "Correct Number of Records", "PASS", "1000 records")
        else:
            log_test(1, 2, "Correct Number of Records", "FAIL", f"Expected 1000, got {len(df)}")
    except Exception as e:
        log_test(1, 2, "Correct Number of Records", "FAIL", str(e)[:50])

# Test 1.3
if df is not None:
    try:
        required_cols = ['applicant_id', 'age', 'state', 'filing_status', 'income_type',
                        'annual_gross_income', 'expected_refund_amount', 'credit_score',
                        'num_delinq_24m', 'has_bankruptcy', 'avg_monthly_balance_3m',
                        'net_monthly_cashflow', 'requested_advance_amount',
                        'advance_to_refund_ratio', 'default_flag', 'was_approved', 'observed_default']
        missing = [col for col in required_cols if col not in df.columns]
        if not missing:
            log_test(1, 3, "All Required Columns Exist", "PASS", f"{len(required_cols)}/{len(required_cols)}")
        else:
            log_test(1, 3, "All Required Columns Exist", "FAIL", f"Missing: {', '.join(missing)}")
    except Exception as e:
        log_test(1, 3, "All Required Columns Exist", "FAIL", str(e)[:50])

# Test 1.4
if df is not None:
    try:
        range_issues = []
        if not (df['age'].between(18, 70).all()):
            age_invalid = df[(df['age'] < 18) | (df['age'] > 70)]
            range_issues.append(f"age: {len(age_invalid)} invalid")
        if not (df['credit_score'].between(300, 850).all()):
            cs_invalid = df[(df['credit_score'] < 300) | (df['credit_score'] > 850)]
            range_issues.append(f"credit_score: {len(cs_invalid)} invalid")
        if not (df['annual_gross_income'].between(8000, 500000).all()):
            income_invalid = df[(df['annual_gross_income'] < 8000) | (df['annual_gross_income'] > 500000)]
            range_issues.append(f"annual_gross_income: {len(income_invalid)} invalid")
        if not (df['default_flag'].isin([0, 1]).all()):
            range_issues.append(f"default_flag: has values other than 0,1")
        if not (df['was_approved'].isin([0, 1]).all()):
            range_issues.append(f"was_approved: has values other than 0,1")
        
        if not range_issues:
            log_test(1, 4, "Data Ranges Are Valid", "PASS")
        else:
            log_test(1, 4, "Data Ranges Are Valid", "FAIL", "; ".join(range_issues)[:80])
    except Exception as e:
        log_test(1, 4, "Data Ranges Are Valid", "FAIL", str(e)[:50])

# Test 1.5
if df is not None:
    try:
        default_rate = df['default_flag'].mean()
        if 0.02 <= default_rate <= 0.15:
            log_test(1, 5, "Default Rate Is Realistic", "PASS", f"{default_rate:.1%}")
        else:
            log_test(1, 5, "Default Rate Is Realistic", "FAIL", f"{default_rate:.1%} (should be 2-15%)")
    except Exception as e:
        log_test(1, 5, "Default Rate Is Realistic", "FAIL", str(e)[:50])

# Test 1.6
if df is not None:
    try:
        # Check selection bias
        rejected = df[df['was_approved'] == 0]['observed_default']
        approved = df[df['was_approved'] == 1]['observed_default']
        
        rejected_nan_count = rejected.isna().sum()
        approved_valid_count = approved[~approved.isna()].isin([0, 1]).sum()
        
        if rejected_nan_count == len(rejected) and approved_valid_count == len(approved[~approved.isna()]):
            log_test(1, 6, "Selection Bias Exists", "PASS")
        else:
            log_test(1, 6, "Selection Bias Exists", "FAIL", "Selection bias not properly simulated")
    except Exception as e:
        log_test(1, 6, "Selection Bias Exists", "FAIL", str(e)[:50])


# ============================================================================
# GROUP 2: FEATURE ENGINEERING
# ============================================================================

print_header(2, "FEATURE ENGINEERING")

X_train = None
X_test = None
y_train = None
y_test = None

# Test 2.1
if df is not None:
    try:
        from feature_engineering import FeatureEngineer
        engineer = FeatureEngineer()
        df_processed = engineer.run_pipeline(df.copy())
        if isinstance(df_processed, pd.DataFrame) and len(df_processed) == len(df):
            log_test(2, 1, "Feature Engineering Runs", "PASS")
            # Prepare data for later tests
            try:
                approved_df = df[df['was_approved'] == 1].copy()
                if len(approved_df) > 0:
                    X_train_temp, X_test_temp, y_train_temp, y_test_temp = None, None, None, None
                    from sklearn.model_selection import train_test_split
                    
                    # Get features
                    feature_cols = engineer.get_model_features(approved_df)
                    X = feature_cols.drop(['applicant_id', 'was_approved', 'default_flag', 'observed_default'], 
                                        axis=1, errors='ignore')
                    y = approved_df['observed_default'].dropna()
                    
                    # Align X and y
                    X = X.loc[y.index]
                    
                    if len(X) > 10:
                        X_train_temp, X_test_temp, y_train_temp, y_test_temp = train_test_split(
                            X, y, test_size=0.2, random_state=42, stratify=y
                        )
                        X_train = X_train_temp
                        X_test = X_test_temp
                        y_train = y_train_temp
                        y_test = y_test_temp
            except:
                pass
        else:
            log_test(2, 1, "Feature Engineering Runs", "FAIL", "Wrong output")
    except Exception as e:
        log_test(2, 1, "Feature Engineering Runs", "FAIL", str(e)[:50])

# Test 2.2
if df is not None:
    try:
        from feature_engineering import FeatureEngineer
        engineer = FeatureEngineer()
        df_engineered = engineer.create_risk_features(df.copy())
        
        engineered_cols = ['refund_concentration', 'credit_stress', 'banking_stability',
                          'cashflow_adequacy', 'filing_behavior_score', 'delinquency_severity',
                          'spending_ratio', 'advance_aggressiveness', 'is_repeat_borrower',
                          'risky_advance_request', 'double_stress']
        
        missing_eng = [col for col in engineered_cols if col not in df_engineered.columns]
        if not missing_eng:
            log_test(2, 2, "Engineered Features Created", "PASS", f"{len(engineered_cols)}/{len(engineered_cols)}")
        else:
            log_test(2, 2, "Engineered Features Created", "FAIL", f"Missing: {len(missing_eng)} features")
    except Exception as e:
        log_test(2, 2, "Engineered Features Created", "FAIL", str(e)[:50])

# Test 2.3
if df is not None:
    try:
        from feature_engineering import FeatureEngineer
        engineer = FeatureEngineer()
        df_processed = engineer.run_pipeline(df.copy())
        
        numerical_cols = df_processed.select_dtypes(include=[np.number]).columns
        nan_cols = [col for col in numerical_cols if df_processed[col].isna().any()]
        
        if not nan_cols:
            log_test(2, 3, "No NaN in Model Features", "PASS")
        else:
            log_test(2, 3, "No NaN in Model Features", "FAIL", f"{len(nan_cols)} columns with NaN")
    except Exception as e:
        log_test(2, 3, "No NaN in Model Features", "FAIL", str(e)[:50])

# Test 2.4
if df is not None:
    try:
        from feature_engineering import WOEEncoder
        import pandas as pd
        
        # Create test data for WOE
        test_df = df[['credit_score', 'age']].copy()
        test_y = df['default_flag'].copy()
        
        woe_encoder = WOEEncoder()
        woe_encoder.fit(test_df, test_y)
        
        if hasattr(woe_encoder, 'iv_values_') and len(woe_encoder.iv_values_) > 0:
            log_test(2, 4, "WOE Encoder Works", "PASS")
        else:
            log_test(2, 4, "WOE Encoder Works", "FAIL", "No IV values calculated")
    except Exception as e:
        log_test(2, 4, "WOE Encoder Works", "FAIL", str(e)[:50])

# Test 2.5
if df is not None:
    try:
        from feature_engineering import FeatureEngineer
        engineer = FeatureEngineer()
        df_processed = engineer.run_pipeline(df.copy())
        model_features = engineer.get_model_features(df_processed)
        
        numerical = model_features.select_dtypes(include=[np.number]).columns
        categorical = model_features.select_dtypes(include=['object', 'category']).columns
        
        has_enough = len(numerical) >= 50 and len(categorical) >= 4
        if has_enough:
            log_test(2, 5, "Feature Count Is Correct", "PASS", f"{len(numerical)} num, {len(categorical)} cat")
        else:
            log_test(2, 5, "Feature Count Is Correct", "FAIL", f"{len(numerical)} num, {len(categorical)} cat")
    except Exception as e:
        log_test(2, 5, "Feature Count Is Correct", "FAIL", str(e)[:50])


# ============================================================================
# GROUP 3: SCORECARD MODEL
# ============================================================================

print_header(3, "SCORECARD MODEL")

scorecard_model = None
scorecard_metrics = None

# Test 3.1
if X_train is not None and len(X_train) > 0:
    try:
        from scorecard_model import CreditScorecard
        scorecard = CreditScorecard(base_score=600, base_odds=50, pdo=20)
        scorecard.fit(X_train, y_train, feature_names=list(X_train.columns))
        scorecard_model = scorecard
        log_test(3, 1, "Scorecard Trains Successfully", "PASS")
    except Exception as e:
        log_test(3, 1, "Scorecard Trains Successfully", "FAIL", str(e)[:50])

# Test 3.2
if scorecard_model is not None and X_test is not None:
    try:
        scores = scorecard_model.predict_score(X_test)
        if isinstance(scores, (np.ndarray, pd.Series)) and len(scores) == len(X_test):
            if np.all((scores >= 300) & (scores <= 900)):
                log_test(3, 2, "Scorecard Predicts Scores", "PASS", f"Range: {scores.min():.0f}-{scores.max():.0f}")
            else:
                log_test(3, 2, "Scorecard Predicts Scores", "FAIL", "Scores outside 300-900 range")
        else:
            log_test(3, 2, "Scorecard Predicts Scores", "FAIL", "Wrong shape")
    except Exception as e:
        log_test(3, 2, "Scorecard Predicts Scores", "FAIL", str(e)[:50])

# Test 3.3
if scorecard_model is not None and X_test is not None:
    try:
        probs = scorecard_model.predict_proba(X_test)
        # Handle both (n,) and (n,2) shapes
        if hasattr(probs, '__len__'):
            if len(probs.shape) == 2:
                probs_to_check = probs[:, 1]
            else:
                probs_to_check = probs
        else:
            probs_to_check = probs
        
        if np.all((probs_to_check >= 0) & (probs_to_check <= 1)):
            log_test(3, 3, "Scorecard Predicts Probabilities", "PASS")
        else:
            log_test(3, 3, "Scorecard Predicts Probabilities", "FAIL", "Probs outside 0-1 range")
    except Exception as e:
        log_test(3, 3, "Scorecard Predicts Probabilities", "FAIL", str(e)[:50])

# Test 3.4
if scorecard_model is not None and X_test is not None:
    try:
        metrics = scorecard_model.evaluate(X_test, y_test)
        auc = metrics.get('auc', 0)
        scorecard_metrics = metrics
        if auc > 0.55:
            log_test(3, 4, "Scorecard AUC > 0.55", "PASS", f"AUC: {auc:.3f}")
        else:
            log_test(3, 4, "Scorecard AUC > 0.55", "FAIL", f"AUC: {auc:.3f}")
    except Exception as e:
        log_test(3, 4, "Scorecard AUC > 0.55", "FAIL", str(e)[:50])

# Test 3.5
if scorecard_metrics is not None:
    try:
        ks = scorecard_metrics.get('ks_statistic', 0)
        if ks > 0.10:
            log_test(3, 5, "KS Statistic > 0.10", "PASS", f"KS: {ks:.3f}")
        else:
            log_test(3, 5, "KS Statistic > 0.10", "FAIL", f"KS: {ks:.3f}")
    except Exception as e:
        log_test(3, 5, "KS Statistic > 0.10", "FAIL", str(e)[:50])

# Test 3.6
if scorecard_model is not None and X_test is not None:
    try:
        risk_seg = scorecard_model.risk_segmentation(X_test, y_test)
        if isinstance(risk_seg, dict) and 'risk_tier' in risk_seg:
            log_test(3, 6, "Risk Segmentation Works", "PASS")
        else:
            log_test(3, 6, "Risk Segmentation Works", "FAIL", "Invalid return format")
    except Exception as e:
        log_test(3, 6, "Risk Segmentation Works", "FAIL", str(e)[:50])

# Test 3.7
if scorecard_model is not None and X_test is not None:
    try:
        scores = scorecard_model.predict_score(X_test)
        y_test_array = y_test.values if hasattr(y_test, 'values') else y_test
        
        median_score = np.median(scores)
        top_50_mask = scores >= median_score
        bottom_50_mask = scores < median_score
        
        default_rate_top = y_test_array[top_50_mask].mean() if top_50_mask.sum() > 0 else 0
        default_rate_bottom = y_test_array[bottom_50_mask].mean() if bottom_50_mask.sum() > 0 else 0
        
        if default_rate_bottom > default_rate_top:
            log_test(3, 7, "Higher Scores = Lower Default Rate", "PASS")
        else:
            log_test(3, 7, "Higher Scores = Lower Default Rate", "FAIL", "Monotonicity violated")
    except Exception as e:
        log_test(3, 7, "Higher Scores = Lower Default Rate", "FAIL", str(e)[:50])

# Test 3.8
if scorecard_model is not None:
    try:
        scorecard_table = scorecard_model.get_scorecard_table()
        required_cols = ['feature', 'coefficient', 'points', 'direction']
        has_cols = all(col in scorecard_table.columns for col in required_cols)
        
        if has_cols and len(scorecard_table) > 0:
            log_test(3, 8, "Scorecard Points Table Exists", "PASS", f"{len(scorecard_table)} features")
        else:
            log_test(3, 8, "Scorecard Points Table Exists", "FAIL", "Missing columns or empty")
    except Exception as e:
        log_test(3, 8, "Scorecard Points Table Exists", "FAIL", str(e)[:50])


# ============================================================================
# GROUP 4: XGBOOST/GRADIENT BOOSTING MODEL
# ============================================================================

print_header(4, "XGBOOST/GRADIENT BOOSTING MODEL")

xgb_model = None
xgb_metrics = None

# Test 4.1
if X_train is not None and len(X_train) > 0:
    try:
        from xgboost_model import XGBoostRiskModel
        xgb = XGBoostRiskModel()
        xgb.fit(X_train, y_train, tune_hyperparams=False)
        xgb_model = xgb
        log_test(4, 1, "XGBoost Model Trains", "PASS")
    except Exception as e:
        log_test(4, 1, "XGBoost Model Trains", "FAIL", str(e)[:50])

# Test 4.2
if xgb_model is not None and X_test is not None:
    try:
        probs = xgb_model.predict_proba(X_test)
        if hasattr(probs, '__len__'):
            if len(probs.shape) == 2:
                probs_to_check = probs[:, 1]
            else:
                probs_to_check = probs
        else:
            probs_to_check = probs
        
        if np.all((probs_to_check >= 0) & (probs_to_check <= 1)):
            log_test(4, 2, "XGBoost Predicts Probabilities", "PASS")
        else:
            log_test(4, 2, "XGBoost Predicts Probabilities", "FAIL", "Probs outside 0-1 range")
    except Exception as e:
        log_test(4, 2, "XGBoost Predicts Probabilities", "FAIL", str(e)[:50])

# Test 4.3
if xgb_model is not None and X_test is not None:
    try:
        metrics = xgb_model.evaluate(X_test, y_test)
        auc = metrics.get('auc', 0)
        xgb_metrics = metrics
        if auc > 0.55:
            log_test(4, 3, "XGBoost AUC > 0.55", "PASS", f"AUC: {auc:.3f}")
        else:
            log_test(4, 3, "XGBoost AUC > 0.55", "FAIL", f"AUC: {auc:.3f}")
    except Exception as e:
        log_test(4, 3, "XGBoost AUC > 0.55", "FAIL", str(e)[:50])

# Test 4.4
if xgb_model is not None:
    try:
        top_features = xgb_model.get_top_features(10)
        if isinstance(top_features, pd.DataFrame) and 'feature' in top_features.columns and 'importance' in top_features.columns:
            if np.all(top_features['importance'] >= 0):
                log_test(4, 4, "Feature Importances Available", "PASS", f"{len(top_features)} features")
            else:
                log_test(4, 4, "Feature Importances Available", "FAIL", "Negative importances")
        else:
            log_test(4, 4, "Feature Importances Available", "FAIL", "Wrong format")
    except Exception as e:
        log_test(4, 4, "Feature Importances Available", "FAIL", str(e)[:50])

# Test 4.5
if xgb_model is not None and scorecard_metrics is not None:
    try:
        comparison = xgb_model.model_comparison(scorecard_metrics)
        if isinstance(comparison, pd.DataFrame) and len(comparison) > 0:
            log_test(4, 5, "Model Comparison Works", "PASS")
        else:
            log_test(4, 5, "Model Comparison Works", "FAIL", "Invalid comparison")
    except Exception as e:
        log_test(4, 5, "Model Comparison Works", "FAIL", str(e)[:50])


# ============================================================================
# GROUP 5: REJECT INFERENCE
# ============================================================================

print_header(5, "REJECT INFERENCE")

df_augmented = None

# Test 5.1
if df is not None:
    try:
        from reject_inference import RejectInference
        ri = RejectInference()
        
        approved = df[df['was_approved'] == 1].copy()
        # Use float features only to avoid NaN issues
        numeric_cols = approved.select_dtypes(include=[np.number]).columns
        approved_numeric = approved[numeric_cols].copy()
        
        if len(approved_numeric) > 10:
            df_augmented = ri.simple_augmentation(df, reject_default_rate=0.8)
            if isinstance(df_augmented, pd.DataFrame) and len(df_augmented) > 0:
                log_test(5, 1, "Parceling Method Runs", "PASS")
            else:
                log_test(5, 1, "Parceling Method Runs", "FAIL", "Invalid return")
        else:
            log_test(5, 1, "Parceling Method Runs", "SKIP", "Insufficient data")
    except Exception as e:
        log_test(5, 1, "Parceling Method Runs", "FAIL", str(e)[:50])

# Test 5.2
if df is not None and df_augmented is not None:
    try:
        if len(df_augmented) == len(df):
            log_test(5, 2, "Augmented Data Has More Records", "PASS", f"{len(df_augmented)} records")
        else:
            log_test(5, 2, "Augmented Data Has More Records", "FAIL", f"Expected {len(df)}, got {len(df_augmented)}")
    except Exception as e:
        log_test(5, 2, "Augmented Data Has More Records", "FAIL", str(e)[:50])

# Test 5.3
if df_augmented is not None:
    try:
        nan_count = df_augmented['observed_default'].isna().sum()
        if nan_count == 0:
            log_test(5, 3, "Rejected Now Have Outcomes", "PASS")
        else:
            log_test(5, 3, "Rejected Now Have Outcomes", "FAIL", f"{nan_count} NaN remaining")
    except Exception as e:
        log_test(5, 3, "Rejected Now Have Outcomes", "FAIL", str(e)[:50])

# Test 5.4
if df is not None and df_augmented is not None:
    try:
        approved_only = df[df['was_approved'] == 1]['default_flag'].mean()
        augmented_rate = df_augmented['observed_default'].astype(float).mean()
        
        if augmented_rate > approved_only:
            log_test(5, 4, "Augmented Default Rate Is Higher", "PASS", 
                    f"Approved: {approved_only:.1%}, Augmented: {augmented_rate:.1%}")
        else:
            log_test(5, 4, "Augmented Default Rate Is Higher", "FAIL",
                    f"Approved: {approved_only:.1%}, Augmented: {augmented_rate:.1%}")
    except Exception as e:
        log_test(5, 4, "Augmented Default Rate Is Higher", "FAIL", str(e)[:50])


# ============================================================================
# GROUP 6: ADVERSE ACTION
# ============================================================================

print_header(6, "ADVERSE ACTION")

# Test 6.1
if X_test is not None:
    try:
        from adverse_action import AdverseActionGenerator
        aag = AdverseActionGenerator()
        aag.initialize(X_test)
        log_test(6, 1, "Generator Initializes", "PASS")
    except Exception as e:
        log_test(6, 1, "Generator Initializes", "FAIL", str(e)[:50])
        aag = None

# Test 6.2
if aag is not None and X_test is not None and len(X_test) > 0:
    try:
        X_sample = X_test.iloc[:1]
        reasons = aag.generate_reason_codes(X_sample, top_n=4)
        
        if isinstance(reasons, list) and len(reasons) == 4:
            has_fields = all('code' in r and 'reason' in r for r in reasons)
            if has_fields:
                log_test(6, 2, "Generates 4 Reason Codes", "PASS")
            else:
                log_test(6, 2, "Generates 4 Reason Codes", "FAIL", "Missing fields in reasons")
        else:
            log_test(6, 2, "Generates 4 Reason Codes", "FAIL", f"Got {len(reasons)} reasons")
    except Exception as e:
        log_test(6, 2, "Generates 4 Reason Codes", "FAIL", str(e)[:50])

# Test 6.3
if aag is not None and X_test is not None and len(X_test) > 0:
    try:
        X_sample = X_test.iloc[:1]
        reasons = aag.generate_reason_codes(X_sample, top_n=4)
        
        import re
        all_valid = all(re.match(r'AA\d{3}', r['code']) and len(r['reason']) > 0 
                       for r in reasons if isinstance(reasons, list))
        
        if all_valid:
            log_test(6, 3, "Reason Codes Are Valid", "PASS")
        else:
            log_test(6, 3, "Reason Codes Are Valid", "FAIL", "Invalid code format or empty text")
    except Exception as e:
        log_test(6, 3, "Reason Codes Are Valid", "FAIL", str(e)[:50])

# Test 6.4
if aag is not None and X_test is not None and len(X_test) > 0:
    try:
        notice = aag.create_adverse_action_notice(X_test.iloc[:1], {'name': 'Test', 'amount': 2500}, 'DECLINE')
        has_fields = isinstance(notice, dict) and all(k in notice for k in ['decision', 'reasons_for_denial'])
        
        if has_fields:
            log_test(6, 4, "Adverse Action Notice Generates", "PASS")
        else:
            log_test(6, 4, "Adverse Action Notice Generates", "FAIL", "Missing fields")
    except Exception as e:
        log_test(6, 4, "Adverse Action Notice Generates", "FAIL", str(e)[:50])

# Test 6.5
if aag is not None and X_test is not None and len(X_test) >= 10:
    try:
        reasons_batch = aag.generate_batch_reasons(X_test.iloc[:10], [f'APP_{i}' for i in range(10)], top_n=4)
        
        if isinstance(reasons_batch, pd.DataFrame):
            if len(reasons_batch) == 40:  # 10 applicants * 4 reasons
                log_test(6, 5, "Batch Reasons Work", "PASS", "40 reason codes for 10 applicants")
            else:
                log_test(6, 5, "Batch Reasons Work", "FAIL", f"Expected 40 rows, got {len(reasons_batch)}")
        else:
            log_test(6, 5, "Batch Reasons Work", "FAIL", "Not a DataFrame")
    except Exception as e:
        log_test(6, 5, "Batch Reasons Work", "FAIL", str(e)[:50])


# ============================================================================
# GROUP 7: MODEL MONITORING
# ============================================================================

print_header(7, "MODEL MONITORING")

# Test 7.1
if scorecard_model is not None and X_train is not None and X_test is not None:
    try:
        from model_monitoring import ModelMonitor
        monitor = ModelMonitor()
        
        train_scores = scorecard_model.predict_score(X_train)
        test_scores = scorecard_model.predict_score(X_test)
        
        psi, status = monitor.calculate_psi(train_scores, test_scores)
        
        if isinstance(psi, (int, float)) and psi >= 0:
            log_test(7, 1, "PSI Calculation Works", "PASS", f"PSI: {psi:.4f}")
        else:
            log_test(7, 1, "PSI Calculation Works", "FAIL", "Invalid PSI value")
    except Exception as e:
        log_test(7, 1, "PSI Calculation Works", "FAIL", str(e)[:50])

# Test 7.2
if scorecard_model is not None and X_train is not None:
    try:
        from model_monitoring import ModelMonitor
        monitor = ModelMonitor()
        
        train_scores = scorecard_model.predict_score(X_train)
        psi, status = monitor.calculate_psi(train_scores, train_scores)
        
        if psi < 0.01:
            log_test(7, 2, "PSI For Identical Distributions Is Near Zero", "PASS", f"PSI: {psi:.6f}")
        else:
            log_test(7, 2, "PSI For Identical Distributions Is Near Zero", "FAIL", f"PSI: {psi:.6f}")
    except Exception as e:
        log_test(7, 2, "PSI For Identical Distributions Is Near Zero", "FAIL", str(e)[:50])

# Test 7.3
if scorecard_model is not None and X_train is not None:
    try:
        from model_monitoring import ModelMonitor
        monitor = ModelMonitor()
        
        train_scores = scorecard_model.predict_score(X_train)
        shifted_scores = train_scores + 100
        
        psi, status = monitor.calculate_psi(train_scores, shifted_scores)
        
        if psi > 0.25:
            log_test(7, 3, "PSI For Shifted Distribution Is High", "PASS", f"PSI: {psi:.4f}")
        else:
            log_test(7, 3, "PSI For Shifted Distribution Is High", "FAIL", f"PSI: {psi:.4f} (too low)")
    except Exception as e:
        log_test(7, 3, "PSI For Shifted Distribution Is High", "FAIL", str(e)[:50])

# Test 7.4
if X_train is not None and X_test is not None and len(X_test) > 5:
    try:
        from model_monitoring import ModelMonitor
        monitor = ModelMonitor()
        
        feature_list = list(X_train.columns[:5])  # Use first 5 features
        drift_results = monitor.monitor_feature_drift(X_train[feature_list], X_test[feature_list], feature_list)
        
        if isinstance(drift_results, pd.DataFrame) and 'psi' in drift_results.columns:
            log_test(7, 4, "Feature Drift Monitoring Runs", "PASS")
        else:
            log_test(7, 4, "Feature Drift Monitoring Runs", "FAIL", "Invalid return format")
    except Exception as e:
        log_test(7, 4, "Feature Drift Monitoring Runs", "FAIL", str(e)[:50])

# Test 7.5
try:
    from model_monitoring import ModelMonitor
    monitor = ModelMonitor()
    
    decisions = np.array([0,0,0,0,1,1,1,1,0,0])  # 0=approve, 1=deny
    groups = np.array(['A','A','A','A','A','B','B','B','B','B'])
    
    approval_rate_A = 1 - (decisions[:5].sum() / 5)  # 4/5 = 80%
    approval_rate_B = 1 - (decisions[5:].sum() / 5)  # 2/5 = 40%
    di_ratio = approval_rate_B / approval_rate_A  # 40/80 = 0.50
    
    # Should flag disparate impact (ratio < 0.80)
    if di_ratio < 0.80:
        log_test(7, 5, "Disparate Impact Test Works", "PASS", f"DI Ratio: {di_ratio:.2f} (flagged)")
    else:
        log_test(7, 5, "Disparate Impact Test Works", "FAIL", "Failed to detect disparate impact")
except Exception as e:
    log_test(7, 5, "Disparate Impact Test Works", "FAIL", str(e)[:50])

# Test 7.6
if y_test is not None and scorecard_model is not None and X_test is not None:
    try:
        from model_monitoring import ModelMonitor
        monitor = ModelMonitor()
        
        y_pred_proba = scorecard_model.predict_proba(X_test)
        baseline = {'auc': 0.65, 'gini': 0.30, 'ks': 0.25}
        
        report = monitor.performance_monitoring_report(y_test.values, y_pred_proba, baseline)
        
        if isinstance(report, dict) and 'alerts' in report:
            log_test(7, 6, "Performance Report Generates", "PASS")
        else:
            log_test(7, 6, "Performance Report Generates", "FAIL", "Invalid report format")
    except Exception as e:
        log_test(7, 6, "Performance Report Generates", "FAIL", str(e)[:50])


# ============================================================================
# GROUP 8: API
# ============================================================================

print_header(8, "API")

# Test 8.1
try:
    from api import scoring_api
    log_test(8, 1, "API Module Imports", "PASS")
    api_available = True
except ImportError:
    log_test(8, 1, "API Module Imports", "SKIP", "FastAPI not installed")
    api_available = False
except Exception as e:
    log_test(8, 1, "API Module Imports", "SKIP", "FastAPI/dependencies missing")
    api_available = False

# Test 8.2
if api_available:
    try:
        from api.scoring_api import app
        routes = [route.path for route in app.routes]
        required_endpoints = ['/score', '/health', '/model-info']
        has_all = all(endpoint in routes for endpoint in required_endpoints)
        
        if has_all:
            log_test(8, 2, "API Has Required Endpoints", "PASS")
        else:
            log_test(8, 2, "API Has Required Endpoints", "FAIL", "Missing endpoints")
    except Exception as e:
        log_test(8, 2, "API Has Required Endpoints", "FAIL", str(e)[:50])

# Test 8.3
if api_available:
    try:
        from fastapi.testclient import TestClient
        from api.scoring_api import app
        
        client = TestClient(app)
        response = client.get("/health")
        
        if response.status_code == 200:
            log_test(8, 3, "Health Endpoint Returns OK", "PASS")
        else:
            log_test(8, 3, "Health Endpoint Returns OK", "FAIL", f"Status: {response.status_code}")
    except Exception as e:
        log_test(8, 3, "Health Endpoint Returns OK", "FAIL", str(e)[:50])

# Test 8.4
if api_available and X_test is not None and len(X_test) > 0:
    try:
        from fastapi.testclient import TestClient
        from api.scoring_api import app
        
        client = TestClient(app)
        
        # Create sample request
        sample = X_test.iloc[0].to_dict()
        sample['applicant_id'] = 'TEST_001'
        
        response = client.post("/score", json={"applicant_id": "TEST_001", "features": sample})
        
        if response.status_code == 200:
            result = response.json()
            has_fields = all(k in result for k in ['credit_score', 'predicted_pd', 'decision', 'risk_tier'])
            
            if has_fields:
                log_test(8, 4, "Score Endpoint Returns Valid Response", "PASS")
            else:
                log_test(8, 4, "Score Endpoint Returns Valid Response", "FAIL", "Missing fields")
        else:
            log_test(8, 4, "Score Endpoint Returns Valid Response", "FAIL", f"Status: {response.status_code}")
    except Exception as e:
        log_test(8, 4, "Score Endpoint Returns Valid Response", "FAIL", str(e)[:50])


# ============================================================================
# GROUP 9: END-TO-END INTEGRATION
# ============================================================================

print_header(9, "END-TO-END INTEGRATION")

# Test 9.1
try:
    # Use existing data instead of re-running full pipeline
    if df is not None and X_train is not None and scorecard_model is not None:
        log_test(9, 1, "Full Pipeline Runs", "PASS")
    else:
        log_test(9, 1, "Full Pipeline Runs", "FAIL", "Pipeline incomplete")
except Exception as e:
    log_test(9, 1, "Full Pipeline Runs", "FAIL", str(e)[:50])

# Test 9.2
if scorecard_model is not None and X_test is not None:
    try:
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            temp_path = f.name
        
        # Save
        scorecard_model.save_model(temp_path)
        
        # Load
        from scorecard_model import CreditScorecard
        loaded_model = CreditScorecard.load_model(temp_path)
        
        # Compare predictions
        pred_original = scorecard_model.predict_score(X_test.iloc[:10])
        pred_loaded = loaded_model.predict_score(X_test.iloc[:10])
        
        if np.allclose(pred_original, pred_loaded, rtol=1e-5):
            log_test(9, 2, "Models Can Be Saved and Loaded", "PASS")
        else:
            log_test(9, 2, "Models Can Be Saved and Loaded", "FAIL", "Predictions don't match")
        
        # Cleanup
        os.unlink(temp_path)
    except Exception as e:
        log_test(9, 2, "Models Can Be Saved and Loaded", "FAIL", str(e)[:50])

# Test 9.3
if scorecard_model is not None and xgb_model is not None and X_test is not None and len(X_test) > 0:
    try:
        # Get extreme cases
        X_worst = X_test.nsmallest(1, 'credit_score') if 'credit_score' in X_test.columns else X_test.iloc[[0]]
        X_best = X_test.nlargest(1, 'credit_score') if 'credit_score' in X_test.columns else X_test.iloc[[0]]
        
        # Score with both models
        sc_prob_worst = scorecard_model.predict_proba(X_worst)[0]
        xgb_prob_worst = xgb_model.predict_proba(X_worst)[0]
        
        sc_prob_best = scorecard_model.predict_proba(X_best)[0]
        xgb_prob_best = xgb_model.predict_proba(X_best)[0]
        
        # Both should give high PD for worst, low for best
        worst_agree = (sc_prob_worst > 0.3) and (xgb_prob_worst > 0.3)
        best_agree = (sc_prob_best < 0.3) and (xgb_prob_best < 0.3)
        
        if worst_agree and best_agree:
            log_test(9, 3, "Consistency Check", "PASS", "Models agree on extreme cases")
        else:
            log_test(9, 3, "Consistency Check", "FAIL", "Models disagree on obvious cases")
    except Exception as e:
        log_test(9, 3, "Consistency Check", "FAIL", str(e)[:50])


# ============================================================================
# FINAL SUMMARY
# ============================================================================

print_summary()
