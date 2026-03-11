from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
import sys
import os

# Add src to path
sys.path.append('/opt/airflow/src')

# Default arguments
default_args = {
    'owner': 'risk_team',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
    'catchup': False
}

# Create DAG
dag = DAG(
    'tax_refund_model_retraining',
    default_args=default_args,
    description='Weekly retraining of tax refund advance risk model',
    schedule_interval='0 2 * * 0',  # Every Sunday at 2 AM
    max_active_runs=1,
    tags=['risk_modeling', 'credit_risk', 'tax_refund']
)

def extract_data():
    """Extract latest data from data warehouse."""
    print("Extracting latest tax refund advance data...")
    # In real implementation, this would connect to your data warehouse
    # For demo, we'll assume data is already available
    return "Data extraction completed"

def feature_engineering():
    """Run feature engineering pipeline."""
    from feature_engineering import FeatureEngineer
    import pandas as pd
    
    print("Running feature engineering...")
    # Load data
    df = pd.read_csv('/opt/airflow/data/synthetic_tax_data.csv')
    
    # Run feature engineering
    engineer = FeatureEngineer()
    df_processed = engineer.run_pipeline(df)
    
    # Save processed data
    df_processed.to_csv('/opt/airflow/data/processed_data.csv', index=False)
    print("Feature engineering completed")
    return "Feature engineering completed"

def train_scorecard():
    """Retrain logistic regression scorecard."""
    from scorecard_model import CreditScorecard
    from sklearn.model_selection import train_test_split
    import pandas as pd
    
    print("Training scorecard model...")
    
    # Load processed data
    df = pd.read_csv('/opt/airflow/data/processed_data.csv')
    
    # Prepare features
    approved_mask = df['was_approved'] == 1
    X = df[approved_mask].drop(['applicant_id', 'was_approved', 'default_flag', 'observed_default'], axis=1, errors='ignore')
    y = df.loc[approved_mask, 'default_flag']
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Train model
    scorecard = CreditScorecard()
    scorecard.fit(X_train, y_train, feature_names=X_train.columns.tolist())
    
    # Evaluate
    metrics = scorecard.evaluate(X_test, y_test)
    
    # Save model
    scorecard.save_model('/opt/airflow/models/scorecard_model.pkl')
    
    print(f"Scorecard training completed - AUC: {metrics['auc']:.3f}")
    return f"AUC: {metrics['auc']:.3f}"

def train_challenger():
    """Retrain gradient boosting challenger model."""
    from xgboost_model import XGBoostRiskModel
    from sklearn.model_selection import train_test_split
    import pandas as pd
    
    print("Training challenger model...")
    
    # Load processed data
    df = pd.read_csv('/opt/airflow/data/processed_data.csv')
    
    # Prepare features
    approved_mask = df['was_approved'] == 1
    X = df[approved_mask].drop(['applicant_id', 'was_approved', 'default_flag', 'observed_default'], axis=1, errors='ignore')
    y = df.loc[approved_mask, 'default_flag']
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Train model
    xgb_model = XGBoostRiskModel()
    xgb_model.fit(X_train, y_train, tune_hyperparams=True)
    
    # Evaluate
    metrics = xgb_model.evaluate(X_test, y_test)
    
    # Save model
    xgb_model.save_model('/opt/airflow/models/xgboost_model.pkl')
    
    print(f"Challenger training completed - AUC: {metrics['auc']:.3f}")
    return f"AUC: {metrics['auc']:.3f}"

def evaluate_models():
    """Run model evaluation and comparison."""
    from scorecard_model import CreditScorecard
    from xgboost_model import XGBoostRiskModel
    from sklearn.model_selection import train_test_split
    import pandas as pd
    
    print("Evaluating models...")
    
    # Load processed data
    df = pd.read_csv('/opt/airflow/data/processed_data.csv')
    
    # Prepare features
    approved_mask = df['was_approved'] == 1
    X = df[approved_mask].drop(['applicant_id', 'was_approved', 'default_flag', 'observed_default'], axis=1, errors='ignore')
    y = df.loc[approved_mask, 'default_flag']
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Load models
    scorecard = CreditScorecard.load_model('/opt/airflow/models/scorecard_model.pkl')
    xgb_model = XGBoostRiskModel.load_model('/opt/airflow/models/xgboost_model.pkl')
    
    # Evaluate both
    scorecard_metrics = scorecard.evaluate(X_test, y_test)
    xgb_metrics = xgb_model.evaluate(X_test, y_test)
    
    # Compare
    comparison = xgb_model.model_comparison(scorecard_metrics)
    
    # Determine which model to deploy
    if xgb_metrics['auc'] > scorecard_metrics['auc'] + 0.02:  # 2% improvement threshold
        best_model = 'xgboost'
        improvement = xgb_metrics['auc'] - scorecard_metrics['auc']
    else:
        best_model = 'scorecard'
        improvement = 0
    
    print(f"Model evaluation completed - Best: {best_model}, Improvement: {improvement:.3f}")
    return f"Best model: {best_model}"

def check_psi():
    """Run PSI monitoring for model drift detection."""
    from model_monitoring import ModelMonitor
    from scorecard_model import CreditScorecard
    import pandas as pd
    
    print("Checking PSI for model drift...")
    
    # Load current data
    df_current = pd.read_csv('/opt/airflow/data/processed_data.csv')
    approved_mask = df_current['was_approved'] == 1
    X_current = df_current[approved_mask].drop(['applicant_id', 'was_approved', 'default_flag', 'observed_default'], axis=1, errors='ignore')
    
    # Load baseline data (from previous run)
    try:
        df_baseline = pd.read_csv('/opt/airflow/data/baseline_data.csv')
        X_baseline = df_baseline.drop(['applicant_id', 'was_approved', 'default_flag', 'observed_default'], axis=1, errors='ignore')
    except:
        print("No baseline data found, skipping PSI check")
        return "PSI check skipped - no baseline"
    
    # Load model for feature selection
    scorecard = CreditScorecard.load_model('/opt/airflow/models/scorecard_model.pkl')
    top_features = scorecard.get_scorecard_table().head(15)['feature'].tolist()
    
    # Run PSI monitoring
    monitor = ModelMonitor()
    drift_results = monitor.monitor_feature_drift(X_baseline[top_features], X_current[top_features], top_features)
    
    # Check for alerts
    critical_drift = drift_results[drift_results['status'] == 'CRITICAL']
    if len(critical_drift) > 0:
        print(f"CRITICAL DRIFT DETECTED in {len(critical_drift)} features")
        return "DRIFT_DETECTED"
    else:
        print("No critical drift detected")
        return "NO_DRIFT"

def check_fairness():
    """Run disparate impact testing."""
    from model_monitoring import ModelMonitor
    from scorecard_model import CreditScorecard
    import pandas as pd
    
    print("Checking fairness and disparate impact...")
    
    # Load data and model
    df = pd.read_csv('/opt/airflow/data/processed_data.csv')
    scorecard = CreditScorecard.load_model('/opt/airflow/models/scorecard_model.pkl')
    
    # Get approved applicants
    approved_mask = df['was_approved'] == 1
    X_approved = df[approved_mask].drop(['applicant_id', 'was_approved', 'default_flag', 'observed_default'], axis=1, errors='ignore')
    
    # Get predictions
    predictions = scorecard.predict(X_approved)
    
    # Test disparate impact on age groups
    age_groups = pd.cut(df.loc[approved_mask, 'age'], 
                       bins=[0, 25, 35, 45, 55, 100], 
                       labels=['18-25', '26-35', '36-45', '46-55', '55+'])
    
    monitor = ModelMonitor()
    di_results = monitor.disparate_impact_test(predictions.astype(int), age_groups.values, favorable_outcome=0)
    
    # Check for violations
    if di_results['flagged_groups']:
        print(f"DISPARATE IMPACT DETECTED in {len(di_results['flagged_groups'])} groups")
        return "FAIRNESS_VIOLATION"
    else:
        print("No disparate impact detected")
        return "FAIRNESS_OK"

def deploy_if_approved():
    """Deploy new model if performance improves and no issues detected."""
    # This would check the results from previous tasks
    # For demo, we'll assume deployment is approved
    print("Deploying new model to production...")
    # In real implementation, this would copy models to production directory
    # and update API to use new models
    return "Model deployed"

def generate_report():
    """Generate model monitoring report."""
    print("Generating model monitoring report...")
    # In real implementation, this would create a comprehensive report
    # with all metrics, alerts, and recommendations
    return "Report generated"

# Define tasks
extract_data_task = PythonOperator(
    task_id='extract_data',
    python_callable=extract_data,
    dag=dag
)

feature_engineering_task = PythonOperator(
    task_id='feature_engineering',
    python_callable=feature_engineering,
    dag=dag
)

train_scorecard_task = PythonOperator(
    task_id='train_scorecard',
    python_callable=train_scorecard,
    dag=dag
)

train_challenger_task = PythonOperator(
    task_id='train_challenger',
    python_callable=train_challenger,
    dag=dag
)

evaluate_models_task = PythonOperator(
    task_id='evaluate_models',
    python_callable=evaluate_models,
    dag=dag
)

check_psi_task = PythonOperator(
    task_id='check_psi',
    python_callable=check_psi,
    dag=dag
)

check_fairness_task = PythonOperator(
    task_id='check_fairness',
    python_callable=check_fairness,
    dag=dag
)

deploy_task = PythonOperator(
    task_id='deploy_if_approved',
    python_callable=deploy_if_approved,
    dag=dag
)

generate_report_task = PythonOperator(
    task_id='generate_report',
    python_callable=generate_report,
    dag=dag
)

# Set task dependencies
extract_data_task >> feature_engineering_task >> [train_scorecard_task, train_challenger_task] >> evaluate_models_task >> [check_psi_task, check_fairness_task] >> deploy_task >> generate_report_task