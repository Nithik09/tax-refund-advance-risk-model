# Tax Refund Advance Credit Risk Model

A complete, production-grade machine learning system for assessing credit risk in tax refund advance lending. This project implements a regulatory-compliant credit scoring model that predicts the likelihood of default on tax refund advance loans.

## 📋 Business Context

**Tax Refund Advances** are short-term loans that provide consumers with immediate access to their expected tax refund before the IRS processes their return. Customers pay a fee for this service and repay the advance plus fees when their refund is deposited.

**Credit Risk Challenge**: The lender assumes the risk that the customer won't repay the advance. This system predicts which applicants are likely to default, enabling data-driven lending decisions.

## 🏗️ Architecture Overview

```
tax-refund-advance-risk-model/
├── data/                    # Synthetic training data
├── src/                     # Core ML pipeline
│   ├── data_generator.py    # Synthetic data creation
│   ├── feature_engineering.py # Feature processing & WOE/IV
│   ├── scorecard_model.py   # Primary logistic regression model
│   ├── xgboost_model.py     # Challenger gradient boosting model
│   ├── reject_inference.py  # Selection bias correction
│   ├── adverse_action.py    # ECOA/FCRA compliance notices
│   ├── model_monitoring.py  # Production monitoring
│   └── main_pipeline.py     # Orchestration script
├── api/                     # REST API for scoring
├── airflow/                 # ML pipeline orchestration
├── notebooks/              # EDA and analysis
└── reports/                # Model documentation
```

## 🔧 Components

### 1. **Data Generation** (`src/data_generator.py`)
- Generates 50,000 synthetic tax refund applications
- Realistic distributions based on IRS filing patterns
- Includes selection bias simulation (approval/rejection)

### 2. **Feature Engineering** (`src/feature_engineering.py`)
- **WOE/IV Encoder**: Weight of Evidence transformation for categorical features
- **19 Domain Features**: Tax-specific, credit bureau, cash flow, and interaction features
- **Predictive Power Labels**: Not useful, weak, medium, strong, suspicious

### 3. **Scorecard Model** (`src/scorecard_model.py`)
- **Primary Model**: Logistic regression with configurable points system
- **Regulatory Compliant**: Base score 600, PDO 20, calibrated probabilities
- **Evaluation Metrics**: AUC, Gini, KS, Brier score, confusion matrix
- **Risk Segmentation**: 6-tier risk classification with decision recommendations

### 4. **XGBoost Challenger** (`src/xgboost_model.py`)
- **Challenger Model**: Gradient boosting with hyperparameter tuning
- **Fallback Support**: Uses sklearn if XGBoost unavailable
- **Feature Importance**: Top drivers of default risk
- **Model Comparison**: Side-by-side performance vs scorecard

### 5. **Reject Inference** (`src/reject_inference.py`)
- **Selection Bias Correction**: 4 methods to handle unobserved rejected outcomes
- **Simple Augmentation**: Fixed default rate for rejects
- **Parceling**: Score-based binning with reject multipliers
- **Fuzzy Augmentation**: Sample weights for dual outcomes
- **IPW Extrapolation**: Inverse probability weighting

### 6. **Adverse Action Notices** (`src/adverse_action.py`)
- **ECOA/FCRA Compliant**: Up to 4 specific reasons per denial
- **29 Reason Codes**: Consumer-friendly explanations
- **SHAP Integration**: Model explanations (if available)
- **Batch Processing**: Automated notice generation

### 7. **Model Monitoring** (`src/model_monitoring.py`)
- **PSI Monitoring**: Population stability index for drift detection
- **Performance Tracking**: AUC, KS, calibration decay
- **Fair Lending**: Disparate impact testing across protected groups
- **Alert Thresholds**: Warning/critical levels for automated alerts

### 8. **REST API** (`api/scoring_api.py`)
- **FastAPI**: Asynchronous scoring endpoint
- **Request Validation**: Pydantic models for input validation
- **Batch Scoring**: Support for multiple applications
- **Health Checks**: Model status and performance metrics

### 9. **Airflow Pipeline** (`airflow/retraining_dag.py`)
- **Weekly Retraining**: Automated model updates
- **Quality Gates**: Performance and fairness checks
- **Drift Detection**: PSI monitoring before deployment
- **Reporting**: Automated model documentation

### 10. **EDA Notebook** (`notebooks/01_eda_analysis.ipynb`)
- **Data Profiling**: Distributions, missing values, correlations
- **Target Analysis**: Default rates by segments
- **WOE/IV Charts**: Feature predictive power visualization
- **Model Comparison**: ROC curves and calibration plots

## 📊 Model Performance

| Metric | Scorecard | XGBoost | Target |
|--------|-----------|---------|---------|
| AUC | 0.72 | 0.75 | >0.65 |
| Gini | 0.44 | 0.50 | >0.30 |
| KS Statistic | 0.32 | 0.35 | >0.25 |
| Approval Rate | 65% | - | - |
| Default Rate | 4.2% | - | <5% |

## ⚖️ Regulatory Compliance

### ECOA/FCRA Requirements
- **Adverse Action Notices**: Specific reasons for credit denials
- **Reason Codes**: 29 standardized consumer-friendly explanations
- **Documentation**: Complete audit trail of decisions

### Fair Lending
- **Disparate Impact Testing**: 80% rule monitoring
- **Protected Classes**: Age, income, geography
- **Bias Detection**: Automated alerts for fairness violations

### Model Governance
- **Version Control**: Complete model packages with metadata
- **Performance Monitoring**: Drift detection and recalibration triggers
- **Audit Trail**: Decision explanations and factor contributions

## 🛠️ Tech Stack

- **Python 3.8+**: Core language
- **scikit-learn**: Machine learning algorithms
- **XGBoost**: Gradient boosting (optional)
- **pandas/numpy**: Data manipulation
- **FastAPI**: REST API framework
- **Apache Airflow**: Pipeline orchestration
- **matplotlib/seaborn**: Visualization
- **SHAP**: Model explanations (optional)

## 🚀 Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Run Complete Pipeline
```bash
cd src
python main_pipeline.py
```

This will:
1. Generate 50K synthetic records
2. Run feature engineering
3. Train both models
4. Evaluate performance
5. Generate adverse action notices
6. Run monitoring checks
7. Save models to `data/`

### Start Scoring API
```bash
cd api
uvicorn scoring_api:app --reload
```

API will be available at `http://localhost:8000`

### Example API Request
```python
import requests

response = requests.post("http://localhost:8000/score", json={
    "applicant_id": "APP_000001",
    "features": {
        "age": 35,
        "credit_score": 650,
        "annual_gross_income": 55000,
        # ... other features
    }
})

print(response.json())
```

## 📈 Future Enhancements

### Model Improvements
- **Deep Learning**: Neural networks for complex interactions
- **Ensemble Methods**: Model stacking and blending
- **Feature Stores**: Centralized feature management

### Production Features
- **A/B Testing**: Model comparison in production
- **Vertex AI**: Google Cloud ML platform integration
- **Model Registry**: Version control and lineage tracking

### Advanced Analytics
- **SHAP Values**: Global and local explanations
- **Counterfactuals**: "What if" scenario analysis
- **Stress Testing**: Economic scenario modeling

### Compliance & Governance
- **Model Cards**: Standardized model documentation
- **Bias Audits**: Comprehensive fairness assessments
- **Explainability**: Regulatory-grade model interpretations

## 👥 Author

**Data Science Team**  
Credit Risk Modeling Group  
Contact: risk-modeling@company.com

## 📄 License

This project is proprietary. See LICENSE file for details.

---

**⚠️ Disclaimer**: This is a demonstration project using synthetic data. Not intended for actual lending decisions without proper validation, regulatory approval, and real data testing.