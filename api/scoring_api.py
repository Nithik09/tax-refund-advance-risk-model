from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime

# Import model classes
from scorecard_model import CreditScorecard

app = FastAPI(
    title="Tax Refund Advance Risk Scoring API",
    description="Production API for scoring tax refund advance applications",
    version="1.0.0"
)

# Global model variables
scorecard_model: Optional[CreditScorecard] = None
adverse_action_gen = None
model_info = {
    "model_version": "1.0.0",
    "training_date": "2024-01-01",
    "feature_count": 0,
    "model_type": "Logistic Regression Scorecard"
}

class ApplicantFeatures(BaseModel):
    """Applicant features for scoring."""
    age: int
    years_at_address: float
    state: str
    filing_status: str
    income_type: str
    annual_gross_income: float
    num_dependents: int
    withholding_ratio: float
    expected_refund_amount: float
    refund_to_income_ratio: float
    has_eitc: int
    has_ctc: int
    years_filing_history: float
    has_amended_return: int
    filing_consistency: float
    same_preparer_years: int
    credit_score: int
    num_trade_lines: int
    credit_utilization: float
    num_delinq_24m: int
    num_inquiries_6m: int
    months_oldest_trade: int
    has_bankruptcy: int
    has_collections: int
    total_outstanding_debt: float
    avg_monthly_balance_3m: float
    balance_volatility: float
    nsf_count_12m: int
    income_stability: float
    has_direct_deposit: int
    avg_monthly_inflow: float
    avg_monthly_outflow: float
    net_monthly_cashflow: float
    prior_advance_count: int
    prior_advance_repay_rate: float
    days_to_repay_last: int
    requested_advance_amount: float
    advance_to_refund_ratio: float
    application_channel: str
    application_month: str
    refund_per_dependent: float
    cashflow_to_advance_ratio: float
    credit_score_bin: str
    debt_to_income: float
    refund_concentration: float
    tax_credit_dependency: int
    income_source_risk: int
    filing_behavior_score: float
    refund_stability: float
    credit_stress: int
    credit_depth: str
    credit_age_score: float
    delinquency_severity: float
    cashflow_adequacy: float
    financial_buffer_months: float
    banking_stability: float
    spending_ratio: float
    advance_aggressiveness: float
    is_repeat_borrower: int
    prior_performance_score: float
    risky_advance_request: int
    income_debt_stress: float
    double_stress: int
    young_thin_file: int

class ScoringRequest(BaseModel):
    """Request body for scoring."""
    applicant_id: str
    features: ApplicantFeatures

class ScoringResponse(BaseModel):
    """Response body for scoring."""
    applicant_id: str
    credit_score: int
    predicted_pd: float
    decision: str
    risk_tier: str
    reason_codes: Optional[List[Dict[str, Any]]] = None
    processing_time_ms: float
    timestamp: str

@app.on_event("startup")
async def load_models():
    """Load models on startup."""
    global scorecard_model, adverse_action_gen
    
    try:
        # Load scorecard model
        model_path = "data/scorecard_model.pkl"
        if os.path.exists(model_path):
            scorecard_model = CreditScorecard.load_model(model_path)
            print("✓ Scorecard model loaded")
        else:
            print("⚠️  Scorecard model not found, API will return mock responses")
        
        # Initialize adverse action generator
        from adverse_action import AdverseActionGenerator
        adverse_action_gen = AdverseActionGenerator()
        
        # Load training data for initialization (simplified)
        try:
            df = pd.read_csv("data/synthetic_tax_data.csv")
            # Get approved applicants for background data
            approved_mask = df['was_approved'] == 1
            background_data = df[approved_mask].drop(['applicant_id', 'was_approved', 'default_flag', 'observed_default'], axis=1, errors='ignore')
            adverse_action_gen.initialize(background_data, scorecard_model)
            print("✓ Adverse action generator initialized")
        except Exception as e:
            print(f"⚠️  Could not initialize adverse action generator: {e}")
            
    except Exception as e:
        print(f"❌ Error loading models: {e}")

@app.post("/score", response_model=ScoringResponse)
async def score_applicant(request: ScoringRequest):
    """
    Score a tax refund advance application.
    
    Returns credit score, PD, decision, and adverse action reasons if denied.
    """
    start_time = datetime.now()
    
    try:
        # Convert features to DataFrame
        features_dict = request.features.dict()
        features_df = pd.DataFrame([features_dict])
        
        # Make prediction
        if scorecard_model is not None:
            credit_score = int(scorecard_model.predict_score(features_df)[0])
            predicted_pd = float(scorecard_model.predict_proba(features_df)[0])
        else:
            # Mock response if model not loaded
            credit_score = np.random.randint(300, 800)
            predicted_pd = np.random.uniform(0.01, 0.50)
        
        # Determine decision and risk tier
        if credit_score < 480:
            decision = "DECLINE"
            risk_tier = "Very High Risk"
        elif credit_score < 560:
            decision = "MANUAL_REVIEW"
            risk_tier = "High Risk"
        else:
            decision = "APPROVE"
            risk_tier = "Low Risk"
        
        # Generate adverse action reasons if denied
        reason_codes = None
        if decision == "DECLINE" and adverse_action_gen is not None:
            try:
                reasons = adverse_action_gen.generate_reason_codes(features_df, top_n=4)
                reason_codes = [{
                    'code': r['code'],
                    'reason': r['reason'],
                    'importance_pct': r['importance_pct']
                } for r in reasons]
            except:
                reason_codes = None
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        response = ScoringResponse(
            applicant_id=request.applicant_id,
            credit_score=credit_score,
            predicted_pd=round(predicted_pd, 4),
            decision=decision,
            risk_tier=risk_tier,
            reason_codes=reason_codes,
            processing_time_ms=round(processing_time, 2),
            timestamp=datetime.now().isoformat()
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring error: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": scorecard_model is not None
    }

@app.get("/model-info")
async def get_model_info():
    """Return model information."""
    return {
        **model_info,
        "feature_count": len(scorecard_model.feature_names_) if scorecard_model else 0,
        "model_loaded": scorecard_model is not None
    }

@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Tax Refund Advance Risk Scoring API",
        "version": "1.0.0",
        "endpoints": {
            "POST /score": "Score an application",
            "GET /health": "Health check",
            "GET /model-info": "Model information"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)