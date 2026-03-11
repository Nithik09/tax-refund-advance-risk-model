import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not available, using coefficient-based explanations")

class AdverseActionGenerator:
    """
    Adverse Action Notice Generator for ECOA/FCRA compliance.
    
    Generates consumer-friendly reason codes and explanations for credit denials,
    ensuring regulatory compliance with Equal Credit Opportunity Act and Fair Credit
    Reporting Act requirements.
    """
    
    def __init__(self):
        # Reason code mapping
        self.reason_codes = {
            'credit_score': 'AA001',
            'num_delinq_24m': 'AA002', 
            'has_collections': 'AA003',
            'has_bankruptcy': 'AA004',
            'credit_utilization': 'AA005',
            'debt_to_income': 'AA006',
            'num_inquiries_6m': 'AA007',
            'months_oldest_trade': 'AA008',
            'num_trade_lines': 'AA009',
            'total_outstanding_debt': 'AA010',
            'annual_gross_income': 'AA011',
            'income_stability': 'AA012',
            'net_monthly_cashflow': 'AA013',
            'avg_monthly_balance_3m': 'AA014',
            'nsf_count_12m': 'AA015',
            'balance_volatility': 'AA016',
            'advance_to_refund_ratio': 'AA017',
            'expected_refund_amount': 'AA018',
            'filing_consistency': 'AA019',
            'has_amended_return': 'AA020',
            'prior_advance_repay_rate': 'AA021',
            'credit_stress': 'AA022',
            'delinquency_severity': 'AA023',
            'banking_stability': 'AA024',
            'spending_ratio': 'AA025',
            'income_source_risk': 'AA026',
            'filing_behavior_score': 'AA027',
            'cashflow_adequacy': 'AA028',
            'financial_buffer_months': 'AA029'
        }
        
        self.reason_descriptions = {
            'AA001': "Credit score below required threshold",
            'AA002': "Recent delinquencies on credit report",
            'AA003': "Accounts in collections on credit report", 
            'AA004': "Bankruptcy on credit record",
            'AA005': "High credit utilization ratio",
            'AA006': "High debt-to-income ratio",
            'AA007': "Too many recent credit inquiries",
            'AA008': "Insufficient length of credit history",
            'AA009': "Insufficient number of established credit accounts",
            'AA010': "Total outstanding debt too high",
            'AA011': "Income insufficient relative to requested amount",
            'AA012': "Insufficient income stability",
            'AA013': "Insufficient monthly cash flow",
            'AA014': "Low average bank balance",
            'AA015': "Recent non-sufficient funds events",
            'AA016': "High variability in bank account balance",
            'AA017': "Requested advance too high relative to expected refund",
            'AA018': "Expected tax refund amount insufficient",
            'AA019': "Inconsistent tax filing history",
            'AA020': "History of amended tax returns",
            'AA021': "Prior refund advance repayment issues",
            'AA022': "Multiple indicators of credit stress",
            'AA023': "Severity of delinquent account history",
            'AA024': "Insufficient banking relationship stability",
            'AA025': "Spending exceeds or nearly equals income",
            'AA026': "Income source type associated with higher risk",
            'AA027': "Tax filing behavior patterns indicate higher risk",
            'AA028': "Cash flow insufficient for advance repayment",
            'AA029': "Insufficient financial reserves"
        }
        
        self.population_means_: Optional[Dict[str, float]] = None
        self.population_stds_: Optional[Dict[str, float]] = None
        self.shap_explainer_: Optional[Any] = None
        
    def initialize(self, X_background: pd.DataFrame, model: Optional[Any] = None):
        """
        Initialize with population statistics for explanations.
        
        Args:
            X_background: Background dataset for population statistics
            model: Optional model for SHAP explanations
        """
        self.population_means_ = X_background.mean().to_dict()
        self.population_stds_ = X_background.std().to_dict()
        
        if SHAP_AVAILABLE and model is not None:
            try:
                if hasattr(model, 'predict_proba'):
                    self.shap_explainer_ = shap.KernelExplainer(model.predict_proba, X_background.sample(min(100, len(X_background))))
                elif hasattr(model, 'predict'):
                    self.shap_explainer_ = shap.KernelExplainer(model.predict, X_background.sample(min(100, len(X_background))))
            except:
                print("SHAP explainer initialization failed, using coefficient-based explanations")
                self.shap_explainer_ = None
    
    def generate_reason_codes(self, X_applicant: pd.DataFrame, top_n: int = 4) -> List[Dict[str, Any]]:
        """
        Generate top adverse factors for a single applicant.
        
        Args:
            X_applicant: Single applicant features
            top_n: Number of top reasons to return
            
        Returns:
            List of reason dictionaries with code, description, contribution, importance
        """
        if self.population_means_ is None:
            raise ValueError("Generator not initialized. Call initialize() first.")
        
        # Get feature contributions
        contributions = self._calculate_contributions(X_applicant.iloc[0])
        
        # Get top contributing features (positive contributions = adverse)
        adverse_factors = sorted(contributions.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        reasons = []
        total_contribution = sum(abs(c) for _, c in contributions.items())
        
        for feature, contribution in adverse_factors:
            if contribution <= 0:  # Only include factors that increase risk
                continue
                
            code = self.reason_codes.get(feature, 'AA099')
            description = self.reason_descriptions.get(code, "Other factors in credit evaluation")
            importance_pct = (contribution / total_contribution * 100) if total_contribution > 0 else 0
            
            reasons.append({
                'code': code,
                'reason': description,
                'contribution': contribution,
                'importance_pct': importance_pct
            })
        
        return reasons[:top_n]
    
    def generate_batch_reasons(self, X_denied: pd.DataFrame, applicant_ids: List[str], 
                             top_n: int = 4) -> pd.DataFrame:
        """
        Generate adverse action reasons for multiple denied applicants.
        
        Args:
            X_denied: Features for denied applicants
            applicant_ids: List of applicant IDs
            top_n: Number of reasons per applicant
            
        Returns:
            DataFrame with reasons for each applicant
        """
        all_reasons = []
        
        for i, (_, applicant) in enumerate(X_denied.iterrows()):
            applicant_id = applicant_ids[i] if i < len(applicant_ids) else f"APP_{i+1}"
            reasons = self.generate_reason_codes(applicant.to_frame().T, top_n)
            
            for reason in reasons:
                all_reasons.append({
                    'applicant_id': applicant_id,
                    **reason
                })
        
        return pd.DataFrame(all_reasons)
    
    def _calculate_contributions(self, applicant_series: pd.Series) -> Dict[str, float]:
        """
        Calculate feature contributions for an applicant.
        
        Args:
            applicant_series: Single applicant's features
            
        Returns:
            Dictionary of feature contributions
        """
        contributions = {}
        
        if self.shap_explainer_ is not None:
            try:
                # Use SHAP for explanation
                shap_values = self.shap_explainer_.shap_values(applicant_series.values.reshape(1, -1))
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]  # For binary classification, take positive class
                
                for i, feature in enumerate(applicant_series.index):
                    contributions[feature] = shap_values[0][i]
                    
                return contributions
            except:
                pass  # Fall back to coefficient method
        
        # Coefficient-based contribution method
        for feature in applicant_series.index:
            if feature in self.population_means_ and feature in self.population_stds_:
                applicant_value = applicant_series[feature]
                population_mean = self.population_means_[feature]
                population_std = self.population_stds_[feature]
                
                if population_std > 0:
                    # Standardized difference * coefficient proxy (assume positive relationship for adverse factors)
                    contribution = (applicant_value - population_mean) / population_std
                    # For adverse factors, higher values = higher risk = positive contribution
                    contributions[feature] = max(contribution, 0)  # Only positive contributions
                else:
                    contributions[feature] = 0
            else:
                contributions[feature] = 0
                
        return contributions
    
    def create_adverse_action_notice(self, X_applicant: pd.DataFrame, 
                                   applicant_info: Dict[str, Any],
                                   decision: str) -> Dict[str, Any]:
        """
        Create complete adverse action notice for an applicant.
        
        Args:
            X_applicant: Applicant features
            applicant_info: Dictionary with applicant details
            decision: Decision (DECLINE, MANUAL_REVIEW)
            
        Returns:
            Dictionary containing the complete notice
        """
        reasons = self.generate_reason_codes(X_applicant, top_n=4)
        
        notice = {
            'applicant_info': applicant_info,
            'decision': decision,
            'reasons': reasons,
            'notice_date': pd.Timestamp.now().strftime('%Y-%m-%d'),
            'ecoa_disclosure': self._get_ecoa_disclosure(),
            'fcra_disclosure': self._get_fcra_disclosure()
        }
        
        return notice
    
    def print_notice(self, notice: Dict[str, Any]):
        """
        Pretty-print an adverse action notice.
        
        Args:
            notice: Notice dictionary from create_adverse_action_notice
        """
        print("\n" + "="*60)
        print("ADVERSE ACTION NOTICE")
        print("="*60)
        
        info = notice['applicant_info']
        print(f"Applicant: {info.get('name', 'N/A')}")
        print(f"Application Date: {info.get('application_date', 'N/A')}")
        print(f"Decision: {notice['decision']}")
        print(f"Notice Date: {notice['notice_date']}")
        
        print("\nREASONS FOR DECISION:")
        print("-" * 30)
        for i, reason in enumerate(notice['reasons'], 1):
            print(f"{i}. {reason['reason']} (Code: {reason['code']})")
            print(".1f")
        
        print(f"\n{notice['ecoa_disclosure']}")
        print(f"\n{notice['fcra_disclosure']}")
        print("="*60)
    
    def reason_code_distribution(self, reasons_df: pd.DataFrame) -> pd.DataFrame:
        """
        Analyze distribution of reason codes across all denials.
        
        Args:
            reasons_df: DataFrame from generate_batch_reasons
            
        Returns:
            DataFrame with reason code frequencies
        """
        if reasons_df.empty:
            return pd.DataFrame()
            
        # Count frequency of each reason code
        code_counts = reasons_df['code'].value_counts().reset_index()
        code_counts.columns = ['code', 'count']
        
        # Add descriptions
        code_counts['description'] = code_counts['code'].map(self.reason_descriptions)
        code_counts['percentage'] = code_counts['count'] / code_counts['count'].sum() * 100
        
        # Sort by frequency
        code_counts = code_counts.sort_values('count', ascending=False)
        
        print("\nReason Code Distribution Across All Denials:")
        print("-" * 50)
        print(code_counts.round(2))
        
        return code_counts
    
    def _get_ecoa_disclosure(self) -> str:
        """Get ECOA regulatory disclosure text."""
        return """
EQUAL CREDIT OPPORTUNITY ACT (ECOA) DISCLOSURE:

The federal Equal Credit Opportunity Act prohibits creditors from discriminating 
against credit applicants on the basis of race, color, religion, national origin, 
sex, marital status, age (provided the applicant has the capacity to contract), 
receipt of public assistance income, or the exercise of any right under the 
Consumer Credit Protection Act.

If you believe you have been discriminated against, you may contact the Consumer 
Financial Protection Bureau at www.consumerfinance.gov/complaint or by calling 
1-855-411-CFPB (1-855-411-2372).
"""
    
    def _get_fcra_disclosure(self) -> str:
        """Get FCRA regulatory disclosure text."""
        return """
FAIR CREDIT REPORTING ACT (FCRA) DISCLOSURE:

This decision was based in whole or in part on information obtained from a consumer 
reporting agency. You have the right to obtain a free copy of your credit report 
within 60 days of this notice. Contact the consumer reporting agency at:

Equifax: 1-800-685-1111 or www.equifax.com
Experian: 1-888-397-3742 or www.experian.com  
TransUnion: 1-800-916-8800 or www.transunion.com

You also have the right to dispute the accuracy of information in your credit report.
"""