import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class WOEEncoder(BaseEstimator, TransformerMixin):
    """
    Weight of Evidence (WOE) and Information Value (IV) encoder for categorical and continuous features.
    
    This encoder transforms features into WOE values, which are useful for credit risk modeling
    as they provide monotonic relationships with the target variable.
    """
    
    def __init__(self, n_bins: int = 10, epsilon: float = 1e-6):
        self.n_bins = n_bins
        self.epsilon = epsilon
        self.woe_mappings_: Dict[str, Dict] = {}
        self.iv_values_: Dict[str, float] = {}
        self.feature_names_: List[str] = []
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'WOEEncoder':
        """
        Fit WOE encoder on training data.
        
        Args:
            X: Feature DataFrame
            y: Target series (0/1 for non-default/default)
            
        Returns:
            Self
        """
        self.feature_names_ = X.columns.tolist()
        
        for feature in self.feature_names_:
            if X[feature].dtype in ['object', 'category'] or X[feature].nunique() <= 20:
                # Categorical feature
                woe_map, iv = self._calculate_woe_categorical(X[feature], y)
            else:
                # Continuous feature - bin using quantiles
                binned, woe_map, iv = self._calculate_woe_continuous(X[feature], y)
                
            self.woe_mappings_[feature] = woe_map
            self.iv_values_[feature] = iv
            
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features using fitted WOE mappings.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with WOE-transformed features
        """
        X_transformed = X.copy()
        
        for feature in self.feature_names_:
            if feature in self.woe_mappings_:
                woe_map = self.woe_mappings_[feature]
                X_transformed[feature] = X_transformed[feature].map(woe_map).fillna(0)
                
        return X_transformed
    
    def _calculate_woe_continuous(self, feature: pd.Series, y: pd.Series) -> Tuple[pd.Series, Dict, float]:
        """Calculate WOE for continuous feature by binning."""
        # Bin the feature using quantiles
        try:
            binned = pd.qcut(feature, q=self.n_bins, duplicates='drop')
        except:
            # Fallback to equal width bins if quantile fails
            binned = pd.cut(feature, bins=self.n_bins)
            
        return self._calculate_woe_categorical(binned, y)
    
    def _calculate_woe_categorical(self, feature: pd.Series, y: pd.Series) -> Tuple[Dict, float]:
        """Calculate WOE for categorical feature."""
        df = pd.DataFrame({'feature': feature, 'target': y})
        
        # Calculate distribution of events (defaults) and non-events
        total_events = y.sum()
        total_non_events = len(y) - total_events
        
        woe_map = {}
        iv = 0
        
        for category in feature.unique():
            if pd.isna(category):
                continue
                
            mask = feature == category
            events = y[mask].sum()
            non_events = mask.sum() - events
            
            # Add epsilon to avoid division by zero
            dist_events = (events + self.epsilon) / (total_events + self.epsilon)
            dist_non_events = (non_events + self.epsilon) / (total_non_events + self.epsilon)
            
            # Calculate WOE
            woe = np.log(dist_non_events / dist_events)
            woe_map[category] = woe
            
            # Calculate IV contribution
            iv += (dist_non_events - dist_events) * woe
            
        return woe_map, iv
    
    def get_iv_summary(self) -> pd.DataFrame:
        """
        Get Information Value summary for all features.
        
        Returns:
            DataFrame with features ranked by IV and predictive power labels
        """
        iv_df = pd.DataFrame({
            'feature': list(self.iv_values_.keys()),
            'iv_value': list(self.iv_values_.values())
        })
        
        # Add predictive power labels
        conditions = [
            (iv_df['iv_value'] < 0.02),
            (iv_df['iv_value'] >= 0.02) & (iv_df['iv_value'] < 0.1),
            (iv_df['iv_value'] >= 0.1) & (iv_df['iv_value'] < 0.3),
            (iv_df['iv_value'] >= 0.3) & (iv_df['iv_value'] < 0.5),
            (iv_df['iv_value'] >= 0.5)
        ]
        choices = ['not_useful', 'weak', 'medium', 'strong', 'suspicious']
        
        iv_df['predictive_power'] = np.select(conditions, choices, default='unknown')
        iv_df = iv_df.sort_values('iv_value', ascending=False).reset_index(drop=True)
        
        return iv_df

class FeatureEngineer:
    """
    Feature engineering pipeline for tax refund advance credit risk model.
    
    Creates domain-specific risk features from raw data.
    """
    
    def __init__(self):
        self.scaler_ = StandardScaler()
        self.label_encoders_ = {}
        self.feature_names_: List[str] = []
        
    def create_risk_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create engineered risk features organized by domain.
        
        Args:
            df: Raw feature DataFrame
            
        Returns:
            DataFrame with additional engineered features
        """
        df_engineered = df.copy()
        
        # Tax-Specific Risk Features
        df_engineered['refund_concentration'] = df['expected_refund_amount'] / np.maximum(df['annual_gross_income'], 1)
        df_engineered['tax_credit_dependency'] = df['has_eitc'] + df['has_ctc']
        df_engineered['income_source_risk'] = df['income_type'].map({'W2': 0, 'mixed': 1, '1099': 2})
        
        filing_score = (0.4 * df['filing_consistency'] + 
                       0.3 * np.minimum(df['same_preparer_years'], 5) / 5 + 
                       0.3 * (1 - df['has_amended_return']))
        df_engineered['filing_behavior_score'] = filing_score
        
        df_engineered['refund_stability'] = (df['filing_consistency'] * 
                                           np.where(df['income_type'] == 'W2', 1.2, 0.8)).clip(0, 1)
        
        # Credit Bureau Risk Features
        credit_stress = ((df['credit_utilization'] > 0.7).astype(int) + 
                        (df['num_delinq_24m'] > 0).astype(int) + 
                        df['has_collections'] + 
                        df['has_bankruptcy'] + 
                        (df['num_inquiries_6m'] > 3).astype(int))
        df_engineered['credit_stress'] = credit_stress
        
        df_engineered['credit_depth'] = pd.cut(df['num_trade_lines'], 
                                             bins=[-1, 2, 5, float('inf')], 
                                             labels=['thin', 'moderate', 'thick'])
        
        df_engineered['credit_age_score'] = (df['months_oldest_trade'] / 120).clip(0, 1)
        
        df_engineered['delinquency_severity'] = (0.5 * df['num_delinq_24m'] + 
                                               1.0 * df['has_collections'] + 
                                               2.0 * df['has_bankruptcy'])
        
        # Cash Flow Risk Features
        df_engineered['cashflow_adequacy'] = (df['net_monthly_cashflow'] / 
                                            np.maximum(df['requested_advance_amount'], 1))
        
        df_engineered['financial_buffer_months'] = (df['avg_monthly_balance_3m'] / 
                                                  np.maximum(df['avg_monthly_outflow'], 1))
        
        banking_stability = (0.3 * (1 - df['balance_volatility'].clip(0, 1)) + 
                           0.3 * (1 - np.minimum(df['nsf_count_12m'], 5) / 5) + 
                           0.2 * df['has_direct_deposit'] + 
                           0.2 * (1 - df['income_stability']))
        df_engineered['banking_stability'] = banking_stability
        
        df_engineered['spending_ratio'] = (df['avg_monthly_outflow'] / 
                                         np.maximum(df['avg_monthly_inflow'], 1))
        
        # Advance Request Risk Features
        df_engineered['advance_aggressiveness'] = df['advance_to_refund_ratio']
        
        df_engineered['is_repeat_borrower'] = (df['prior_advance_count'] > 0).astype(int)
        
        df_engineered['prior_performance_score'] = np.where(
            df['prior_advance_count'] > 0,
            df['prior_advance_repay_rate'] * (1 - np.minimum(df['days_to_repay_last'], 60) / 60),
            0.5
        )
        
        # Interaction Features
        df_engineered['risky_advance_request'] = (
            (df['credit_score'] < 600) & (df['advance_to_refund_ratio'] > 0.3)
        ).astype(int)
        
        df_engineered['income_debt_stress'] = df['income_stability'] * df['debt_to_income']
        
        df_engineered['double_stress'] = (
            (df['net_monthly_cashflow'] < 0) & (df['credit_score'] < 620)
        ).astype(int)
        
        df_engineered['young_thin_file'] = (
            (df['age'] < 25) & (df['num_trade_lines'] <= 2)
        ).astype(int)
        
        return df_engineered
    
    def get_model_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Select and prepare features for modeling.
        
        Args:
            df: DataFrame with raw and engineered features
            
        Returns:
            DataFrame with selected model features
        """
        # Define feature sets
        numerical_features = [
            'age', 'years_at_address', 'annual_gross_income', 'num_dependents',
            'withholding_ratio', 'expected_refund_amount', 'refund_to_income_ratio',
            'years_filing_history', 'filing_consistency', 'same_preparer_years',
            'credit_score', 'num_trade_lines', 'credit_utilization', 'num_delinq_24m',
            'num_inquiries_6m', 'months_oldest_trade', 'total_outstanding_debt',
            'avg_monthly_balance_3m', 'balance_volatility', 'nsf_count_12m',
            'income_stability', 'avg_monthly_inflow', 'avg_monthly_outflow',
            'net_monthly_cashflow', 'prior_advance_count', 'prior_advance_repay_rate',
            'days_to_repay_last', 'requested_advance_amount', 'advance_to_refund_ratio',
            'refund_per_dependent', 'cashflow_to_advance_ratio', 'debt_to_income',
            # Engineered features
            'refund_concentration', 'tax_credit_dependency', 'income_source_risk',
            'filing_behavior_score', 'refund_stability', 'credit_stress', 'credit_age_score',
            'delinquency_severity', 'cashflow_adequacy', 'financial_buffer_months',
            'banking_stability', 'spending_ratio', 'advance_aggressiveness',
            'prior_performance_score', 'income_debt_stress'
        ]
        
        categorical_features = [
            'state', 'filing_status', 'income_type', 'credit_score_bin', 'credit_depth',
            'application_channel', 'application_month'
        ]
        
        binary_features = [
            'has_eitc', 'has_ctc', 'has_amended_return', 'has_bankruptcy', 'has_collections',
            'has_direct_deposit', 'is_repeat_borrower', 'risky_advance_request',
            'double_stress', 'young_thin_file'
        ]
        
        # Select features
        selected_features = numerical_features + categorical_features + binary_features
        df_model = df[selected_features].copy()
        
        return df_model
    
    def encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode categorical features using label encoding.
        
        Args:
            df: DataFrame with categorical features
            
        Returns:
            DataFrame with encoded categoricals
        """
        df_encoded = df.copy()
        
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_cols:
            if col not in self.label_encoders_:
                self.label_encoders_[col] = LabelEncoder()
                df_encoded[col] = self.label_encoders_[col].fit_transform(df[col].astype(str))
            else:
                df_encoded[col] = self.label_encoders_[col].transform(df[col].astype(str))
                
        return df_encoded
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            df: DataFrame with potential missing values
            
        Returns:
            DataFrame with missing values handled
        """
        df_clean = df.copy()
        
        # Fill numerical missing values with median
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if df[col].isnull().any():
                df_clean[col] = df[col].fillna(df[col].median())
        
        # Fill categorical missing values with mode
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            if df[col].isnull().any():
                df_clean[col] = df[col].fillna(df[col].mode().iloc[0])
                
        return df_clean
    
    def run_pipeline(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run complete feature engineering pipeline.
        
        Args:
            df: Raw input DataFrame
            
        Returns:
            Processed DataFrame ready for modeling
        """
        print("Running feature engineering pipeline...")
        
        # Step 1: Create risk features
        df = self.create_risk_features(df)
        print(f"Created {len(df.columns) - len(df.columns)} engineered features")
        
        # Step 2: Select model features
        df = self.get_model_features(df)
        print(f"Selected {len(df.columns)} model features")
        
        # Step 3: Encode categoricals
        df = self.encode_categoricals(df)
        print("Encoded categorical features")
        
        # Step 4: Handle missing values
        df = self.handle_missing_values(df)
        print("Handled missing values")
        
        self.feature_names_ = df.columns.tolist()
        
        return df