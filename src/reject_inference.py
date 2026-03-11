import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class RejectInference:
    """
    Reject Inference methods to handle selection bias in credit risk modeling.
    
    Since we only observe outcomes for approved applicants, rejected applicants'
    outcomes are unknown. This creates selection bias. Reject inference attempts
    to estimate what would have happened if rejects had been approved.
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.approval_model_: Optional[LogisticRegression] = None
        
    def simple_augmentation(self, df: pd.DataFrame, reject_default_rate: float = 0.8) -> pd.DataFrame:
        """
        Method 1: Simple Augmentation
        Assign a fixed default rate to all rejected applicants.
        
        Args:
            df: DataFrame with 'was_approved' and 'default_flag' columns
            reject_default_rate: Fixed default rate to assign to rejects
            
        Returns:
            Augmented DataFrame with estimated outcomes for rejects
        """
        df_augmented = df.copy()
        
        # For rejected applicants, randomly assign defaults based on fixed rate
        reject_mask = df['was_approved'] == 0
        n_rejects = reject_mask.sum()
        n_reject_defaults = int(n_rejects * reject_default_rate)
        
        # Randomly select rejects to be defaults
        reject_indices = df[reject_mask].index
        default_indices = np.random.choice(reject_indices, n_reject_defaults, replace=False)
        
        # Set observed_default for rejects
        df_augmented['observed_default'] = df['default_flag']
        df_augmented.loc[default_indices, 'observed_default'] = 1
        df_augmented.loc[reject_indices.difference(default_indices), 'observed_default'] = 0
        
        return df_augmented
    
    def parceling(self, df: pd.DataFrame, approved_model: LogisticRegression, 
                 reject_multiplier: float = 1.5) -> pd.DataFrame:
        """
        Method 2: Parceling
        Score rejected applicants using approved-only model, then bin and assign default rates.
        
        Args:
            df: DataFrame with features and approval status
            approved_model: Model trained on approved applicants only
            reject_multiplier: Multiplier for reject default rates
            
        Returns:
            Augmented DataFrame with estimated outcomes for rejects
        """
        df_augmented = df.copy()
        
        # Get features for scoring
        feature_cols = [col for col in df.columns if col not in 
                       ['applicant_id', 'was_approved', 'default_flag', 'observed_default']]
        
        # Score all applicants
        scores = approved_model.predict_proba(df[feature_cols])[:, 1]
        df_augmented['predicted_pd'] = scores
        
        # Create 10 bins based on predicted scores
        df_augmented['score_bin'] = pd.qcut(df_augmented['predicted_pd'], q=10, 
                                          labels=False, duplicates='drop')
        
        # Calculate default rates for approved applicants by bin
        approved_mask = df_augmented['was_approved'] == 1
        bin_default_rates = df_augmented[approved_mask].groupby('score_bin')['default_flag'].mean()
        
        # For rejected applicants, assign defaults based on bin rates * multiplier
        reject_mask = df_augmented['was_approved'] == 0
        
        def assign_reject_outcome(row):
            if row['was_approved'] == 1:
                return row['default_flag']
            else:
                bin_rate = bin_default_rates.get(row['score_bin'], 0.5)
                adjusted_rate = min(bin_rate * reject_multiplier, 1.0)
                return np.random.binomial(1, adjusted_rate)
        
        df_augmented['observed_default'] = df_augmented.apply(assign_reject_outcome, axis=1)
        
        return df_augmented
    
    def fuzzy_augmentation(self, df: pd.DataFrame, approved_model: LogisticRegression) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Method 3: Fuzzy Augmentation
        Create two copies of each reject: one default, one non-default, with sample weights.
        
        Args:
            df: DataFrame with features and approval status
            approved_model: Model trained on approved applicants only
            
        Returns:
            Tuple of (augmented DataFrame, sample weights)
        """
        # Get features
        feature_cols = [col for col in df.columns if col not in 
                       ['applicant_id', 'was_approved', 'default_flag', 'observed_default']]
        
        # Score rejects
        reject_mask = df['was_approved'] == 0
        reject_scores = approved_model.predict_proba(df.loc[reject_mask, feature_cols])[:, 1]
        
        # Create two copies of each reject
        rejects = df[reject_mask].copy()
        rejects_1 = rejects.copy()
        rejects_1['observed_default'] = 1
        rejects_1['sample_weight'] = reject_scores
        
        rejects_0 = rejects.copy()
        rejects_0['observed_default'] = 0
        rejects_0['sample_weight'] = 1 - reject_scores
        
        # Combine with approved applicants
        approved = df[~reject_mask].copy()
        approved['observed_default'] = approved['default_flag']
        approved['sample_weight'] = 1.0
        
        # Concatenate all
        df_augmented = pd.concat([approved, rejects_1, rejects_0], ignore_index=True)
        sample_weights = df_augmented['sample_weight'].values
        
        return df_augmented, sample_weights
    
    def extrapolation_ipw(self, df: pd.DataFrame, target_col: str = 'default_flag') -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Method 4: Extrapolation (Inverse Probability Weighting)
        Train model to predict approval, then weight approved applicants by inverse approval probability.
        
        Args:
            df: DataFrame with features and approval status
            target_col: Name of target column
            
        Returns:
            Tuple of (DataFrame with weights, sample weights for approved applicants)
        """
        df_weighted = df.copy()
        
        # Features for approval model
        feature_cols = [col for col in df.columns if col not in 
                       ['applicant_id', 'was_approved', 'default_flag', 'observed_default']]
        
        # Train approval model
        X = df[feature_cols]
        y = df['was_approved']
        
        self.approval_model_ = LogisticRegression(random_state=self.random_state)
        self.approval_model_.fit(X, y)
        
        # Predict approval probabilities
        approval_probs = self.approval_model_.predict_proba(X)[:, 1]
        
        # Calculate IPW weights for approved applicants
        approved_mask = df['was_approved'] == 1
        ipw_weights = np.where(approved_mask, 1 / approval_probs, 1.0)
        
        # Normalize weights
        ipw_weights = ipw_weights / ipw_weights.mean()
        
        df_weighted['ipw_weight'] = ipw_weights
        df_weighted['observed_default'] = np.where(approved_mask, df[target_col], np.nan)
        
        # Return only approved applicants with weights
        df_approved_weighted = df_weighted[approved_mask].copy()
        sample_weights = df_approved_weighted['ipw_weight'].values
        
        return df_approved_weighted, sample_weights
    
    def compare_methods(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compare all 4 reject inference methods.
        
        Args:
            df: Original DataFrame with approval and default data
            
        Returns:
            DataFrame comparing method results
        """
        results = []
        
        # Original approved-only stats
        approved_mask = df['was_approved'] == 1
        n_approved = approved_mask.sum()
        n_rejected = (~approved_mask).sum()
        original_rate = df.loc[approved_mask, 'default_flag'].mean()
        
        print(f"Original: {n_approved} approved, {n_rejected} rejected")
        print(".3f")
        
        # Method 1: Simple Augmentation
        df_method1 = self.simple_augmentation(df, reject_default_rate=0.8)
        method1_rate = df_method1['observed_default'].mean()
        results.append({
            'method': 'Simple Augmentation',
            'n_total': len(df_method1),
            'default_rate': method1_rate,
            'reject_default_rate': 0.8
        })
        print(".3f")
        
        # Train approved-only model for methods 2-3
        feature_cols = [col for col in df.columns if col not in 
                       ['applicant_id', 'was_approved', 'default_flag', 'observed_default']
                       and df[col].dtype in ['int64', 'float64']]
        X_approved = df.loc[approved_mask, feature_cols]
        y_approved = df.loc[approved_mask, 'default_flag']
        
        approved_model = LogisticRegression(random_state=self.random_state)
        approved_model.fit(X_approved, y_approved)
        
        # Method 2: Parceling
        df_method2 = self.parceling(df, approved_model, reject_multiplier=1.5)
        method2_rate = df_method2['observed_default'].mean()
        results.append({
            'method': 'Parceling',
            'n_total': len(df_method2),
            'default_rate': method2_rate,
            'reject_multiplier': 1.5
        })
        print(".3f")
        
        # Method 3: Fuzzy Augmentation
        df_method3, weights3 = self.fuzzy_augmentation(df, approved_model)
        method3_rate = np.average(df_method3['observed_default'], weights=weights3)
        results.append({
            'method': 'Fuzzy Augmentation',
            'n_total': len(df_method3),
            'default_rate': method3_rate,
            'weighted': True
        })
        print(".3f")
        
        # Method 4: IPW
        df_method4, weights4 = self.extrapolation_ipw(df)
        method4_rate = df_method4['default_flag'].mean()  # Only approved, but weighted
        results.append({
            'method': 'IPW Extrapolation',
            'n_total': len(df_method4),
            'default_rate': method4_rate,
            'weighted': True
        })
        print(".3f")
        
        results_df = pd.DataFrame(results)
        
        print("\nReject Inference Methods Comparison:")
        print("-" * 50)
        print(results_df.round(4))
        
        return results_df