import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, roc_curve, auc, brier_score_loss, 
                           accuracy_score, precision_score, recall_score, f1_score,
                           confusion_matrix, classification_report)
from typing import Dict, List, Tuple, Optional, Any
import pickle
import os

class CreditScorecard:
    """
    Credit Scorecard model for tax refund advance risk assessment.
    
    Implements a regulatory-compliant scorecard with configurable points system,
    probability calibration, and comprehensive evaluation metrics.
    """
    
    def __init__(self, base_score: int = 600, base_odds: float = 50.0, pdo: int = 20):
        """
        Initialize credit scorecard.
        
        Args:
            base_score: Base credit score (e.g., 600)
            base_odds: Base odds at base score (e.g., 50:1)
            pdo: Points to Double Odds (e.g., 20 points doubles the odds)
        """
        self.base_score = base_score
        self.base_odds = base_odds
        self.pdo = pdo
        
        # Calculate scorecard constants
        self.factor = self.pdo / np.log(2)
        self.offset = self.base_score - self.factor * np.log(self.base_odds)
        
        # Model components
        self.model_: Optional[LogisticRegression] = None
        self.calibrator_: Optional[CalibratedClassifierCV] = None
        self.scaler_: Optional[StandardScaler] = None
        self.feature_names_: List[str] = []
        self.coefficients_: Optional[np.ndarray] = None
        self.intercept_: Optional[float] = None
        self.scorecard_points_: Optional[Dict[str, float]] = None
        
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, feature_names: Optional[List[str]] = None) -> 'CreditScorecard':
        """
        Fit the credit scorecard model.
        
        Args:
            X_train: Training features
            y_train: Training target (0=non-default, 1=default)
            feature_names: Feature names (if None, uses X_train.columns)
            
        Returns:
            Self
        """
        self.feature_names_ = feature_names or X_train.columns.tolist()
        
        # Scale features
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_train)
        
        # Fit logistic regression
        self.model_ = LogisticRegression(C=0.1, penalty='l2', class_weight='balanced', random_state=42)
        self.model_.fit(X_scaled, y_train)
        
        # Store coefficients
        self.coefficients_ = self.model_.coef_[0]
        self.intercept_ = self.model_.intercept_[0]
        
        # Fit calibrator
        self.calibrator_ = CalibratedClassifierCV(self.model_, method='isotonic', cv=3)
        self.calibrator_.fit(X_scaled, y_train)
        
        # Generate scorecard points
        self._generate_scorecard_points()
        
        return self
    
    def _generate_scorecard_points(self):
        """Generate scorecard points for each feature."""
        self.scorecard_points_ = {}
        
        for i, feature in enumerate(self.feature_names_):
            # Points = -(coefficient * Factor + intercept/n * Factor)
            points = -(self.coefficients_[i] * self.factor + 
                      self.intercept_ / len(self.feature_names_) * self.factor)
            self.scorecard_points_[feature] = points
    
    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict credit scores.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Array of credit scores
        """
        if self.scaler_ is None or self.scorecard_points_ is None:
            raise ValueError("Model not fitted")
            
        X_scaled = self.scaler_.transform(X)
        scores = np.full(len(X), self.offset)
        
        for i, feature in enumerate(self.feature_names_):
            if feature in X.columns:
                scores += self.scorecard_points_[feature] * X_scaled[:, i]
                
        return scores
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict calibrated default probabilities.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Array of default probabilities
        """
        if self.calibrator_ is None or self.scaler_ is None:
            raise ValueError("Model not fitted")
            
        X_scaled = self.scaler_.transform(X)
        return self.calibrator_.predict_proba(X_scaled)[:, 1]
    
    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary decisions.
        
        Args:
            X: Feature DataFrame
            threshold: Probability threshold for positive class
            
        Returns:
            Array of binary predictions
        """
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """
        Evaluate model performance on test set.
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary of evaluation metrics
        """
        y_pred_proba = self.predict_proba(X_test)
        y_pred = self.predict(X_test)
        scores = self.predict_score(X_test)
        
        # Basic metrics
        auc = roc_auc_score(y_test, y_pred_proba)
        gini = 2 * auc - 1
        
        # KS statistic
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        ks = max(tpr - fpr)
        
        # Other metrics
        brier = brier_score_loss(y_test, y_pred_proba)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Score distribution stats
        score_stats = {
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'min_score': scores.min(),
            'max_score': scores.max(),
            'score_range': scores.max() - scores.min()
        }
        
        metrics = {
            'auc': auc,
            'gini': gini,
            'ks_statistic': ks,
            'brier_score': brier,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'score_distribution': score_stats
        }
        
        # Print formatted results
        print("\n" + "="*50)
        print("SCORECARD MODEL EVALUATION")
        print("="*50)
        print(f"AUC: {auc:.3f}")
        print(f"Gini: {gini:.3f}")
        print(f"KS Statistic: {ks:.3f}")
        print(f"Brier Score: {brier:.4f}")
        print(f"Accuracy: {accuracy:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall: {recall:.3f}")
        print(f"F1 Score: {f1:.3f}")
        print("\nConfusion Matrix:")
        print(cm)
        print("\nScore Distribution:")
        print(f"Mean Score: {score_stats['mean_score']:.0f}")
        print(f"Std Score: {score_stats['std_score']:.0f}")
        print(f"Min Score: {score_stats['min_score']:.0f}")
        print(f"Max Score: {score_stats['max_score']:.0f}")
        
        return metrics
    
    def pd_calibration_analysis(self, X_test: pd.DataFrame, y_test: pd.Series, n_bins: int = 10) -> pd.DataFrame:
        """
        Analyze probability calibration by binning predictions.
        
        Args:
            X_test: Test features
            y_test: Test target
            n_bins: Number of bins for analysis
            
        Returns:
            DataFrame with calibration analysis
        """
        y_pred_proba = self.predict_proba(X_test)
        
        # Create bins
        bins = pd.qcut(y_pred_proba, q=n_bins, duplicates='drop')
        df_cal = pd.DataFrame({
            'predicted_pd': y_pred_proba,
            'actual_default': y_test,
            'bin': bins
        })
        
        # Calculate stats per bin
        calibration = df_cal.groupby('bin').agg({
            'predicted_pd': 'mean',
            'actual_default': 'mean'
        }).reset_index()
        
        calibration.columns = ['bin', 'avg_predicted_pd', 'actual_default_rate']
        calibration['calibration_ratio'] = calibration['actual_default_rate'] / calibration['avg_predicted_pd']
        
        print("\nProbability Calibration Analysis:")
        print("-" * 40)
        print(calibration.round(4))
        print(".4f")
        
        return calibration
    
    def risk_segmentation(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """
        Assign risk tiers based on credit scores.
        
        Args:
            X: Feature DataFrame
            y: Optional target for default rates by segment
            
        Returns:
            DataFrame with risk segmentation
        """
        scores = self.predict_score(X)
        
        # Define risk tiers
        conditions = [
            (scores < 450),
            (scores >= 450) & (scores < 520),
            (scores >= 520) & (scores < 580),
            (scores >= 580) & (scores < 640),
            (scores >= 640) & (scores < 700),
            (scores >= 700)
        ]
        tiers = ['Very High Risk', 'High Risk', 'Medium Risk', 'Low Risk', 'Very Low Risk', 'Minimal Risk']
        
        df_segment = pd.DataFrame({
            'credit_score': scores,
            'risk_tier': np.select(conditions, tiers, default='Unknown')
        })
        
        # Add recommendations
        recommendations = []
        for score in scores:
            if score < 480:
                recommendations.append('DECLINE')
            elif score < 560:
                recommendations.append('MANUAL_REVIEW')
            else:
                recommendations.append('APPROVE')
                
        df_segment['recommendation'] = recommendations
        
        if y is not None:
            df_segment['actual_default'] = y
            
            # Calculate default rates by tier
            tier_stats = df_segment.groupby('risk_tier').agg({
                'actual_default': 'mean',
                'credit_score': ['count', 'mean', 'min', 'max']
            }).round(4)
            
            print("\nRisk Segmentation Analysis:")
            print("-" * 40)
            print(tier_stats)
        
        return df_segment
    
    def get_scorecard_table(self) -> pd.DataFrame:
        """
        Get formatted scorecard table.
        
        Returns:
            DataFrame with feature, coefficient, points, direction
        """
        if self.coefficients_ is None or self.scorecard_points_ is None:
            raise ValueError("Model not fitted")
            
        scorecard_df = pd.DataFrame({
            'feature': self.feature_names_,
            'coefficient': self.coefficients_,
            'points': [self.scorecard_points_[feat] for feat in self.feature_names_]
        })
        
        scorecard_df['direction'] = np.where(scorecard_df['coefficient'] > 0, 'increases_risk', 'decreases_risk')
        scorecard_df = scorecard_df.sort_values('points', key=abs, ascending=False)
        
        return scorecard_df
    
    def save_model(self, filepath: str):
        """
        Save model to pickle file.
        
        Args:
            filepath: Path to save model
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_package = {
            'model': self.model_,
            'calibrator': self.calibrator_,
            'scaler': self.scaler_,
            'feature_names': self.feature_names_,
            'coefficients': self.coefficients_,
            'intercept': self.intercept_,
            'scorecard_points': self.scorecard_points_,
            'config': {
                'base_score': self.base_score,
                'base_odds': self.base_odds,
                'pdo': self.pdo,
                'factor': self.factor,
                'offset': self.offset
            }
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_package, f)
            
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'CreditScorecard':
        """
        Load model from pickle file.
        
        Args:
            filepath: Path to load model from
            
        Returns:
            Loaded CreditScorecard instance
        """
        with open(filepath, 'rb') as f:
            model_package = pickle.load(f)
        
        # Create instance
        config = model_package['config']
        instance = cls(
            base_score=config['base_score'],
            base_odds=config['base_odds'],
            pdo=config['pdo']
        )
        
        # Restore model components
        instance.model_ = model_package['model']
        instance.calibrator_ = model_package['calibrator']
        instance.scaler_ = model_package['scaler']
        instance.feature_names_ = model_package['feature_names']
        instance.coefficients_ = model_package['coefficients']
        instance.intercept_ = model_package['intercept']
        instance.scorecard_points_ = model_package['scorecard_points']
        
        print(f"Model loaded from {filepath}")
        return instance