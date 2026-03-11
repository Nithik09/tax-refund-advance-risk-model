import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (roc_auc_score, roc_curve, auc, brier_score_loss, 
                           accuracy_score, precision_score, recall_score, f1_score,
                           confusion_matrix)
from typing import Dict, List, Optional, Any, Tuple
import pickle
import os

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier as xgb
    XGBOOST_AVAILABLE = False
    print("XGBoost not available, using GradientBoostingClassifier as fallback")

class XGBoostRiskModel:
    """
    XGBoost-based challenger model for tax refund advance risk assessment.
    
    Uses XGBoost (or GradientBoostingClassifier fallback) with hyperparameter tuning
    and probability calibration for credit risk modeling.
    """
    
    def __init__(self, use_xgboost: bool = True):
        """
        Initialize XGBoost risk model.
        
        Args:
            use_xgboost: Whether to use XGBoost (True) or fallback to GradientBoosting (False)
        """
        self.use_xgboost = use_xgboost and XGBOOST_AVAILABLE
        
        if self.use_xgboost:
            self.model_ = xgb.XGBClassifier(
                n_estimators=500,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=50,
                gamma=1,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1
            )
        else:
            self.model_ = xgb.GradientBoostingClassifier(
                n_estimators=500,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                min_samples_split=50,
                min_samples_leaf=20,
                random_state=42
            )
        
        self.calibrator_: Optional[CalibratedClassifierCV] = None
        self.feature_names_: List[str] = []
        self.best_params_: Optional[Dict] = None
        self.feature_importance_: Optional[pd.DataFrame] = None
        
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, 
            tune_hyperparams: bool = True) -> 'XGBoostRiskModel':
        """
        Fit the XGBoost model with optional hyperparameter tuning.
        
        Args:
            X_train: Training features
            y_train: Training target
            tune_hyperparams: Whether to perform hyperparameter tuning
            
        Returns:
            Self
        """
        self.feature_names_ = X_train.columns.tolist()
        
        # Calculate scale_pos_weight for class imbalance
        pos_weight = len(y_train) / (2 * y_train.sum())
        
        if self.use_xgboost:
            self.model_.set_params(scale_pos_weight=pos_weight)
        else:
            # For sklearn, we can use sample_weight
            sample_weight = np.where(y_train == 1, pos_weight, 1.0)
        
        sample_weight = None
        
        if tune_hyperparams:
            self._tune_hyperparameters(X_train, y_train, sample_weight)
        
        # Fit the model
        if sample_weight is not None and not self.use_xgboost:
            self.model_.fit(X_train, y_train, sample_weight=sample_weight)
        else:
            self.model_.fit(X_train, y_train)
        
        # Fit calibrator
        self.calibrator_ = CalibratedClassifierCV(self.model_, method='isotonic', cv=3)
        self.calibrator_.fit(X_train, y_train)
        
        # Store feature importance
        self._extract_feature_importance()
        
        return self
    
    def _tune_hyperparameters(self, X_train: pd.DataFrame, y_train: pd.Series, 
                            sample_weight: Optional[np.ndarray] = None):
        """Perform hyperparameter tuning using RandomizedSearchCV."""
        if self.use_xgboost:
            param_dist = {
                'max_depth': [3, 4, 5, 6, 7],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'n_estimators': [100, 200, 300, 500],
                'min_child_weight': [10, 20, 30, 50],
                'gamma': [0, 0.1, 0.5, 1, 2],
                'subsample': [0.6, 0.7, 0.8, 0.9],
                'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
                'reg_alpha': [0, 0.1, 0.5, 1],
                'reg_lambda': [0.5, 1, 1.5, 2]
            }
        else:
            param_dist = {
                'max_depth': [3, 4, 5, 6, 7],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'n_estimators': [100, 200, 300, 500],
                'min_samples_split': [20, 50, 100],
                'min_samples_leaf': [10, 20, 30],
                'subsample': [0.6, 0.7, 0.8, 0.9]
            }
        
        search = RandomizedSearchCV(
            self.model_,
            param_dist,
            n_iter=20,
            cv=3,
            scoring='roc_auc',
            random_state=42,
            n_jobs=-1
        )
        
        if sample_weight is not None and not self.use_xgboost:
            search.fit(X_train, y_train, sample_weight=sample_weight)
        else:
            search.fit(X_train, y_train)
        
        self.model_ = search.best_estimator_
        self.best_params_ = search.best_params_
        
        print(f"Best hyperparameters: {self.best_params_}")
    
    def _extract_feature_importance(self):
        """Extract and store feature importance."""
        if hasattr(self.model_, 'feature_importances_'):
            importance = self.model_.feature_importances_
        elif hasattr(self.model_, 'get_booster'):
            # XGBoost specific
            importance = self.model_.get_booster().get_score(importance_type='gain')
            # Convert to array in correct order
            importance = np.array([importance.get(f, 0) for f in self.feature_names_])
        else:
            importance = np.zeros(len(self.feature_names_))
        
        self.feature_importance_ = pd.DataFrame({
            'feature': self.feature_names_,
            'importance': importance
        }).sort_values('importance', ascending=False)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict calibrated default probabilities.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Array of default probabilities
        """
        if self.calibrator_ is None:
            raise ValueError("Model not fitted")
            
        return self.calibrator_.predict_proba(X)[:, 1]
    
    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary decisions.
        
        Args:
            X: Feature DataFrame
            threshold: Probability threshold
            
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
        
        metrics = {
            'auc': auc,
            'gini': gini,
            'ks_statistic': ks,
            'brier_score': brier,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm
        }
        
        # Print formatted results
        print("\n" + "="*50)
        print("XGBOOST MODEL EVALUATION")
        print("="*50)
        print(".3f")
        print(".3f")
        print(".3f")
        print(".4f")
        print(".3f")
        print(".3f")
        print(".3f")
        print(".3f")
        print("\nConfusion Matrix:")
        print(cm)
        
        return metrics
    
    def get_top_features(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get top N most important features.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with top features and their importance
        """
        if self.feature_importance_ is None:
            raise ValueError("Model not fitted")
            
        return self.feature_importance_.head(top_n)
    
    def model_comparison(self, scorecard_metrics: Dict[str, Any]) -> pd.DataFrame:
        """
        Compare XGBoost performance against scorecard.
        
        Args:
            scorecard_metrics: Metrics from scorecard evaluation
            
        Returns:
            DataFrame comparing the two models
        """
        # This would need to be called after both models are evaluated
        # For now, return a placeholder that can be filled later
        comparison = pd.DataFrame({
            'metric': ['AUC', 'Gini', 'KS', 'Brier', 'Accuracy', 'Precision', 'Recall', 'F1'],
            'scorecard': [scorecard_metrics.get(m.lower(), 0) for m in 
                         ['auc', 'gini', 'ks_statistic', 'brier_score', 'accuracy', 
                          'precision', 'recall', 'f1_score']],
            'xgboost': [0] * 8  # Placeholder - would be filled with actual metrics
        })
        
        print("\nModel Comparison: Scorecard vs XGBoost")
        print("-" * 40)
        print(comparison.round(4))
        
        return comparison
    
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
            'feature_names': self.feature_names_,
            'best_params': self.best_params_,
            'feature_importance': self.feature_importance_,
            'use_xgboost': self.use_xgboost
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_package, f)
            
        print(f"XGBoost model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'XGBoostRiskModel':
        """
        Load model from pickle file.
        
        Args:
            filepath: Path to load model from
            
        Returns:
            Loaded XGBoostRiskModel instance
        """
        with open(filepath, 'rb') as f:
            model_package = pickle.load(f)
        
        # Create instance
        instance = cls(use_xgboost=model_package.get('use_xgboost', True))
        
        # Restore model components
        instance.model_ = model_package['model']
        instance.calibrator_ = model_package['calibrator']
        instance.feature_names_ = model_package['feature_names']
        instance.best_params_ = model_package.get('best_params')
        instance.feature_importance_ = model_package.get('feature_importance')
        
        print(f"XGBoost model loaded from {filepath}")
        return instance