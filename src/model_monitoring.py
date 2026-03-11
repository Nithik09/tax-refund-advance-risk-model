import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from scipy import stats
from typing import Dict, List, Optional, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

class ModelMonitor:
    """
    Production model monitoring system for credit risk models.
    
    Monitors model performance, data drift, and fairness metrics to ensure
    ongoing model reliability and regulatory compliance.
    """
    
    def __init__(self):
        # Alert thresholds
        self.psi_warning = 0.10
        self.psi_critical = 0.25
        self.ks_warning = 0.05  # 5% relative change
        self.auc_warning = 0.02  # 2% absolute drop
        self.disparate_impact_threshold = 0.80  # 80% rule
        
    def calculate_psi(self, baseline: np.ndarray, current: np.ndarray, 
                     n_bins: int = 10) -> Tuple[float, str]:
        """
        Calculate Population Stability Index (PSI) between baseline and current distributions.
        
        Args:
            baseline: Baseline distribution
            current: Current distribution
            n_bins: Number of bins for PSI calculation
            
        Returns:
            Tuple of (PSI value, status: STABLE/WARNING/CRITICAL)
        """
        # Create bins from baseline
        try:
            bins = pd.qcut(baseline, q=n_bins, duplicates='drop', retbins=True)[1]
        except:
            # Fallback to percentile bins
            bins = np.percentile(baseline, np.linspace(0, 100, n_bins+1))
        
        # Calculate distributions
        baseline_dist, _ = np.histogram(baseline, bins=bins)
        current_dist, _ = np.histogram(current, bins=bins)
        
        # Convert to percentages
        baseline_pct = baseline_dist / len(baseline) + 1e-6
        current_pct = current_dist / len(current) + 1e-6
        
        # Calculate PSI
        psi = np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct))
        
        # Determine status
        if psi < self.psi_warning:
            status = "STABLE"
        elif psi < self.psi_critical:
            status = "WARNING"
        else:
            status = "CRITICAL"
            
        return psi, status
    
    def monitor_feature_drift(self, baseline_df: pd.DataFrame, current_df: pd.DataFrame, 
                            features: List[str]) -> pd.DataFrame:
        """
        Monitor feature drift using PSI for multiple features.
        
        Args:
            baseline_df: Baseline dataset
            current_df: Current dataset
            features: List of features to monitor
            
        Returns:
            DataFrame with PSI values and status for each feature
        """
        drift_results = []
        
        for feature in features:
            if feature in baseline_df.columns and feature in current_df.columns:
                baseline_values = baseline_df[feature].dropna().values
                current_values = current_df[feature].dropna().values
                
                if len(baseline_values) > 0 and len(current_values) > 0:
                    psi, status = self.calculate_psi(baseline_values, current_values)
                    drift_results.append({
                        'feature': feature,
                        'psi': psi,
                        'status': status,
                        'baseline_n': len(baseline_values),
                        'current_n': len(current_values)
                    })
        
        drift_df = pd.DataFrame(drift_results).sort_values('psi', ascending=False)
        
        # Print alerts
        warnings = drift_df[drift_df['status'] == 'WARNING']
        critical = drift_df[drift_df['status'] == 'CRITICAL']
        
        if not warnings.empty:
            print(f"\nWARNING: {len(warnings)} features show significant drift:")
            for _, row in warnings.iterrows():
                print(f"  {row['feature']}: PSI = {row['psi']:.4f}")
        
        if not critical.empty:
            print(f"\nCRITICAL: {len(critical)} features show severe drift:")
            for _, row in critical.iterrows():
                print(f"  {row['feature']}: PSI = {row['psi']:.4f}")
        
        return drift_df
    
    def calculate_ks(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        """
        Calculate Kolmogorov-Smirnov statistic.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            
        Returns:
            KS statistic value
        """
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        ks = max(tpr - fpr)
        return ks
    
    def disparate_impact_test(self, decisions: np.ndarray, protected_attribute: np.ndarray, 
                            favorable_outcome: int = 1) -> Dict[str, Any]:
        """
        Test for disparate impact across protected attribute groups.
        
        Args:
            decisions: Model decisions (0/1)
            protected_attribute: Protected attribute values
            favorable_outcome: Value representing favorable outcome
            
        Returns:
            Dictionary with disparate impact analysis
        """
        df = pd.DataFrame({
            'decision': decisions,
            'protected': protected_attribute
        })
        
        # Calculate approval rates by group
        group_stats = df.groupby('protected').agg({
            'decision': ['count', 'mean']
        }).reset_index()
        
        group_stats.columns = ['group', 'total', 'approval_rate']
        
        # Find reference group (highest approval rate)
        reference_group = group_stats.loc[group_stats['approval_rate'].idxmax()]
        
        # Calculate DI ratios
        group_stats['di_ratio'] = group_stats['approval_rate'] / reference_group['approval_rate']
        group_stats['passes_80pct_rule'] = group_stats['di_ratio'] >= self.disparate_impact_threshold
        
        # Overall stats
        overall_approval = decisions.mean()
        
        results = {
            'group_stats': group_stats,
            'reference_group': reference_group['group'],
            'reference_rate': reference_group['approval_rate'],
            'overall_approval_rate': overall_approval,
            'flagged_groups': group_stats[~group_stats['passes_80pct_rule']]['group'].tolist()
        }
        
        # Print results
        print(f"\nDisparate Impact Analysis - Protected Attribute: {protected_attribute.name if hasattr(protected_attribute, 'name') else 'Unknown'}")
        print("-" * 60)
        print(f"Reference group: {reference_group['group']} (highest approval rate: {reference_group['approval_rate']:.1%})")
        print(f"Overall approval rate: {overall_approval:.1%}")
        print("\nGroup Statistics:")
        print(group_stats.round(4))
        
        if results['flagged_groups']:
            print(f"\nPOTENTIAL DISPARATE IMPACT: {len(results['flagged_groups'])} groups fail 80% rule")
            for group in results['flagged_groups']:
                group_row = group_stats[group_stats['group'] == group].iloc[0]
                print(f"  - Group {group}: {group_row['approval_rate']:.1%} approval rate (DI ratio: {group_row['di_ratio']:.3f})")
        else:
            print("\nAll groups pass 80% rule - no disparate impact detected")
        
        return results
    
    def comprehensive_fairness_audit(self, df: pd.DataFrame, decision_col: str, 
                                   protected_cols: List[str], score_col: Optional[str] = None) -> Dict[str, Any]:
        """
        Comprehensive fairness audit across multiple protected attributes.
        
        Args:
            df: Dataset with decisions and protected attributes
            decision_col: Column name for decisions
            protected_cols: List of protected attribute column names
            score_col: Optional score column for additional KS tests
            
        Returns:
            Dictionary with comprehensive fairness results
        """
        audit_results = {}
        
        for protected_col in protected_cols:
            if protected_col in df.columns:
                di_results = self.disparate_impact_test(
                    df[decision_col].values, 
                    df[protected_col].values
                )
                audit_results[f'di_{protected_col}'] = di_results
                
                # If scores available, test KS between groups
                if score_col and score_col in df.columns:
                    groups = df[protected_col].unique()
                    if len(groups) >= 2:
                        ks_results = {}
                        for i in range(len(groups)):
                            for j in range(i+1, len(groups)):
                                group1_mask = df[protected_col] == groups[i]
                                group2_mask = df[protected_col] == groups[j]
                                
                                scores1 = df.loc[group1_mask, score_col]
                                scores2 = df.loc[group2_mask, score_col]
                                
                                if len(scores1) > 0 and len(scores2) > 0:
                                    ks_stat, p_value = stats.ks_2samp(scores1, scores2)
                                    ks_results[f'{groups[i]}_vs_{groups[j]}'] = {
                                        'ks_statistic': ks_stat,
                                        'p_value': p_value,
                                        'significant': p_value < 0.05
                                    }
                        
                        audit_results[f'ks_{protected_col}'] = ks_results
        
        return audit_results
    
    def performance_monitoring_report(self, y_true: np.ndarray, y_pred_proba: np.ndarray, 
                                    baseline_metrics: Dict[str, float]) -> Dict[str, Any]:
        """
        Generate comprehensive performance monitoring report.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            baseline_metrics: Baseline performance metrics
            
        Returns:
            Dictionary with current metrics and alerts
        """
        # Calculate current metrics
        current_auc = roc_auc_score(y_true, y_pred_proba)
        current_gini = 2 * current_auc - 1
        current_ks = self.calculate_ks(y_true, y_pred_proba)
        
        # Compare with baseline
        alerts = []
        
        auc_change = current_auc - baseline_metrics.get('auc', current_auc)
        if abs(auc_change) > self.auc_warning:
            alerts.append(f"AUC {'dropped' if auc_change < 0 else 'improved'} by {abs(auc_change):.3f}")
        
        ks_change = current_ks - baseline_metrics.get('ks', current_ks)
        if abs(ks_change) > self.ks_warning:
            alerts.append(f"KS {'dropped' if ks_change < 0 else 'improved'} by {abs(ks_change):.3f}")
        
        # Print report
        print("\n" + "="*50)
        print("MODEL PERFORMANCE MONITORING REPORT")
        print("="*50)
        print(f"Report Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"Sample Size: {len(y_true)}")
        
        print("\nCurrent Metrics:")
        print(f"AUC: {metrics['auc']:.3f}")
        print(f"Gini: {metrics['gini']:.3f}")
        print(f"KS Statistic: {metrics['ks_statistic']:.3f}")
        
        print("\nBaseline Comparison:")
        print(f"AUC Change: {metrics['auc'] - baseline_metrics['auc']:.3f}")
        print(f"Gini Change: {metrics['gini'] - baseline_metrics['gini']:.3f}")
        print(f"KS Change: {metrics['ks_statistic'] - baseline_metrics['ks_statistic']:.3f}")
        
        if alerts:
            print("\nALERTS:")
            for alert in alerts:
                print(f"  ⚠️  {alert}")
        else:
            print("\n✅ No performance alerts")
        
        # Quality assessment
        if current_ks > 0.40:
            quality = "Excellent"
        elif current_ks > 0.30:
            quality = "Good"
        elif current_ks > 0.20:
            quality = "Acceptable"
        else:
            quality = "Poor"
            
        print(f"\nModel Quality: {quality} (KS = {current_ks:.3f})")
        
        results = {
            'current_metrics': {
                'auc': current_auc,
                'gini': current_gini,
                'ks': current_ks
            },
            'baseline_metrics': baseline_metrics,
            'alerts': alerts,
            'quality': quality,
            'sample_size': len(y_true)
        }
        
        return results