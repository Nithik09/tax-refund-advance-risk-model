import numpy as np
import pandas as pd
from scipy import stats
import os

np.random.seed(42)

def generate_applicant_demographics(n_records: int) -> pd.DataFrame:
    """Generate applicant demographic features."""
    # applicant_id
    applicant_ids = [f"APP_{i+1:06d}" for i in range(n_records)]
    
    # age: Normal distribution, mean=38, std=12, range 18-70
    age = np.clip(np.random.normal(38, 12, n_records), 18, 70).astype(int)
    
    # state: Top 10 US states by filing volume + "OTHER"
    states = ['CA', 'TX', 'FL', 'NY', 'IL', 'PA', 'OH', 'GA', 'NC', 'MI', 'OTHER']
    state_probs = [0.12, 0.10, 0.08, 0.07, 0.06, 0.06, 0.05, 0.05, 0.04, 0.04, 0.33]
    state = np.random.choice(states, n_records, p=state_probs)
    
    # years_at_address: Exponential distribution, mean=4, range 0-30
    years_at_address = np.clip(np.random.exponential(4, n_records), 0, 30).astype(int)
    
    return pd.DataFrame({
        'applicant_id': applicant_ids,
        'age': age,
        'state': state,
        'years_at_address': years_at_address
    })

def generate_tax_characteristics(n_records: int) -> pd.DataFrame:
    """Generate tax return characteristics."""
    # filing_status
    filing_status_options = ['single', 'married_joint', 'married_separate', 'head_of_household']
    filing_status_probs = [0.40, 0.35, 0.05, 0.20]
    filing_status = np.random.choice(filing_status_options, n_records, p=filing_status_probs)
    
    # income_type
    income_type_options = ['W2', '1099', 'mixed']
    income_type_probs = [0.60, 0.20, 0.20]
    income_type = np.random.choice(income_type_options, n_records, p=income_type_probs)
    
    # annual_gross_income: Log-normal, adjusted for filing_status
    base_income = np.random.lognormal(np.log(45000), 0.6, n_records)
    married_multiplier = np.where(filing_status == 'married_joint', 1.3, 1.0)
    hoh_multiplier = np.where(filing_status == 'head_of_household', 1.1, 1.0)
    annual_gross_income = np.clip(base_income * married_multiplier * hoh_multiplier, 8000, 500000)
    
    # num_dependents
    dependents_probs = np.array([0.3, 0.25, 0.2, 0.15, 0.1])  # 0 to 4 dependents
    num_dependents = np.random.choice([0,1,2,3,4], n_records, p=dependents_probs)
    # Adjust for filing status
    num_dependents = np.where(filing_status == 'married_joint', 
                            np.random.choice([0,1,2,3,4], n_records, p=[0.1, 0.2, 0.3, 0.25, 0.15]), 
                            num_dependents)
    num_dependents = np.where(filing_status == 'head_of_household', 
                            np.random.choice([0,1,2,3,4], n_records, p=[0.05, 0.15, 0.3, 0.3, 0.2]), 
                            num_dependents)
    
    # withholding_ratio: Normal mean=1.05, std=0.15
    withholding_ratio = np.clip(np.random.normal(1.05, 0.15, n_records), 0.5, 2.0)
    
    # expected_refund_amount
    tax_rate = 0.22
    base_refund = annual_gross_income * (withholding_ratio - 1) * tax_rate
    dependent_bonus = num_dependents * 500  # Assume $500 per dependent
    expected_refund_amount = np.maximum(base_refund + dependent_bonus, 0)
    expected_refund_amount = np.clip(expected_refund_amount, 0, 35000)
    
    # refund_to_income_ratio
    refund_to_income_ratio = expected_refund_amount / np.maximum(annual_gross_income, 1)
    
    # has_eitc: More common for lower income
    income_threshold = 25000
    eitc_prob = np.where(annual_gross_income < income_threshold, 0.4, 0.1)
    has_eitc = np.random.binomial(1, eitc_prob)
    
    # has_ctc
    has_ctc = (num_dependents > 0).astype(int)
    
    # years_filing_history
    years_filing_history = np.clip(np.random.normal(15, 5, n_records), 1, 50).astype(int)
    
    # has_amended_return
    has_amended_return = np.random.binomial(1, 0.08, n_records)
    
    # filing_consistency: Beta(8,2), range 0.3-1.0
    filing_consistency = np.clip(stats.beta.rvs(8, 2, size=n_records), 0.3, 1.0)
    
    # same_preparer_years
    same_preparer_years = np.random.choice([0,1,2,3,4,5], n_records, p=[0.4, 0.25, 0.15, 0.1, 0.06, 0.04])
    
    return pd.DataFrame({
        'filing_status': filing_status,
        'income_type': income_type,
        'annual_gross_income': annual_gross_income,
        'num_dependents': num_dependents,
        'withholding_ratio': withholding_ratio,
        'expected_refund_amount': expected_refund_amount,
        'refund_to_income_ratio': refund_to_income_ratio,
        'has_eitc': has_eitc,
        'has_ctc': has_ctc,
        'years_filing_history': years_filing_history,
        'has_amended_return': has_amended_return,
        'filing_consistency': filing_consistency,
        'same_preparer_years': same_preparer_years
    })

def generate_credit_bureau(n_records: int) -> pd.DataFrame:
    """Generate credit bureau attributes."""
    # credit_score: Normal mean=670, std=80, range 300-850
    credit_score = np.clip(np.random.normal(670, 80, n_records), 300, 850).astype(int)
    
    # num_trade_lines: Poisson(5), range 0-30
    num_trade_lines = np.clip(np.random.poisson(5, n_records), 0, 30)
    
    # credit_utilization: Beta(2,5), range 0-1.0
    credit_utilization = stats.beta.rvs(2, 5, size=n_records)
    
    # num_delinq_24m: Poisson, rate inversely correlated with credit score
    delinq_rate = np.maximum(0.01, (850 - credit_score) / 1000)
    num_delinq_24m = np.random.poisson(delinq_rate, n_records)
    
    # num_inquiries_6m: Poisson(1.5), range 0-15
    num_inquiries_6m = np.clip(np.random.poisson(1.5, n_records), 0, 15)
    
    # months_oldest_trade: Exponential(60), range 1-480
    months_oldest_trade = np.clip(np.random.exponential(60, n_records), 1, 480).astype(int)
    
    # has_bankruptcy
    bankruptcy_prob = np.where(credit_score < 600, 0.1, 0.02)
    has_bankruptcy = np.random.binomial(1, bankruptcy_prob)
    
    # has_collections: inversely correlated with credit score
    collections_prob = np.maximum(0.01, (750 - credit_score) / 1000)
    has_collections = np.random.binomial(1, collections_prob)
    
    # total_outstanding_debt: Log-normal, range $0-$500K
    debt_base = np.random.lognormal(np.log(15000), 1.2, n_records)
    debt_multiplier = np.where(credit_score < 600, 2.0, 1.0)
    total_outstanding_debt = np.clip(debt_base * debt_multiplier, 0, 500000)
    
    return pd.DataFrame({
        'credit_score': credit_score,
        'num_trade_lines': num_trade_lines,
        'credit_utilization': credit_utilization,
        'num_delinq_24m': num_delinq_24m,
        'num_inquiries_6m': num_inquiries_6m,
        'months_oldest_trade': months_oldest_trade,
        'has_bankruptcy': has_bankruptcy,
        'has_collections': has_collections,
        'total_outstanding_debt': total_outstanding_debt
    })

def generate_cash_flow(n_records: int, annual_income: np.ndarray, income_type: np.ndarray) -> pd.DataFrame:
    """Generate cash flow and bank account features."""
    # avg_monthly_balance_3m: Log-normal, range $50-$100K
    balance_base = np.random.lognormal(np.log(5000), 1.0, n_records)
    income_multiplier = np.log(annual_income / 45000 + 1)
    avg_monthly_balance_3m = np.clip(balance_base * income_multiplier, 50, 100000)
    
    # balance_volatility: Exponential(0.4), range 0.01-3.0
    balance_volatility = np.clip(np.random.exponential(0.4, n_records), 0.01, 3.0)
    
    # nsf_count_12m: Poisson, rate inversely correlated with balance
    nsf_rate = np.maximum(0.01, 1 / (avg_monthly_balance_3m / 1000 + 1))
    nsf_count_12m = np.random.poisson(nsf_rate, n_records)
    
    # income_stability
    income_stability = np.where(income_type == 'W2', 
                              np.random.normal(0.1, 0.05, n_records),
                              np.random.normal(0.35, 0.15, n_records))
    income_stability = np.clip(income_stability, 0, 1)
    
    # has_direct_deposit
    has_direct_deposit = np.where(income_type == 'W2', 
                                np.random.binomial(1, 0.85, n_records),
                                np.random.binomial(1, 0.30, n_records))
    
    # avg_monthly_inflow
    avg_monthly_inflow = annual_income / 12 * (1 + np.random.normal(0, 0.1, n_records))
    
    # avg_monthly_outflow
    outflow_ratio = np.random.normal(0.88, 0.12, n_records)
    avg_monthly_outflow = avg_monthly_inflow * outflow_ratio
    
    # net_monthly_cashflow
    net_monthly_cashflow = avg_monthly_inflow - avg_monthly_outflow
    
    return pd.DataFrame({
        'avg_monthly_balance_3m': avg_monthly_balance_3m,
        'balance_volatility': balance_volatility,
        'nsf_count_12m': nsf_count_12m,
        'income_stability': income_stability,
        'has_direct_deposit': has_direct_deposit,
        'avg_monthly_inflow': avg_monthly_inflow,
        'avg_monthly_outflow': avg_monthly_outflow,
        'net_monthly_cashflow': net_monthly_cashflow
    })

def generate_historical_usage(n_records: int) -> pd.DataFrame:
    """Generate historical refund advance usage."""
    # prior_advance_count
    prior_counts = [0, 1, 2, 3, 4, 5]
    prior_probs = [0.45, 0.25, 0.15, 0.08, 0.04, 0.03]
    prior_advance_count = np.random.choice(prior_counts, n_records, p=prior_probs)
    
    # prior_advance_repay_rate: Beta(8, 1.5) if has prior advance
    has_prior = prior_advance_count > 0
    prior_advance_repay_rate = np.where(has_prior, 
                                       stats.beta.rvs(8, 1.5, size=n_records), 
                                       0)
    
    # days_to_repay_last
    days_to_repay_last = np.where(has_prior, 
                                 np.clip(np.random.exponential(15, n_records), 1, 120).astype(int), 
                                 0)
    
    return pd.DataFrame({
        'prior_advance_count': prior_advance_count,
        'prior_advance_repay_rate': prior_advance_repay_rate,
        'days_to_repay_last': days_to_repay_last
    })

def generate_loan_request(n_records: int, expected_refund: np.ndarray) -> pd.DataFrame:
    """Generate loan request details."""
    # requested_advance_amount
    max_advance = np.minimum(expected_refund * 0.5, 3500)
    requested_advance_amount = np.random.uniform(200, max_advance, n_records)
    
    # advance_to_refund_ratio
    advance_to_refund_ratio = requested_advance_amount / np.maximum(expected_refund, 1)
    
    # application_channel
    channels = ['online', 'mobile_app', 'in_store', 'phone']
    channel_probs = [0.40, 0.35, 0.15, 0.10]
    application_channel = np.random.choice(channels, n_records, p=channel_probs)
    
    # application_month
    months = ['January', 'February', 'March', 'April']
    month_probs = [0.25, 0.35, 0.30, 0.10]
    application_month = np.random.choice(months, n_records, p=month_probs)
    
    return pd.DataFrame({
        'requested_advance_amount': requested_advance_amount,
        'advance_to_refund_ratio': advance_to_refund_ratio,
        'application_channel': application_channel,
        'application_month': application_month
    })

def generate_target_variable(n_records: int, df: pd.DataFrame) -> pd.DataFrame:
    """Generate target variable using logistic function."""
    # Base intercept
    intercept = -3.5
    
    # Risk factors
    risk_score = intercept
    
    # Positive contributors (increase default risk)
    risk_score += 0.01 * (750 - df['credit_score'])  # Low credit score
    risk_score += 0.5 * df['num_delinq_24m']  # Delinquencies
    risk_score += 0.8 * df['has_collections']  # Collections
    risk_score += 1.2 * df['has_bankruptcy']  # Bankruptcy
    risk_score += 0.5 * (df['total_outstanding_debt'] / df['annual_gross_income'])  # High DTI
    risk_score += 0.3 * (df['income_type'] == '1099').astype(int)  # 1099 income
    risk_score += 0.4 * df['has_amended_return']  # Amended returns
    risk_score += 0.2 * df['nsf_count_12m']  # NSF events
    risk_score += 0.3 * df['balance_volatility']  # High volatility
    risk_score += 0.2 * (1 - df['has_direct_deposit'])  # No direct deposit
    risk_score += 0.5 * df['advance_to_refund_ratio']  # High advance ratio
    risk_score += 0.3 * (df['net_monthly_cashflow'] < 0).astype(int)  # Negative cashflow
    risk_score += 0.4 * df['income_stability']  # High income instability
    
    # Negative contributors (decrease default risk)
    risk_score -= 0.3 * df['filing_consistency']  # High filing consistency
    risk_score -= 0.4 * df['prior_advance_repay_rate']  # Good prior repayment
    risk_score -= 0.2 * (df['years_at_address'] > 5).astype(int)  # Stable address
    
    # Add noise
    risk_score += np.random.normal(0, 0.3, n_records)
    
    # Convert to probability
    prob_default = 1 / (1 + np.exp(-risk_score))
    
    # Sample default flag
    default_flag = np.random.binomial(1, prob_default)
    
    return pd.DataFrame({
        'default_flag': default_flag
    })

def generate_selection_bias(n_records: int, df: pd.DataFrame) -> pd.DataFrame:
    """Generate approval decision and observed default."""
    # Approval model based on credit score, delinquencies, bankruptcy, filing consistency, direct deposit, advance ratio
    approval_score = (df['credit_score'] - 600) / 100  # Scale credit score
    approval_score -= 0.5 * df['num_delinq_24m']
    approval_score -= 1.0 * df['has_bankruptcy']
    approval_score -= 0.3 * df['has_collections']
    approval_score += 0.5 * df['filing_consistency']
    approval_score += 0.3 * df['has_direct_deposit']
    approval_score -= 0.5 * df['advance_to_refund_ratio']
    
    # Approval probability
    prob_approve = 1 / (1 + np.exp(-approval_score))
    
    # Sample approval
    was_approved = np.random.binomial(1, prob_approve)
    
    # Observed default: only for approved
    observed_default = np.where(was_approved == 1, df['default_flag'], np.nan)
    
    return pd.DataFrame({
        'was_approved': was_approved,
        'observed_default': observed_default
    })

def generate_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate derived features."""
    # refund_per_dependent
    refund_per_dependent = df['expected_refund_amount'] / np.maximum(df['num_dependents'], 1)
    
    # cashflow_to_advance_ratio
    cashflow_to_advance_ratio = df['net_monthly_cashflow'] / np.maximum(df['requested_advance_amount'], 1)
    
    # credit_score_bin
    bins = [0, 579, 669, 739, 799, 850]
    labels = ['very_poor', 'poor', 'fair_low', 'fair_high', 'good']
    credit_score_bin = pd.cut(df['credit_score'], bins=bins, labels=labels, right=False)
    
    # debt_to_income
    debt_to_income = df['total_outstanding_debt'] / np.maximum(df['annual_gross_income'], 1)
    
    return pd.DataFrame({
        'refund_per_dependent': refund_per_dependent,
        'cashflow_to_advance_ratio': cashflow_to_advance_ratio,
        'credit_score_bin': credit_score_bin,
        'debt_to_income': debt_to_income
    })

def generate_synthetic_data(n_records: int = 50000) -> pd.DataFrame:
    """Generate complete synthetic dataset."""
    print(f"Generating {n_records} synthetic tax refund advance records...")
    
    # Generate each category
    demo_df = generate_applicant_demographics(n_records)
    tax_df = generate_tax_characteristics(n_records)
    credit_df = generate_credit_bureau(n_records)
    cash_df = generate_cash_flow(n_records, tax_df['annual_gross_income'].values, tax_df['income_type'].values)
    usage_df = generate_historical_usage(n_records)
    loan_df = generate_loan_request(n_records, tax_df['expected_refund_amount'].values)
    
    # Combine all features
    df = pd.concat([demo_df, tax_df, credit_df, cash_df, usage_df, loan_df], axis=1)
    
    # Generate target
    target_df = generate_target_variable(n_records, df)
    df = pd.concat([df, target_df], axis=1)
    
    # Generate selection bias
    bias_df = generate_selection_bias(n_records, df)
    df = pd.concat([df, bias_df], axis=1)
    
    # Generate derived features
    derived_df = generate_derived_features(df)
    df = pd.concat([df, derived_df], axis=1)
    
    return df

def save_synthetic_data(df: pd.DataFrame, output_path: str = 'data/synthetic_tax_data.csv'):
    """Save synthetic data to CSV."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} records to {output_path}")

if __name__ == "__main__":
    df = generate_synthetic_data(50000)
    save_synthetic_data(df)
    
    # Print summary stats
    print("\nDataset Summary:")
    print(f"Total records: {len(df)}")
    print(f"Approval rate: {df['was_approved'].mean():.1%}")
    print(f"Overall default rate: {df['default_flag'].mean():.1%}")
    print(f"Approved default rate: {df.loc[df['was_approved']==1, 'observed_default'].mean():.1%}")
    print(f"Features: {len(df.columns)}")
    print(f"Missing values: {df.isnull().sum().sum()}")