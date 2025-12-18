import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
warnings.filterwarnings('ignore')


def adf_test(series: pd.Series) -> Dict[str, Any]:
    series_clean = series.dropna()
    
    if len(series_clean) < 20:
        return {
            'test_statistic': None,
            'p_value': None,
            'critical_values': {},
            'is_stationary': None,
            'interpretation': "Insufficient data for ADF test (need at least 20 observations)"
        }
    
    try:
        result = adfuller(series_clean, autolag='AIC')
        
        p_value = result[1]
        is_stationary = p_value < 0.05
        
        if p_value < 0.01:
            interpretation = "Strong evidence against unit root - Series is STATIONARY (p < 0.01)"
        elif p_value < 0.05:
            interpretation = "Evidence against unit root - Series is STATIONARY (p < 0.05)"
        elif p_value < 0.10:
            interpretation = "Weak evidence - Series may be NON-STATIONARY (0.05 < p < 0.10)"
        else:
            interpretation = "No evidence against unit root - Series is NON-STATIONARY (p >= 0.10)"
        
        return {
            'test_statistic': result[0],
            'p_value': p_value,
            'lags_used': result[2],
            'n_observations': result[3],
            'critical_values': result[4],
            'is_stationary': is_stationary,
            'interpretation': interpretation
        }
    except Exception as e:
        return {
            'test_statistic': None,
            'p_value': None,
            'critical_values': {},
            'is_stationary': None,
            'interpretation': f"ADF test failed: {str(e)}"
        }


def compute_acf_pacf(series: pd.Series, nlags: int = 40) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    series_clean = series.dropna()
    
    nlags = min(nlags, len(series_clean) // 2 - 1)
    nlags = max(nlags, 1)
    
    try:
        acf_values = acf(series_clean, nlags=nlags, fft=True)
        pacf_values = pacf(series_clean, nlags=nlags, method='ywm')
        lags = np.arange(nlags + 1)
        
        return acf_values, pacf_values, lags
    except Exception as e:
        print(f"Error computing ACF/PACF: {e}")
        return np.array([1.0]), np.array([1.0]), np.array([0])


def plot_acf_pacf(series: pd.Series, nlags: int = 40) -> Tuple[plt.Figure, plt.Figure]:
    series_clean = series.dropna()
    nlags = min(nlags, len(series_clean) // 2 - 1)
    nlags = max(nlags, 1)
    
    fig_acf, ax_acf = plt.subplots(figsize=(10, 4))
    plot_acf(series_clean, lags=nlags, ax=ax_acf, alpha=0.05)
    ax_acf.set_title('Autocorrelation Function (ACF)', fontsize=12, fontweight='bold')
    ax_acf.set_xlabel('Lag')
    ax_acf.set_ylabel('ACF')
    fig_acf.tight_layout()
    
    fig_pacf, ax_pacf = plt.subplots(figsize=(10, 4))
    plot_pacf(series_clean, lags=nlags, ax=ax_pacf, alpha=0.05, method='ywm')
    ax_pacf.set_title('Partial Autocorrelation Function (PACF)', fontsize=12, fontweight='bold')
    ax_pacf.set_xlabel('Lag')
    ax_pacf.set_ylabel('PACF')
    fig_pacf.tight_layout()
    
    return fig_acf, fig_pacf


def calculate_volatility(series: pd.Series, window: int = 30) -> pd.Series:
    series_clean = series.fillna(0)
    rolling_std = series_clean.rolling(window=window, min_periods=1).std()
    return rolling_std


def calculate_statistics(series: pd.Series) -> Dict[str, float]:
    series_clean = series.dropna()
    
    return {
        'mean': series_clean.mean(),
        'median': series_clean.median(),
        'std': series_clean.std(),
        'min': series_clean.min(),
        'max': series_clean.max(),
        'skewness': series_clean.skew(),
        'kurtosis': series_clean.kurtosis(),
        'zero_percentage': (series_clean == 0).sum() / len(series_clean) * 100,
        'cv': series_clean.std() / series_clean.mean() if series_clean.mean() != 0 else np.inf,
        'count': len(series_clean)
    }


def detect_seasonality(series: pd.Series) -> Dict[str, Any]:
    series_clean = series.dropna()
    
    if len(series_clean) < 14:
        return {'has_weekly': False, 'has_monthly': False, 'message': 'Insufficient data'}
    
    try:
        acf_values = acf(series_clean, nlags=min(35, len(series_clean)//2), fft=True)
        
        has_weekly = False
        has_monthly = False
        
        if len(acf_values) > 7:
            has_weekly = abs(acf_values[7]) > 0.2
        
        if len(acf_values) > 30:
            has_monthly = abs(acf_values[30]) > 0.15
        
        return {
            'has_weekly': has_weekly,
            'has_monthly': has_monthly,
            'acf_lag7': acf_values[7] if len(acf_values) > 7 else None,
            'acf_lag30': acf_values[30] if len(acf_values) > 30 else None
        }
    except Exception as e:
        return {'has_weekly': False, 'has_monthly': False, 'error': str(e)}


if __name__ == "__main__":
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=365, freq='D')
    sales = np.random.poisson(5, 365) + np.random.choice([0, 0, 0, 1], 365)
    ts = pd.Series(sales, index=dates)
    
    print("=== ADF Test ===")
    adf_result = adf_test(ts)
    for k, v in adf_result.items():
        print(f"{k}: {v}")
    
    print("\n=== Statistics ===")
    stats = calculate_statistics(ts)
    for k, v in stats.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
    
    print("\n=== Seasonality ===")
    seasonality = detect_seasonality(ts)
    print(seasonality)
    
    print("\n=== Volatility (last 10) ===")
    vol = calculate_volatility(ts)
    print(vol.tail(10))
