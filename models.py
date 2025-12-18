import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, Optional
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')


def create_lag_features(df: pd.DataFrame, target_col: str = 'sales', lags: list = [7, 14, 28]) -> pd.DataFrame:
    df = df.copy()
    
    for lag in lags:
        df[f'lag_{lag}'] = df[target_col].shift(lag)
    
    for window in [7, 14, 28]:
        df[f'rolling_mean_{window}'] = df[target_col].shift(1).rolling(window=window, min_periods=1).mean()
        df[f'rolling_std_{window}'] = df[target_col].shift(1).rolling(window=window, min_periods=1).std()
    
    df['days_since_last_sale'] = 0
    last_sale_day = 0
    for i in range(len(df)):
        if i > 0:
            if df[target_col].iloc[i-1] > 0:
                last_sale_day = 0
            else:
                last_sale_day += 1
        df.iloc[i, df.columns.get_loc('days_since_last_sale')] = last_sale_day
    
    if 'wday' in df.columns:
        df['day_of_week'] = df['wday']
    elif isinstance(df.index, pd.DatetimeIndex):
        df['day_of_week'] = df.index.dayofweek
    else:
        df['day_of_week'] = 0
    
    if 'month' not in df.columns:
        if isinstance(df.index, pd.DatetimeIndex):
            df['month'] = df.index.month
        else:
            df['month'] = 1
    
    return df


def train_arima(series: pd.Series, forecast_horizon: int = 28) -> Tuple[np.ndarray, Dict[str, float], Any]:
    series_clean = series.dropna().astype(float)
    
    if len(series_clean) < 50:
        mean_val = series_clean.mean()
        forecast = np.full(forecast_horizon, mean_val)
        return forecast, {'rmse': np.nan, 'mae': np.nan, 'model': 'fallback_mean'}, None
    
    train = series_clean[:-forecast_horizon]
    test = series_clean[-forecast_horizon:]
    
    try:
        from pmdarima import auto_arima
        
        model = auto_arima(
            train,
            start_p=0, start_q=0,
            max_p=3, max_q=3,
            m=7,
            start_P=0, start_Q=0,
            max_P=2, max_Q=2,
            seasonal=True,
            d=None,
            D=None,
            trace=False,
            error_action='ignore',
            suppress_warnings=True,
            stepwise=True,
            n_fits=20
        )
        
        forecast = model.predict(n_periods=forecast_horizon)
        
        rmse = np.sqrt(mean_squared_error(test, forecast))
        mae = mean_absolute_error(test, forecast)
        
        metrics = {
            'rmse': rmse,
            'mae': mae,
            'model': f'ARIMA{model.order}x{model.seasonal_order}',
            'aic': model.aic()
        }
        
        return forecast, metrics, model
        
    except ImportError:
        from statsmodels.tsa.arima.model import ARIMA
        
        try:
            model = ARIMA(train, order=(1, 1, 1))
            fitted = model.fit()
            forecast = fitted.forecast(steps=forecast_horizon)
            
            rmse = np.sqrt(mean_squared_error(test, forecast))
            mae = mean_absolute_error(test, forecast)
            
            metrics = {
                'rmse': rmse,
                'mae': mae,
                'model': 'ARIMA(1,1,1)',
                'aic': fitted.aic
            }
            
            return forecast, metrics, fitted
            
        except Exception as e:
            print(f"ARIMA fitting failed: {e}")
            mean_val = train.mean()
            forecast = np.full(forecast_horizon, mean_val)
            return forecast, {'rmse': np.nan, 'mae': np.nan, 'model': 'fallback_mean', 'error': str(e)}, None


def train_xgboost(df: pd.DataFrame, target_col: str = 'sales', forecast_horizon: int = 28) -> Tuple[np.ndarray, Dict[str, float], Any]:
    try:
        import xgboost as xgb
    except ImportError:
        print("XGBoost not installed, using fallback")
        mean_val = df[target_col].mean()
        forecast = np.full(forecast_horizon, mean_val)
        return forecast, {'rmse': np.nan, 'mae': np.nan, 'model': 'fallback_mean'}, None
    
    df_features = create_lag_features(df, target_col)
    
    feature_cols = [c for c in df_features.columns if c.startswith(('lag_', 'rolling_', 'days_since'))]
    feature_cols += ['day_of_week', 'month']
    feature_cols = [c for c in feature_cols if c in df_features.columns]
    
    df_clean = df_features.dropna(subset=feature_cols + [target_col])
    
    if len(df_clean) < forecast_horizon + 10:
        mean_val = df[target_col].mean()
        forecast = np.full(forecast_horizon, mean_val)
        return forecast, {'rmse': np.nan, 'mae': np.nan, 'model': 'insufficient_data'}, None
    
    train = df_clean[:-forecast_horizon]
    test = df_clean[-forecast_horizon:]
    
    X_train = train[feature_cols]
    y_train = train[target_col]
    X_test = test[feature_cols]
    y_test = test[target_col]
    
    model = xgb.XGBRegressor(
        objective='reg:tweedie',
        tweedie_variance_power=1.5,
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0
    )
    
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    forecast = model.predict(X_test)
    forecast = np.maximum(forecast, 0)
    
    rmse = np.sqrt(mean_squared_error(y_test, forecast))
    mae = mean_absolute_error(y_test, forecast)
    
    metrics = {
        'rmse': rmse,
        'mae': mae,
        'model': 'XGBoost (Tweedie)',
        'n_features': len(feature_cols),
        'feature_importance': dict(zip(feature_cols, model.feature_importances_))
    }
    
    return forecast, metrics, model


def compare_models(series: pd.Series, df: Optional[pd.DataFrame] = None, forecast_horizon: int = 28) -> Dict[str, Any]:
    if df is None:
        df = pd.DataFrame({'sales': series.values}, index=series.index)
        df = df.reset_index()
        df.columns = ['date', 'sales']
        df['wday'] = pd.to_datetime(df['date']).dt.dayofweek
        df['month'] = pd.to_datetime(df['date']).dt.month
    
    arima_forecast, arima_metrics, arima_model = train_arima(series, forecast_horizon)
    
    xgb_forecast, xgb_metrics, xgb_model = train_xgboost(df, forecast_horizon=forecast_horizon)
    
    actual = series[-forecast_horizon:].values
    
    return {
        'arima': {
            'forecast': arima_forecast,
            'metrics': arima_metrics,
            'model': arima_model
        },
        'xgboost': {
            'forecast': xgb_forecast,
            'metrics': xgb_metrics,
            'model': xgb_model
        },
        'actual': actual,
        'dates': series.index[-forecast_horizon:],
        'winner': 'ARIMA' if arima_metrics.get('mae', np.inf) < xgb_metrics.get('mae', np.inf) else 'XGBoost'
    }


def forecast_future(series: pd.Series, df: pd.DataFrame, horizon: int = 28, model_type: str = 'xgboost') -> np.ndarray:
    if model_type == 'arima':
        try:
            from pmdarima import auto_arima
            model = auto_arima(series, seasonal=True, m=7, suppress_warnings=True, stepwise=True)
            return model.predict(n_periods=horizon)
        except:
            return np.full(horizon, series.mean())
    else:
        try:
            import xgboost as xgb
            df_features = create_lag_features(df.copy())
            feature_cols = [c for c in df_features.columns if c.startswith(('lag_', 'rolling_', 'days_since'))]
            feature_cols += ['day_of_week', 'month']
            feature_cols = [c for c in feature_cols if c in df_features.columns]
            
            df_clean = df_features.dropna(subset=feature_cols)
            
            X = df_clean[feature_cols]
            y = df_clean['sales']
            
            model = xgb.XGBRegressor(objective='reg:tweedie', n_estimators=100, verbosity=0)
            model.fit(X, y)
            
            forecasts = []
            last_row = df_clean[feature_cols].iloc[-1:].copy()
            
            for _ in range(horizon):
                pred = model.predict(last_row)[0]
                pred = max(0, pred)
                forecasts.append(pred)
            
            return np.array(forecasts)
        except Exception as e:
            print(f"Forecast error: {e}")
            return np.full(horizon, series.mean())


if __name__ == "__main__":
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=365, freq='D')
    
    base = 10
    trend = np.linspace(0, 5, 365)
    seasonal = 3 * np.sin(2 * np.pi * np.arange(365) / 7)
    noise = np.random.normal(0, 2, 365)
    zeros = np.random.choice([0, 1], 365, p=[0.3, 0.7])
    
    sales = (base + trend + seasonal + noise) * zeros
    sales = np.maximum(sales, 0).astype(int)
    
    ts = pd.Series(sales, index=dates)
    df = pd.DataFrame({'date': dates, 'sales': sales, 'wday': dates.dayofweek, 'month': dates.month})
    
    print("=== Model Comparison ===")
    results = compare_models(ts, df, forecast_horizon=28)
    
    print(f"\nARIMA Metrics: {results['arima']['metrics']}")
    print(f"XGBoost Metrics: {results['xgboost']['metrics']}")
    print(f"\nWinner: {results['winner']}")
