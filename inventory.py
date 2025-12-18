import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from scipy import stats


def calculate_z_score(current_stock: float, forecast: float, volatility: float) -> float:
    if volatility == 0 or np.isnan(volatility):
        volatility = 1.0
    
    z_score = (current_stock - forecast) / volatility
    return z_score


def calculate_stockout_probability(z_score: float) -> float:
    prob = 1 - stats.norm.cdf(z_score)
    return min(max(prob, 0), 1) * 100


def calculate_safety_stock(
    forecast_error_std: float,
    lead_time: int,
    service_level: float = 0.95
) -> float:
    z_value = stats.norm.ppf(service_level)
    
    safety_stock = z_value * forecast_error_std * np.sqrt(lead_time)
    
    return max(0, safety_stock)


def calculate_reorder_point(
    average_demand: float,
    lead_time: int,
    safety_stock: float
) -> float:
    reorder_point = (average_demand * lead_time) + safety_stock
    return max(0, reorder_point)


def calculate_reorder_quantity(
    forecast_demand: float,
    current_stock: float,
    safety_stock: float,
    lead_time: int
) -> float:
    required_stock = forecast_demand + safety_stock
    
    reorder_qty = max(0, required_stock - current_stock)
    
    return np.ceil(reorder_qty)


def inventory_analysis(
    sales_history: pd.Series,
    forecast: np.ndarray,
    current_stock: float,
    lead_time: int = 7,
    service_level: float = 0.95
) -> Dict[str, Any]:
    sales_clean = sales_history.dropna()
    
    average_demand = sales_clean.mean()
    demand_std = sales_clean.std()
    
    volatility = sales_clean.rolling(window=30, min_periods=1).std().iloc[-1]
    if np.isnan(volatility) or volatility == 0:
        volatility = demand_std
    
    forecast_mean = np.mean(forecast) if len(forecast) > 0 else average_demand
    forecast_total = np.sum(forecast[:lead_time]) if len(forecast) >= lead_time else forecast_mean * lead_time
    
    forecast_error_std = demand_std * 0.3
    
    safety_stock = calculate_safety_stock(forecast_error_std, lead_time, service_level)
    
    reorder_point = calculate_reorder_point(average_demand, lead_time, safety_stock)
    
    z_score = calculate_z_score(current_stock, forecast_total, volatility * np.sqrt(lead_time))
    
    stockout_prob = calculate_stockout_probability(z_score)
    
    reorder_qty = calculate_reorder_quantity(forecast_total, current_stock, safety_stock, lead_time)
    
    if stockout_prob > 80:
        risk_level = "CRITICAL"
        risk_color = "red"
    elif stockout_prob > 50:
        risk_level = "HIGH"
        risk_color = "orange"
    elif stockout_prob > 20:
        risk_level = "MODERATE"
        risk_color = "yellow"
    else:
        risk_level = "LOW"
        risk_color = "green"
    
    days_of_stock = current_stock / average_demand if average_demand > 0 else np.inf
    
    return {
        'current_stock': current_stock,
        'average_daily_demand': round(average_demand, 2),
        'demand_volatility': round(volatility, 2),
        'forecast_demand_lead_time': round(forecast_total, 2),
        'safety_stock': round(safety_stock, 2),
        'reorder_point': round(reorder_point, 2),
        'reorder_quantity': round(reorder_qty, 0),
        'z_score': round(z_score, 2),
        'stockout_probability': round(stockout_prob, 1),
        'risk_level': risk_level,
        'risk_color': risk_color,
        'days_of_stock': round(days_of_stock, 1),
        'service_level': service_level,
        'lead_time': lead_time
    }


def simulate_inventory(
    sales_history: pd.Series,
    forecast: np.ndarray,
    initial_stock: float,
    reorder_point: float,
    reorder_quantity: float,
    lead_time: int,
    simulation_days: int = 28
) -> pd.DataFrame:
    stock_levels = []
    orders = []
    stockouts = []
    
    current_stock = initial_stock
    pending_orders = []
    
    demand = forecast[:simulation_days] if len(forecast) >= simulation_days else \
             np.concatenate([forecast, np.full(simulation_days - len(forecast), np.mean(forecast))])
    
    for day in range(simulation_days):
        new_orders = [order for order in pending_orders if order['arrival_day'] == day]
        for order in new_orders:
            current_stock += order['quantity']
        pending_orders = [order for order in pending_orders if order['arrival_day'] > day]
        
        daily_demand = max(0, demand[day])
        
        if current_stock >= daily_demand:
            current_stock -= daily_demand
            stockout = 0
        else:
            stockout = daily_demand - current_stock
            current_stock = 0
        
        if current_stock <= reorder_point and not pending_orders:
            pending_orders.append({
                'quantity': reorder_quantity,
                'arrival_day': day + lead_time
            })
            orders.append(day)
        
        stock_levels.append(current_stock)
        stockouts.append(stockout)
    
    results = pd.DataFrame({
        'day': range(simulation_days),
        'stock_level': stock_levels,
        'demand': demand[:simulation_days],
        'stockout': stockouts
    })
    
    results['order_placed'] = results['day'].isin(orders)
    
    return results


def get_service_level_z(service_level: float) -> float:
    return stats.norm.ppf(service_level)


SERVICE_LEVELS = {
    0.90: 1.28,
    0.95: 1.645,
    0.97: 1.88,
    0.99: 2.33
}


if __name__ == "__main__":
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=365, freq='D')
    sales = np.random.poisson(10, 365) * np.random.choice([0, 1], 365, p=[0.2, 0.8])
    sales_series = pd.Series(sales, index=dates)
    
    forecast = np.random.poisson(10, 28)
    
    results = inventory_analysis(
        sales_history=sales_series,
        forecast=forecast,
        current_stock=50,
        lead_time=7,
        service_level=0.95
    )
    
    print("=== Inventory Analysis ===")
    for k, v in results.items():
        print(f"{k}: {v}")
    
    print("\n=== Simulation ===")
    sim = simulate_inventory(
        sales_history=sales_series,
        forecast=forecast,
        initial_stock=50,
        reorder_point=results['reorder_point'],
        reorder_quantity=results['reorder_quantity'],
        lead_time=7
    )
    print(sim.head(14))
