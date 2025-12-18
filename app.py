import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from data_loader import (
    load_data, load_sku_timeseries, get_categories, get_skus, 
    check_data_available, set_debug_mode
)
from stats_engine import (
    adf_test, compute_acf_pacf, calculate_volatility, 
    calculate_statistics, detect_seasonality
)
from models import compare_models, train_arima, train_xgboost, create_lag_features
from inventory import inventory_analysis, simulate_inventory

st.set_page_config(
    page_title="M5 Demand Forecasting Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A5F;
        text-align: center;
        margin-bottom: 1rem;
        font-family: 'Segoe UI', sans-serif;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #5A6C7D;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .warning-critical {
        background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
        background-color: #f0f2f6;
        border-radius: 8px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=3600)
def load_cached_data(sku_id: str):
    return load_sku_timeseries(sku_id)


@st.cache_data(ttl=3600)
def get_cached_categories():
    return get_categories()


@st.cache_data(ttl=3600)
def get_cached_skus(category: str, limit: int):
    return get_skus(category=category, limit=limit)


st.markdown('<h1 class="main-header">📊 M5 Demand Forecasting System</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Syllabus-Aligned Zero-Inflated Demand Forecasting | ARIMA vs XGBoost</p>', unsafe_allow_html=True)

with st.sidebar:
    st.image("https://images.unsplash.com/photo-1460925895917-afdab827c52f?w=300&h=150&fit=crop", use_container_width=True)
    
    st.markdown("### ⚙️ Configuration")
    
    data_available = check_data_available()
    
    debug_mode = st.checkbox(
        "🔧 Debug Mode (Synthetic Data)", 
        value=not data_available,
        help="Enable to use synthetic data for testing"
    )
    set_debug_mode(debug_mode)
    
    if debug_mode:
        st.info("📝 Using synthetic data for demo")
    elif data_available:
        st.success("✅ M5 Dataset detected")
    else:
        st.warning("⚠️ M5 files not found, using synthetic data")
    
    st.markdown("---")
    st.markdown("### 📦 Product Selection")
    
    categories = get_cached_categories()
    selected_category = st.selectbox(
        "Category",
        options=categories,
        index=0
    )
    
    skus = get_cached_skus(selected_category, limit=500)
    selected_sku = st.selectbox(
        "SKU (Item ID)",
        options=skus[:100],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### 🚚 Inventory Parameters")
    
    lead_time = st.slider(
        "Lead Time (days)",
        min_value=1,
        max_value=30,
        value=7,
        help="Time between placing an order and receiving it"
    )
    
    service_level = st.slider(
        "Service Level (%)",
        min_value=80,
        max_value=99,
        value=95,
        help="Desired probability of not having a stockout"
    ) / 100.0
    
    current_stock = st.number_input(
        "Current Stock (units)",
        min_value=0,
        max_value=10000,
        value=100,
        step=10
    )
    
    st.markdown("---")
    st.markdown("### 📈 Forecast Settings")
    
    forecast_horizon = st.slider(
        "Forecast Horizon (days)",
        min_value=7,
        max_value=56,
        value=28
    )

with st.spinner("Loading data..."):
    try:
        ts_data = load_cached_data(selected_sku)
        if ts_data.empty:
            st.error("No data found for selected SKU. Please select another.")
            st.stop()
        
        sales_series = ts_data['sales'] if isinstance(ts_data, pd.DataFrame) else ts_data
        
        df_full = load_data(sku_id=selected_sku)
        if 'date' not in df_full.columns and isinstance(df_full.index, pd.DatetimeIndex):
            df_full = df_full.reset_index()
            df_full.columns = ['date'] + list(df_full.columns[1:])
        
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()

tab1, tab2, tab3 = st.tabs([
    "📊 Statistical Profiling", 
    "🔮 Forecast Studio", 
    "🏭 Inventory War Room"
])

with tab1:
    st.markdown("## Statistical Analysis")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Historical Sales")
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Scatter(
            x=sales_series.index,
            y=sales_series.values,
            mode='lines',
            name='Daily Sales',
            line=dict(color='#667eea', width=1.5),
            fill='tozeroy',
            fillcolor='rgba(102, 126, 234, 0.2)'
        ))
        
        volatility = calculate_volatility(sales_series, window=30)
        fig_hist.add_trace(go.Scatter(
            x=sales_series.index,
            y=volatility.values,
            mode='lines',
            name='30-Day Volatility',
            line=dict(color='#ff6b6b', width=2, dash='dot'),
            yaxis='y2'
        ))
        
        fig_hist.update_layout(
            title=f'Sales History: {selected_sku}',
            xaxis_title='Date',
            yaxis_title='Sales (units)',
            yaxis2=dict(
                title='Volatility',
                overlaying='y',
                side='right',
                showgrid=False
            ),
            height=400,
            template='plotly_white',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
            hovermode='x unified'
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with col2:
        st.markdown("### Key Statistics")
        stats = calculate_statistics(sales_series)
        
        st.metric("Mean Daily Sales", f"{stats['mean']:.2f}")
        st.metric("Std Deviation", f"{stats['std']:.2f}")
        st.metric("Zero Sales Days", f"{stats['zero_percentage']:.1f}%")
        st.metric("Coefficient of Variation", f"{stats['cv']:.2f}")
        
        seasonality = detect_seasonality(sales_series)
        st.markdown("### Seasonality Detection")
        st.write(f"Weekly Pattern: {'✅ Yes' if seasonality.get('has_weekly') else '❌ No'}")
        st.write(f"Monthly Pattern: {'✅ Yes' if seasonality.get('has_monthly') else '❌ No'}")
    
    st.markdown("---")
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown("### ADF Stationarity Test")
        adf_result = adf_test(sales_series)
        
        if adf_result['p_value'] is not None:
            p_color = "green" if adf_result['is_stationary'] else "red"
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); 
                        padding: 1.5rem; border-radius: 12px; border-left: 5px solid {p_color};'>
                <h4>Test Results</h4>
                <p><strong>Test Statistic:</strong> {adf_result['test_statistic']:.4f}</p>
                <p><strong>P-Value:</strong> <span style='color: {p_color}; font-weight: bold;'>{adf_result['p_value']:.4f}</span></p>
                <p><strong>Lags Used:</strong> {adf_result['lags_used']}</p>
                <p><strong>Interpretation:</strong> {adf_result['interpretation']}</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("#### Critical Values")
            for key, value in adf_result['critical_values'].items():
                st.write(f"{key}: {value:.4f}")
        else:
            st.warning(adf_result['interpretation'])
    
    with col4:
        st.markdown("### ACF / PACF Analysis")
        
        acf_values, pacf_values, lags = compute_acf_pacf(sales_series, nlags=min(40, len(sales_series)//3))
        
        fig_acf_pacf = make_subplots(rows=2, cols=1, subplot_titles=('ACF', 'PACF'), vertical_spacing=0.15)
        
        conf_int = 1.96 / np.sqrt(len(sales_series))
        
        fig_acf_pacf.add_trace(go.Bar(x=lags, y=acf_values, name='ACF', marker_color='#667eea'), row=1, col=1)
        fig_acf_pacf.add_hline(y=conf_int, line_dash="dash", line_color="red", row=1, col=1)
        fig_acf_pacf.add_hline(y=-conf_int, line_dash="dash", line_color="red", row=1, col=1)
        
        fig_acf_pacf.add_trace(go.Bar(x=lags, y=pacf_values, name='PACF', marker_color='#764ba2'), row=2, col=1)
        fig_acf_pacf.add_hline(y=conf_int, line_dash="dash", line_color="red", row=2, col=1)
        fig_acf_pacf.add_hline(y=-conf_int, line_dash="dash", line_color="red", row=2, col=1)
        
        fig_acf_pacf.update_layout(
            height=500, 
            showlegend=False, 
            template='plotly_white',
            title_text="Autocorrelation Analysis"
        )
        st.plotly_chart(fig_acf_pacf, use_container_width=True)

with tab2:
    st.markdown("## Forecast Comparison: ARIMA vs XGBoost")
    
    with st.spinner("Training models... This may take a moment."):
        try:
            if 'wday' not in df_full.columns:
                if 'date' in df_full.columns:
                    df_full['wday'] = pd.to_datetime(df_full['date']).dt.dayofweek
                    df_full['month'] = pd.to_datetime(df_full['date']).dt.month
            
            results = compare_models(sales_series, df_full, forecast_horizon=forecast_horizon)
            
            arima_forecast = results['arima']['forecast']
            xgb_forecast = results['xgboost']['forecast']
            actual = results['actual']
            forecast_dates = results['dates']
            
        except Exception as e:
            st.error(f"Error during model training: {e}")
            st.stop()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        arima_mae = results['arima']['metrics'].get('mae', np.nan)
        st.metric(
            "ARIMA MAE", 
            f"{arima_mae:.2f}" if not np.isnan(arima_mae) else "N/A",
            delta=None
        )
        st.caption(f"Model: {results['arima']['metrics'].get('model', 'Unknown')}")
    
    with col2:
        xgb_mae = results['xgboost']['metrics'].get('mae', np.nan)
        st.metric(
            "XGBoost MAE", 
            f"{xgb_mae:.2f}" if not np.isnan(xgb_mae) else "N/A",
            delta=None
        )
        st.caption(f"Model: {results['xgboost']['metrics'].get('model', 'Unknown')}")
    
    with col3:
        winner = results['winner']
        st.metric("🏆 Winner", winner)
        improvement = abs(arima_mae - xgb_mae) / max(arima_mae, xgb_mae) * 100 if not np.isnan(arima_mae) and not np.isnan(xgb_mae) else 0
        st.caption(f"Improvement: {improvement:.1f}%")
    
    st.markdown("---")
    
    fig_forecast = go.Figure()
    
    train_end_idx = len(sales_series) - forecast_horizon
    fig_forecast.add_trace(go.Scatter(
        x=sales_series.index[:train_end_idx],
        y=sales_series.values[:train_end_idx],
        mode='lines',
        name='Historical (Training)',
        line=dict(color='#5a6c7d', width=1.5)
    ))
    
    fig_forecast.add_trace(go.Scatter(
        x=forecast_dates,
        y=actual,
        mode='lines+markers',
        name='Actual (Test)',
        line=dict(color='#333', width=2),
        marker=dict(size=6)
    ))
    
    fig_forecast.add_trace(go.Scatter(
        x=forecast_dates,
        y=arima_forecast,
        mode='lines+markers',
        name='ARIMA Forecast',
        line=dict(color='#ff6b6b', width=2, dash='dash'),
        marker=dict(size=5, symbol='diamond')
    ))
    
    fig_forecast.add_trace(go.Scatter(
        x=forecast_dates,
        y=xgb_forecast,
        mode='lines+markers',
        name='XGBoost Forecast',
        line=dict(color='#51cf66', width=2, dash='dash'),
        marker=dict(size=5, symbol='square')
    ))
    
    fig_forecast.update_layout(
        title=f'{forecast_horizon}-Day Forecast Comparison',
        xaxis_title='Date',
        yaxis_title='Sales (units)',
        height=500,
        template='plotly_white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        hovermode='x unified'
    )
    
    st.plotly_chart(fig_forecast, use_container_width=True)
    
    st.markdown("### Detailed Metrics")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### ARIMA Performance")
        arima_metrics = results['arima']['metrics']
        for k, v in arima_metrics.items():
            if k != 'feature_importance':
                st.write(f"**{k}:** {v:.4f}" if isinstance(v, float) else f"**{k}:** {v}")
    
    with col2:
        st.markdown("#### XGBoost Performance")
        xgb_metrics = results['xgboost']['metrics']
        for k, v in xgb_metrics.items():
            if k != 'feature_importance':
                st.write(f"**{k}:** {v:.4f}" if isinstance(v, float) else f"**{k}:** {v}")
        
        if 'feature_importance' in xgb_metrics:
            st.markdown("**Top Features:**")
            fi = xgb_metrics['feature_importance']
            sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:5]
            for feat, imp in sorted_fi:
                st.write(f"• {feat}: {imp:.3f}")

with tab3:
    st.markdown("## Inventory War Room")
    
    best_forecast = xgb_forecast if results['winner'] == 'XGBoost' else arima_forecast
    
    inv_analysis = inventory_analysis(
        sales_history=sales_series,
        forecast=best_forecast,
        current_stock=current_stock,
        lead_time=lead_time,
        service_level=service_level
    )
    
    if inv_analysis['stockout_probability'] > 80:
        st.markdown("""
        <div class="warning-critical">
            ⚠️ STOCKOUT IMMINENT ⚠️<br>
            <span style="font-size: 3rem;">🚨</span><br>
            Probability: {:.1f}%<br>
            <small>Immediate action required!</small>
        </div>
        """.format(inv_analysis['stockout_probability']), unsafe_allow_html=True)
        st.markdown("")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "📦 Reorder Quantity",
            f"{inv_analysis['reorder_quantity']:.0f} units",
            help="Recommended quantity to order now"
        )
    
    with col2:
        st.metric(
            "🎯 Reorder Point",
            f"{inv_analysis['reorder_point']:.0f} units",
            help="Stock level at which to trigger reorder"
        )
    
    with col3:
        st.metric(
            "🛡️ Safety Stock",
            f"{inv_analysis['safety_stock']:.0f} units",
            help="Buffer stock for demand variability"
        )
    
    with col4:
        risk_colors = {'CRITICAL': '🔴', 'HIGH': '🟠', 'MODERATE': '🟡', 'LOW': '🟢'}
        st.metric(
            "Risk Level",
            f"{risk_colors.get(inv_analysis['risk_level'], '⚪')} {inv_analysis['risk_level']}",
            delta=f"{inv_analysis['stockout_probability']:.1f}% stockout prob"
        )
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Inventory Status Dashboard")
        
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=current_stock,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Current Stock Level", 'font': {'size': 20}},
            delta={'reference': inv_analysis['reorder_point'], 'increasing': {'color': "green"}},
            gauge={
                'axis': {'range': [None, max(current_stock * 2, inv_analysis['reorder_point'] * 2)]},
                'bar': {'color': "#667eea"},
                'steps': [
                    {'range': [0, inv_analysis['safety_stock']], 'color': "#ff6b6b"},
                    {'range': [inv_analysis['safety_stock'], inv_analysis['reorder_point']], 'color': "#ffd93d"},
                    {'range': [inv_analysis['reorder_point'], max(current_stock * 2, inv_analysis['reorder_point'] * 2)], 'color': "#6bcb77"}
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': inv_analysis['reorder_point']
                }
            }
        ))
        fig_gauge.update_layout(height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        st.markdown("### Key Metrics")
        metrics_df = pd.DataFrame({
            'Metric': [
                'Current Stock',
                'Avg Daily Demand',
                'Demand Volatility',
                f'Forecast ({lead_time} days)',
                'Days of Stock',
                'Z-Score'
            ],
            'Value': [
                f"{inv_analysis['current_stock']:.0f}",
                f"{inv_analysis['average_daily_demand']:.2f}",
                f"{inv_analysis['demand_volatility']:.2f}",
                f"{inv_analysis['forecast_demand_lead_time']:.0f}",
                f"{inv_analysis['days_of_stock']:.1f}",
                f"{inv_analysis['z_score']:.2f}"
            ]
        })
        st.table(metrics_df)
    
    with col2:
        st.markdown("### 28-Day Inventory Simulation")
        
        sim_results = simulate_inventory(
            sales_history=sales_series,
            forecast=best_forecast,
            initial_stock=current_stock,
            reorder_point=inv_analysis['reorder_point'],
            reorder_quantity=inv_analysis['reorder_quantity'],
            lead_time=lead_time
        )
        
        fig_sim = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig_sim.add_trace(
            go.Scatter(
                x=sim_results['day'],
                y=sim_results['stock_level'],
                mode='lines+markers',
                name='Stock Level',
                line=dict(color='#667eea', width=2),
                fill='tozeroy',
                fillcolor='rgba(102, 126, 234, 0.2)'
            ),
            secondary_y=False
        )
        
        fig_sim.add_trace(
            go.Bar(
                x=sim_results['day'],
                y=sim_results['demand'],
                name='Daily Demand',
                marker_color='rgba(255, 107, 107, 0.5)',
                opacity=0.7
            ),
            secondary_y=True
        )
        
        fig_sim.add_hline(
            y=inv_analysis['reorder_point'],
            line_dash="dash",
            line_color="orange",
            annotation_text="Reorder Point"
        )
        
        fig_sim.add_hline(
            y=inv_analysis['safety_stock'],
            line_dash="dot",
            line_color="red",
            annotation_text="Safety Stock"
        )
        
        order_days = sim_results[sim_results['order_placed']]['day'].tolist()
        for day in order_days:
            fig_sim.add_vline(x=day, line_dash="dash", line_color="green", opacity=0.5)
        
        fig_sim.update_layout(
            title='Projected Stock Levels',
            height=400,
            template='plotly_white',
            legend=dict(orientation='h', yanchor='bottom', y=1.02)
        )
        fig_sim.update_xaxes(title_text='Day')
        fig_sim.update_yaxes(title_text='Stock Level', secondary_y=False)
        fig_sim.update_yaxes(title_text='Demand', secondary_y=True)
        
        st.plotly_chart(fig_sim, use_container_width=True)
        
        total_stockouts = sim_results['stockout'].sum()
        stockout_days = (sim_results['stockout'] > 0).sum()
        
        st.markdown("### Simulation Summary")
        sim_col1, sim_col2, sim_col3 = st.columns(3)
        with sim_col1:
            st.metric("Stockout Days", f"{stockout_days}/28")
        with sim_col2:
            st.metric("Total Unmet Demand", f"{total_stockouts:.0f} units")
        with sim_col3:
            st.metric("Orders Placed", f"{len(order_days)}")

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888; padding: 1rem;'>
    <p>M5 Forecasting Dashboard | Built with Streamlit</p>
    <p>Course Project: Time Series Analysis | Zero-Inflated Demand Forecasting</p>
</div>
""", unsafe_allow_html=True)
