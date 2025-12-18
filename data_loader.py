import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List

DATA_PATH = Path(r"C:\Desktop\BTech_AIE\tsa_project\m5-forecasting-accuracy")

DEBUG_MODE = False

def generate_fake_data(n_items: int = 100, n_days: int = 365) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    np.random.seed(42)
    
    categories = ['FOODS', 'HOUSEHOLD', 'HOBBIES']
    stores = ['CA_1', 'CA_2', 'TX_1', 'TX_2', 'WI_1']
    
    items = []
    for i in range(n_items):
        cat = np.random.choice(categories)
        store = np.random.choice(stores)
        item_id = f"{cat[:3]}_{i:04d}"
        items.append({
            'id': f"{item_id}_{store}_evaluation",
            'item_id': item_id,
            'dept_id': f"{cat}_1",
            'cat_id': cat,
            'store_id': store,
            'state_id': store.split('_')[0]
        })
    
    dates = pd.date_range(end='2016-06-19', periods=n_days, freq='D')
    
    sales_data = []
    for item in items:
        base_demand = np.random.uniform(0.5, 10)
        zero_prob = np.random.uniform(0.3, 0.7)
        
        sales = []
        for d in range(n_days):
            if np.random.random() < zero_prob:
                sale = 0
            else:
                weekly_pattern = 1 + 0.3 * np.sin(2 * np.pi * d / 7)
                trend = 1 + 0.0005 * d
                noise = np.random.exponential(base_demand * weekly_pattern * trend)
                sale = int(noise)
            sales.append(sale)
        
        row = {**item}
        for i, d in enumerate(dates):
            row[f'd_{i+1}'] = sales[i]
        sales_data.append(row)
    
    sales_df = pd.DataFrame(sales_data)
    
    calendar_data = []
    for i, d in enumerate(dates):
        calendar_data.append({
            'd': f'd_{i+1}',
            'date': d.strftime('%Y-%m-%d'),
            'wm_yr_wk': int(d.strftime('%Y%W')),
            'weekday': d.strftime('%A'),
            'wday': d.weekday() + 1,
            'month': d.month,
            'year': d.year,
            'event_name_1': np.random.choice([None, 'SuperBowl', 'Christmas'], p=[0.95, 0.025, 0.025]),
            'event_type_1': None,
            'event_name_2': None,
            'event_type_2': None,
            'snap_CA': np.random.randint(0, 2),
            'snap_TX': np.random.randint(0, 2),
            'snap_WI': np.random.randint(0, 2)
        })
    calendar_df = pd.DataFrame(calendar_data)
    
    return sales_df, calendar_df, categories, [item['id'] for item in items]


def downcast_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.select_dtypes(include=['float64']).columns:
        df[col] = df[col].astype('float32')
    for col in df.select_dtypes(include=['int64']).columns:
        df[col] = pd.to_numeric(df[col], downcast='integer')
    return df


def check_data_available() -> bool:
    required_files = ['calendar.csv', 'sales_train_evaluation.csv', 'sell_prices.csv']
    return all((DATA_PATH / f).exists() for f in required_files)


def get_categories() -> List[str]:
    if DEBUG_MODE or not check_data_available():
        return ['FOODS', 'HOUSEHOLD', 'HOBBIES']
    
    sales = pd.read_csv(DATA_PATH / 'sales_train_evaluation.csv', usecols=['cat_id'], nrows=30000)
    return sorted(sales['cat_id'].unique().tolist())


def get_skus(category: Optional[str] = None, limit: int = 1000) -> List[str]:
    if DEBUG_MODE or not check_data_available():
        _, _, _, skus = generate_fake_data()
        if category:
            skus = [s for s in skus if category[:3] in s]
        return skus[:limit]
    
    cols = ['id', 'cat_id']
    sales = pd.read_csv(DATA_PATH / 'sales_train_evaluation.csv', usecols=cols)
    
    if category:
        sales = sales[sales['cat_id'] == category]
    
    return sales['id'].head(limit).tolist()


def load_calendar() -> pd.DataFrame:
    if DEBUG_MODE or not check_data_available():
        _, calendar, _, _ = generate_fake_data()
        return calendar
    
    calendar = pd.read_csv(DATA_PATH / 'calendar.csv')
    calendar = downcast_dtypes(calendar)
    return calendar


def load_data(sku_id: Optional[str] = None, category: Optional[str] = None, sample_size: int = 1000) -> pd.DataFrame:
    if DEBUG_MODE or not check_data_available():
        print("DEBUG MODE: Using synthetic data")
        sales_df, calendar_df, _, _ = generate_fake_data(n_items=100)
        
        if sku_id:
            sales_df = sales_df[sales_df['id'] == sku_id]
        elif category:
            sales_df = sales_df[sales_df['cat_id'] == category]
        
        sales_df = sales_df.head(sample_size)
        
        id_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
        d_cols = [c for c in sales_df.columns if c.startswith('d_')]
        
        melted = pd.melt(
            sales_df,
            id_vars=id_cols,
            value_vars=d_cols,
            var_name='d',
            value_name='sales'
        )
        
        merged = melted.merge(calendar_df, on='d', how='left')
        merged['date'] = pd.to_datetime(merged['date'])
        merged = merged.sort_values(['id', 'date'])
        
        return downcast_dtypes(merged)
    
    print("Loading real M5 data...")
    
    meta_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    
    sales_meta = pd.read_csv(DATA_PATH / 'sales_train_evaluation.csv', usecols=meta_cols)
    
    if sku_id:
        target_ids = [sku_id]
    elif category:
        target_ids = sales_meta[sales_meta['cat_id'] == category]['id'].head(sample_size).tolist()
    else:
        target_ids = sales_meta['id'].head(sample_size).tolist()
    
    chunks = []
    chunksize = 5000
    
    for chunk in pd.read_csv(DATA_PATH / 'sales_train_evaluation.csv', chunksize=chunksize):
        filtered = chunk[chunk['id'].isin(target_ids)]
        if not filtered.empty:
            chunks.append(filtered)
    
    if not chunks:
        print("No data found for the specified filters")
        return pd.DataFrame()
    
    sales_df = pd.concat(chunks, ignore_index=True)
    
    id_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    d_cols = [c for c in sales_df.columns if c.startswith('d_')]
    
    melted = pd.melt(
        sales_df,
        id_vars=id_cols,
        value_vars=d_cols,
        var_name='d',
        value_name='sales'
    )
    
    calendar = pd.read_csv(DATA_PATH / 'calendar.csv')
    
    merged = melted.merge(calendar, on='d', how='left')
    merged['date'] = pd.to_datetime(merged['date'])
    merged = merged.sort_values(['id', 'date'])
    
    try:
        prices = pd.read_csv(DATA_PATH / 'sell_prices.csv')
        merged = merged.merge(
            prices,
            on=['store_id', 'item_id', 'wm_yr_wk'],
            how='left'
        )
    except Exception as e:
        print(f"Warning: Could not merge prices: {e}")
        merged['sell_price'] = np.nan
    
    merged = downcast_dtypes(merged)
    
    return merged


def load_sku_timeseries(sku_id: str) -> pd.DataFrame:
    df = load_data(sku_id=sku_id)
    if df.empty:
        return df
    
    ts = df[['date', 'sales']].copy()
    ts = ts.set_index('date').sort_index()
    ts = ts[~ts.index.duplicated(keep='first')]
    
    return ts


def set_debug_mode(enabled: bool):
    global DEBUG_MODE
    DEBUG_MODE = enabled


if __name__ == "__main__":
    print("Data available:", check_data_available())
    print("\nCategories:", get_categories())
    print("\nSample SKUs:", get_skus(limit=5))
    
    print("\nLoading sample data...")
    df = load_data(sample_size=10)
    print(f"Loaded {len(df)} rows")
    print(df.head())
