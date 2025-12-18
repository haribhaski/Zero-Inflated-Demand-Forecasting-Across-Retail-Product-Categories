import pandas as pd

DATA_PATH = r"C:\Desktop\BTech_AIE\tsa_project\m5-forecasting-accuracy"

print("=== CALENDAR.CSV ===")
calendar = pd.read_csv(f"{DATA_PATH}/calendar.csv", nrows=5)
print("Columns:", calendar.columns.tolist())
print(calendar.head())

print("\n=== SALES_TRAIN_EVALUATION.CSV ===")
sales = pd.read_csv(f"{DATA_PATH}/sales_train_evaluation.csv", nrows=3)
print("Total columns:", len(sales.columns))
print("First 10 cols:", sales.columns[:10].tolist())
print("Last 5 cols:", sales.columns[-5:].tolist())
print(sales.iloc[:, :8])

print("\n=== SELL_PRICES.CSV ===")
prices = pd.read_csv(f"{DATA_PATH}/sell_prices.csv", nrows=5)
print("Columns:", prices.columns.tolist())
print(prices.head())

print("\n=== UNIQUE CATEGORIES ===")
print("Categories:", sales['cat_id'].unique().tolist())
print("Stores:", sales['store_id'].unique().tolist())
