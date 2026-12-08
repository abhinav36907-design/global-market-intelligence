
from dashboard.utils.data_loader import load_dashboard_data

data, missing, failed = load_dashboard_data()

print("=" * 75)
print("DASHBOARD DATASET COLUMN INSPECTION")
print("=" * 75)

for name, df in data.items():
    print(f"\n{name.upper()}")
    print("-" * 60)
    print("Columns:", df.columns.tolist())
    print("First 2 rows:")
    print(df.head(2).to_string(index=False))

print("\nINSPECTION COMPLETED")
