import pandas as pd
import numpy as np

df = pd.DataFrame({
    "Timestamp": ["2026-09-01 08:00", "2026-09-01 08:01", "2026-09-01 08:02",
                  "2026-09-01 08:02", "2026-09-01 08:03", "2026-09-01 08:04"],
    "Temperature": [40.2, np.nan, 42.8, 42.8, 43.5, np.nan],
    "Pressure": [2.0, 2.1, np.nan, np.nan, 2.3, 2.4],
})

print("Missing values before:")
print(df.isna().sum())
print("Duplicate rows:", df.duplicated().sum())

df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df = df.drop_duplicates()

for col in ["Temperature", "Pressure"]:
    df[col] = df[col].fillna(df[col].median())

print("\nCleaned data:")
display(df)

print("\nData types:")
print(df.dtypes)

print("\nMissing values after:")
print(df.isna().sum())
