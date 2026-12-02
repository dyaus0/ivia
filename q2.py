import pandas as pd

data = {
    "Machine": ["M1", "M1", "M2", "M2", "M3", "M3", "M4", "M4"],
    "Temperature": [40.8, 44.2, 52.6, 50.1, 38.9, 41.5, 47.3, 46.0],
    "Pressure": [2.0, 2.2, 2.9, 2.7, 1.8, 2.0, 2.4, 2.3],
    "Vibration": [1.7, 2.3, 3.4, 3.0, 1.4, 1.8, 2.5, 2.4],
}

df = pd.DataFrame(data)

display(df.head())
print("\nShape:", df.shape)

print("\nHigh temperature readings (> 45):")
display(df[df["Temperature"] > 45])

print("\nSorted by vibration (descending):")
display(df.sort_values("Vibration", ascending=False))

print("\nMachine-wise averages:")
display(df.groupby("Machine")[["Temperature", "Pressure", "Vibration"]].mean().round(2))
