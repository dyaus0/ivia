import numpy as np

temperature = np.array([38.4, 39.1, 40.6, 41.2, 43.0, 42.5, 44.3, 45.1])
vibration = np.array([1.9, 2.0, 1.8, 2.3, 2.6, 2.9, 2.8, 3.2])

print("Temperature mean:", temperature.mean())
print("Temperature min/max:", temperature.min(), temperature.max())
print("Vibration standard deviation:", round(vibration.std(), 4))

# Min-max normalization
temp_norm = (temperature - temperature.min()) / (temperature.max() - temperature.min())
print("Normalized temperature:")
print(np.round(temp_norm, 3))

# Z-score standardization
z = (vibration - vibration.mean()) / vibration.std()
print("Vibration z-scores:")
print(np.round(z, 3))

print("Correlation coefficient:", round(np.corrcoef(temperature, vibration)[0, 1], 4))
