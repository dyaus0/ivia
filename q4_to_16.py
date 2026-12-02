# ============================================================
#                    DATA ANALYTICS LAB
#                    EXPERIMENTS 4 TO 16
# ============================================================
#
# Name: Aditya Jha
# Roll No: 03919051724
# Subject: Data Analytics Lab (ARI-351)
#
# ============================================================


# ============================================================
# EXPERIMENT 4
# EXPLORATORY DATA ANALYSIS AND DESCRIPTIVE STATISTICS
# ============================================================

import pandas as pd
import numpy as np

np.random.seed(19)

df = pd.DataFrame({
    "Temperature": np.random.normal(52, 6, 120),
    "Pressure": np.random.normal(2.6, 0.3, 120),
    "Vibration": np.random.normal(2.1, 0.4, 120),
    "Mode": np.random.choice(["Idle", "Normal", "HighLoad"], 120),
})

display(df.describe().round(2))

print("\nMedian:")
print(df[["Temperature", "Pressure", "Vibration"]].median().round(2))

print("\nMode-wise temperature:")
display(df.groupby("Mode")["Temperature"].agg(["mean", "median", "std"]).round(2))

threshold = df["Temperature"].mean() + 2 * df["Temperature"].std()

print("\nThreshold (mean + 2 std):", round(threshold, 2))
print("High-temperature observations:", (df["Temperature"] > threshold).sum())


# ============================================================
# EXPERIMENT 5
# INDUSTRIAL DATA VISUALIZATION
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(5)

t = pd.date_range("2026-09-01 09:00", periods=120, freq="min")

df = pd.DataFrame({
    "Timestamp": t,
    "Temperature": 46 + np.cumsum(np.random.normal(0, 0.12, 120)),
    "Vibration": 2 + np.random.normal(0, 0.25, 120),
    "Pressure": 2.4 + np.random.normal(0, 0.15, 120),
})

tag = "\nAditya Jha - Roll No. 03919051724"

# Line Plot
plt.figure()
plt.plot(df["Timestamp"], df["Temperature"])
plt.title("Machine Temperature Trend" + tag)
plt.xlabel("Time")
plt.ylabel("Temperature")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Histogram
plt.figure()
sns.histplot(df["Temperature"], kde=True)
plt.title("Temperature Distribution" + tag)
plt.show()

# Scatter Plot
plt.figure()
sns.scatterplot(data=df, x="Temperature", y="Vibration")
plt.title("Temperature vs Vibration" + tag)
plt.show()

# Box Plot
plt.figure()
sns.boxplot(y=df["Pressure"])
plt.title("Pressure Outlier View" + tag)
plt.show()


# ============================================================
# EXPERIMENT 6
# FEATURE ENGINEERING FOR IIOT SENSOR DATA
# ============================================================

import pandas as pd
import numpy as np

np.random.seed(14)

df = pd.DataFrame({
    "Time": pd.date_range("2026-09-01", periods=30, freq="min").strftime("%H:%M"),
    "Temp": 46 + np.cumsum(np.random.normal(0, 0.3, 30)),
    "Vib": np.abs(np.random.normal(2, 0.35, 30)),
})

# Calculate different features
df["dTemp"] = df["Temp"].diff()
df["Temp%Chg"] = df["Temp"].pct_change() * 100
df["TempRM5"] = df["Temp"].rolling(5).mean()
df["VibRStd5"] = df["Vib"].rolling(5).std()
df["VibEnergy"] = df["Vib"] ** 2

pd.set_option("display.width", 100)

display(df.round(3).tail(10))

print("\nNaN count in rolling features (first window):")
print(df[["TempRM5", "VibRStd5"]].isna().sum())


# ============================================================
# EXPERIMENT 7
# CORRELATION ANALYSIS AND FEATURE SELECTION
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(23)

n = 150
temperature = np.random.normal(52, 5, n)

df = pd.DataFrame({
    "Temperature": temperature,
    "Pressure": 2.0 + 0.02 * temperature + np.random.normal(0, 0.12, n),
    "Vibration": 1.5 + 0.03 * temperature + np.random.normal(0, 0.25, n),
    "Current": 8 + 0.08 * temperature + np.random.normal(0, 0.5, n),
})

corr = df.corr()

display(corr.round(2))

print("\nCorrelation of each sensor with Temperature:")
print(corr["Temperature"].drop("Temperature").sort_values(ascending=False).round(2))

# Correlation Heatmap
plt.figure()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)

plt.title("Sensor Correlation Matrix\nAditya Jha - Roll No. 03919051724")
plt.tight_layout()
plt.show()


# ============================================================
# EXPERIMENT 8
# LINEAR REGRESSION FOR PREDICTING MACHINE TEMPERATURE
# ============================================================

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(33)

n = 250

df = pd.DataFrame({
    "Pressure": np.random.normal(2.5, 0.25, n),
    "Vibration": np.random.normal(2.0, 0.35, n),
    "Current": np.random.normal(9, 1.2, n),
    "RPM": np.random.normal(1450, 120, n),
})

df["Temperature"] = (
    25 + 3 * df["Pressure"] + 2.5 * df["Vibration"]
    + 1.8 * df["Current"] + 0.008 * df["RPM"]
    + np.random.normal(0, 1.5, n)
)

X = df[["Pressure", "Vibration", "Current", "RPM"]]
y = df["Temperature"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression().fit(X_train, y_train)

pred = model.predict(X_test)

print("MAE :", round(mean_absolute_error(y_test, pred), 3))
print("RMSE :", round(np.sqrt(mean_squared_error(y_test, pred)), 3))
print("R2   :", round(r2_score(y_test, pred), 3))

print("Intercept:", round(model.intercept_, 3))

print("Coefficients:")

for name, coef in zip(X.columns, model.coef_):
    print(f" {name:<10}{coef:8.3f}")


# ============================================================
# EXPERIMENT 9
# CLASSIFICATION: MACHINE HEALTH / FAULT PREDICTION
# ============================================================

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

np.random.seed(37)

n = 400

df = pd.DataFrame({
    "Temperature": np.random.normal(50, 7, n),
    "Vibration": np.random.normal(2.2, 0.55, n),
    "Current": np.random.normal(9.5, 1.5, n),
    "Pressure": np.random.normal(2.5, 0.3, n),
})

score = (
    (df["Temperature"] > 56).astype(int)
    + (df["Vibration"] > 2.6).astype(int)
    + (df["Current"] > 10.3).astype(int)
)

df["Fault"] = (score >= 2).astype(int)

print("Fault share:", round(df["Fault"].mean(), 3))

X = df.drop(columns="Fault")
y = df["Fault"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# Class balancing
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight="balanced")
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

print(classification_report(
    y_test, pred, target_names=["Normal", "Fault"]
))

print("Confusion matrix:")
print(confusion_matrix(y_test, pred))


# ============================================================
# EXPERIMENT 10
# K-NEAREST NEIGHBOUR AND SUPPORT VECTOR MACHINE
# ============================================================

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

np.random.seed(41)

n = 300

df = pd.DataFrame({
    "Temperature": np.random.normal(50, 8, n),
    "Vibration": np.random.normal(2.2, 0.7, n),
    "Current": np.random.normal(9, 1.5, n),
})

df["Fault"] = (
    (df["Temperature"] + 4 * df["Vibration"]
     + 0.8 * df["Current"]) > 67
).astype(int)

X = df.drop(columns="Fault")
y = df["Fault"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

models = {
    "KNN (k=5)": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),

    "SVM (RBF)": make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf")
    ),
}

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    print(
        f"{name:<10} Accuracy = {accuracy_score(y_test, pred):.3f} "
        f"F1 = {f1_score(y_test, pred):.3f}"
    )


# ============================================================
# EXPERIMENT 11
# FREQUENT ITEMSET MINING USING APRIORI
# ============================================================

from itertools import combinations
import pandas as pd

transactions = [
    ["HighTemp", "HighVibration", "Alarm"],
    ["HighTemp", "HighCurrent"],
    ["HighTemp", "HighVibration", "HighCurrent"],
    ["HighVibration", "Alarm"],
    ["HighTemp", "HighVibration", "Alarm"],
    ["HighCurrent", "Alarm"],
    ["HighTemp", "HighVibration"],
    ["HighTemp", "HighVibration", "HighCurrent", "Alarm"],
]

N = len(transactions)

MIN_SUPPORT, MIN_CONF = 0.30, 0.60


# Calculate support
def support(itemset):
    return sum(set(itemset) <= set(t) for t in transactions) / N


# Level-wise search for frequent itemsets
items = sorted({i for t in transactions for i in t})

current = [frozenset([i]) for i in items]

frequent = {}

while current:

    level = {
        s: support(s)
        for s in current
        if support(s) >= MIN_SUPPORT
    }

    frequent.update(level)

    keys = list(level)

    current = {
        a | b
        for a, b in combinations(keys, 2)
        if len(a | b) == len(a) + 1
    }


print("Frequent itemsets:")

for s, sup in sorted(frequent.items(), key=lambda x: (-x[1], len(x[0]))):
    print(f" {sup:.3f} {{{', '.join(sorted(s))}}}")


# Association rules
rows = []

for itemset, sup in frequent.items():

    if len(itemset) < 2:
        continue

    for r in range(1, len(itemset)):

        for ante in map(frozenset, combinations(itemset, r)):

            cons = itemset - ante

            conf = sup / support(ante)

            if conf >= MIN_CONF:

                rows.append((
                    ", ".join(sorted(ante)),
                    ", ".join(sorted(cons)),
                    round(sup, 3),
                    round(conf, 2),
                    round(conf / support(cons), 2)
                ))


rules = pd.DataFrame(
    rows,
    columns=["antecedent", "consequent", "support", "confidence", "lift"]
)

print("\nRules:")

display(rules.sort_values("lift", ascending=False).reset_index(drop=True))


# ============================================================
# EXPERIMENT 12
# K-MEANS CLUSTERING OF MACHINE OPERATING STATES
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

np.random.seed(53)

n = 300

df = pd.DataFrame({
    "Temperature": np.r_[
        np.random.normal(40, 2, n // 3),
        np.random.normal(55, 3, n // 3),
        np.random.normal(70, 3, n // 3)
    ],

    "Vibration": np.r_[
        np.random.normal(1.2, 0.15, n // 3),
        np.random.normal(2.1, 0.2, n // 3),
        np.random.normal(3.2, 0.25, n // 3)
    ],

    "Current": np.r_[
        np.random.normal(5, 0.5, n // 3),
        np.random.normal(9, 0.7, n // 3),
        np.random.normal(13, 0.8, n // 3)
    ],
})

X = StandardScaler().fit_transform(df)

model = KMeans(n_clusters=3, random_state=42, n_init=10)

df["Cluster"] = model.fit_predict(X)

print("Cluster means:")

display(
    df.groupby("Cluster")[
        ["Temperature", "Vibration", "Current"]
    ].mean().round(2)
)

print("\nCluster sizes:")
print(df["Cluster"].value_counts().sort_index())

print(
    "\nSilhouette score (K=3):",
    round(silhouette_score(X, df["Cluster"]), 3)
)

# Elbow Method
inertia = [
    KMeans(n_clusters=k, random_state=42, n_init=10).fit(X).inertia_
    for k in range(1, 8)
]

plt.figure()
plt.plot(range(1, 8), inertia, marker="o")
plt.xlabel("K")
plt.ylabel("Inertia")
plt.title("Elbow Method\nAditya Jha - Roll No. 03919051724")
plt.show()


# ============================================================
# EXPERIMENT 13
# DBSCAN FOR ANOMALY / CLUSTER DISCOVERY
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

np.random.seed(67)

a = np.random.normal([45, 1.5], [2, 0.15], (120, 2))

b = np.random.normal([60, 2.5], [2, 0.2], (120, 2))

outliers = np.array([
    [75, 4.2],
    [78, 4.5],
    [30, 0.4],
    [82, 5.0]
])

X = np.vstack([a, b, outliers])

df = pd.DataFrame(X, columns=["Temperature", "Vibration"])

Xs = StandardScaler().fit_transform(X)

df["Cluster"] = DBSCAN(
    eps=0.28,
    min_samples=6
).fit_predict(Xs)

print("Points per cluster (-1 = noise):")

print(df["Cluster"].value_counts().sort_index())

print("\nNoise points (anomalies):")

display(df[df["Cluster"] == -1].round(2))

# Plot clusters
plt.figure()

plt.scatter(
    df["Temperature"],
    df["Vibration"],
    c=df["Cluster"]
)

plt.xlabel("Temperature")
plt.ylabel("Vibration")

plt.title(
    "DBSCAN Clusters and Noise\nAditya Jha - Roll No. 03919051724"
)

plt.show()


# ============================================================
# EXPERIMENT 14
# TIME-SERIES ANALYSIS AND ANOMALY DETECTION
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(73)

t = pd.date_range("2026-09-01", periods=200, freq="min")

temp = 50 + np.cumsum(np.random.normal(0, 0.12, 200))

temp[[55, 120, 165]] += [8, 10, 7]

df = pd.DataFrame({
    "Timestamp": t,
    "Temperature": temp
})

# Rolling statistics of the PREVIOUS 20 readings
# shift(1) keeps the current point out of its own baseline

df["RollingMean"] = df["Temperature"].rolling(20).mean().shift(1)

df["RollingStd"] = df["Temperature"].rolling(20).std().shift(1)

df["Upper"] = df["RollingMean"] + 4 * df["RollingStd"]

df["Anomaly"] = df["Temperature"] > df["Upper"]

pd.set_option("display.width", 100)

print("Number of flagged anomalies:", df["Anomaly"].sum())

flagged = df.loc[
    df["Anomaly"],
    ["Timestamp", "Temperature", "RollingMean", "Upper"]
]

display(
    flagged.round({
        "Temperature": 2,
        "RollingMean": 2,
        "Upper": 2
    })
)

# Plot temperature and anomaly threshold
plt.figure()

plt.plot(
    df["Timestamp"],
    df["Temperature"],
    label="Temperature"
)

plt.plot(
    df["Timestamp"],
    df["Upper"],
    label="Upper threshold",
    alpha=0.7
)

plt.scatter(
    df.loc[df["Anomaly"], "Timestamp"],
    df.loc[df["Anomaly"], "Temperature"],
    color="red",
    label="Anomaly"
)

plt.title(
    "Time-Series Anomaly Detection\nAditya Jha - Roll No. 03919051724"
)

plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# EXPERIMENT 15
# MAPREDUCE / BIG DATA ANALYTICS USING PYTHON
# ============================================================

from collections import defaultdict

logs = [
    "M1 HighTemp Alarm",
    "M2 Normal",
    "M1 HighVibration Alarm",
    "M2 HighTemp",
    "M3 Normal",
    "M1 HighTemp Alarm",
    "M3 HighVibration",
    "M2 HighTemp Alarm",
]

# MAP STAGE
# Emit (event, 1) for every word in every log line

mapped = [
    (event, 1)
    for line in logs
    for event in line.split()
]

print("Sample of map output:", mapped[:5])


# SHUFFLE STAGE
# Group all values belonging to the same key

grouped = defaultdict(list)

for key, value in mapped:
    grouped[key].append(value)


# REDUCE STAGE
# Aggregate each group

reduced = {
    key: sum(values)
    for key, values in grouped.items()
}

print("\nEvent counts:")

for key, count in sorted(
    reduced.items(),
    key=lambda x: (-x[1], x[0])
):
    print(f"{key}: {count}")


# ============================================================
# EXPERIMENT 16
# MINI PROJECT: END-TO-END IIOT PREDICTIVE ANALYTICS
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

tag = "\nAditya Jha - Roll No. 03919051724"


# ------------------------------------------------------------
# 0. GENERATE RAW DATASET (SIMULATED MOTOR SENSOR LOG)
# ------------------------------------------------------------

np.random.seed(103)

n = 600

raw = pd.DataFrame({
    "Timestamp": pd.date_range("2026-09-01", periods=n, freq="min"),
    "Temperature": 55 + np.random.normal(0, 2, n),
    "Vibration": np.random.normal(2.0, 0.4, n),
    "Current": np.random.normal(9, 1.2, n),
    "Pressure": np.random.normal(2.5, 0.25, n),
})

risk = (
    (raw["Temperature"] > 56.5).astype(int)
    + (raw["Vibration"] > 2.4).astype(int)
    + (raw["Current"] > 10).astype(int)
)

raw["Fault"] = (risk >= 2).astype(int)

raw.loc[
    np.random.choice(n, 20, replace=False),
    "Temperature"
] = np.nan

raw.loc[
    np.random.choice(n, 15, replace=False),
    "Current"
] = np.nan

raw = pd.concat([
    raw,
    raw.sample(8, random_state=1)
], ignore_index=True)

raw.to_csv("iiot_sensor_data.csv", index=False)


# ------------------------------------------------------------
# 1. INSPECT DATA
# ------------------------------------------------------------

df = pd.read_csv(
    "iiot_sensor_data.csv",
    parse_dates=["Timestamp"]
)

display(df.head())

df.info()

print(df.isna().sum())


# ------------------------------------------------------------
# 2. DATA CLEANING
# ------------------------------------------------------------

df = (
    df.drop_duplicates()
    .sort_values("Timestamp")
    .reset_index(drop=True)
)

sensors = [
    "Temperature",
    "Vibration",
    "Current",
    "Pressure"
]

df[sensors] = df[sensors].fillna(
    df[sensors].median()
)

print(
    "\nRows after cleaning:",
    len(df),
    "| Missing values:",
    df.isna().sum().sum()
)


# ------------------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS
# ------------------------------------------------------------

display(
    df[sensors + ["Fault"]].describe().round(2)
)

print(
    "\nFault share:",
    round(df["Fault"].mean(), 3)
)


# ------------------------------------------------------------
# 4. DATA VISUALIZATION
# ------------------------------------------------------------

df[sensors].hist(figsize=(10, 6))

plt.suptitle("Sensor Distributions" + tag)

plt.tight_layout()

plt.show()


# ------------------------------------------------------------
# 5. FEATURE ENGINEERING
# ------------------------------------------------------------

df["Temp_Roll_Mean"] = (
    df["Temperature"]
    .rolling(5, min_periods=1)
    .mean()
)

df["Vib_Roll_Std"] = (
    df["Vibration"]
    .rolling(5, min_periods=1)
    .std()
    .fillna(0)
)

df["Vib_Energy"] = df["Vibration"] ** 2

features = sensors + [
    "Temp_Roll_Mean",
    "Vib_Roll_Std",
    "Vib_Energy"
]


# ------------------------------------------------------------
# 6. MODEL TRAINING
# CHRONOLOGICAL TRAIN / TEST SPLIT
# ------------------------------------------------------------

split = int(len(df) * 0.75)

X_train = df[features][:split]
X_test = df[features][split:]

y_train = df["Fault"][:split]
y_test = df["Fault"][split:]


model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

print(
    "\n",
    classification_report(
        y_test,
        pred,
        target_names=["Normal", "Fault"]
    )
)

print("Confusion matrix:")

print(confusion_matrix(y_test, pred))


# ------------------------------------------------------------
# 7. FEATURE IMPORTANCE PLOT
# ------------------------------------------------------------

imp = pd.Series(
    model.feature_importances_,
    index=features
).sort_values()

plt.figure()

imp.plot(kind="barh")

plt.xlabel("Importance")

plt.title("Feature Importance for Fault Prediction" + tag)

plt.tight_layout()

plt.show()


# ============================================================
#                 END OF EXPERIMENTS 4 TO 16
# ============================================================
