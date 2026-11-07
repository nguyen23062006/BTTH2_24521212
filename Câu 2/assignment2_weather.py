from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from softmax_regression import SoftmaxRegression

def load_weather(data_path: Path):
    data = pd.read_csv(data_path, parse_dates=["time"])
    years = data["time"].dt.year.to_numpy()
    train = (years >= 2021) & (years <= 2024)
    test = years == 2025
    columns = ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean", "sunshine_duration", "wind_speed_10m_max",]
    scaler = StandardScaler().fit(data.loc[train, columns])
    numeric = scaler.transform(data[columns])

    encoder = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    encoder.fit(data.loc[train, ["city"]])
    city = encoder.transform(data[["city"]])

    angle = 2 * np.pi * (data["time"].dt.month.to_numpy() - 1) / 12
    season = np.column_stack((np.sin(angle), np.cos(angle)))
    X = np.column_stack((numeric, season, city))

    rain = data["precipitation_sum"].to_numpy()
    y = (rain > 0).astype(int)
    y[rain >= 10] = 2

    return X[train], y[train], X[test], y[test]

def evaluate(y: np.ndarray, predicted_labels: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted_labels, average="macro", zero_division=0
    )
    return {"precision": precision, "recall": recall, "f1": f1}

data_path = Path(__file__).resolve().parent / "data" / "weather_daily.csv"
X_train, y_train, X_test, y_test = load_weather(data_path)

encoder = OneHotEncoder(sparse_output=False)
encoded_train_labels = encoder.fit_transform(y_train.reshape(-1, 1))

model = SoftmaxRegression(epoch=1000, lr=0.1)
model.fit(X_train, encoded_train_labels)

y_hat = model.predict(X_test)
predicted_labels = np.argmax(y_hat, axis=1)
metrics = evaluate(y_test, predicted_labels)
for name, value in metrics.items():
    print(f"{name}: {value}")

plt.plot(range(1, len(model.losses) + 1), model.losses)
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy loss")
plt.title("Training loss - Weather (3 classes)")
plt.show()
