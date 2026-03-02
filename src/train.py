import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

DATA_PATH = r"D:\FPT\Spring2026\IAW301\bf-cs-detection\dataset\simulated_access_logs.csv"

def build_features(df: pd.DataFrame, window="1min") -> pd.DataFrame:
    # parse time
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["window_time"] = df["timestamp"].dt.floor(window)

    grouped = df.groupby(["ip", "window_time"], as_index=False)

    feat = grouped.agg(
        total_requests=("ip", "count"),
        login_attempts=("path", lambda x: (x == "/login").sum()),
        failed_logins=("status", lambda x: (x == 401).sum()),
        success_logins=("status", lambda x: (x == 200).sum()),
        unique_users=("username", "nunique"),
        unique_user_agents=("user_agent", "nunique"),
        avg_resp_ms=("response_time_ms", "mean"),
    )

    # label for each window: take majority label inside the window
    label = df.groupby(["ip", "window_time"])["label"] \
              .agg(lambda x: x.value_counts().idxmax()) \
              .reset_index()

    out = feat.merge(label, on=["ip", "window_time"], how="left")
    return out

def main():
    df = pd.read_csv(DATA_PATH)

    # Optional: only keep relevant paths (but keep all is ok)
    # df = df[df["path"].isin(["/login", "/api/v1/items", "/", "/home", "/search", "/product", "/pricing", "/about", "/contact", "/logout"])]

    features = build_features(df, window="1min")

    # Drop windows with no login attempts if you want to focus detection around auth
    # features = features[features["login_attempts"] > 0]

    X = features[
        ["total_requests", "login_attempts", "failed_logins", "success_logins",
         "unique_users", "unique_user_agents", "avg_resp_ms"]
    ]
    y = features["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred))

    print("\n=== Confusion Matrix (rows=true, cols=pred) ===")
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("labels:", labels)
    print(cm)

    # Simple plot: feature importance
    importances = model.feature_importances_
    plt.figure()
    plt.bar(X.columns, importances)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()