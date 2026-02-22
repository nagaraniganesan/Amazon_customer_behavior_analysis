import pandas as pd
import numpy as np
from flask import Flask, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer

import warnings
warnings.filterwarnings("ignore")



def parse_amazon_behavior(df_raw):
    df = df_raw.copy()
    df.columns = df.columns.str.strip()

    # handle duplicate column names
    seen = {}
    new_cols = []
    for col in df.columns:
        if col not in seen:
            seen[col] = 0
            new_cols.append(col)
        else:
            seen[col] += 1
            new_cols.append(f"{col}_{seen[col]}")
    df.columns = new_cols

    df = df.dropna(how="all")

    for col in ['age', 'Shopping_Satisfaction', 'Customer_Reviews_Importance',
                'Rating_Accuracy', 'Service_Appreciation']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    if 'Purchase_Categories' in df.columns:
        df['Num_Purchase_Categories'] = df['Purchase_Categories'].apply(
            lambda x: len(str(x).split(';')) if pd.notna(x) else 0
        )

    if 'Shopping_Satisfaction' in df.columns:
        df = df.dropna(subset=['Shopping_Satisfaction'])
        df['Shopping_Satisfaction'] = df['Shopping_Satisfaction'].astype(int)

    return df


def recommend_for_customer(row):
    recs = []
    freq = str(row.get('Purchase_Frequency', '')).lower()
    categories = str(row.get('Purchase_Categories', '')).lower()

    if 'week' in freq:
        recs.append('Loyalty rewards')
    if 'month' in freq:
        recs.append('Reminders')
    if 'beauty' in categories:
        recs.append('Beauty deals')
    if 'clothing' in categories:
        recs.append('Fashion deals')

    return ' | '.join(recs) if recs else 'General offers'


# ---------- load data and train once when container starts ----------

print("Loading dataset...")
df_raw = pd.read_csv("Amazon-Customer-Behavior-Survey.csv")
df = parse_amazon_behavior(df_raw)
print(f"Dataset ready: {df.shape}")

target_col = "Shopping_Satisfaction"
X_cols = [c for c in df.columns if c not in [target_col, "Timestamp"]]
X = df[X_cols]
y = df[target_col]

numeric_features = []
categorical_features = []
for col in X.columns:
    if X[col].dtype in ["int64", "float64", "int32", "float32"]:
        numeric_features.append(col)
    else:
        categorical_features.append(col)

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

transformers = []
if numeric_features:
    transformers.append(("num", numeric_transformer, numeric_features))
if categorical_features:
    transformers.append(("cat", categorical_transformer, categorical_features))

preprocessor = ColumnTransformer(transformers, remainder="drop")

model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model_pipeline.fit(X_train, y_train)
print("✅ RandomForest behavior model trained inside API!")

# global KMeans clusters
X_proc_full = model_pipeline.named_steps["preprocessor"].transform(X)
X_proc_full = np.nan_to_num(X_proc_full)
kmeans_global = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters_global = kmeans_global.fit_predict(X_proc_full)
df["Cluster"] = clusters_global

cluster_summary = df.groupby("Cluster").agg({
    "age": ["mean", "min", "max"],
    "Shopping_Satisfaction": ["mean", "count"],
    "Num_Purchase_Categories": "mean"
})

# flatten MultiIndex columns
cluster_summary.columns = [
    "_".join([str(c) for c in col if c != ""])
    for col in cluster_summary.columns.values
]

cluster_summary = cluster_summary.reset_index()


print("Cluster summary ready.")

# ---------- Flask app ----------

app = Flask(__name__)


@app.route("/predict_satisfaction", methods=["POST"])
def predict_satisfaction():
    """
    Expects JSON with the same feature names as in the CSV (except target/Timestamp).
    Example minimal body:
    {
      "age": 23,
      "Gender": "Female",
      "Purchase_Frequency": "Few times a month",
      "Purchase_Categories": "Beauty and Personal Care"
    }
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON body received"}), 400

    input_df = pd.DataFrame([data])
    # ensure all expected columns exist
    for col in X_cols:
        if col not in input_df.columns:
            input_df[col] = np.nan
    input_df = input_df[X_cols]

    pred = model_pipeline.predict(input_df)[0]
    return jsonify({"predicted_satisfaction": int(pred)})


@app.route("/cluster_summary", methods=["GET"])
def get_cluster_summary():
    return jsonify({"cluster_summary": cluster_summary.to_dict(orient="records")})


@app.route("/customer_recommendation", methods=["POST"])
def customer_recommendation():
    """
    Option 1: pass an existing row index:
      { "index": 0 }

    Option 2: pass a partial feature dict:
      {
        "age": 23,
        "Gender": "Female",
        "Purchase_Frequency": "Few times a month",
        "Purchase_Categories": "Beauty and Personal Care"
      }
    """
    data = request.get_json()
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON"}), 400

    # Use index if provided
    if "index" in data:
        try:
            idx = int(data["index"])
        except ValueError:
            return jsonify({"error": "index must be an integer"}), 400
        if idx < 0 or idx >= len(df):
            return jsonify({"error": "index out of range"}), 400
        row = df.iloc[idx]
    else:
        # Build a Series from provided fields
        row = pd.Series(data)

    rec = recommend_for_customer(row)
    return jsonify({"recommendation": rec})



if __name__ == "__main__":
    # host/port suitable for Docker
    app.run(host="0.0.0.0", port=5000)
