# Machine Learning (ML)

**Libraries:** `scikit-learn` 1.6+, `polars` 1.x, `xgboost` 2.x, `optuna` 4.x

---

## Learning Content

### 1. Supervised Learning Pipeline

End-to-end classification with modern data handling (Polars) and modeling (XGBoost).

```python
import polars as pl
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from xgboost import XGBClassifier

# Load and prepare data with Polars (faster than pandas for large datasets)
df = pl.read_csv("customer_churn.csv")
X = df.drop("churned").to_pandas()
y = df["churned"].to_pandas()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42,
    )),
])

# Cross-validation before final fit
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="f1")
print(f"CV F1: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

pipeline.fit(X_train, y_train)
print(classification_report(y_test, pipeline.predict(X_test)))
```

### 2. Hyperparameter Tuning with Optuna

```python
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

def objective(trial: optuna.Trial) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "class_weight": "balanced",
        "random_state": 42,
    }
    model = RandomForestClassifier(**params)
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1")
    return scores.mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50, show_progress_bar=True)
print(f"Best F1: {study.best_value:.3f}", study.best_params)
```

### 3. Feature Engineering with Polars

```python
import polars as pl

df = pl.read_csv("transactions.csv")

features = (
    df.group_by("customer_id")
    .agg([
        pl.col("amount").sum().alias("total_spend"),
        pl.col("amount").mean().alias("avg_transaction"),
        pl.col("amount").std().alias("spend_volatility"),
        pl.col("date").max().alias("last_purchase"),
        pl.len().alias("transaction_count"),
    ])
    .with_columns(
        (pl.lit(pl.datetime("now")) - pl.col("last_purchase"))
        .dt.total_days()
        .alias("days_since_last_purchase")
    )
)
```

### 4. Unsupervised Learning — Clustering

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method + silhouette
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    print(f"k={k}: silhouette={silhouette_score(X_scaled, labels):.3f}")
```

### 5. Model Persistence & Versioning

```python
import joblib
from datetime import datetime

model_path = f"models/xgb_churn_{datetime.now():%Y%m%d}.joblib"
joblib.dump(pipeline, model_path)

loaded = joblib.load(model_path)
predictions = loaded.predict(X_test)
```

---

## Interview Questions

### Fundamentals

1. **What is the bias-variance tradeoff?** How does it affect model selection?
2. **Explain overfitting vs underfitting.** What techniques prevent each?
3. **Difference between L1 and L2 regularization?** When would you use Ridge vs Lasso?
4. **What is cross-validation?** Why is stratified k-fold preferred for imbalanced data?
5. **Explain precision, recall, and F1.** When is high recall more important than precision?

### Algorithms

6. **How does XGBoost differ from Random Forest?** (boosting vs bagging, gradient descent on trees)
7. **What is the kernel trick in SVM?** Give an example of a non-linearly separable problem.
8. **Explain k-means limitations.** How does DBSCAN handle irregular cluster shapes?
9. **What is feature importance in tree models?** How is SHAP different from built-in importance?
10. **When would you choose logistic regression over a neural network?**

### Practical / System Design

11. **How do you handle class imbalance?** (SMOTE, class weights, threshold tuning, stratified sampling)
12. **Describe a production ML pipeline.** (data validation → training → evaluation → registry → serving)
13. **What is data leakage?** Give a real-world example and how to detect it.
14. **How do you monitor model drift in production?** (PSI, KL divergence, performance decay)
15. **Polars vs Pandas — when and why?** (lazy evaluation, parallelism, memory efficiency)

### Coding

16. Implement **train/test split with stratification** without sklearn.
17. Write code to detect **multicollinearity** using VIF (Variance Inflation Factor).
18. How would you implement **early stopping** in a custom training loop?
