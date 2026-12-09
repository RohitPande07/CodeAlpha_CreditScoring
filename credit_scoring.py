# Credit scoring - CodeAlpha Task 1
# Predicts whether a person is a good or bad credit risk using the German Credit dataset.
# Models: Logistic Regression, Decision Tree, Random Forest
#
# Run:  python credit_scoring.py
# (or:  python credit_scoring.py my_data.csv   if the download doesn't work)

import sys
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, confusion_matrix)

# ---------- 1. load data ----------
if len(sys.argv) > 1:
    df = pd.read_csv(sys.argv[1])
else:
    data = fetch_openml("credit-g", version=1, as_frame=True)
    df = data.frame

print("Shape:", df.shape)
print(df["class"].value_counts())
print("Missing values:", df.isnull().sum().sum())

# ---------- 2. prepare data ----------
# target: 1 = bad credit, 0 = good credit
y = (df["class"] == "bad").astype(int)
X = df.drop(columns=["class"])

# two extra columns that might help
X["monthly_payment"] = X["credit_amount"] / X["duration"]
X["amount_per_age"] = X["credit_amount"] / X["age"]

# text columns -> numbers (one-hot)
X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# scale the numbers (needed for logistic regression)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ---------- 3. models ----------
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
}

results = []
plt.figure(figsize=(6, 5))

for name, model in models.items():
    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)
    prob = model.predict_proba(X_test_s)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, prob),
    })

    print("\n" + name)
    print(confusion_matrix(y_test, pred))

    fpr, tpr, _ = roc_curve(y_test, prob)
    plt.plot(fpr, tpr, label=name)

# ---------- 4. results ----------
results = pd.DataFrame(results).round(3)
print("\n", results.to_string(index=False))
results.to_csv("results.csv", index=False)

plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curves")
plt.legend()
plt.savefig("roc_curves.png")

# which features matter most (random forest)
rf = models["Random Forest"]
importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 10 features:")
print(importance.head(10).round(3))

best = results.sort_values("ROC-AUC", ascending=False).iloc[0]["Model"]
print("\nBest model:", best)
