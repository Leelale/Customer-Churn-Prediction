import pandas as pd
import joblib

from sklearn.preprocessing import RobustScaler, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# -----------------------------------
# LOAD TRAIN DATA
# -----------------------------------
df_train = pd.read_csv(
    "dataset/Telco-Customer-Churn-dataset-Train.csv",
    index_col=0
)

X = df_train.drop("Churn", axis=1)
y = df_train["Churn"]

# -----------------------------------
# PREPROCESSING
# -----------------------------------
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = list(set(X.columns) - set(num_cols))

encoder = OrdinalEncoder()
X[cat_cols] = encoder.fit_transform(X[cat_cols])

scaler = RobustScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# -----------------------------------
# LOGISTIC REGRESSION
# -----------------------------------
logreg = LogisticRegression(max_iter=1000)
logreg.fit(X, y)

joblib.dump(logreg, "models/model_logreg.pkl")

# -----------------------------------
# RANDOM FOREST
# -----------------------------------
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)
rf.fit(X, y)

joblib.dump(rf, "models/model_rf.pkl")

print("✅ Models trained and saved successfully!")
