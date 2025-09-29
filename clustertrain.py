import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("credit_risk_dataset.csv")

# Step 1: Feature selection
features = ["person_age", "person_income", "person_home_ownership",
            "person_emp_length", "loan_intent", "loan_grade", "loan_amnt",
            "loan_int_rate", "loan_percent_income",
            "cb_person_default_on_file", "cb_person_cred_hist_length"]

data = df[features].copy()

# Step 2: Convert categorical columns into numeric (one-hot encoding)
categorical_cols = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]
data = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

# Step 3: Scale numeric features
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# Step 4: Apply KMeans clustering (3 groups)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(scaled_data)

# Preview results
print(df[["person_age","person_income","loan_grade","loan_percent_income","cb_person_default_on_file","cluster"]].head())
