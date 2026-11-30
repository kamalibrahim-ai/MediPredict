import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import joblib
from imblearn.over_sampling import SMOTE


BASE_DIR = Path(__file__).resolve().parent.parent

def save_preprocessors(imputer, scaler):

    output_dir = BASE_DIR / "preprocessing" / "saved"
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(imputer, output_dir / "imputer.pkl")
    joblib.dump(scaler, output_dir / "scaler.pkl")

def handle_zero_values(df):

    zero_columns = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    df[zero_columns] = df[zero_columns].replace(0, np.nan)

    return df

# Load dataset

df = pd.read_csv(BASE_DIR / "data" / "diabetes.csv")

# Apply function
df = handle_zero_values(df)

# # Check zeros
# print(df[["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]].isna().sum())

# # Check columns that should keep their zeros
# print("Pregnancies zeros:", (df["Pregnancies"] == 0).sum())
# print("Target zeros:", (df["y"] == 0).sum())

# Separating X and y
X = df.drop("y", axis=1)
y = df["y"]

feature_names = X.columns.to_numpy(dtype=str)

# # Check Separating to X, Y
# print("X shape:", X.shape)
# print("y shape:", y.shape)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# # Check Separating to Training, Testing, Validation
# print("Training:", X_train.shape)
# print("Validation:", X_val.shape)
# print("Testing:", X_test.shape)

def handle_missing_values(X_train, X_val, X_test):

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)

    X_val = imputer.transform(X_val)

    X_test = imputer.transform(X_test)

    return X_train, X_val, X_test, imputer

X_train, X_val, X_test, imputer = handle_missing_values(
    X_train, X_val, X_test
)

# # Check Missing values
# print("Missing values in train:", np.isnan(X_train).sum())
# print("Missing values in validation:", np.isnan(X_val).sum())
# print("Missing values in test:", np.isnan(X_test).sum())

def scale_data(X_train, X_val, X_test):

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)

    X_val = scaler.transform(X_val)

    X_test = scaler.transform(X_test)

    return X_train, X_val, X_test, scaler

X_train, X_val, X_test, scaler = scale_data(
    X_train, X_val, X_test
)

# # Check Scaling
# print("Training mean:", X_train.mean(axis=0))
# print("Training std:", X_train.std(axis=0))

save_preprocessors(imputer, scaler)

def balance_data(X_train, y_train):

    smote = SMOTE(random_state=42)

    X_train_balanced, y_train_balanced = smote.fit_resample(
        X_train, y_train
    )

    return X_train_balanced, y_train_balanced

# # Show original data
# print("Before SMOTE:")
# print(y_train.value_counts())

X_train_smote, y_train_smote = balance_data(X_train, y_train)

# # Check SMOTE
# print("After SMOTE:")
# print(pd.Series(y_train_smote).value_counts())

output_dir = BASE_DIR / "preprocessing" / "saved"
output_dir.mkdir(parents=True, exist_ok=True)

np.savez(
    output_dir / "processed_data.npz",

    feature_names=feature_names,

    X_train=X_train,
    y_train=y_train,

    X_train_smote=X_train_smote,
    y_train_smote=y_train_smote,

    X_val=X_val,
    y_val=y_val,

    X_test=X_test,
    y_test=y_test
)

data = np.load(output_dir / "processed_data.npz")

print("Feature names:")
print(data["feature_names"])

# # Check data_processed
# data = np.load(output_dir / "processed_data.npz")

# print("X_train:", data["X_train"].shape)
# print("X_train_smote:", data["X_train_smote"].shape)
# print("X_val:", data["X_val"].shape)
# print("X_test:", data["X_test"].shape)