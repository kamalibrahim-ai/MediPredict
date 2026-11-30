import pandas as pd

# Load the dataset
df = pd.read_csv("data/diabetes.csv")

# # Display first 5 rows
# print(df.head())

# # Display dataset shape
# print("\nDataset Shape:")
# print(df.shape)

# # Display column names
# print("\nColumn Names:")
# print(df.columns)

# # Display dataset information
# print("\nDataset Information:")
# print(df.info())

# # Display statistical summary
# print("\nStatistical Summary:")
# print(df.describe())



# Count zeros in each column
print("\nZero Values Count:")
print((df == 0).sum())

# Count target classes
print("\nTarget Distribution:")
print(df["y"].value_counts())

# Target percentages
print("\nTarget Percentages:")
print(df["y"].value_counts(normalize=True) * 100)

# Check duplicated rows
print("\nDuplicated Rows:")
print(df.duplicated().sum())