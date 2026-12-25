
import pandas as pd

# Load the banking fraud dataset
file_path = "Dataset/banking_fraud_working.csv"

df = pd.read_csv(file_path)

# Total transactions
print("Total Transactions:", len(df))

# Fraud distribution
print("\nFraud Distribution:")
print(df["fraud"].value_counts())

# Fraud percentage
print("\nFraud Percentage:")
print(df["fraud"].value_counts(normalize=True) * 100)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nColumn Data Types:")
print(df.dtypes)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())







