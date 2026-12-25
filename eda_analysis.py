import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


# Load dataset
file_path = "Dataset/banking_fraud_working.csv"
df = pd.read_csv(file_path)

# Display first 5 records
print("First 5 Transactions:")
print(df.head())

# Fraud transactions by category
print("\nFraud Transactions by Category:")
print(df.groupby("category")["fraud"].sum().sort_values(ascending=False))


# Fraud Analysis by Category

fraud_by_category = df.groupby("category")["fraud"].sum().sort_values(ascending=False)

plt.figure(figsize=(12, 6))
sns.barplot(x=fraud_by_category.index, y=fraud_by_category.values)

plt.title("Fraud Transactions by Category")
plt.xlabel("Transaction Category")
plt.ylabel("Number of Fraud Transactions")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# Fraud vs Transaction Amount

plt.figure(figsize=(8, 6))
sns.boxplot(x="fraud", y="amount", data=df)

plt.title("Fraud vs Normal Transaction Amount")
plt.xlabel("Transaction Type (0 = Normal, 1 = Fraud)")
plt.ylabel("Transaction Amount")

plt.tight_layout()
plt.show()


# Fraud Percentage by Category

fraud_rate = df.groupby("category")["fraud"].mean() * 100

fraud_rate = fraud_rate.sort_values(ascending=False)

plt.figure(figsize=(12, 6))

sns.barplot(x=fraud_rate.index, y=fraud_rate.values)

plt.title("Fraud Percentage by Transaction Category")
plt.xlabel("Transaction Category")
plt.ylabel("Fraud Percentage (%)")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Fraud Transactions by Gender

fraud_by_gender = df.groupby("gender")["fraud"].sum()

plt.figure(figsize=(8, 5))

sns.barplot(x=fraud_by_gender.index, y=fraud_by_gender.values)

plt.title("Fraud Transactions by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Fraud Transactions")

plt.tight_layout()
plt.show()

# Fraud Percentage by Gender

fraud_gender_rate = df.groupby("gender")["fraud"].mean() * 100

plt.figure(figsize=(8, 5))

sns.barplot(x=fraud_gender_rate.index,
            y=fraud_gender_rate.values)

plt.title("Fraud Percentage by Gender")
plt.xlabel("Gender")
plt.ylabel("Fraud Percentage (%)")

plt.tight_layout()
plt.show()


plt.figure(figsize=(8, 5))

sns.boxplot(x="fraud", y="amount", data=df)

plt.title("Transaction Amount by Fraud Status")
plt.xlabel("Fraud (0 = Genuine, 1 = Fraud)")
plt.ylabel("Transaction Amount")

plt.tight_layout()
plt.show()

fraud_merchant = df[df["fraud"] == 1].groupby("merchant")["fraud"].count().sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 5))

sns.barplot(x=fraud_merchant.index, y=fraud_merchant.values)

plt.title("Top 10 Merchants by Fraud Transactions")
plt.xlabel("Merchant")
plt.ylabel("Number of Fraud Transactions")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

print("\nCustomer Age Distribution:")
print(df["age"].value_counts().sort_index())

print("\nFraud Transactions by Age Category:")
fraud_age = df[df["fraud"] == 1].groupby("age").size().sort_values(ascending=False)

print(fraud_age)

plt.figure(figsize=(8, 5))

sns.barplot(x=fraud_age.index, y=fraud_age.values)

plt.title("Fraud Transactions by Age Category")
plt.xlabel("Age Category")
plt.ylabel("Number of Fraud Transactions")

plt.tight_layout()
plt.show()

print("\n===== FRAUD ANALYSIS SUMMARY =====")

total_transactions = len(df)
fraud_transactions = df["fraud"].sum()
genuine_transactions = (df["fraud"] == 0).sum()

fraud_percentage = (fraud_transactions / total_transactions) * 100

print("Total Transactions:", total_transactions)
print("Fraud Transactions:", fraud_transactions)
print("Genuine Transactions:", genuine_transactions)
print("Fraud Percentage:", round(fraud_percentage, 2), "%")

print("Dataset Columns:", df.columns.tolist())

# Fraud vs Genuine Transaction Amount Boxplot

plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="fraud", y="amount")

plt.title("Fraud vs Genuine Transaction Amount")
plt.xlabel("Transaction Type (0 = Genuine, 1 = Fraud)")
plt.ylabel("Transaction Amount")

plt.savefig("fraud_vs_genuine_boxplot.png", dpi=300, bbox_inches="tight")
plt.show()