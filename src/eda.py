# eda.py - Exploratory Data Analysis (EDA) of the churn data.
# Run from the repo root:  python src/eda.py
# All charts are saved as PNG images in reports/figures/ (we use them in the report).

import os                        # to create the folder for the images
import matplotlib.pyplot as plt  # the basic library for drawing charts
import seaborn as sns            # makes nicer charts with less code
from data import load_clean_data # our own function from data.py

# Folder where we save the images; create it if it does not exist yet.
FIG_DIR = "reports/figures"
os.makedirs(FIG_DIR, exist_ok=True)

# The three columns that contain numbers (all other columns are text).
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Load the clean data (Churn is 1 = left, 0 = stayed).
df = load_clean_data()


# ---- 1. Class balance: how many customers left vs. stayed ----
plt.figure(figsize=(5, 4))
sns.countplot(data=df, x="Churn")
plt.title("Class balance (0 = stayed, 1 = left)")
plt.savefig(f"{FIG_DIR}/class_balance.png")
plt.close()
# Print the same numbers as percentages (about 73% stayed, 27% left).
print(df["Churn"].value_counts(normalize=True) * 100)


# ---- 2. Histograms: how the values of each numeric column are spread ----
for col in NUMERIC_COLS:
    plt.figure(figsize=(6, 4))
    sns.histplot(data=df, x=col, hue="Churn", bins=30)
    plt.title(f"Histogram of {col}")
    plt.savefig(f"{FIG_DIR}/hist_{col}.png")
    plt.close()


# ---- 3. Box plots: compare each numeric column for stayed vs. left ----
for col in NUMERIC_COLS:
    plt.figure(figsize=(5, 4))
    sns.boxplot(data=df, x="Churn", y=col)
    plt.title(f"{col} by Churn")
    plt.savefig(f"{FIG_DIR}/box_{col}.png")
    plt.close()


# ---- 4. Correlation heatmap: which number columns move together ----
# Correlation goes from -1 to +1; near 0 means no relation.
corr = df[["SeniorCitizen"] + NUMERIC_COLS + ["Churn"]].corr()
plt.figure(figsize=(6, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation heatmap")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/correlation_heatmap.png")
plt.close()


# ---- 5. Bonus: churn rate (%) for each contract type ----
# The mean of a 0/1 column is the share of 1s, so mean * 100 = churn rate in %.
rate = df.groupby("Contract")["Churn"].mean() * 100
plt.figure(figsize=(6, 4))
rate.plot(kind="bar", rot=0)
plt.ylabel("Churn rate (%)")
plt.title("Churn rate by contract type")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/churn_rate_by_contract.png")
plt.close()

print("All charts saved in", FIG_DIR)
