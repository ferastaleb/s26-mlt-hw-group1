# data.py - load and clean the Telco churn data.
# Other files use it like this:  from data import load_clean_data

import pandas as pd  # pandas is the library we use to work with tables

# The place where the CSV file lives (path from the repo root).
DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_clean_data(path=DATA_PATH):
    # Read the CSV file into a table (a DataFrame).
    df = pd.read_csv(path)

    # Remove the customerID column, because an ID does not help predict churn.
    df = df.drop(columns=["customerID"])

    # Change TotalCharges from text to numbers; blank cells become empty (NaN).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # The 11 empty cells are new customers who have not paid yet, so use 0.
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Change the target to numbers: "Yes" (left) becomes 1, "No" (stayed) becomes 0.
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Give the clean table back to whoever called this function.
    return df


# This part runs only when we start this file directly: python src/data.py
if __name__ == "__main__":
    # Load the raw file so we can look at it before cleaning.
    raw = pd.read_csv(DATA_PATH)

 # Show how many rows and columns the raw file has.
    print("Raw shape (rows, columns):", raw.shape)

  # Show the type of each column (number or text).
    print(raw.dtypes)

 # Show the first 5 rows so we can see what the data looks like.
    print(raw.head())

 # Count the blank TotalCharges cells (they look like a space " ").
    print("Blank TotalCharges:", (raw["TotalCharges"] == " ").sum())

# Load the clean version using our function above.
    df = load_clean_data()

# Show the shape after cleaning (one column less, because customerID is gone).
    print("Clean shape:", df.shape)

 # Check that no empty cells are left anywhere in the table.
    print("Empty cells left:", df.isna().sum().sum())

 # Show how many customers stayed (0) and how many left (1).
    print(df["Churn"].value_counts())
