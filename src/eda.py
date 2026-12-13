"""Exploratory data analysis (EDA) for the Telco customer churn dataset.

Run from the repository root:
    python src/eda.py

The charts are saved in reports/figures/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# Same order and colors in every chart, so the groups are easy to recognize.
STATUS_COLORS = {"No Churn": "#356A92", "Churn": "#C66B4E"}
STATUS_ORDER = list(STATUS_COLORS)
TEXT_COLOR = "#333333"

# column: (chart title, axis label with unit, histogram bin width)
NUMERICAL_FEATURES = {
    "tenure": ("Tenure", "Tenure (months)", 6),
    "MonthlyCharges": ("Monthly Charges", "Monthly charges (USD)", 5),
    "TotalCharges": ("Total Charges", "Total charges (USD)", 500),
}
CORRELATION_COLUMNS = ["SeniorCitizen", *NUMERICAL_FEATURES, "Churn"]


def load_data():
    """Read the CSV and prepare only the column types that the charts need.

    TODO: use load_clean_data() from src/data.py once it is merged into develop.
    Missing values are not filled here, because that is a data-cleaning decision.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)

    missing_columns = {*CORRELATION_COLUMNS, "Contract"} - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing columns in the dataset: {sorted(missing_columns)}")

    unexpected = set(df["Churn"].unique()) - {"Yes", "No"}
    if unexpected:
        raise ValueError(f"Unexpected values in Churn: {unexpected}")
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    df["Status"] = df["Churn"].map({0: "No Churn", 1: "Churn"})

    # TotalCharges is read as text because some rows contain a blank space.
    # Values that are not numbers become NaN, and pandas/seaborn skip them.
    for column in ["SeniorCitizen", *NUMERICAL_FEATURES]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        if df[column].isna().any():
            print(f"Note: {column} has {df[column].isna().sum()} missing or invalid values (not plotted).")
    return df


def set_chart_style():
    """Use one simple style for all charts."""
    sns.set_theme(
        style="whitegrid",
        rc={
            "text.color": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "axes.edgecolor": "#BBBBBB",
            "grid.color": "#E6E6E6",
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
        },
    )


def save_figure(fig, filename):
    """Save a figure as a 300 DPI PNG and close it to free memory."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {filename}")


def plot_class_distribution(df):
    """Bar chart of how many customers stayed and how many left."""
    counts = df["Status"].value_counts().reindex(STATUS_ORDER)
    percentages = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(counts.index, counts, color=STATUS_COLORS.values(), width=0.55)
    labels = [f"{n:,} ({p:.1f}%)" for n, p in zip(counts, percentages)]
    ax.bar_label(bars, labels=labels, padding=4)
    ax.set(title="Customer Churn Distribution", xlabel="", ylabel="Number of customers")
    ax.margins(y=0.1)
    ax.grid(axis="x", visible=False)
    save_figure(fig, "class_balance.png")

    print(f"\nClass distribution ({counts.sum():,} customers):")
    for status, label in zip(STATUS_ORDER, labels):
        print(f"  {status}: {label}")


def plot_feature_distributions(df):
    """One histogram and one box plot per numerical feature, grouped by churn."""
    for column, (title, axis_label, bin_width) in NUMERICAL_FEATURES.items():
        # The groups have very different sizes, so each one is scaled to 100%.
        # This compares the shapes instead of the group sizes.
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.histplot(
            data=df, x=column, hue="Status", hue_order=STATUS_ORDER, palette=STATUS_COLORS,
            binwidth=bin_width, stat="percent", common_norm=False, element="step",
            alpha=0.35, ax=ax,
        )
        ax.set(
            title=f"{title} Distribution by Churn Status",
            xlabel=axis_label,
            ylabel="Share of customers in each group (%)",
        )
        ax.get_legend().set_title("")
        ax.grid(axis="x", visible=False)
        save_figure(fig, f"hist_{column}.png")

        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.boxplot(
            data=df, x="Status", y=column, hue="Status", order=STATUS_ORDER,
            hue_order=STATUS_ORDER, palette=STATUS_COLORS, width=0.5, saturation=1,
            medianprops={"color": "white", "linewidth": 2},
            flierprops={"markersize": 3, "alpha": 0.5}, ax=ax,
        )
        ax.set(title=f"{title} by Churn Status", xlabel="", ylabel=axis_label)
        save_figure(fig, f"box_{column}.png")

    print("\nMedian value per group:")
    print(df.groupby("Status")[list(NUMERICAL_FEATURES)].median().reindex(STATUS_ORDER))


def plot_correlation_heatmap(df):
    """Pearson correlation between the numerical columns and churn (0 = No, 1 = Yes).

    Text categories such as Contract are left out, because giving them
    arbitrary numbers would produce meaningless correlations.
    """
    correlations = df[CORRELATION_COLUMNS].corr(method="pearson")

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        correlations, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, square=True,
        linewidths=1, cbar_kws={"label": "Pearson correlation coefficient"}, ax=ax,
    )
    ax.set_title("Correlation Between Numerical Features and Churn")
    ax.tick_params(axis="both", rotation=0, labelsize=10)
    save_figure(fig, "correlation_heatmap.png")

    print("\nPearson correlation with Churn (association, not causation):")
    print(correlations["Churn"].drop("Churn").round(2).to_string())


def plot_contract_churn_rate(df):
    """Percentage of customers who left, for each contract type."""
    # Churn is 0 or 1, so its mean is the churn rate.
    contracts = df.groupby("Contract")["Churn"].agg(["mean", "size"])
    contracts = contracts.sort_values("mean", ascending=False)
    rates = contracts["mean"] * 100
    names = [f"{name}\n(n = {size:,})" for name, size in contracts["size"].items()]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(names, rates, color=STATUS_COLORS["Churn"], width=0.55)
    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.set(title="Churn Rate by Contract Type", xlabel="", ylabel="Customers who churned (%)")
    ax.margins(y=0.1)
    ax.grid(axis="x", visible=False)
    save_figure(fig, "churn_rate_by_contract.png")

    print("\nChurn rate by contract type (%):")
    print(rates.round(1).to_string())


def main():
    df = load_data()
    set_chart_style()
    plot_class_distribution(df)
    plot_feature_distributions(df)
    plot_correlation_heatmap(df)
    plot_contract_churn_rate(df)


if __name__ == "__main__":
    main()
