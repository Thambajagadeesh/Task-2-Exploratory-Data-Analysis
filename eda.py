import pandas as pd

df = pd.read_csv("dataset/data.csv")

print("First Five Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)
print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())
print("\nData Cleaning:")

print("Shape Before Cleaning:", df.shape)

df = df.drop_duplicates()

df = df.dropna()

df = df[df["price"] > 0]

df["date"] = pd.to_datetime(df["date"])

print("\nShape After Cleaning:", df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nRemaining Duplicate Records:")
print(df.duplicated().sum())

print("\nCleaned Dataset:")
print(df.head())
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("visualizations", exist_ok=True)

print("\nGenerating Histograms:")

columns = ["price", "bedrooms", "bathrooms", "sqft_living"]

for column in columns:
    plt.figure(figsize=(8, 5))
    sns.histplot(df[column], bins=30, kde=True)
    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"visualizations/{column}_histogram.png")
    plt.close()

print("\nGenerating Boxplots:")

for column in columns:
    plt.figure(figsize=(8, 5))
    sns.boxplot(y=df[column])
    plt.title(f"Boxplot of {column}")
    plt.tight_layout()
    plt.savefig(f"visualizations/{column}_boxplot.png")
    plt.close()

print("All histograms and boxplots saved successfully!")
print("\nCorrelation Analysis:")

numeric_df = df.select_dtypes(include="number")

correlation = numeric_df.corr()

print(correlation)

plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("House Price Correlation Heatmap")

plt.tight_layout()

plt.savefig("visualizations/correlation_heatmap.png")

plt.close()

print("\nCorrelation with House Price:")
print(correlation["price"].sort_values(ascending=False))

print("\nCorrelation heatmap saved successfully!")
print("\nGenerating Scatter Plots:")

features = ["sqft_living", "bedrooms",
            "bathrooms", "sqft_lot"]

for feature in features:
    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        data=df,
        x=feature,
        y="price",
        alpha=0.5
    )

    plt.title(f"{feature} vs House Price")
    plt.xlabel(feature)
    plt.ylabel("House Price")

    plt.tight_layout()
    plt.savefig(f"visualizations/{feature}_vs_price.png")
    plt.close()

print("All scatter plots saved successfully!")
print("\nGenerating Pairplot:")

pairplot_columns = [
    "price",
    "sqft_living",
    "bedrooms",
    "bathrooms"
]

pair_plot = sns.pairplot(
    df[pairplot_columns],
    diag_kind="hist",
    plot_kws={"alpha": 0.4}
)

pair_plot.savefig(
    "visualizations/pairplot.png",
    dpi=200
)

plt.close("all")

print("Pairplot saved successfully!")
print("\nSkewness Analysis:")

print(df.select_dtypes(include="number").skew())

print("\nHouse Price Anomaly Analysis:")

Q1 = df["price"].quantile(0.25)
Q3 = df["price"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = df[
    (df["price"] < lower_bound) |
    (df["price"] > upper_bound)
]

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)
print("Total Outliers:", len(outliers))

print("\nTop 10 Potential Anomalies:")

print(outliers.sort_values(
    "price", ascending=False
).head(10))

outliers.to_csv(
    "dataset/price_outliers.csv",
    index=False
)

print("\nAnomaly analysis completed successfully!")
import plotly.express as px

print("\nGenerating Interactive Visualizations:")

fig = px.scatter(
    df,
    x="sqft_living",
    y="price",
    color="bedrooms",
    hover_data=["city", "bathrooms"],
    title="Living Area vs House Price"
)

fig.write_html(
    "visualizations/interactive_scatter.html"
)

fig = px.histogram(
    df,
    x="price",
    nbins=50,
    title="Interactive House Price Distribution"
)

fig.write_html(
    "visualizations/interactive_histogram.html"
)

fig = px.box(
    df,
    x="bedrooms",
    y="price",
    title="House Price by Number of Bedrooms"
)

fig.write_html(
    "visualizations/interactive_boxplot.html"
)

print("Interactive visualizations saved successfully!")
print("\n========== FINAL EDA REPORT ==========")

print("Total Houses:", len(df))

print("Average House Price:", round(df["price"].mean(), 2))

print("Median House Price:", df["price"].median())

print("Minimum House Price:", df["price"].min())

print("Maximum House Price:", df["price"].max())

print("\nTop 5 Features Correlated with Price:")

print(
    correlation["price"]
    .drop("price")
    .sort_values(key=abs, ascending=False)
    .head(5)
)

print("\nTop 5 Cities by Average House Price:")

print(
    df.groupby("city")["price"]
    .mean()
    .sort_values(ascending=False)
    .head(5)
)

print("\nPrice Skewness:", df["price"].skew())

print("Total Price Outliers:", len(outliers))

print("Outlier Percentage:",
      round(len(outliers) / len(df) * 100, 2))

print("\nEDA Project Completed Successfully!")