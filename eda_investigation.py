import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set plotting style & directories
sns.set_theme(style="whitegrid")
os.makedirs("figures", exist_ok=True)
os.makedirs("data", exist_ok=True)

print("--- Project 2: Independent Exploratory Data Analysis & Visual Storytelling ---")

# 1. Load Real CSV Dataset
possible_paths = [
    Path("data/eda_dataset.csv"),
    Path("/content/eda_dataset.csv"),
    Path("/content/Student Mental health.csv"),
]

data_path = next((p for p in possible_paths if p.exists()), None)
if data_path is None:
    searched = "\n  - ".join(str(p) for p in possible_paths)
    raise FileNotFoundError(
        f"No CSV file found in any of:\n  - {searched}\n"
        "Place your CSV file in one of these paths or update possible_paths."
    )

df = pd.read_csv(data_path)
print(f"Loaded dataset from: {data_path} | Shape: {df.shape}")

# Identify numeric and categorical columns dynamically
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

if len(numeric_cols) < 2:
    raise ValueError(f"Expected at least 2 numeric columns, found: {numeric_cols}")

num_1 = numeric_cols[0]
num_2 = numeric_cols[1]
num_3 = numeric_cols[2] if len(numeric_cols) > 2 else None
cat_1 = cat_cols[0] if len(cat_cols) > 0 else None
cat_2 = cat_cols[1] if len(cat_cols) > 1 else None

# 2. Data Audit & Summary Statistics
print("\n--- Data Audit ---")
print(df.info())
print("\nSummary Statistics:")
print(df.describe(include="all"))
print("\nMissing Values:")
print(df.isna().sum())
print("\nDuplicate Rows:", df.duplicated().sum())

# 3. Substantive Aggregations
print("\n--- Analytical Aggregations ---")
if cat_1:
    agg_1 = df.groupby(cat_1, as_index=False)[num_1].mean()
    print(f"1. Mean {num_1} by {cat_1}:")
    print(agg_1)

if cat_1 and cat_2:
    agg_2 = df.groupby([cat_1, cat_2], as_index=False)[num_2].sum()
    print(f"\n2. Total {num_2} by {cat_1} and {cat_2}:")
    print(agg_2)
elif cat_1:
    agg_2 = df.groupby(cat_1, as_index=False)[num_2].sum()
    print(f"\n2. Total {num_2} by {cat_1}:")
    print(agg_2)

if cat_1:
    agg_3 = df.groupby(cat_1, as_index=False).agg(
        Mean_Num1=(num_1, "mean"),
        Median_Num2=(num_2, "median"),
        Count=(num_1, "count"),
    )
    print(f"\n3. Summary Metrics by {cat_1}:")
    print(agg_3)

if cat_1:
    group_cols = [cat_1, cat_2] if cat_2 else [cat_1]
    agg_4 = df.groupby(group_cols, as_index=False)[num_1].std()
    print(f"\n4. Standard Deviation of {num_1} by {', '.join(group_cols)}:")
    print(agg_4)

# 4. Generate & Save Each Chart as an Individual PNG
print("\n--- Generating Individual PNG Visualizations ---")


def save_chart(filename: str, title: str) -> None:
    plt.title(title)
    plt.tight_layout()
    out_file = Path("figures") / filename
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_file}")


# Fig 1: Histogram + KDE
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x=num_1, kde=True, color="steelblue")
save_chart("fig_01_hist_kde.png", f"Fig 1: Distribution of {num_1}")

# Fig 2: Boxplot across category (or full series fallback)
plt.figure(figsize=(8, 5))
if cat_1:
    sns.boxplot(data=df, x=cat_1, y=num_2, hue=cat_1, legend=False, palette="Set2")
    save_chart("fig_02_box_by_cat.png", f"Fig 2: {num_2} by {cat_1}")
else:
    sns.boxplot(data=df, y=num_2, color="Set2")
    save_chart("fig_02_box_by_cat.png", f"Fig 2: Boxplot of {num_2}")

# Fig 3: Category frequency or second numeric distribution
plt.figure(figsize=(8, 5))
if cat_1:
    sns.countplot(data=df, x=cat_1, hue=cat_1, legend=False, palette="viridis")
    save_chart("fig_03_counts.png", f"Fig 3: Frequency of {cat_1}")
else:
    sns.histplot(data=df, x=num_2, kde=True, color="teal")
    save_chart("fig_03_counts.png", f"Fig 3: Distribution of {num_2}")

# Fig 4: Scatterplot
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x=num_1,
    y=num_2,
    hue=cat_1 if cat_1 else None,
    alpha=0.65,
)
save_chart("fig_04_scatter.png", f"Fig 4: {num_1} vs. {num_2}")

# Fig 5: Barplot of mean metric
plt.figure(figsize=(8, 5))
if cat_2:
    sns.barplot(
        data=df, x=cat_2, y=num_1, hue=cat_2, legend=False,
        errorbar=None, palette="coolwarm"
    )
    save_chart("fig_05_bar_mean.png", f"Fig 5: Mean {num_1} by {cat_2}")
elif cat_1:
    sns.barplot(
        data=df, x=cat_1, y=num_1, hue=cat_1, legend=False,
        errorbar=None, palette="coolwarm"
    )
    save_chart("fig_05_bar_mean.png", f"Fig 5: Mean {num_1} by {cat_1}")
else:
    sns.barplot(data=df[[num_1, num_2]], errorbar=None, palette="coolwarm")
    save_chart("fig_05_bar_mean.png", f"Fig 5: Mean Comparison ({num_1} vs. {num_2})")

# Fig 6: Violin plot
plt.figure(figsize=(8, 5))
if cat_1:
    sns.violinplot(data=df, x=cat_1, y=num_1, hue=cat_1, legend=False, palette="muted")
    save_chart("fig_06_violin.png", f"Fig 6: {num_1} Density by {cat_1}")
else:
    sns.violinplot(data=df, y=num_1, color="muted")
    save_chart("fig_06_violin.png", f"Fig 6: Violin Plot of {num_1}")

# Fig 7: Line trend
plt.figure(figsize=(8, 5))
if cat_1 and cat_2:
    grouped_line = df.groupby([cat_2, cat_1], as_index=False)[num_2].mean()
    sns.lineplot(data=grouped_line, x=cat_2, y=num_2, hue=cat_1, marker="o")
    save_chart("fig_07_line_trend.png", f"Fig 7: Mean {num_2} Across {cat_2} by {cat_1}")
else:
    sns.lineplot(data=df.reset_index(), x="index", y=num_2, marker="o")
    save_chart("fig_07_line_trend.png", f"Fig 7: {num_2} Across Row Index")

# Fig 8: KDE plot
plt.figure(figsize=(8, 5))
if cat_1:
    sns.kdeplot(data=df, x=num_1, hue=cat_1, common_norm=False)
    save_chart("fig_08_kde.png", f"Fig 8: KDE of {num_1} by {cat_1}")
else:
    sns.kdeplot(data=df, x=num_1, fill=True)
    save_chart("fig_08_kde.png", f"Fig 8: KDE of {num_1}")

# Fig 9: Second boxplot
plt.figure(figsize=(8, 5))
if cat_2:
    sns.boxplot(data=df, x=cat_2, y=num_2, hue=cat_2, legend=False, palette="pastel")
    save_chart("fig_09_box_secondary.png", f"Fig 9: {num_2} by {cat_2}")
elif cat_1:
    sns.boxplot(data=df, x=cat_1, y=num_1, hue=cat_1, legend=False, palette="pastel")
    save_chart("fig_09_box_secondary.png", f"Fig 9: {num_1} by {cat_1}")
else:
    sns.boxplot(data=df, y=num_1, color="pastel")
    save_chart("fig_09_box_secondary.png", f"Fig 9: Boxplot of {num_1}")

# Fig 10: Correlation heatmap
plt.figure(figsize=(8, 6))
corr_cols = numeric_cols[:8]
corr = df[corr_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
save_chart("fig_10_correlation_heatmap.png", "Fig 10: Numeric Correlation Heatmap")

print("\nAll 10 individual PNG files have been saved to figures/.")
