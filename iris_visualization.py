from sklearn.datasets import load_iris
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

# ── Style ──────────────────────────────────────────────────────────────────────
PALETTE = {"Setosa": "#4C72B0", "Versicolor": "#DD8452", "Virginica": "#55A868"}
sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
})

# ── Data ───────────────────────────────────────────────────────────────────────
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = (
    pd.Categorical(iris.target)
    .rename_categories({0: "Setosa", 1: "Versicolor", 2: "Virginica"})
)

print(df.head())
print(f"\n{df.shape[0]} samples · {df['species'].nunique()} species\n")

# ── 1. Histogram – coloured by species ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
for species, grp in df.groupby("species"):
    ax.hist(
        grp["sepal length (cm)"],
        bins=15,
        alpha=0.7,
        label=species,
        color=PALETTE[species],
        edgecolor="white",
        linewidth=0.5,
    )
ax.set_xlabel("Sepal Length (cm)")
ax.set_ylabel("Count")
ax.set_title("Sepal Length Distribution by Species")
ax.legend(title="Species", frameon=False)
ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
fig.tight_layout()
fig.savefig("histogram.png", dpi=150)
plt.close(fig)

# ── 2. Scatter Plot – coloured & annotated ────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
for species, grp in df.groupby("species"):
    ax.scatter(
        grp["sepal length (cm)"],
        grp["petal length (cm)"],
        label=species,
        color=PALETTE[species],
        alpha=0.8,
        s=55,
        edgecolors="white",
        linewidths=0.4,
    )
ax.set_xlabel("Sepal Length (cm)")
ax.set_ylabel("Petal Length (cm)")
ax.set_title("Sepal Length vs. Petal Length")
ax.legend(title="Species", frameon=False)
fig.tight_layout()
fig.savefig("scatter.png", dpi=150)
plt.close(fig)

# ── 3. Bar Chart – horizontal, value-labelled ─────────────────────────────────
counts = df["species"].value_counts().sort_values()
colors = [PALETTE[s] for s in counts.index]

fig, ax = plt.subplots(figsize=(6, 3.5))
bars = ax.barh(counts.index, counts.values, color=colors, edgecolor="white", height=0.55)
ax.bar_label(bars, padding=4, fontsize=10)
ax.set_xlabel("Count")
ax.set_title("Samples per Species")
ax.set_xlim(0, counts.max() * 1.15)
ax.xaxis.set_major_locator(ticker.MultipleLocator(10))
fig.tight_layout()
fig.savefig("bar_chart.png", dpi=150)
plt.close(fig)

print("Saved: histogram.png · scatter.png · bar_chart.png")