# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 2: Statistics with Python

## Chapter 14: Matplotlib and Seaborn — Visualization for Analysis

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain the Figure/Axes architecture of Matplotlib and use the object-oriented API to build multi-panel figures
2. Customize plots: titles, axis labels, tick formatting, colors, legends, and annotations
3. Save publication-quality figures at appropriate resolution and format
4. Select the appropriate chart type for a given data type and analytical question
5. Use Seaborn's `hue`, `size`, and `style` parameters to encode additional variables
6. Build small-multiple figures using `FacetGrid`
7. Apply the data-ink ratio principle to produce clean, informative charts
8. Choose between linear and log scales correctly
9. Apply colorblind-safe palettes
10. Write chart titles that state the finding rather than merely labeling the content

---

### Introduction

Across Chapters 10 through 13, you have produced dozens of charts — histograms, box plots, KDE plots, ECDFs, scatter plots, regression plots, pair plots, and heatmaps. Each was introduced at the moment it was needed to illustrate a statistical concept. You have been using Matplotlib and Seaborn; you just have not stopped to understand their architecture or the principles behind good visualization.

This chapter does both. The first half is technical: the Matplotlib Figure/Axes object model, the full customization toolkit, and a systematic catalog of chart types organized by the question they answer. The second half is principled: the choices that separate an informative chart from a misleading one, a clear chart from a cluttered one, a professional deliverable from a rough draft.

Visualization is the skill that most directly affects how your analytical work is received. A correctly computed p-value buried in undifferentiated output is less convincing than the same finding presented in a well-designed chart with a title that states the conclusion. Analysis is only as effective as its communication, and charts are the primary medium of that communication in data analytics.

There is also a forward-looking purpose. In Section 5, you will visualize model outputs — ROC curves, precision-recall curves, learning curves, feature importance plots, confusion matrix heatmaps, and residual plots. All of these are Matplotlib/Seaborn outputs built on the foundations of this chapter. Getting comfortable with the full API now means those model evaluation plots will feel familiar rather than new.

---

### 14.1 The Matplotlib Architecture

#### The Two-Level Object Model

Every Matplotlib visualization is built around two objects:

- **Figure** (`fig`): the entire canvas — the window, the image file, the white space around everything
- **Axes** (`ax`): a single plot within the Figure — the coordinate system, the data, the labels, the title

One Figure can contain one or many Axes objects (subplots). Each Axes is independent: it has its own x-axis, y-axis, title, and data. The Figure is just the container.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="colorblind")
rng = np.random.default_rng(42)

# Single Axes — the most common case
fig, ax = plt.subplots(figsize=(8, 5))

x = np.linspace(0, 10, 200)
ax.plot(x, np.sin(x), color="steelblue", linewidth=2)
ax.set_title("A Simple Line Chart")
ax.set_xlabel("x")
ax.set_ylabel("sin(x)")

plt.tight_layout()
plt.show()
```

`plt.subplots()` returns a tuple `(fig, ax)`. Assigning both to named variables gives you explicit control over each. This is the **object-oriented (OO) API** — the recommended approach for all but the simplest one-off plots.

#### Single vs. Multi-Panel Figures

`plt.subplots(nrows, ncols)` creates a grid of Axes objects. For a single row or column, `axes` is a 1D array; for a grid, it is a 2D array. Use `.flat` to iterate over all axes regardless of shape:

```python
# 2×3 grid of subplots
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for i, ax in enumerate(axes.flat):
    ax.hist(rng.normal(i, 1, 200), bins=25,
            color=f"C{i}", alpha=0.75, edgecolor="white")
    ax.set_title(f"Panel {i+1}")
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")

plt.suptitle("Six Distributions — A Multi-Panel Figure",
             fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("outputs/multipanel_example.png", dpi=150, bbox_inches="tight")
plt.show()
```

`plt.suptitle()` adds a title for the entire Figure (not any individual Axes). `y=1.02` lifts it above the top subplot.

#### The OO API vs. the `plt.` Functional API

You will see two styles in tutorials and documentation:

```python
# Functional API — quick but less controllable
plt.figure(figsize=(8, 5))
plt.plot(x, np.sin(x))
plt.title("Sine Wave")
plt.xlabel("x")
plt.show()

# Object-oriented API — explicit, controllable, composable
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x, np.sin(x))
ax.set_title("Sine Wave")
ax.set_xlabel("x")
plt.show()
```

**Use the OO API for all analytical work.** The functional API is fine for a quick exploratory sketch, but it becomes ambiguous when you have multiple Axes — Matplotlib has to guess which Axes you mean with each `plt.` call. The OO API is unambiguous: every method call goes on the specific `ax` object you intend.

One practical difference in method names:

| Functional API | OO API |
|---|---|
| `plt.title("...")` | `ax.set_title("...")` |
| `plt.xlabel("...")` | `ax.set_xlabel("...")` |
| `plt.xlim(0, 10)` | `ax.set_xlim(0, 10)` |
| `plt.legend()` | `ax.legend()` |
| `plt.xticks(...)` | `ax.set_xticks(...)` |

The prefix changes from `plt.` (functional) to `ax.set_` (OO), but the concept is the same.

#### Saving Figures

```python
# Save to file — always call before plt.show()
plt.savefig(
    "outputs/my_chart.png",
    dpi=150,               # Resolution: 72 for screen, 150–300 for print/reports
    bbox_inches="tight",   # Trim whitespace around the figure
    facecolor="white",     # Ensure white background (not transparent)
    format="png"           # png for presentations/reports, svg for scalable, pdf for print
)

# Common formats and their uses
# PNG:  raster, good for web and slide decks
# SVG:  vector, scales without pixelation — ideal for HTML reports
# PDF:  vector, high quality for print
# EPS:  vector, for LaTeX documents
```

Always call `savefig()` before `plt.show()` — `plt.show()` clears the figure, so saving after showing produces an empty file.

---

### 14.2 Customizing Plots

Customization serves communication: every element you add or modify should make the chart easier to read and interpret. The goal is not decoration — it is clarity.

#### Titles and Labels

```python
fig, ax = plt.subplots(figsize=(10, 6))
revenue = rng.lognormal(8.0, 0.5, 200)
ax.hist(revenue, bins=35, color="steelblue", alpha=0.75, edgecolor="white")

# Title — should state the finding or describe the chart clearly
ax.set_title(
    "Revenue Distribution Is Right-Skewed — Median Better Represents\nTypical Transaction",
    fontsize=13, fontweight="bold", pad=15
)

# Axis labels — always include units
ax.set_xlabel("Transaction Revenue ($)", fontsize=12)
ax.set_ylabel("Number of Transactions", fontsize=12)

# Tick label size
ax.tick_params(axis="both", labelsize=10)
```

A title like "Revenue Distribution" describes the chart type. A title like "Revenue Distribution Is Right-Skewed — Median Better Represents Typical Transaction" states the finding. The second is a professional deliverable; the first is a draft.

#### Tick Formatting

Raw numbers on axes are often hard to read. Format them with currency symbols, commas, or percentages:

```python
import matplotlib.ticker as ticker

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# ── Currency formatting ───────────────────────────────────
ax = axes[0]
ax.hist(revenue, bins=30, color="steelblue", alpha=0.75, edgecolor="white")
ax.xaxis.set_major_formatter(ticker.FuncFormatter(
    lambda x, _: f"${x:,.0f}"
))
ax.set_title("Revenue ($)")

# ── Thousands with K ─────────────────────────────────────
ax = axes[1]
counts = rng.integers(0, 50000, 100)
ax.bar(range(len(counts[:10])), counts[:10], color="steelblue", alpha=0.75)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(
    lambda y, _: f"{y/1000:.0f}K" if y >= 1000 else f"{y:.0f}"
))
ax.set_title("Counts (K format)")

# ── Percentage ───────────────────────────────────────────
ax = axes[2]
rates = rng.uniform(0, 0.35, 10)
ax.bar(range(10), rates, color="steelblue", alpha=0.75)
ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1, decimals=0))
ax.set_title("Conversion Rate (%)")

plt.suptitle("Tick Formatting Examples", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/tick_formatting.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Colors

```python
# Named colors
ax.bar(categories, values, color="steelblue")
ax.plot(x, y,              color="tomato")
ax.scatter(x, y,           color="mediumseagreen")

# Hex codes for precise brand colors
ax.bar(categories, values, color="#2563EB")    # Brand blue

# Seaborn palettes — always prefer these for multi-category charts
colors = sns.color_palette("colorblind", n_colors=6)
for i, (cat, val) in enumerate(zip(categories, values)):
    ax.bar(cat, val, color=colors[i])

# View available palettes
sns.palplot(sns.color_palette("colorblind"))
sns.palplot(sns.color_palette("Set2"))
sns.palplot(sns.color_palette("Blues", n_colors=8))    # Sequential

# Diverging palette — for data centered at zero (e.g., correlation matrices)
sns.palplot(sns.color_palette("RdBu_r", n_colors=11))
```

#### Legends

```python
fig, ax = plt.subplots(figsize=(10, 6))

for region, color in zip(["East", "West", "North", "South"],
                          sns.color_palette("colorblind", 4)):
    data = rng.lognormal(8.0 + 0.1 * i, 0.5, 150)
    sns.kdeplot(data, ax=ax, color=color, linewidth=2, label=region, fill=True, alpha=0.12)

# Legend placement
ax.legend(
    title="Region",
    loc="upper right",        # Location: 'upper right', 'lower left', 'center', etc.
    framealpha=0.9,           # Legend box transparency
    fontsize=10,
    title_fontsize=11
)

ax.set_title("Revenue Distribution by Region")
ax.set_xlabel("Revenue ($)")
plt.tight_layout()
plt.show()
```

**When to omit the legend:** If every line or bar is already labeled directly on the chart via annotations, a separate legend is redundant and adds clutter. For charts with only one series, no legend is needed. When in doubt, annotate the lines directly:

```python
# Direct annotation — cleaner than a legend for line charts
for region, color, data_mean in zip(["East","West","North","South"],
                                     sns.color_palette("colorblind", 4),
                                     [53000, 34000, 24000, 19000]):
    ax.axhline(data_mean, color=color, linewidth=1.5)
    ax.text(ax.get_xlim()[1] * 1.01, data_mean, region,
            color=color, va="center", fontsize=10)
```

#### Annotating Specific Points

```python
fig, ax = plt.subplots(figsize=(10, 6))
x_data = rng.uniform(5000, 25000, 60)
y_data = 2.5 * x_data + rng.normal(0, 12000, 60)

ax.scatter(x_data, y_data, alpha=0.6, color="steelblue",
           edgecolors="white", s=50)

# Annotate the highest-revenue point
max_idx = np.argmax(y_data)
ax.annotate(
    f"Highest: ${y_data[max_idx]:,.0f}",
    xy=(x_data[max_idx], y_data[max_idx]),        # Point to annotate
    xytext=(x_data[max_idx] - 5000, y_data[max_idx] + 8000),    # Text position
    arrowprops=dict(arrowstyle="->", color="tomato", linewidth=1.5),
    fontsize=10, color="tomato"
)

ax.set_xlabel("Advertising Spend ($)")
ax.set_ylabel("Monthly Revenue ($)")
ax.set_title("Revenue vs. Advertising Spend")
plt.tight_layout()
plt.show()
```

---

### 14.3 Chart Types and When to Use Each

The most consequential visualization decision is choosing the right chart type. Every chart type is designed to answer a specific class of question. Using the wrong chart produces misleading or unreadable output even when the data is correct.

#### Decision Framework

```
What question are you answering?
│
├── How is this variable distributed?
│       → Histogram, KDE, Box plot, Violin plot, ECDF
│
├── How do groups compare on a metric?
│       → Bar chart, Grouped bar, Dot plot, Box plot by group
│
├── What is the relationship between two variables?
│       → Scatter plot, Regression plot, Pair plot, Heatmap
│
├── What proportion does each part contribute?
│       → Stacked bar, (not pie — see note below)
│
└── How does this value change over time?
        → Line chart, Area chart
```

#### Distribution Charts

Already covered in Chapter 10. Quick reference:

```python
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
data = rng.lognormal(8.0, 0.6, 300)
df_regional = pd.DataFrame({
    "revenue": np.concatenate([
        rng.lognormal(8.3, 0.5, 80),
        rng.lognormal(8.1, 0.55, 70),
        rng.lognormal(7.9, 0.5, 80),
        rng.lognormal(7.7, 0.55, 70),
    ]),
    "region": ["East"]*80 + ["West"]*70 + ["North"]*80 + ["South"]*70
})

# Histogram
axes[0, 0].hist(data, bins=35, color="steelblue", alpha=0.75, edgecolor="white")
axes[0, 0].set_title("Histogram\nBest for: shape, one variable")

# KDE
sns.kdeplot(data, ax=axes[0, 1], color="steelblue", linewidth=2, fill=True, alpha=0.3)
axes[0, 1].set_title("KDE Plot\nBest for: smooth shape, comparing groups")

# Box plot
sns.boxplot(data=df_regional, x="region", y="revenue",
            ax=axes[0, 2], palette="colorblind")
axes[0, 2].set_title("Box Plot\nBest for: five-number summary, outliers")

# Violin plot
sns.violinplot(data=df_regional, x="region", y="revenue",
               ax=axes[1, 0], palette="colorblind", inner="quartile")
axes[1, 0].set_title("Violin Plot\nBest for: full shape by group")

# ECDF
sns.ecdfplot(data, ax=axes[1, 1], color="steelblue", linewidth=2)
axes[1, 1].set_title("ECDF\nBest for: exact percentiles, no bin choice")

# Strip plot (alternative for small datasets)
sns.stripplot(data=df_regional, x="region", y="revenue",
              ax=axes[1, 2], palette="colorblind", alpha=0.4, jitter=True, size=4)
axes[1, 2].set_title("Strip Plot\nBest for: small datasets, show every point")

plt.suptitle("Distribution Chart Types — Reference", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("outputs/distribution_chart_types.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Comparison Charts

```python
fig, axes = plt.subplots(1, 3, figsize=(16, 6))

# Simulated data: revenue by region and product
regions  = ["East", "West", "North", "South"]
products = ["Laptop", "Monitor", "Keyboard"]
rev_data = {
    "region":  regions * 3,
    "product": [p for p in products for _ in regions],
    "revenue": [248750, 182100, 118400, 89300,    # Laptop
                142300, 98700,  65200, 49100,    # Monitor
                 38400, 27600, 18900, 14200],    # Keyboard
}
df_comp = pd.DataFrame(rev_data)

# Simple bar chart
region_totals = df_comp.groupby("region")["revenue"].sum().reset_index()
region_totals = region_totals.sort_values("revenue", ascending=False)
sns.barplot(data=region_totals, x="region", y="revenue",
            palette="colorblind", ax=axes[0])
axes[0].yaxis.set_major_formatter(ticker.FuncFormatter(
    lambda y, _: f"${y/1000:.0f}K"
))
axes[0].set_title("Total Revenue by Region\n(Simple Bar)")
axes[0].set_xlabel("Region")
axes[0].set_ylabel("Revenue ($K)")

# Grouped bar chart — two variables
sns.barplot(data=df_comp, x="region", y="revenue",
            hue="product", palette="colorblind", ax=axes[1])
axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(
    lambda y, _: f"${y/1000:.0f}K"
))
axes[1].set_title("Revenue by Region and Product\n(Grouped Bar)")
axes[1].set_xlabel("Region")
axes[1].set_ylabel("Revenue ($K)")
axes[1].legend(title="Product")

# Horizontal bar — better for many categories or long labels
region_totals_h = region_totals.copy()
axes[2].barh(region_totals_h["region"][::-1],
             region_totals_h["revenue"][::-1],
             color=sns.color_palette("colorblind", 4))
axes[2].xaxis.set_major_formatter(ticker.FuncFormatter(
    lambda x, _: f"${x/1000:.0f}K"
))
axes[2].set_title("Total Revenue by Region\n(Horizontal Bar — better for labels)")

plt.suptitle("Comparison Chart Types", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("outputs/comparison_chart_types.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### A Note on Pie Charts

Pie charts should be used rarely and cautiously. The human visual system is poor at comparing angles and arc lengths, making pie charts the least accurate chart type for communicating proportions. A bar chart ordered by value is almost always more readable.

When are pies acceptable? When you have two to three categories and one dominant category (e.g., 78% vs. 22%) that you want to emphasize as a simple majority/minority comparison. Even then, a single horizontal bar chart (a "part-of-whole" bar) is more accurate.

```python
# A comparison: pie vs. bar for the same data
proportions = [0.35, 0.28, 0.22, 0.15]
labels       = ["East", "West", "North", "South"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Pie — hard to rank accurately
axes[0].pie(proportions, labels=labels, autopct="%1.1f%%",
            colors=sns.color_palette("colorblind", 4),
            startangle=90)
axes[0].set_title("Pie Chart — Angles are Hard to Compare")

# Bar — immediately rankable
bars = axes[1].bar(labels, proportions,
                   color=sns.color_palette("colorblind", 4))
axes[1].yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
for bar, val in zip(bars, proportions):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.0%}", ha="center", va="bottom", fontsize=11)
axes[1].set_ylim(0, 0.45)
axes[1].set_title("Bar Chart — Easier to Rank and Compare")

plt.suptitle("Same Data: Bar Charts Communicate Proportions More Accurately",
             fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig("outputs/pie_vs_bar.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Composition Charts: Stacked Bar

```python
fig, ax = plt.subplots(figsize=(10, 6))

regions     = ["East", "West", "North", "South"]
laptop_rev  = [248750, 182100, 118400, 89300]
monitor_rev = [142300,  98700,  65200, 49100]
keyboard_rev = [38400,  27600,  18900, 14200]

colors = sns.color_palette("colorblind", 3)
x      = np.arange(len(regions))
width  = 0.5

b1 = ax.bar(x, laptop_rev,   width, label="Laptop",   color=colors[0])
b2 = ax.bar(x, monitor_rev,  width, label="Monitor",  color=colors[1],
            bottom=laptop_rev)
b3 = ax.bar(x, keyboard_rev, width, label="Keyboard", color=colors[2],
            bottom=[l + m for l, m in zip(laptop_rev, monitor_rev)])

ax.set_xticks(x)
ax.set_xticklabels(regions)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(
    lambda y, _: f"${y/1000:.0f}K"
))
ax.set_xlabel("Region")
ax.set_ylabel("Revenue")
ax.set_title("Product Revenue Mix by Region\n(Stacked Bar — shows total and composition)")
ax.legend(title="Product", loc="upper right")
plt.tight_layout()
plt.savefig("outputs/stacked_bar.png", dpi=150, bbox_inches="tight")
plt.show()
```

Stacked bars show both total value (the bar height) and composition (the segments). They work well when you have a clear total that matters. They become hard to read with more than four segments — in that case, consider a grouped bar or a series of small multiples.

#### Time Series: Line Chart

```python
# Monthly revenue over two years
months = pd.date_range(start="2023-01", periods=24, freq="MS")
rev_ts = pd.Series(
    42000 + np.cumsum(rng.normal(1500, 3000, 24)),
    index=months
)

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(rev_ts.index, rev_ts.values,
        color="steelblue", linewidth=2.5, marker="o",
        markersize=5, markerfacecolor="white", markeredgewidth=1.5)

# Shade a recession / event period
ax.axvspan(pd.Timestamp("2023-07"), pd.Timestamp("2023-10"),
           alpha=0.15, color="tomato", label="Supply disruption")

ax.yaxis.set_major_formatter(ticker.FuncFormatter(
    lambda y, _: f"${y:,.0f}"
))
ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(interval=3))
plt.xticks(rotation=45)

ax.set_xlabel("Month")
ax.set_ylabel("Monthly Revenue ($)")
ax.set_title("Revenue Grew Steadily Despite Mid-2023 Supply Disruption",
             fontsize=12)
ax.legend()
plt.tight_layout()
plt.savefig("outputs/time_series.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

### 14.4 Seaborn's Statistical Plotting Layer

Seaborn is built on Matplotlib but adds a statistical layer that makes common analytical visualizations easier and more informative. Understanding how they relate prevents confusion when you need to customize a Seaborn plot.

**The relationship:** Every Seaborn plot is drawn on a Matplotlib Axes. After calling a Seaborn function, the resulting Axes can be customized with standard Matplotlib OO API methods (`ax.set_title()`, `ax.set_xlabel()`, etc.). Seaborn is a higher-level interface — it handles color palettes, faceting, and statistical overlays automatically.

#### `hue`, `size`, and `style`: Encoding Additional Variables

These three parameters encode a third (and fourth) variable into a two-dimensional chart, extending what can be communicated without adding another panel:

```python
# Sample data: customer transactions
customers_df = pd.DataFrame({
    "tenure":      rng.integers(1, 72, 200),
    "revenue":     rng.lognormal(7.8, 0.6, 200),
    "region":      rng.choice(["East","West","North","South"], 200),
    "tier":        rng.choice(["Bronze","Silver","Gold","Platinum"], 200,
                               p=[0.45, 0.30, 0.18, 0.07]),
    "is_active":   rng.choice([True, False], 200, p=[0.78, 0.22]),
})

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# hue — color encodes a categorical third variable
sns.scatterplot(
    data=customers_df,
    x="tenure", y="revenue",
    hue="region",               # Color by region
    palette="colorblind",
    alpha=0.7, s=50,
    ax=axes[0]
)
axes[0].set_title("Revenue vs. Tenure\nhue = Region")
axes[0].set_xlabel("Tenure (months)")
axes[0].set_ylabel("Revenue ($)")

# size — marker size encodes a numeric third variable
sns.scatterplot(
    data=customers_df,
    x="tenure", y="revenue",
    size="revenue",             # Size by revenue magnitude
    hue="region",
    palette="colorblind",
    sizes=(20, 300),            # Min and max marker size
    alpha=0.6,
    ax=axes[1]
)
axes[1].set_title("Revenue vs. Tenure\nhue = Region, size = Revenue")
axes[1].set_xlabel("Tenure (months)")
axes[1].set_ylabel("Revenue ($)")
axes[1].legend(loc="upper left", fontsize=8)

# style — marker shape encodes a categorical variable
sns.scatterplot(
    data=customers_df[customers_df["tier"].isin(["Silver","Gold","Platinum"])],
    x="tenure", y="revenue",
    hue="tier",
    style="tier",               # Shape by tier
    palette="colorblind",
    markers={"Silver": "o", "Gold": "s", "Platinum": "D"},
    alpha=0.7, s=60,
    ax=axes[2]
)
axes[2].set_title("Revenue vs. Tenure\nhue + style = Tier")
axes[2].set_xlabel("Tenure (months)")
axes[2].set_ylabel("Revenue ($)")

plt.suptitle("Encoding Additional Variables with hue, size, and style",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/hue_size_style.png", dpi=150, bbox_inches="tight")
plt.show()
```

**Guidelines for encoding additional variables:**
- **`hue`** is the most readable encoding — use it first
- **`style`** is good for distinguishing groups in black-and-white prints
- **`size`** should be used sparingly — it is harder to read accurately than color or shape
- Never encode more than three variables in a single panel — use small multiples instead

#### FacetGrid: Small Multiples

Small multiples (faceting) repeat the same chart for each subgroup, placing them side by side. This is often cleaner than encoding a variable in color, especially when there are many categories or when the overlap between groups makes a single panel hard to read.

```python
# The same chart, one panel per region
g = sns.FacetGrid(
    customers_df,
    col="region",           # One column per region
    col_wrap=2,             # Wrap to 2 columns
    height=4,               # Height of each panel
    aspect=1.3,             # Width = aspect × height
    sharex=True,            # Same x-axis scale across panels
    sharey=True             # Same y-axis scale across panels
)

g.map_dataframe(
    sns.histplot,
    x="revenue",
    bins=25,
    color="steelblue",
    alpha=0.75
)

g.set_titles(col_template="{col_name} Region")
g.set_axis_labels("Monthly Revenue ($)", "Count")
g.figure.suptitle("Revenue Distribution by Region (Small Multiples)",
                   fontsize=13, y=1.02)

g.savefig("outputs/facet_grid.png", dpi=150, bbox_inches="tight")
plt.show()
```

FacetGrid can also facet by row and column simultaneously:

```python
g2 = sns.FacetGrid(
    customers_df[customers_df["tier"].isin(["Silver", "Gold"])],
    row="tier",
    col="region",
    height=3, aspect=1.2,
    margin_titles=True
)
g2.map_dataframe(sns.scatterplot, x="tenure", y="revenue",
                 alpha=0.5, s=25, color="steelblue")
g2.set_axis_labels("Tenure (months)", "Revenue ($)")
g2.figure.suptitle("Revenue vs. Tenure by Tier and Region", y=1.02)
plt.tight_layout()
g2.savefig("outputs/facet_grid_2d.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

### 14.5 Visualization Best Practices for Analysts

The technical skills in sections 14.1–14.4 let you produce any chart you want. The principles in this section determine whether the chart you produce is actually useful.

#### The Data-Ink Ratio

Edward Tufte coined the term **data-ink ratio**: the proportion of a chart's ink (pixels) that encodes actual data, as opposed to decorative elements.

$$\text{Data-ink ratio} = \frac{\text{Ink used to display data}}{\text{Total ink in the chart}}$$

Maximize the data-ink ratio by removing everything that does not carry information. This includes: heavy gridlines, chartjunk (3D effects, unnecessary gradients, decorative borders), redundant labels, and excessive tick marks.

```python
# Before: cluttered default chart
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

regions  = ["East", "West", "North", "South"]
values   = [248750, 182100, 118400, 89300]
colors   = sns.color_palette("colorblind", 4)

# ── Before (cluttered) ───────────────────────────────────
ax = axes[0]
bars = ax.bar(regions, values, color=colors, edgecolor="black",
              linewidth=1.5, width=0.6)
ax.set_title("Revenue by Region", fontsize=14, fontweight="bold")
ax.set_xlabel("Region", fontsize=12)
ax.set_ylabel("Revenue ($)", fontsize=12)
ax.grid(axis="y", linestyle="-", linewidth=0.8, color="grey", alpha=0.5)
ax.set_facecolor("#F0F0F0")
ax.spines["top"].set_visible(True)
ax.spines["right"].set_visible(True)
# Add data labels
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 2000,
            f"${bar.get_height():,.0f}", ha="center", fontsize=9)

# ── After (clean) ─────────────────────────────────────────
ax = axes[1]
# Sort by value (most important insight is often the ranking)
sorted_idx = np.argsort(values)[::-1]
sorted_reg = [regions[i] for i in sorted_idx]
sorted_val = [values[i]  for i in sorted_idx]

bars = ax.barh(sorted_reg, sorted_val, color="steelblue", alpha=0.85, height=0.6)

# Remove top and right spines
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)

# Minimal grid
ax.xaxis.grid(True, linestyle="--", linewidth=0.5, color="grey", alpha=0.4)
ax.set_axisbelow(True)

# Direct value labels — eliminate the need for axis tick numbers
for bar in bars:
    ax.text(bar.get_width() + 2000, bar.get_y() + bar.get_height()/2,
            f"${bar.get_width()/1000:.0f}K",
            va="center", ha="left", fontsize=11, color="steelblue")

ax.set_xlim(0, max(sorted_val) * 1.18)
ax.set_xlabel("")
ax.xaxis.set_visible(False)    # Labels serve same purpose; axis is redundant
ax.set_title("East Region Generates 2× West Region Revenue",
             fontsize=12, fontweight="bold", pad=10)

plt.suptitle("Data-Ink Ratio: Before (Left) vs. After (Right)",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/data_ink_ratio.png", dpi=150, bbox_inches="tight")
plt.show()
```

The "after" chart removed: the background fill, heavy borders, the y-axis (replaced by direct labels), the gridlines (replaced by minimal dashed lines), and the vertical orientation (replaced by horizontal, which is easier to read for labeled bars).

#### Choosing Scales

**Start at zero for bar charts.** Bar length is proportional to value — if the y-axis does not start at zero, the visual proportion of bars misrepresents the ratio of values. A bar chart starting at 80,000 makes a difference of 10,000 look as large as a difference of 80,000.

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
categories = ["Q1", "Q2", "Q3", "Q4"]
values_q   = [84200, 88100, 91300, 94700]

# Misleading — axis does not start at zero
axes[0].bar(categories, values_q, color="steelblue", alpha=0.8)
axes[0].set_ylim(80000, 100000)
axes[0].set_title("Misleading: Q4 Looks 4× Larger Than Q1", fontsize=11)
axes[0].yaxis.set_major_formatter(ticker.FuncFormatter(lambda y,_: f"${y:,.0f}"))

# Correct — axis starts at zero
axes[1].bar(categories, values_q, color="steelblue", alpha=0.8)
axes[1].set_ylim(0, 110000)
axes[1].set_title("Correct: Proportional Bars Starting at Zero", fontsize=11)
axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(lambda y,_: f"${y:,.0f}"))

plt.suptitle("Bar Charts Must Start at Zero", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/zero_baseline.png", dpi=150, bbox_inches="tight")
plt.show()
```

**Log scale for data spanning multiple orders of magnitude.** When values range from 10 to 10,000,000, a linear scale compresses all small values into an indistinguishable band at the bottom.

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
x = np.arange(1, 21)
y = 2 ** x    # Exponential growth

axes[0].plot(x, y, color="steelblue", linewidth=2, marker="o", markersize=5)
axes[0].set_title("Linear Scale — Growth Invisible Until End")
axes[0].set_xlabel("Period")
axes[0].set_ylabel("Value")

axes[1].plot(x, y, color="steelblue", linewidth=2, marker="o", markersize=5)
axes[1].set_yscale("log")
axes[1].set_title("Log Scale — Consistent Growth Rate Visible Throughout")
axes[1].set_xlabel("Period")
axes[1].set_ylabel("Value (log scale)")

plt.suptitle("When to Use Log Scale: Exponential Growth", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/log_scale.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Color for Meaning, Not Decoration

Use color purposefully:

- **Categorical data:** Use qualitative palettes (`colorblind`, `Set2`, `tab10`). Each category gets a distinct color.
- **Sequential data** (low to high): Use sequential palettes (`Blues`, `Greens`, `YlOrRd`). Darker = higher.
- **Diverging data** (negative to positive, centered at zero): Use diverging palettes (`RdBu_r`, `coolwarm`). Neutral center, diverging extremes.
- **Single-series charts:** Use one color consistently. Do not color bars differently just because the categories are different — that implies a categorical distinction that does not exist.

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Wrong: meaningless color variation
axes[0].bar(["A","B","C","D"],
            [40, 65, 50, 80],
            color=sns.color_palette("colorblind", 4))
axes[0].set_title("Wrong: Color Implies Categories\n(They're all the same type)")

# Correct: single color for single series
axes[1].bar(["A","B","C","D"],
            [40, 65, 50, 80],
            color="steelblue", alpha=0.85)
axes[1].set_title("Correct: Single Color for Single Series")

# Correct: color highlights a specific bar
bar_colors = ["steelblue"] * 4
bar_colors[3] = "tomato"    # Highlight the highest
axes[2].bar(["A","B","C","D"],
            [40, 65, 50, 80],
            color=bar_colors, alpha=0.85)
axes[2].text(3, 83, "Highest", ha="center", color="tomato", fontsize=10)
axes[2].set_title("Correct: Color Highlights One Meaningful Bar")

plt.suptitle("Color as Meaning vs. Color as Decoration", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/color_meaning.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Accessibility: Colorblind-Safe Palettes

Approximately 8% of men and 0.5% of women have some form of color vision deficiency. The most common form (red-green colorblindness) makes the default Matplotlib color cycle difficult to distinguish.

Always use Seaborn's `"colorblind"` palette for categorical data in analytical deliverables:

```python
# Default palette — problematic for red-green colorblindness
# sns.set_palette("deep")    # The default

# Colorblind-safe
sns.set_palette("colorblind")

# Preview both
fig, axes = plt.subplots(2, 1, figsize=(10, 4))
palettes = [sns.color_palette("tab10"), sns.color_palette("colorblind")]
names    = ["Default (tab10) — Some pairs hard to distinguish",
            "Colorblind-safe — All pairs distinguishable"]
for ax, pal, name in zip(axes, palettes, names):
    sns.palplot(pal, ax=None)
    ax.set_title(name)

plt.tight_layout()
plt.savefig("outputs/colorblind_palettes.png", dpi=150, bbox_inches="tight")
plt.show()
```

For continuous colormaps, `"viridis"` and `"cividis"` are both perceptually uniform and colorblind-safe. Avoid `"jet"` (the old Matplotlib default) — it is neither.

#### Titles That State the Finding

This is the single most impactful habit change for analytical communication. Compare:

| Descriptive title (a label) | Finding title (a conclusion) |
|---|---|
| "Revenue by Region" | "East Generates 40% of Total Revenue Despite 35% of Customer Base" |
| "Monthly Sales Trend" | "Sales Recovered to Pre-2023 Levels by Q4" |
| "Customer Satisfaction Scores" | "Satisfaction Dropped 12 Points Following Wait Time Increase" |
| "Advertising Spend vs. Revenue" | "Each $1 of Advertising Generates $2.50 in Expected Revenue" |

The finding title turns a chart into an argument. A reader can scan the titles of a 10-page report and understand the key conclusions without examining every chart in detail. This is how analysts communicate to decision-makers.

```python
# Demonstrate with the regression chart from Chapter 13
fig, ax = plt.subplots(figsize=(10, 6))

ad_spend = rng.normal(15000, 4500, 80)
revenue  = 2.5 * ad_spend + rng.normal(30000, 15000, 80)

ax.scatter(ad_spend, revenue, alpha=0.6, color="steelblue",
           edgecolors="white", s=50)

# Regression line
slope, intercept, r_value, _, _ = stats.linregress(ad_spend, revenue)
x_line = np.linspace(ad_spend.min(), ad_spend.max(), 200)
ax.plot(x_line, intercept + slope * x_line, color="tomato", linewidth=2.5)

ax.text(0.05, 0.93,
        f"R² = {r_value**2:.2f}\nSlope = ${slope:.2f}/$ ad spend",
        transform=ax.transAxes, fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

ax.set_xlabel("Monthly Advertising Spend ($)")
ax.set_ylabel("Monthly Revenue ($)")
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x,_: f"${x:,.0f}"))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y,_: f"${y:,.0f}"))

# Finding title — not "Revenue vs. Advertising Spend"
ax.set_title("Each $1 of Advertising Spend Generates $2.50 in Expected Revenue\n"
             f"(r = {r_value:.2f}, R² = {r_value**2:.2f})", fontsize=12)

plt.tight_layout()
plt.savefig("outputs/finding_title_example.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

### A Complete Visualization Report

Here is a template for producing a multi-panel analytical report — the kind of output you would present in a business review or submit as part of an analytical deliverable.

```python
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import numpy as np
import pandas as pd
from scipy import stats

sns.set_theme(style="whitegrid", palette="colorblind")
rng = np.random.default_rng(42)

# ── Generate a realistic dataset ─────────────────────────────
n = 400
df = pd.DataFrame({
    "region":      rng.choice(["East","West","North","South"], n,
                               p=[0.35,0.28,0.22,0.15]),
    "product":     rng.choice(["Laptop","Monitor","Keyboard"], n,
                               p=[0.38,0.35,0.27]),
    "revenue":     rng.lognormal(8.0, 0.6, n),
    "tenure":      rng.integers(1, 72, n),
    "satisfaction":rng.integers(5, 11, n),
})
df["revenue"] *= (1 + 0.003 * df["tenure"])

# ── 4-panel analytical report ────────────────────────────────
fig = plt.figure(figsize=(16, 12))
fig.suptitle("Customer Revenue Analysis — Q1 2024\nExecutive Summary",
             fontsize=16, fontweight="bold", y=0.98)

gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.30)

# Panel 1: Revenue distribution by region
ax1 = fig.add_subplot(gs[0, 0])
order = (df.groupby("region")["revenue"]
           .median()
           .sort_values(ascending=False)
           .index.tolist())
sns.boxplot(data=df, x="region", y="revenue", order=order,
            palette="colorblind", ax=ax1)
ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y,_: f"${y:,.0f}"))
ax1.set_title("East Region Has Highest Median Revenue\nand Most Variability",
              fontsize=11)
ax1.set_xlabel("")
ax1.set_ylabel("Revenue ($)")

# Panel 2: Revenue trend with product breakdown
ax2 = fig.add_subplot(gs[0, 1])
prod_region = df.groupby(["region","product"])["revenue"].mean().reset_index()
prod_region = prod_region[prod_region["region"].isin(["East","West"])]
sns.barplot(data=prod_region, x="region", y="revenue",
            hue="product", palette="colorblind", ax=ax2)
ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y,_: f"${y:,.0f}"))
ax2.set_title("Laptops Drive Highest Revenue\nAcross All Regions",
              fontsize=11)
ax2.set_xlabel("")
ax2.set_ylabel("Mean Revenue ($)")
ax2.legend(title="Product", fontsize=9)

# Panel 3: Tenure vs Revenue scatter
ax3 = fig.add_subplot(gs[1, 0])
sns.scatterplot(data=df, x="tenure", y="revenue",
                hue="region", palette="colorblind",
                alpha=0.5, s=30, ax=ax3)
slope, intercept, r, _, _ = stats.linregress(df["tenure"], df["revenue"])
x_range = np.linspace(df["tenure"].min(), df["tenure"].max(), 200)
ax3.plot(x_range, intercept + slope * x_range,
         color="black", linewidth=2, linestyle="--",
         label=f"Trend (r={r:.2f})")
ax3.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y,_: f"${y:,.0f}"))
ax3.set_title(f"Longer-Tenured Customers Spend Modestly More\n(r = {r:.2f})",
              fontsize=11)
ax3.set_xlabel("Customer Tenure (months)")
ax3.set_ylabel("Revenue ($)")
ax3.legend(fontsize=8)

# Panel 4: Satisfaction distribution
ax4 = fig.add_subplot(gs[1, 1])
region_order = (df.groupby("region")["satisfaction"]
                  .mean()
                  .sort_values(ascending=False)
                  .index.tolist())
sns.violinplot(data=df, x="region", y="satisfaction",
               order=region_order, palette="colorblind",
               inner="quartile", ax=ax4)
ax4.set_title("Satisfaction Scores Consistent Across Regions\nNo Significant Regional Differences",
              fontsize=11)
ax4.set_xlabel("")
ax4.set_ylabel("Satisfaction Score (1–10)")

plt.savefig("outputs/analytical_report.png", dpi=150, bbox_inches="tight")
plt.show()
print("Report saved.")
```

This four-panel layout — distribution by group, comparison by category, relationship scatter, and second distribution — covers the four most common analytical questions and serves as a template you can adapt for any dataset.

---

### Chapter Summary

This chapter has given you the complete visualization toolkit for analytical work:

- **The Matplotlib Figure/Axes architecture** is the foundation of all Python visualization. Use the object-oriented API (`fig, ax = plt.subplots()`), which is unambiguous and composable. Every Seaborn chart is a Matplotlib Axes.
- **Customization** — titles, labels, tick formatting, colors, legends, and annotations — serves communication. Every element should make the chart clearer, not more decorated.
- **Chart selection** follows the question: distribution charts for shape; comparison charts for group differences; relationship charts for associations; composition charts for proportions; line charts for time trends. Bar charts must start at zero. Pie charts are rarely the best choice.
- **Seaborn extends Matplotlib** with a statistical layer. `hue`, `size`, and `style` encode additional variables. `FacetGrid` creates small multiples — the same chart for each subgroup — which is often cleaner than encoding a fourth variable.
- **The data-ink ratio principle** says: remove everything that does not carry information. Clean, minimal charts communicate more effectively than cluttered, decorated ones.
- **Always use colorblind-safe palettes** (`"colorblind"` for categorical, `"viridis"` for sequential). Color should carry meaning, not decoration.
- **Finding titles** — titles that state the analytical conclusion rather than merely describing the chart content — are the single most impactful habit for analytical communication.

---

### Key Terms

**Figure** — The outermost Matplotlib container. Represents the entire canvas or image file.

**Axes** — A single plot within a Figure. Has its own coordinate system, data, labels, and title.

**Object-oriented (OO) API** — The Matplotlib API where `fig` and `ax` are explicit objects with methods called on them. Preferred for analytical work.

**`plt.subplots()`** — Creates a Figure and one or more Axes. Returns `(fig, ax)` or `(fig, axes_array)`.

**`plt.tight_layout()`** — Automatically adjusts subplot parameters to prevent overlapping labels and titles.

**Data-ink ratio** — The proportion of a chart's visual elements that encode actual data (Tufte). Maximize by removing decorative elements.

**Small multiples (FacetGrid)** — A set of identical charts, each showing a different subset of the data. More readable than encoding many variables in a single panel.

**Sequential palette** — A color palette that progresses from light to dark, encoding ordered data (e.g., `Blues`, `viridis`).

**Diverging palette** — A palette centered at a neutral midpoint with contrasting colors at each extreme, for data centered at zero (e.g., `RdBu_r`).

**Qualitative palette** — A palette of distinct colors for categorical data (e.g., `colorblind`, `Set2`).

**Log scale** — An axis where equal distances represent equal multiplicative ratios rather than equal additive differences. Use for data spanning multiple orders of magnitude.

**Finding title** — A chart title that states the analytical conclusion rather than describing the chart type or variables. Turns a chart into an argument.

---

### Review Questions

1. What is the difference between a Figure and an Axes in Matplotlib? Why does it matter for multi-panel charts?
2. You are comparing the proportion of customers in four satisfaction segments across five regions. You have 20 combinations. What chart type would you use, and why?
3. A bar chart's y-axis starts at 85,000 instead of 0. The tallest bar is at 98,000 and the shortest at 86,000. What visual distortion does this create, and what is the potential consequence for a decision-maker?
4. Explain the data-ink ratio principle using a specific example of something you would remove from a chart to improve it.
5. When is a log scale appropriate and when is it misleading? Give one example of each.
6. A colleague's chart has eight different colors because there are eight product categories. They have used a qualitative palette, but the chart is still hard to read. What alternatives to color would you suggest?

---

### Exercises

**Exercise 14.1 — The OO API**

Create a 2×2 figure containing four different chart types on the same dataset (use any dataset from earlier chapters). Each panel must have:
- A finding title (not a descriptive label)
- Labeled axes with units
- Colorblind-safe colors
- Formatted tick labels (currency, percentage, or K/M as appropriate)

Save the figure at 150 dpi.

**Exercise 14.2 — Chart Type Selection**

For each of the following analytical questions, state which chart type you would use and why. Then produce the chart using simulated data:

1. What is the distribution of transaction values, and is it skewed?
2. How does average revenue compare across five product categories?
3. Is there a relationship between customer tenure and satisfaction score?
4. What proportion of revenue comes from each region, and how does that compare to last year?
5. How has monthly active users changed over 24 months, and when did growth accelerate?

**Exercise 14.3 — Encoding Multiple Variables**

Using the customer dataset from section 14.4:
1. Produce a scatter plot of tenure vs. revenue, encoded with: `hue=region`, `style=is_active`, and a regression line for each region
2. Produce a FacetGrid version of the same chart — one panel per region
3. Write a two-sentence comparison: when would you prefer the encoded single-panel version, and when would you prefer the FacetGrid version?

**Exercise 14.4 — Before and After**

Take any chart you produced in Chapters 10–13 and improve it following the principles of section 14.5:
1. Apply the data-ink ratio: remove at least three decorative elements
2. Write a finding title
3. Ensure colorblind-safe colors
4. Add formatted tick labels with units
5. Annotate the key data point (highest bar, most extreme outlier, regression slope)

Produce side-by-side before/after panels and write a paragraph explaining each change made.

**Exercise 14.5 — A Visualization Report**

Using any dataset with at least 500 rows, 3 numeric variables, and 2 categorical variables, produce a four-panel analytical report in a single Figure following the template from section 14.5. Each panel must:
- Use the appropriate chart type for the question it answers
- Have a finding title
- Be fully labeled and formatted
- Use colorblind-safe colors

Include a Markdown cell below the figure with five bullet-point findings that a non-technical executive could act on.

---

### Challenge Problem

**Exercise 14.6 — The Model Evaluation Preview**

In Section 5, you will visualize machine learning model outputs. This exercise builds the visualization infrastructure before you build the models.

**Part A:** Simulate a binary classification model's outputs:
```python
rng = np.random.default_rng(42)
n   = 500
y_true  = rng.integers(0, 2, n)          # True labels (0 or 1)
y_scores = rng.beta(2 + y_true * 3, 5 - y_true * 2, n)  # Predicted probabilities
```

**Part B:** Produce the following four model evaluation plots (look up the formulas if needed — you will use them fully in Section 5):

1. **Score Distribution:** Histogram of `y_scores`, colored by `y_true`. How well does the model separate the two classes?
2. **ROC Curve:** Plot True Positive Rate (sensitivity) vs. False Positive Rate (1-specificity) for all possible thresholds. Add the diagonal "random classifier" baseline. Annotate the AUC.
3. **Precision-Recall Curve:** Plot Precision vs. Recall for all thresholds.
4. **Calibration Plot:** Bin predictions into deciles, plot mean predicted probability (x) vs. mean actual proportion (y). Add the "perfect calibration" diagonal.

**Part C:** For each chart, write the finding title and a two-sentence interpretation.

*Note: You do not yet need to know what AUC means mechanistically — that is Section 5 material. The goal here is to build the visualization before you need it, so when the concept is introduced, you are not simultaneously learning the chart and the concept.*

---

*This completes Section 2: Statistics with Python.*

> **Section 2 Complete.** You have now built the statistical foundation that every predictive model in Section 5 depends on. NumPy arrays are the format scikit-learn expects. Pandas DataFrames are how you load and prepare data. Descriptive statistics guide your preprocessing decisions. Probability distributions underlie every model output. Hypothesis tests validate feature selection and model comparisons. Correlation and regression are the simplest form of the models you will extend. Visualization is how you communicate all of it.
>
> **Section 3** introduces data wrangling — the practical work of taking data from its raw, messy, real-world form and making it analysis-ready. You will use Pandas at full depth: merging datasets, handling missing values, reshaping structures, parsing dates, and building repeatable cleaning pipelines. Clean data is a prerequisite for valid analysis and reliable models, and Section 3 gives you the tools to produce it.

---

*Chapter 14 of 14 — Section 2: Statistics with Python*

---

## Appendix B: Statistical Reference — Formulas and Critical Values

### B.1 Descriptive Statistics Formulas

| Statistic | Formula | Pandas Method |
|---|---|---|
| Sample mean | $\bar{x} = \frac{1}{n}\sum x_i$ | `.mean()` |
| Sample variance | $s^2 = \frac{1}{n-1}\sum(x_i-\bar{x})^2$ | `.var()` |
| Sample std dev | $s = \sqrt{s^2}$ | `.std()` |
| Coefficient of variation | $CV = s/\bar{x} \times 100$ | — |
| IQR | $Q_3 - Q_1$ | `.quantile(0.75) - .quantile(0.25)` |
| Skewness | $\frac{n}{(n-1)(n-2)}\sum\left(\frac{x_i-\bar{x}}{s}\right)^3$ | `.skew()` |

### B.2 Confidence Interval Formulas

| Parameter | Formula | Degrees of freedom |
|---|---|---|
| Population mean (σ unknown) | $\bar{x} \pm t^*_{n-1} \cdot \frac{s}{\sqrt{n}}$ | $n-1$ |
| Difference of means (Welch's) | $(\bar{x}_1-\bar{x}_2) \pm t^* \cdot SE_{\text{diff}}$ | Welch-Satterthwaite |
| Population proportion | Wilson interval via `proportion_confint()` | — |

### B.3 Hypothesis Test Summary

| Test | Statistic | Use case | Python function |
|---|---|---|---|
| One-sample t | $t = (\bar{x}-\mu_0)/(s/\sqrt{n})$ | Mean vs. known value | `stats.ttest_1samp()` |
| Two-sample t (Welch) | $t = (\bar{x}_1-\bar{x}_2)/SE_{\text{diff}}$ | Compare two means | `stats.ttest_ind(equal_var=False)` |
| Paired t | $t = \bar{d}/(s_d/\sqrt{n})$ | Before/after same subjects | `stats.ttest_rel()` |
| Chi-square | $\chi^2 = \sum(O-E)^2/E$ | Categorical independence | `stats.chi2_contingency()` |
| One-way ANOVA | $F = MS_{\text{between}}/MS_{\text{within}}$ | Compare 3+ group means | `stats.f_oneway()` |

### B.4 Effect Size Reference

| Measure | Negligible | Small | Medium | Large |
|---|---|---|---|---|
| Cohen's d | < 0.20 | 0.20–0.50 | 0.50–0.80 | > 0.80 |
| Pearson r | < 0.10 | 0.10–0.30 | 0.30–0.50 | > 0.50 |
| Cramér's V | < 0.10 | 0.10–0.30 | 0.30–0.50 | > 0.50 |
| R² | < 0.01 | 0.01–0.09 | 0.09–0.25 | > 0.25 |

### B.5 Critical t-Values (Two-Tailed, α = 0.05)

| df | t* | df | t* | df | t* |
|---|---|---|---|---|---|
| 5 | 2.571 | 20 | 2.086 | 60 | 2.000 |
| 10 | 2.228 | 25 | 2.060 | 80 | 1.990 |
| 15 | 2.131 | 30 | 2.042 | 100 | 1.984 |
| ∞ | 1.960 | 40 | 2.021 | 120 | 1.980 |

### B.6 Common `scipy.stats` Functions Reference

```python
from scipy import stats

# Distributions
stats.norm(loc=mu, scale=sigma)          # Normal
stats.t(df=n-1)                          # Student's t
stats.binom(n=n, p=p)                    # Binomial
stats.poisson(mu=lam)                    # Poisson
stats.chi2(df=k)                         # Chi-square

# Each distribution object supports:
dist.pdf(x)       # Probability density at x (continuous)
dist.pmf(k)       # Probability mass at k (discrete)
dist.cdf(x)       # P(X ≤ x)
dist.ppf(q)       # Inverse CDF: x such that P(X ≤ x) = q
dist.mean()       # Expected value
dist.std()        # Standard deviation

# Hypothesis tests
stats.ttest_1samp(data, popmean)         # One-sample t
stats.ttest_ind(a, b, equal_var=False)   # Welch's two-sample t
stats.ttest_rel(before, after)           # Paired t
stats.chi2_contingency(table)            # Chi-square
stats.f_oneway(g1, g2, g3, g4)          # One-way ANOVA
stats.tukey_hsd(g1, g2, g3, g4)         # Tukey's HSD post-hoc
stats.pearsonr(x, y)                     # Pearson correlation + p-value
stats.spearmanr(x, y)                    # Spearman correlation + p-value
stats.linregress(x, y)                   # Simple linear regression
stats.shapiro(data)                      # Shapiro-Wilk normality test
```

---

*End of Section 2: Statistics with Python*
*Next: Section 3 — Introduction to Data Wrangling*
