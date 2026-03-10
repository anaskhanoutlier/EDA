

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# SECTION 1: GENERATE / LOAD DATASET
# ─────────────────────────────────────────

def generate_education_dataset(n=500, seed=42):
    """
    Simulates India district-level education & socioeconomic dataset.
    Columns: district, state, literacy_rate, school_count, teachers_per_1000,
             avg_income, dropout_rate, urban_population_pct, year
    """
    np.random.seed(seed)
    states = ['Uttar Pradesh', 'Bihar', 'Maharashtra', 'Tamil Nadu',
              'Rajasthan', 'West Bengal', 'Madhya Pradesh', 'Karnataka',
              'Gujarat', 'Kerala']

    state_literacy = {
        'Kerala': 94, 'Maharashtra': 83, 'Tamil Nadu': 80,
        'Karnataka': 76, 'Gujarat': 79, 'West Bengal': 77,
        'Rajasthan': 66, 'Madhya Pradesh': 69, 'Uttar Pradesh': 67, 'Bihar': 61
    }

    data = []
    for i in range(n):
        state = np.random.choice(states)
        base_literacy = state_literacy[state]
        literacy = np.clip(np.random.normal(base_literacy, 8), 40, 99)
        income = np.random.normal(45000 + literacy * 300, 8000)
        teachers = np.random.normal(3.5 + literacy * 0.02, 0.5)
        schools = int(np.random.normal(150 + literacy * 2, 40))
        dropout = np.clip(100 - literacy + np.random.normal(0, 5), 1, 60)
        urban_pct = np.clip(np.random.normal(35 + literacy * 0.3, 12), 5, 95)
        year = np.random.choice([2018, 2019, 2020, 2021, 2022])

        data.append({
            'district'          : f"District_{i+1:03d}",
            'state'             : state,
            'literacy_rate'     : round(literacy, 2),
            'school_count'      : max(schools, 20),
            'teachers_per_1000' : round(max(teachers, 0.5), 2),
            'avg_income'        : round(max(income, 15000), 0),
            'dropout_rate'      : round(dropout, 2),
            'urban_population_pct': round(urban_pct, 2),
            'year'              : year
        })

    return pd.DataFrame(data)


# ─────────────────────────────────────────
# SECTION 2: DATA CLEANING & PREPROCESSING
# ─────────────────────────────────────────

def clean_data(df):
    """Data cleaning pipeline."""
    print("\n━━━ DATA CLEANING ━━━")
    print(f"  Raw shape: {df.shape}")

    # Introduce some nulls for demo
    np.random.seed(0)
    null_idx = np.random.choice(df.index, size=15, replace=False)
    df.loc[null_idx[:8], 'avg_income'] = np.nan
    df.loc[null_idx[8:], 'school_count'] = np.nan

    print(f"\n  Missing values before cleaning:")
    print(df.isnull().sum()[df.isnull().sum() > 0].to_string(header=False))

    # Fill numeric nulls with median
    for col in df.select_dtypes(include=np.number).columns:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"  Filled '{col}' nulls with median = {median_val:.2f}")

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"\n  Duplicates removed: {before - len(df)}")

    # Outlier detection via IQR for literacy_rate
    Q1 = df['literacy_rate'].quantile(0.25)
    Q3 = df['literacy_rate'].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df['literacy_rate'] < Q1 - 1.5*IQR) |
                  (df['literacy_rate'] > Q3 + 1.5*IQR)]
    print(f"  Outliers in literacy_rate: {len(outliers)}")

    print(f"\n  Clean shape: {df.shape}")
    return df


def feature_engineering(df):
    """Create new features from existing ones."""
    df = df.copy()
    df['income_per_school']     = df['avg_income'] / df['school_count']
    df['literacy_category']     = pd.cut(df['literacy_rate'],
                                          bins=[0, 60, 75, 85, 100],
                                          labels=['Low', 'Medium', 'High', 'Very High'])
    df['high_urban']            = (df['urban_population_pct'] > 50).astype(int)
    df['teacher_quality_index'] = df['teachers_per_1000'] * df['literacy_rate'] / 100
    return df


# ─────────────────────────────────────────
# SECTION 3: STATISTICAL SUMMARY
# ─────────────────────────────────────────

def statistical_summary(df):
    """Detailed statistical summary with skewness and kurtosis."""
    print("\n━━━ STATISTICAL SUMMARY ━━━")

    num_cols = ['literacy_rate', 'avg_income', 'dropout_rate',
                'teachers_per_1000', 'urban_population_pct']

    summary_data = []
    for col in num_cols:
        s = df[col]
        summary_data.append({
            'Column'   : col,
            'Mean'     : round(s.mean(), 2),
            'Median'   : round(s.median(), 2),
            'Std'      : round(s.std(), 2),
            'Min'      : round(s.min(), 2),
            'Max'      : round(s.max(), 2),
            'Skewness' : round(stats.skew(s.dropna()), 3),
            'Kurtosis' : round(stats.kurtosis(s.dropna()), 3),
        })

    summary_df = pd.DataFrame(summary_data).set_index('Column')
    print(summary_df.to_string())

    print("\n  State-wise Average Literacy Rate:")
    state_summary = df.groupby('state')['literacy_rate'].agg(['mean', 'std', 'count'])
    state_summary.columns = ['Mean Literacy', 'Std Dev', 'Districts']
    state_summary = state_summary.sort_values('Mean Literacy', ascending=False)
    print(state_summary.round(2).to_string())


# ─────────────────────────────────────────
# SECTION 4: VISUALIZATION
# ─────────────────────────────────────────

def visualize(df):
    """Comprehensive EDA visualizations."""
    sns.set_style("whitegrid")
    fig = plt.figure(figsize=(18, 14))
    fig.suptitle("EDA — India District-Level Education Dataset\n"
                 "BSc Mathematics Project | Python · Pandas · Seaborn · NumPy",
                 fontsize=13, fontweight='bold', y=0.99)

    # Layout
    axes = []
    for i in range(1, 7):
        axes.append(fig.add_subplot(2, 3, i))

    # ── Plot 1: Distribution of Literacy Rate ──
    ax = axes[0]
    ax.hist(df['literacy_rate'], bins=30, color='steelblue', edgecolor='white', linewidth=0.5)
    ax.axvline(df['literacy_rate'].mean(), color='red', linestyle='--', label=f"Mean={df['literacy_rate'].mean():.1f}")
    ax.axvline(df['literacy_rate'].median(), color='orange', linestyle='--', label=f"Median={df['literacy_rate'].median():.1f}")
    ax.set_xlabel("Literacy Rate (%)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Literacy Rate", fontweight='bold')
    ax.legend(fontsize=8)

    # ── Plot 2: Boxplot by State ──
    ax = axes[1]
    top_states = df.groupby('state')['literacy_rate'].mean().nlargest(6).index
    df_top = df[df['state'].isin(top_states)]
    state_order = df_top.groupby('state')['literacy_rate'].median().sort_values(ascending=False).index
    sns.boxplot(data=df_top, x='state', y='literacy_rate', order=state_order,
                palette='Set2', ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right', fontsize=7)
    ax.set_title("Literacy Rate by State", fontweight='bold')

    # ── Plot 3: Scatter — Literacy vs Income ──
    ax = axes[2]
    scatter = ax.scatter(df['literacy_rate'], df['avg_income'],
                         c=df['dropout_rate'], cmap='RdYlGn_r',
                         alpha=0.6, s=20, edgecolors='none')
    m, b, r, p, _ = stats.linregress(df['literacy_rate'], df['avg_income'])
    x_line = np.linspace(df['literacy_rate'].min(), df['literacy_rate'].max(), 100)
    ax.plot(x_line, m * x_line + b, 'k--', linewidth=1.5,
            label=f"r={r:.3f}, p<0.001")
    plt.colorbar(scatter, ax=ax, label='Dropout Rate')
    ax.set_xlabel("Literacy Rate (%)")
    ax.set_ylabel("Avg Income (₹)")
    ax.set_title("Literacy vs Income\n(Color = Dropout Rate)", fontweight='bold')
    ax.legend(fontsize=8)

    # ── Plot 4: Correlation Heatmap ──
    ax = axes[3]
    num_cols = ['literacy_rate', 'avg_income', 'dropout_rate',
                'teachers_per_1000', 'school_count', 'urban_population_pct']
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                ax=ax, linewidths=0.5, annot_kws={'size': 7},
                vmin=-1, vmax=1, center=0)
    ax.set_title("Correlation Heatmap", fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=7)
    ax.tick_params(axis='y', rotation=0, labelsize=7)

    # ── Plot 5: Literacy Category Pie ──
    ax = axes[4]
    cat_counts = df['literacy_category'].value_counts()
    colors = ['#d32f2f', '#f57c00', '#388e3c', '#1976d2']
    wedges, texts, autotexts = ax.pie(cat_counts.values, labels=cat_counts.index,
                                       autopct='%1.1f%%', colors=colors,
                                       startangle=90, pctdistance=0.85)
    for text in autotexts:
        text.set_fontsize(8)
    ax.set_title("Literacy Category Distribution", fontweight='bold')

    # ── Plot 6: Year-wise Trend ──
    ax = axes[5]
    year_group = df.groupby('year')['literacy_rate'].agg(['mean', 'std'])
    ax.plot(year_group.index, year_group['mean'], 'o-', color='steelblue',
            linewidth=2, markersize=6, label='Mean Literacy')
    ax.fill_between(year_group.index,
                    year_group['mean'] - year_group['std'],
                    year_group['mean'] + year_group['std'],
                    alpha=0.2, color='steelblue', label='±1 Std Dev')
    ax.set_xlabel("Year")
    ax.set_ylabel("Literacy Rate (%)")
    ax.set_title("Year-wise Literacy Trend", fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig("project6_eda_education.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ EDA plot saved as 'project6_eda_education.png'")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    print("=" * 65)
    print("PROJECT 6: Exploratory Data Analysis — Education Dataset")
    print("BSc Mathematics + CS | IGNOU | Python · Pandas · Seaborn")
    print("=" * 65)

    # Load
    df = generate_education_dataset(n=500)
    print(f"\n  Dataset shape: {df.shape}")
    print(f"\n  First 3 rows:\n{df.head(3).to_string()}")
    print(f"\n  dtypes:\n{df.dtypes.to_string()}")

    # Clean
    df = clean_data(df)

    # Feature Engineering
    df = feature_engineering(df)
    print(f"\n  After feature engineering: {df.shape}")

    # Stats
    statistical_summary(df)

    # Visualize
    print("\n📊 Generating visualizations...")
    visualize(df)

    # Save clean dataset
    df.to_csv("education_clean_dataset.csv", index=False)
    print("✅ Cleaned dataset saved: 'education_clean_dataset.csv'")


if __name__ == "__main__":
    main()
