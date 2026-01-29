import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))  
OUTPUT_DIR = os.path.join(BASE_DIR, "analysis_output") 
DATA_PATH = os.path.join(os.path.dirname(BASE_DIR), "dataset", "Supermart Grocery Sales - Retail Analytics Dataset.csv")


os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Output directory: {OUTPUT_DIR}")

print("\nLoading dataset...")
df = pd.read_csv(DATA_PATH)

print("\n=== Data Preprocessing ===")
print(f"Original dataset shape: {df.shape}")


df.drop_duplicates(inplace=True)
print(f"After removing duplicates: {df.shape}")

df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d-%m-%Y', errors='coerce')

df['Month'] = df['Order Date'].dt.month
df['Month_Name'] = df['Order Date'].dt.strftime('%B')
df['Year'] = df['Order Date'].dt.year
df['Day'] = df['Order Date'].dt.day

print("\nDataset Info:")
print(df.info())

print("\n=== Basic Statistics ===")
print(df[['Sales', 'Discount', 'Profit']].describe())

print("\n=== Creating Visualizations ===")

plt.figure(figsize=(12, 6))
category_sales = df.groupby('Category')['Sales'].sum().sort_values(ascending=False)
plt.subplot(1, 2, 1)
category_sales.plot(kind='bar', color='steelblue')
plt.title('Total Sales by Category', fontsize=14, fontweight='bold')
plt.xlabel('Category', fontsize=12)
plt.ylabel('Total Sales', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

plt.subplot(1, 2, 2)
category_profit = df.groupby('Category')['Profit'].sum().sort_values(ascending=False)
category_profit.plot(kind='bar', color='darkgreen')
plt.title('Total Profit by Category', fontsize=14, fontweight='bold')
plt.xlabel('Category', fontsize=12)
plt.ylabel('Total Profit', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, '01_sales_profit_by_category.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path}")
plt.show()
plt.close()

plt.figure(figsize=(14, 6))
sns.boxplot(data=df, x='Category', y='Sales', palette='Set2')
plt.title('Sales Distribution by Category', fontsize=14, fontweight='bold')
plt.xlabel('Category', fontsize=12)
plt.ylabel('Sales', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, '02_sales_distribution_boxplot.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path}")
plt.show()
plt.close()

plt.figure(figsize=(12, 6))
monthly_sales = df.groupby('Month')['Sales'].sum().sort_index()
plt.plot(monthly_sales.index, monthly_sales.values, marker='o', linewidth=2, markersize=8, color='coral')
plt.title('Monthly Sales Trend', fontsize=14, fontweight='bold')
plt.xlabel('Month', fontsize=12)
plt.ylabel('Total Sales', fontsize=12)
plt.xticks(range(1, 13), ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                           'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
plt.grid(True, alpha=0.3)
plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, '03_monthly_sales_trend.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path}")
plt.show()
plt.close()

plt.figure(figsize=(10, 8))
yearly_sales = df.groupby('Year')['Sales'].sum()
colors = plt.cm.Set3(range(len(yearly_sales)))
plt.pie(yearly_sales, labels=yearly_sales.index, autopct='%1.1f%%', 
        startangle=90, colors=colors, textprops={'fontsize': 12})
plt.title('Sales Distribution by Year', fontsize=14, fontweight='bold')
plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, '04_yearly_sales_pie.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path}")
plt.show()
plt.close()

plt.figure(figsize=(12, 6))
city_sales = df.groupby('City')['Sales'].sum().sort_values(ascending=False).head(10)
plt.barh(range(len(city_sales)), city_sales.values, color='teal')
plt.yticks(range(len(city_sales)), city_sales.index)
plt.xlabel('Total Sales', fontsize=12)
plt.ylabel('City', fontsize=12)
plt.title('Top 10 Cities by Sales', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, '05_top_cities_sales.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path}")
plt.show()
plt.close()

plt.figure(figsize=(10, 6))
region_sales = df.groupby('Region')['Sales'].sum().sort_values(ascending=False)
plt.bar(region_sales.index, region_sales.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A'])
plt.title('Total Sales by Region', fontsize=14, fontweight='bold')
plt.xlabel('Region', fontsize=12)
plt.ylabel('Total Sales', fontsize=12)
plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, '06_sales_by_region.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path}")
plt.show()
plt.close()

plt.figure(figsize=(10, 6))
plt.scatter(df['Discount'], df['Profit'], alpha=0.5, c=df['Sales'], cmap='viridis', s=30)
plt.colorbar(label='Sales')
plt.title('Discount vs Profit Relationship', fontsize=14, fontweight='bold')
plt.xlabel('Discount', fontsize=12)
plt.ylabel('Profit', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, '07_discount_vs_profit.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path}")
plt.show()
plt.close()

# 9. Correlation Heatmap
plt.figure(figsize=(10, 8))
correlation_cols = ['Sales', 'Discount', 'Profit', 'Month', 'Year']
corr_matrix = df[correlation_cols].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, '08_correlation_heatmap.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path}")
plt.show()
plt.close()


plt.figure(figsize=(12, 6))
subcat_sales = df.groupby('Sub Category')['Sales'].sum().sort_values(ascending=False).head(10)
plt.barh(range(len(subcat_sales)), subcat_sales.values, color='mediumpurple')
plt.yticks(range(len(subcat_sales)), subcat_sales.index)
plt.xlabel('Total Sales', fontsize=12)
plt.ylabel('Sub Category', fontsize=12)
plt.title('Top 10 Sub Categories by Sales', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, '09_top_subcategories_sales.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path}")
plt.show()
plt.close()

plt.figure(figsize=(14, 6))
daily_data = df.groupby('Order Date')[['Sales', 'Profit']].sum()
plt.subplot(1, 2, 1)
plt.plot(daily_data.index, daily_data['Sales'], color='blue', linewidth=1, alpha=0.7)
plt.title('Sales Trend Over Time', fontsize=12, fontweight='bold')
plt.xlabel('Date', fontsize=10)
plt.ylabel('Sales', fontsize=10)
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(daily_data.index, daily_data['Profit'], color='green', linewidth=1, alpha=0.7)
plt.title('Profit Trend Over Time', fontsize=12, fontweight='bold')
plt.xlabel('Date', fontsize=10)
plt.ylabel('Profit', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, '10_sales_profit_trend_over_time.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path}")
plt.show()
plt.close()

# Summary Statistics to CSV
print("\n=== Saving Summary Statistics ===")
summary_stats = {
    'Metric': ['Total Sales', 'Total Profit', 'Average Discount', 'Number of Orders', 
               'Unique Customers', 'Number of Cities', 'Date Range Start', 'Date Range End'],
    'Value': [
        f"${df['Sales'].sum():,.2f}",
        f"${df['Profit'].sum():,.2f}",
        f"{df['Discount'].mean():.2%}",
        len(df),
        df['Customer Name'].nunique(),
        df['City'].nunique(),
        df['Order Date'].min().strftime('%Y-%m-%d'),
        df['Order Date'].max().strftime('%Y-%m-%d')
    ]
}
summary_df = pd.DataFrame(summary_stats)
summary_path = os.path.join(OUTPUT_DIR, 'summary_statistics.csv')
summary_df.to_csv(summary_path, index=False)
print(f"✓ Saved: {summary_path}")

category_analysis = pd.DataFrame({
    'Category': category_sales.index,
    'Total Sales': category_sales.values,
    'Total Profit': [category_profit[cat] for cat in category_sales.index],
    'Avg Discount': [df[df['Category'] == cat]['Discount'].mean() for cat in category_sales.index]
})
category_path = os.path.join(OUTPUT_DIR, 'category_analysis.csv')
category_analysis.to_csv(category_path, index=False)
print(f"✓ Saved: {category_path}")

city_analysis = pd.DataFrame({
    'City': city_sales.head(20).index,
    'Total Sales': city_sales.head(20).values
})
city_path = os.path.join(OUTPUT_DIR, 'top_cities_analysis.csv')
city_analysis.to_csv(city_path, index=False)
print(f"✓ Saved: {city_path}")

# Summary Statistics Console Output
print("\n" + "="*60)
print("=== SUMMARY STATISTICS ===")
print("="*60)
print(f"\n Total Sales: ${df['Sales'].sum():,.2f}")
print(f" Total Profit: ${df['Profit'].sum():,.2f}")
print(f" Average Discount: {df['Discount'].mean():.2%}")
print(f" Number of Orders: {len(df):,}")
print(f" Unique Customers: {df['Customer Name'].nunique():,}")
print(f"  Number of Cities: {df['City'].nunique()}")
print(f" Date Range: {df['Order Date'].min().strftime('%Y-%m-%d')} to {df['Order Date'].max().strftime('%Y-%m-%d')}")

print("\n" + "="*60)
print("Top 5 Categories by Sales:")
print("="*60)
for idx, (cat, sales) in enumerate(category_sales.head().items(), 1):
    print(f"{idx}. {cat}: ${sales:,.2f}")

print("\n" + "="*60)
print("Top 5 Cities by Sales:")
print("="*60)
for idx, (city, sales) in enumerate(city_sales.head().items(), 1):
    print(f"{idx}. {city}: ${sales:,.2f}")

print("\n" + "="*60)
print("=== ANALYSIS COMPLETE! ===")
print("="*60)
print(f"\n All visualizations and reports saved to:")
print(f"   {OUTPUT_DIR}")
print(f"\n Total files created: 13")
print(f"   - 10 visualization PNG files")
print(f"   - 3 CSV analysis reports")
print("\n" + "="*60)