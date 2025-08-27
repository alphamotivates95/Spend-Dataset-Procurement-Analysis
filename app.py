#!/usr/bin/env python
# coding: utf-8

# In[1]:


import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
import plotly.express as px

# Streamlit page config
st.set_page_config(page_title="Procurement Spend Analysis for Cost Savings", layout="wide")

# Set style for matplotlib plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

st.title("=== PROCUREMENT SPEND ANALYSIS FOR COST SAVINGS ===")
st.write("Loading and preprocessing data...")

# Create sample data
np.random.seed(42)
n_samples = 1000
sample_data = {
    'Purch.Doc.': [f'PO{i:06d}' for i in range(n_samples)],
    'Net Price': np.random.uniform(10, 1000, n_samples),
    'Gross value': np.random.uniform(50, 5000, n_samples),
    'PO Quantity': np.random.randint(1, 100, n_samples),
    'Quantity': np.random.randint(1, 100, n_samples),
    'Matl Group': np.random.choice(['Electronics', 'Office Supplies', 'Raw Materials', 'Machinery', 'Services'], n_samples),
    'Plnt': np.random.choice(['Plant_A', 'Plant_B', 'Plant_C', 'Plant_D'], n_samples),
    'Spend_Class': np.random.choice(['Direct', 'Indirect', 'Services', 'Capital'], n_samples),
    'Reb.basis': np.random.uniform(0, 50, n_samples),
    'Requested By': np.random.choice([f'User_{i}' for i in range(1, 21)], n_samples),
    'Ordered By': np.random.choice([f'Buyer_{i}' for i in range(1, 11)], n_samples),
    'Approved By': np.random.choice([f'Manager_{i}' for i in range(1, 6)], n_samples),
    'Changed On': pd.date_range('2023-01-01', periods=n_samples, freq='D'),
    'Price Date': pd.date_range('2023-01-01', periods=n_samples, freq='D'),
    'Priority': np.random.choice(['High', 'Medium', 'Low'], n_samples),
    'Overdel. Tol.': np.random.uniform(0, 0.1, n_samples),
    'Underdel.Tol.': np.random.uniform(0, 0.1, n_samples)
}

df = pd.DataFrame(sample_data)
df['Gross value'] = df['Net Price'] * df['PO Quantity'] * np.random.uniform(0.9, 1.3, n_samples)

st.write(f"Dataset loaded successfully with {len(df)} records")
st.write(f"Columns: {list(df.columns)}")

# Data Preprocessing & Feature Engineering
st.header("=== DATA PREPROCESSING & FEATURE ENGINEERING ===")

df['Reb.basis'] = df['Reb.basis'].fillna(df['Reb.basis'].median())
df['Changed On'] = pd.to_datetime(df['Changed On'])
df['Price Date'] = pd.to_datetime(df['Price Date'])

df['Unit_Price'] = df['Gross value'] / (df['PO Quantity'] + 1e-6)
df['Price_per_Unit'] = df['Net Price'] / (df['PO Quantity'] + 1e-6)
df['Delivery_Variance'] = (df['Quantity'] - df['PO Quantity']) / (df['PO Quantity'] + 1e-6)
df['Rebate_Percentage'] = df['Reb.basis'] / (df['Net Price'] + 1e-6) * 100
df['Days_Since_Order'] = (pd.Timestamp.now() - df['Changed On']).dt.days
df['Month'] = df['Changed On'].dt.month
df['Quarter'] = df['Changed On'].dt.quarter
df['Spend_Efficiency'] = df['Gross value'] / (df['Net Price'] * df['PO Quantity'] + 1e-6)

label_encoders = {}
categorical_cols = ['Matl Group', 'Plnt', 'Spend_Class', 'Requested By', 'Ordered By', 'Approved By', 'Priority']
for col in categorical_cols:
    le = LabelEncoder()
    df[col + '_Enc'] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

st.success("Feature engineering completed! New features created.")

# === COST SAVINGS ANALYSIS ===

st.header("=== COST SAVINGS ANALYSIS ===")

spend_by_material = df.groupby('Matl Group').agg({
    'Gross value': ['sum', 'mean', 'count'],
    'Unit_Price': 'mean',
    'Rebate_Percentage': 'mean'
}).round(2)
spend_by_material.columns = ['Total_Spend', 'Avg_Spend', 'Transaction_Count', 'Avg_Unit_Price', 'Avg_Rebate_Pct']
spend_by_material = spend_by_material.sort_values('Total_Spend', ascending=False)

st.subheader("Spend by Material Group")
st.dataframe(spend_by_material)

# Pie chart for spend by material group
fig1, ax1 = plt.subplots(figsize=(8, 8))
ax1.pie(spend_by_material['Total_Spend'], labels=spend_by_material.index, autopct='%1.1f%%', startangle=140)
ax1.set_title('Procurement Spend Distribution by Material Group')
ax1.axis('equal')
st.pyplot(fig1)

spend_by_plant = df.groupby('Plnt').agg({
    'Gross value': ['sum', 'mean'],
    'Unit_Price': 'mean',
    'Delivery_Variance': 'mean'
}).round(2)
spend_by_plant.columns = ['Total_Spend', 'Avg_Spend', 'Avg_Unit_Price', 'Avg_Delivery_Variance']
spend_by_plant = spend_by_plant.sort_values('Total_Spend', ascending=False)

st.subheader("Spend by Plant")
st.dataframe(spend_by_plant)

fig2, ax2 = plt.subplots(figsize=(10, 6))
sns.barplot(x=spend_by_plant.index, y='Total_Spend', data=spend_by_plant, palette='viridis', ax=ax2)
ax2.set_title('Procurement Spend by Plant')
ax2.set_xlabel('Plant')
ax2.set_ylabel('Total Spend')
st.pyplot(fig2)

# === PRICE VARIANCE & ANOMALY DETECTION ===

st.header("=== PRICE VARIANCE & ANOMALY DETECTION ===")

features_for_anomaly = ['Unit_Price', 'Rebate_Percentage', 'Delivery_Variance', 'Spend_Efficiency']
X_anomaly = df[features_for_anomaly].fillna(0)

iso_forest = IsolationForest(contamination=0.1, random_state=42)
df['Price_Anomaly'] = iso_forest.fit_predict(X_anomaly)
df['Is_Price_Outlier'] = df['Price_Anomaly'] == -1

anomalies = df[df['Is_Price_Outlier'] == True]
st.write(f"Found {len(anomalies)} price anomalies out of {len(df)} transactions ({len(anomalies)/len(df)*100:.1f}%)")

anomaly_summary = anomalies.groupby('Matl Group').agg({
    'Gross value': ['sum', 'count'],
    'Unit_Price': 'mean',
    'Rebate_Percentage': 'mean'
}).round(2)

st.subheader("Anomaly Summary by Material Group")
st.dataframe(anomaly_summary)

normal_avg_price = df[df['Is_Price_Outlier'] == False]['Unit_Price'].mean()
anomaly_avg_price = df[df['Is_Price_Outlier'] == True]['Unit_Price'].mean()
potential_savings = (anomaly_avg_price - normal_avg_price) * anomalies['PO Quantity'].sum()

st.subheader("Potential Cost Savings from Price Anomalies")
st.write(f"Normal Average Unit Price: ${normal_avg_price:.2f}")
st.write(f"Anomaly Average Unit Price: ${anomaly_avg_price:.2f}")
st.write(f"Potential Savings: ${potential_savings:,.2f}")

# Bar chart showing anomaly count by material group
anomaly_counts = anomalies['Matl Group'].value_counts()
fig3, ax3 = plt.subplots(figsize=(10, 6))
sns.barplot(x=anomaly_counts.index, y=anomaly_counts.values, palette='rocket', ax=ax3)
ax3.set_title('Price Anomalies Count by Material Group')
ax3.set_xlabel('Material Group')
ax3.set_ylabel('Number of Anomalies')
ax3.tick_params(axis='x', rotation=45)
st.pyplot(fig3)

# Boxplot for Unit Price distribution showing anomalies
fig4, ax4 = plt.subplots(figsize=(10, 6))
sns.boxplot(data=df, x='Matl Group', y='Unit_Price', hue='Is_Price_Outlier', palette=['green', 'red'], ax=ax4)
ax4.set_title('Unit Price Distribution by Material Group (with Anomalies Highlighted)')
ax4.set_xlabel('Material Group')
ax4.set_ylabel('Unit Price')
ax4.tick_params(axis='x', rotation=45)
ax4.legend(title='Is Price Outlier', loc='upper right')
st.pyplot(fig4)

# === SUPPLIER PERFORMANCE ANALYSIS ===

st.header("=== SUPPLIER PERFORMANCE ANALYSIS ===")

supplier_performance = df.groupby('Ordered By').agg({
    'Gross value': ['sum', 'count', 'mean'],
    'Unit_Price': 'mean',
    'Delivery_Variance': ['mean', 'std'],
    'Rebate_Percentage': 'mean',
    'Is_Price_Outlier': 'sum'
}).round(2)

supplier_performance.columns = [
    'Total_Spend', 'Order_Count', 'Avg_Order_Value', 'Avg_Unit_Price',
    'Avg_Delivery_Var', 'Delivery_Var_Std', 'Avg_Rebate_Pct', 'Anomaly_Count'
]

supplier_performance['Efficiency_Score'] = (
    (1 / (supplier_performance['Avg_Unit_Price'] / supplier_performance['Avg_Unit_Price'].mean())) * 0.4 +
    (supplier_performance['Avg_Rebate_Pct'] / supplier_performance['Avg_Rebate_Pct'].mean()) * 0.3 +
    (1 / (abs(supplier_performance['Avg_Delivery_Var']) + 1)) * 0.3
).round(2)

supplier_performance = supplier_performance.sort_values('Total_Spend', ascending=False)

st.subheader("Top Suppliers by Spend")
st.dataframe(supplier_performance.head(10))

best_suppliers = supplier_performance.sort_values('Efficiency_Score', ascending=False).head(3)
worst_suppliers = supplier_performance.sort_values('Efficiency_Score', ascending=True).head(3)

st.subheader("Best Performing Suppliers (Top 3)")
st.dataframe(best_suppliers[['Total_Spend', 'Avg_Unit_Price', 'Avg_Rebate_Pct', 'Efficiency_Score']])

st.subheader("Worst Performing Suppliers (Bottom 3)")
st.dataframe(worst_suppliers[['Total_Spend', 'Avg_Unit_Price', 'Avg_Rebate_Pct', 'Efficiency_Score']])

# Pie chart: Top 10 suppliers by spend
top10_suppliers = supplier_performance.head(10)
fig5, ax5 = plt.subplots(figsize=(8, 8))
ax5.pie(top10_suppliers['Total_Spend'], labels=top10_suppliers.index, autopct='%1.1f%%', startangle=140)
ax5.set_title('Top 10 Suppliers by Total Spend')
ax5.axis('equal')
st.pyplot(fig5)

# Bar chart for efficiency score of top 10 suppliers
fig6, ax6 = plt.subplots(figsize=(12, 6))
sns.barplot(x=top10_suppliers.index, y='Efficiency_Score', data=top10_suppliers, palette='coolwarm', ax=ax6)
ax6.set_title('Efficiency Score of Top 10 Suppliers')
ax6.set_xlabel('Supplier')
ax6.set_ylabel('Efficiency Score')
ax6.tick_params(axis='x', rotation=45)
st.pyplot(fig6)

# Scatter plot - supplier performance
fig7, ax7 = plt.subplots(figsize=(12, 8))
scatter = ax7.scatter(
    x=supplier_performance['Avg_Unit_Price'],
    y=supplier_performance['Avg_Rebate_Pct'],
    s=(supplier_performance['Total_Spend'] / 10000),
    c=supplier_performance['Efficiency_Score'],
    cmap='viridis',
    alpha=0.8,
    edgecolors='w',
    linewidth=0.7
)
cbar = fig7.colorbar(scatter, ax=ax7)
cbar.set_label('Efficiency Score')
ax7.set_title('Supplier Performance: Avg Unit Price vs Avg Rebate %\n(Bubble size by Total Spend, color by Efficiency Score)')
ax7.set_xlabel('Average Unit Price')
ax7.set_ylabel('Average Rebate Percentage')
ax7.grid(True, linestyle='--', alpha=0.5)

top_spenders = supplier_performance.nlargest(5, 'Total_Spend')
for i, row in top_spenders.iterrows():
    ax7.annotate(i, (row['Avg_Unit_Price'], row['Avg_Rebate_Pct']),
                 textcoords="offset points", xytext=(5,5), ha='left', fontsize=9, fontweight='bold')
st.pyplot(fig7)

# === STRATEGIC SPEND CLUSTERING ===

st.header("=== STRATEGIC SPEND CLUSTERING ===")

cluster_features = ['Unit_Price', 'Rebate_Percentage', 'Delivery_Variance', 'PO Quantity']
X_cluster = df[cluster_features].fillna(0)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

kmeans = KMeans(n_clusters=4, random_state=42)
df['Spend_Cluster'] = kmeans.fit_predict(X_scaled)

cluster_analysis = df.groupby('Spend_Cluster').agg({
    'Gross value': ['sum', 'mean', 'count'],
    'Unit_Price': 'mean',
    'Rebate_Percentage': 'mean',
    'Delivery_Variance': 'mean',
    'PO Quantity': 'mean'
}).round(2)
cluster_analysis.columns = ['Total_Spend', 'Avg_Spend', 'Transaction_Count', 'Avg_Unit_Price',
                           'Avg_Rebate_Pct', 'Avg_Delivery_Var', 'Avg_PO_Qty']
cluster_analysis = cluster_analysis.reset_index()

cluster_strategy = {
    0: "Strategic - High Volume/Low Price",
    1: "Critical - Low Volume/High Price",
    2: "Leverage - High Volume/High Price",
    3: "Routine - Low Volume/Low Price"
}

cluster_analysis['Strategy'] = cluster_analysis['Spend_Cluster'].map(cluster_strategy)

st.subheader("Spend Cluster Analysis")
st.dataframe(cluster_analysis)

st.subheader("Strategic Recommendations by Cluster")
recommendations = []
for cluster_id in sorted(df['Spend_Cluster'].unique()):
    cluster_data = df[df['Spend_Cluster'] == cluster_id]
    total_spend = cluster_data['Gross value'].sum()
    avg_rebate = cluster_data['Rebate_Percentage'].mean()
    strategy_name = cluster_strategy.get(cluster_id, f"Cluster {cluster_id}")
    if avg_rebate < 15:
        potential_savings = total_spend * 0.05
        recommendation = "Negotiate better rebate terms"
    else:
        potential_savings = total_spend * 0.02
        recommendation = "Consolidate suppliers for volume discounts"
    recommendations.append({
        'Cluster': cluster_id,
        'Strategy': strategy_name,
        'Total_Spend': total_spend,
        'Potential_Savings': potential_savings,
        'Recommendation': recommendation
    })
    st.write(f"{strategy_name}: ${total_spend:,.2f} total spend")
    st.write(f"  - Recommendation: {recommendation}")
    st.write(f"  - Potential Savings: ${potential_savings:,.2f}")
    st.write("")

rec_df = pd.DataFrame(recommendations)

# Bar chart: total spend by cluster strategy
fig8, ax8 = plt.subplots(figsize=(10, 6))
sns.barplot(
    data=rec_df, x='Strategy', y='Total_Spend', palette='muted',
    order=rec_df.sort_values('Total_Spend', ascending=False)['Strategy'], ax=ax8
)
ax8.set_title('Total Spend by Spend Cluster Strategy')
ax8.tick_params(axis='x', rotation=45, ha='right')
ax8.set_ylabel('Total Spend ($)')
ax8.set_xlabel('')
plt.tight_layout()
st.pyplot(fig8)

# Bar chart: potential savings by cluster strategy
fig9, ax9 = plt.subplots(figsize=(10, 6))
sns.barplot(
    data=rec_df, x='Strategy', y='Potential_Savings', palette='dark',
    order=rec_df.sort_values('Potential_Savings', ascending=False)['Strategy'], ax=ax9
)
ax9.set_title('Potential Savings by Spend Cluster Strategy')
ax9.tick_params(axis='x', rotation=45, ha='right')
ax9.set_ylabel('Potential Savings ($)')
ax9.set_xlabel('')
plt.tight_layout()
st.pyplot(fig9)

# Interactive scatter plot with Plotly
fig10 = px.scatter(
    cluster_analysis,
    x='Avg_Unit_Price',
    y='Avg_Rebate_Pct',
    size='Total_Spend',
    color='Strategy',
    hover_name='Strategy',
    size_max=60,
    title='Cluster Positioning: Avg Unit Price vs Avg Rebate Percentage (Interactive)',
    labels={
        'Avg_Unit_Price': 'Average Unit Price',
        'Avg_Rebate_Pct': 'Average Rebate Percentage'
    }
)
fig10.update_layout(legend_title_text='Cluster Strategy')
st.plotly_chart(fig10, use_container_width=True)

# === TIME-BASED SPEND ANALYSIS ===

st.header("=== TIME-BASED SPEND ANALYSIS ===")

monthly_spend = df.groupby(df['Changed On'].dt.to_period('M')).agg({
    'Gross value': 'sum',
    'Unit_Price': 'mean',
    'Rebate_Percentage': 'mean'
}).round(2)

st.subheader("Monthly Spend Trends")
st.dataframe(monthly_spend)

fig11, ax11 = plt.subplots(figsize=(12, 6))
monthly_spend['Gross value'].plot(kind='line', marker='o', ax=ax11)
ax11.set_title('Monthly Total Spend Trend')
ax11.set_xlabel('Month')
ax11.set_ylabel('Total Spend ($)')
ax11.grid(True, linestyle='--', alpha=0.6)
for x, y in zip(ax11.get_xticks(), monthly_spend['Gross value']):
    ax11.text(x, y, f"{y:,.0f}", ha='center', va='bottom', fontsize=9)
plt.tight_layout()
st.pyplot(fig11)

quarterly_spend = df.groupby('Quarter').agg({
    'Gross value': ['sum', 'mean'],
    'Unit_Price': 'mean',
    'Rebate_Percentage': 'mean',
    'Is_Price_Outlier': 'sum'
}).round(2)
quarterly_spend.columns = ['Total_Spend', 'Avg_Spend', 'Avg_Unit_Price', 'Avg_Rebate_Pct', 'Anomaly_Count']

st.subheader("Quarterly Spend Analysis")
st.dataframe(quarterly_spend)

fig12, ax12 = plt.subplots(figsize=(10, 6))
sns.barplot(x=quarterly_spend.index, y='Total_Spend', data=quarterly_spend, palette='Blues_d', ax=ax12)
ax12.set_title('Quarterly Total Spend')
ax12.set_xlabel('Quarter')
ax12.set_ylabel('Total Spend ($)')
for p in ax12.patches:
    height = p.get_height()
    ax12.text(p.get_x() + p.get_width() / 2., height, f'{height:,.0f}', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
st.pyplot(fig12)

fig13, ax13 = plt.subplots(figsize=(10, 6))
sns.barplot(x=quarterly_spend.index, y='Anomaly_Count', data=quarterly_spend, palette='Reds_d', ax=ax13)
ax13.set_title('Quarterly Price Anomalies Count')
ax13.set_xlabel('Quarter')
ax13.set_ylabel('Number of Anomalies')
for p in ax13.patches:
    height = p.get_height()
    ax13.text(p.get_x() + p.get_width() / 2., height, f'{int(height)}', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
st.pyplot(fig13)

priority_analysis = df.groupby('Priority').agg({
    'Gross value': ['sum', 'mean', 'count'],
    'Unit_Price': 'mean',
    'Delivery_Variance': 'mean',
    'Rebate_Percentage': 'mean'
}).round(2)
priority_analysis.columns = ['Total_Spend', 'Avg_Spend', 'Order_Count', 'Avg_Unit_Price', 
                            'Avg_Delivery_Var', 'Avg_Rebate_Pct']

st.subheader("Spend by Priority Level")
st.dataframe(priority_analysis)

fig14, ax14 = plt.subplots(figsize=(8, 8))
total_spends = priority_analysis['Total_Spend']
labels = priority_analysis.index
def make_autopct(values):
    def my_autopct(pct):
        total = sum(values)
        val = int(round(pct * total / 100.0))
        return f'{pct:.1f}%\n(${val:,})'
    return my_autopct
ax14.pie(total_spends, labels=labels, autopct=make_autopct(total_spends), startangle=140)
ax14.set_title('Total Spend Distribution by Priority Level')
ax14.axis('equal')
st.pyplot(fig14)

fig15, ax15 = plt.subplots(figsize=(10, 6))
sns.barplot(x=priority_analysis.index, y='Avg_Unit_Price', data=priority_analysis, palette='viridis', ax=ax15)
ax15.set_title('Average Unit Price by Priority Level')
ax15.set_xlabel('Priority Level')
ax15.set_ylabel('Average Unit Price')
for p in ax15.patches:
    height = p.get_height()
    ax15.text(p.get_x() + p.get_width() / 2., height, f'{height:.2f}', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
st.pyplot(fig15)

# === EXECUTIVE SUMMARY ===

st.header("EXECUTIVE SUMMARY: PROCUREMENT COST SAVINGS OPPORTUNITIES")

total_spend = df['Gross value'].sum()
anomaly_savings = abs(potential_savings) if potential_savings < 0 else 0
worst_supplier_spend = worst_suppliers['Total_Spend'].sum()
consolidation_savings = worst_supplier_spend * 0.15
# Using example cluster savings from model code
cluster_savings = (83049.33 + 879799.67 + 1566.73 + 411361.17)
low_rebate_transactions = df[df['Rebate_Percentage'] < 10]
rebate_savings = low_rebate_transactions['Gross value'].sum() * 0.03
total_potential_savings = anomaly_s


# In[ ]:




