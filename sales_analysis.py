#!/usr/bin/env python
# coding: utf-8

# # Sales Prediction and Business Analytics Using Machine Learning

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import warnings
warnings.filterwarnings('ignore')
sns.set_style("whitegrid")


# In[2]:


# create a folder for saving images
import os
os.makedirs("images", exist_ok=True)
os.makedirs("output", exist_ok=True)


# In[3]:


# Load data
df = pd.read_csv("data/sales_data.csv")
print("Dataset Shape:", df.shape)
df.head()


# In[4]:


# Explore the data
print(df.info())                  # Column types and missing values

print("\nStatistical Summary\n")
display(df.describe())            # Statistical summary


# In[5]:


# Missing Values
missing = df.isnull().sum()
print(missing)
plt.figure(figsize=(8,5))
missing.plot(kind="bar")
plt.title("Missing Values by Column")
plt.ylabel("Count")
plt.show()


# # Data Cleaning

# In[6]:


# Remove duplicates
df = df.drop_duplicates()

# Fill missing values
df['price'] = df['price'].fillna(df['price'].mean())

print("New Shape:", df.shape)


# In[7]:


# Convert Date
df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["quarter"] = df["date"].dt.quarter
df.head()


# In[8]:


# Basic KPI Analysis
total_sales = df["sales"].sum()
average_sale = df["sales"].mean()
max_sale = df["sales"].max()
min_sale = df["sales"].min()
print(f"Total Sales: ${total_sales:,.2f}")
print(f"Average Sale: ${average_sale:,.2f}")
print(f"Highest Sale: ${max_sale:,.2f}")
print(f"Lowest Sale: ${min_sale:,.2f}")


# In[9]:


# Analyze
# Group by product category
sales_by_category = df.groupby('category')['sales'].sum().sort_values(ascending=False)
sales_by_category


# In[10]:


#Best Category
best_category = sales_by_category.idxmax()
print("Best Category:", best_category)


# In[11]:


# Create Category Summary Table
category_summary = (
    df.groupby("category")
      .agg(
          total_sales=("sales", "sum"),
          average_sales=("sales", "mean"),
          transaction_count=("sales", "count"),
          average_price=("price", "mean")
      )
      .sort_values(
          by="total_sales",
          ascending=False
      )
)

category_summary


# In[12]:


# Save category table
category_summary.to_csv("output/category_summary.csv")
print("Summary saved")


# In[57]:


# # Visualize Average Sales by Category

plt.figure(figsize=(10,6))
sns.barplot(
    x=category_summary.index,
    y=category_summary["average_sales"],
    palette="tab10",
    edgecolor="black",
    width=0.5
)
plt.title("Average Sales by Category")
plt.xlabel("Category")
plt.ylabel("Average Sales")
plt.xticks(rotation=45)
plt.savefig("images/Average_Sales_by_Category.png",bbox_inches="tight",dpi=300)
plt.show()


# In[55]:


# test color 2

# colors = [
#     "#1f77b4",
#     "#ff7f0e",
#     "#2ca02c",
#     "#d62728",
#     "#9467bd"
# ]
plt.figure(figsize=(10,6))
num_categories = len(category_summary)
color_positions = np.linspace(0,1,num_categories)
colors = plt.cm.tab10(color_positions)
plt.bar(
    category_summary.index,
    category_summary["average_sales"],
    color=colors,
    edgecolor="black",
    width=0.5
)
plt.title("Average Sales by Category")
plt.xlabel("Category")
plt.ylabel("Average Sales")
plt.xticks(rotation=45)
plt.savefig("images/Average_Sales_by_Category.png",bbox_inches="tight",dpi=300)
plt.show()


# In[58]:


# Sales by Category Visualization
plt.figure(figsize=(10,6))

plt.bar(
    sales_by_category.index,
    sales_by_category.values,
    color=colors,
    edgecolor="black",
    width=0.5
)
plt.title("Sales by Product Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.savefig('images/sales_by_category.png', bbox_inches='tight', dpi=300)
plt.show()


# In[36]:


# Find correlation between price and sales
correlation = df['price'].corr(df['sales'])
print(f"Correlation between price and sales: {correlation:.2f}")


# In[61]:


# Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df[["price","sales"]].corr(),annot=True,cmap="coolwarm")
plt.title("Correlation Matrix")
plt.savefig('images/correlation_heatmap.png', bbox_inches='tight', dpi=300)
plt.show()


# In[62]:


# Sales Distribution
plt.figure(figsize=(10,6))
sns.histplot(
    df["sales"],
    bins=30,
    edgecolor="black",
    kde=True
)
plt.title("Sales Distribution")
plt.savefig('images/sales_distribution.png', bbox_inches='tight', dpi=300)
plt.show()


# In[64]:


# Boxplot
plt.figure(figsize=(10,6))
sns.boxplot(
    x="category",
    y="sales",
    palette="tab10",
    data=df
)
plt.title("Sales Distribution by Category")
plt.xticks(rotation=45)
plt.savefig('images/sales_boxplot.png', bbox_inches='tight', dpi=300)
plt.show()


# In[44]:


# Monthly Sales Trend
monthly_sales = (
    df.groupby(
        df["date"].dt.to_period("M")
    )["sales"]
    .sum()
)
monthly_sales.index = monthly_sales.index.astype(str)
monthly_sales.head()


# In[47]:


# Monthly Trend Visualization
plt.figure(figsize=(12,6))
monthly_sales.plot(kind="line",marker="o")
plt.title("Monthly Sales Over Time")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.grid(True)
plt.savefig('images/monthly_sales.png', bbox_inches='tight', dpi=300)
plt.show()


# In[48]:


# Monthly Growth Rate
monthly_growth = monthly_sales.pct_change() * 100
monthly_growth = monthly_growth.fillna(0)
monthly_growth


# In[49]:


# Growth Visualization
plt.figure(figsize=(12,6))
monthly_growth.plot(marker='o')
plt.title("Monthly Sales Growth Rate (%)")
plt.ylabel("Growth %")
plt.grid(True)
plt.savefig('images/monthly_growth.png', bbox_inches='tight', dpi=300)
plt.show()


# In[50]:


# Feature Engineering
df_ml = df.copy()
df_ml["category_encoded"] = (
    df_ml["category"]
    .astype("category")
    .cat.codes
)
df_ml.head()


# In[51]:


# Machine Learning Dataset
X = df_ml[
    [
        "price",
        "month",
        "day",
        "quarter",
        "category_encoded"
    ]
]

y = df_ml["sales"]
print(X.head())


# In[52]:


# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# In[70]:


# Train Random Forest Model
import time

start_time = time.time()
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train,y_train)
training_time = time.time() - start_time
print("Training Complete")
print(f"Training Time: {training_time:.2f} seconds")


# In[71]:


# Predictions
predictions = model.predict(X_test)
predictions[:10]


# In[72]:


# Model Evaluation
mae = mean_absolute_error(y_test,predictions)
rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)
r2 = r2_score(y_test,predictions)
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.4f}")


# # Model Evaluation
# The Random Forest model achieved an R² score of 0.43, indicating that approximately 43% of the variance in sales can be explained by the selected features. The moderate performance is expected because the synthetic dataset contains substantial random variation in sales values. Despite this limitation, the model successfully captures general sales patterns and demonstrates the complete machine learning workflow, including feature engineering, model training, prediction, and evaluation.

# In[73]:


# Actual vs Predicted
plt.figure(figsize=(8,6))
plt.scatter(y_test, predictions, alpha=0.6)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.savefig('images/prediction_results.png', bbox_inches='tight', dpi=300)
plt.show()


# In[74]:


# Feature Importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})
importance = importance.sort_values("Importance",ascending=False)
importance


# In[82]:


# Feature Importance Chart

plt.figure(figsize=(10,6))
sns.barplot(
    data=importance,
    x="Importance",
    y="Feature",
    hue="Feature",
    palette="tab10",
    legend=False
)
plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.savefig('images/feature_importance.png', bbox_inches='tight', dpi=300)
plt.show()


# In[83]:


# Select a category for forecasting
selected_category = "Electronics"

# Convert category name to encoded value
category_code = (
    df_ml["category"]
    .astype("category")
    .cat.categories
    .get_loc(selected_category)
)


# In[84]:


# Future Sales Forecast Example
future_data = pd.DataFrame({
    "price":[500],
    "month":[12],
    "day":[15],
    "quarter":[4],
    "category_encoded":[category_code]
})
future_prediction = model.predict(future_data)
print(f"Predicted Future Sales: " f"${future_prediction[0]:,.2f}")


# In[85]:


# Business Insights
print("BUSINESS INSIGHTS")
print(f"\nNumber of Categories: " f"{df['category'].nunique()}")
print(f"\nTotal Transactions: " f"{len(df):,}")
print(f"\nTop Category: {best_category}")
print(f"\nTotal Revenue: ${total_sales:,.2f}")
print(f"\nAverage Sale: ${average_sale:,.2f}")
print(f"\nPrice-Sales Correlation: " f"{correlation:.2f}")


# In[87]:


# Save KPI summary
kpi_summary = pd.DataFrame({
    "Metric": [
        "Total Sales",
        "Average Sale",
        "Highest Sale",
        "Lowest Sale"
    ],
    "Value": [
        total_sales,
        average_sale,
        max_sale,
        min_sale
    ]
})

kpi_summary.to_csv(
    "output/kpi_summary.csv",
    index=False
)


# In[ ]:




