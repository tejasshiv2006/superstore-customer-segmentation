# ==========================================
# Customer Segmentation using Superstore Data
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load Dataset
df = pd.read_csv("C:/Users/Tejas/Desktop/Tejas/Data_Analysis_Intern/Sample - Superstore.csv", encoding='latin1')

# Preview Dataset
print(df.head())

# ------------------------------------------
# Create Customer-Level Features
# ------------------------------------------

customer_data = df.groupby(
    ['Customer ID', 'Customer Name']
).agg({
    'Sales': 'sum',
    'Profit': 'sum',
    'Quantity': 'sum',
    'Order ID': 'nunique'
}).reset_index()

customer_data.rename(columns={
    'Sales': 'Total_Sales',
    'Profit': 'Total_Profit',
    'Quantity': 'Total_Quantity',
    'Order ID': 'Total_Orders'
}, inplace=True)

print("\nCustomer Summary")
print(customer_data.head())

# ------------------------------------------
# Select Features
# ------------------------------------------

X = customer_data[
    ['Total_Sales',
     'Total_Profit',
     'Total_Quantity',
     'Total_Orders']
]

# ------------------------------------------
# Standardize Features
# ------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------------------
# Elbow Method
# ------------------------------------------

wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.show()

# ------------------------------------------
# K-Means Clustering
# ------------------------------------------

kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

customer_data['Cluster'] = kmeans.fit_predict(X_scaled)

# ------------------------------------------
# Cluster Distribution
# ------------------------------------------

print("\nCluster Counts")
print(customer_data['Cluster'].value_counts())

# ------------------------------------------
# Cluster Summary
# ------------------------------------------

cluster_summary = customer_data.groupby('Cluster').agg({
    'Total_Sales':'mean',
    'Total_Profit':'mean',
    'Total_Quantity':'mean',
    'Total_Orders':'mean'
}).round(2)

print("\nCluster Summary")
print(cluster_summary)

# ------------------------------------------
# Visualization 1
# ------------------------------------------

plt.figure(figsize=(10,6))

sns.scatterplot(
    data=customer_data,
    x='Total_Sales',
    y='Total_Profit',
    hue='Cluster',
    palette='Set1',
    s=100
)

plt.title("Customer Segmentation")
plt.xlabel("Total Sales")
plt.ylabel("Total Profit")
plt.show()

# ------------------------------------------
# Visualization 2
# ------------------------------------------

plt.figure(figsize=(8,5))

sns.countplot(
    x='Cluster',
    data=customer_data
)

plt.title("Number of Customers per Cluster")
plt.show()

# ------------------------------------------
# Visualization 3
# ------------------------------------------

plt.figure(figsize=(10,6))

sns.boxplot(
    x='Cluster',
    y='Total_Sales',
    data=customer_data
)

plt.title("Sales Distribution by Cluster")
plt.show()

# ------------------------------------------
# Top Customers
# ------------------------------------------

top_customers = customer_data.sort_values(
    by='Total_Sales',
    ascending=False
)

print("\nTop 10 Customers")
print(top_customers.head(10))