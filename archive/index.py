import pandas as pd
import numpy as np

# 1. Load the raw dataset (ensure the CSV is in the same directory)
# Note: You may need to change encoding to 'windows-1252' depending on the Kaggle file
df = pd.read_csv('superstore.csv', encoding='utf-8')

# 2. Inject Warehouse Status (Simulating real-time supply chain health)
# Logic: High volume but negative profit = Critical. Low volume = Warning.
conditions = [
    (df['Profit'] < 0) & (df['Quantity'] >= 5),
    (df['Profit'] >= 0) & (df['Quantity'] <= 2)
]
choices = ['Critical - Alert', 'Warning - Low Stock']
df['Warehouse_Status'] = np.select(conditions, choices, default='Optimal')

# 3. Inject Predictive AI Column (Next Month's Projected Sales)
# Simulating a machine learning output with a -5% to +15% variance
np.random.seed(42)
df['Predicted_Sales'] = df['Sales'] * np.random.uniform(0.95, 1.15, size=len(df))

# 4. Inject Geo-Coordinates (CRITICAL for the FineVis 3D Earth Map)
# We will map a few primary hubs. In production, you'd geocode the entire 'City' column.
geo_hubs = {
    'United States': [37.0902, -95.7129],
    'China': [35.8617, 104.1954],
    'Australia': [-25.2744, 133.7751],
    'France': [46.2276, 2.2137],
    'Mexico': [23.6345, -102.5528]
}

# Apply coordinates based on Country; default to [0,0] if not in our hub list
df['Latitude'] = df['Country'].map(lambda x: geo_hubs.get(x, [0.0, 0.0])[0])
df['Longitude'] = df['Country'].map(lambda x: geo_hubs.get(x, [0.0, 0.0])[1])

# 5. Export the enriched dataset
df.to_csv('nexus_retail_enriched.csv', index=False)
print("Data enrichment complete. Ready for database ingestion.")