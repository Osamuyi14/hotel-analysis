import pandas as pd
import numpy as np

#Load and Inspect dataset
df = pd.read_csv(r"C:\Users\osakp\hotel-ca\data\raw\hotel_bookings.csv")
df.shape
df.head()
df.info()

#Find missing values 
missing_values = df.isna().mean().sort_values(ascending=False)
print(missing_values)