import os

import pandas as pd
import numpy as np

#Load and Inspect dataset
RAW_DATA_PATH = "data/raw/hotel_bookings.csv"
PROCESSED_DATA_PATH = "data/processed/hotel_bookings_clean.csv"

df = pd.read_csv(RAW_DATA_PATH)
print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")

#Find missing values 
missing_values = df.isna().mean().sort_values(ascending=False) * 100
print(missing_values[missing_values > 0].round(2).to_string())

# Check for Data Leakage
print(pd.crosstab(df['is_canceled'], df['reservation_status']).to_string())

# Check for known data traps
zero_guests = ((df['adults'] == 0) & (df['children'].fillna(0) == 0) & (df['babies'] == 0)).sum()
print(f"\nZero-guest bookings: {zero_guests}")
print(f"Zero or negative ADR (Price): {(df['adr'] <= 0).sum()}")
print(f"Exact duplicate rows: {df.duplicated().sum()}")

# DATA PREPARATION (Feature Selection & Cleaning)
# Drop Leakage & Noise
drop_cols = [
    'reservation_status', 'reservation_status_date', 
    'company', 'agent', 
    'arrival_date_week_number', 'arrival_date_day_of_month'
]
df = df.drop(columns=drop_cols).copy()
print(f"Dropped {len(drop_cols)} leakage/noise columns.")

# Filter Impossible Rows (Zero Guests)
initial_rows = len(df)
df = df[~((df['adults'] == 0) & (df['children'].fillna(0) == 0) & (df['babies'] == 0))]
print(f"Dropped {initial_rows - len(df)} zero-guest rows.")

# Handle ADR Outliers
initial_rows = len(df)
df = df[df['adr'] > 0].copy()
adr_99 = df['adr'].quantile(0.99)
df = df[df['adr'] <= adr_99].copy()
print(f"Removed {initial_rows - len(df)} invalid/extreme ADR rows.")

# Drop Duplicates
initial_rows = len(df)
subset_cols = [
    'hotel', 'lead_time', 'arrival_date_year', 'arrival_date_month',
    'stays_in_weekend_nights', 'stays_in_week_nights', 'adults',
    'children', 'babies', 'adr', 'country'
]
df = df.drop_duplicates(subset=subset_cols).copy()
print(f"Dropped {initial_rows - len(df)} duplicate bookings.")

# Impute Missing Values
df['country'] = df['country'].fillna('Unknown')
df['children'] = df['children'].fillna(0).astype(int)
print("Imputed missing 'country' and 'children' data.")

# Format Months
months = ['January', 'February', 'March', 'April', 'May', 'June', 
          'July', 'August', 'September', 'October', 'November', 'December']
df['arrival_date_month'] = pd.Categorical(df['arrival_date_month'], categories=months, ordered=True)

# Reset Index
df = df.reset_index(drop=True)
print(f"\nFinal Cleaned Shape: {df.shape[0]} rows, {df.shape[1]} columns")


# 3. SAVE CLEAN DATA
os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
df.to_csv(PROCESSED_DATA_PATH, index=False)
print(f"\n[SUCCESS] Clean dataset saved to: {PROCESSED_DATA_PATH}")