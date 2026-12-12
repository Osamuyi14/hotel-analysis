import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set professional aesthetic for charts
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (10, 6)

# Create images folder if it doesn't exist
os.makedirs("images", exist_ok=True)

# Load the CLEAN dataset
df = pd.read_csv("data/processed/hotel_bookings_clean.csv")

print("Generating EDA Charts...")


# CHART 1: Cancellation Rate by Hotel Type
plt.figure()
cancel_by_hotel = df.groupby('hotel')['is_canceled'].mean().reset_index()
cancel_by_hotel['is_canceled'] = cancel_by_hotel['is_canceled'] * 100

ax = sns.barplot(x='hotel', y='is_canceled', data=cancel_by_hotel, hue='hotel', palette="muted", legend=False)
plt.title('Cancellation Rate by Hotel Type', fontsize=14, fontweight='bold')
plt.xlabel('Hotel Type')
plt.ylabel('Cancellation Rate (%)')

for p in ax.patches:
    ax.annotate(f'{p.get_height():.1f}%', 
                (p.get_x() + p.get_width() / 2., p.get_height()), 
                ha='center', va='center', xytext=(0, 9), textcoords='offset points')

plt.tight_layout()
plt.savefig("images/chart1_cancel_by_hotel.png", dpi=300)
print("Saved: images/chart1_cancel_by_hotel.png")
plt.close()


# CHART 2: Cancellation Rate by Deposit Type
plt.figure()
cancel_by_deposit = df.groupby('deposit_type')['is_canceled'].mean().reset_index()
cancel_by_deposit['is_canceled'] = cancel_by_deposit['is_canceled'] * 100

ax = sns.barplot(x='deposit_type', y='is_canceled', data=cancel_by_deposit, hue='deposit_type', palette="viridis", legend=False)
plt.title('Cancellation Rate by Deposit Type', fontsize=14, fontweight='bold')
plt.xlabel('Deposit Type')
plt.ylabel('Cancellation Rate (%)')

for p in ax.patches:
    ax.annotate(f'{p.get_height():.1f}%', 
                (p.get_x() + p.get_width() / 2., p.get_height()), 
                ha='center', va='center', xytext=(0, 9), textcoords='offset points')

plt.tight_layout()
plt.savefig("images/chart2_cancel_by_deposit.png", dpi=300)
print("Saved: images/chart2_cancel_by_deposit.png")
plt.close()


# CHART 3: Cancellation Rate by Market Segment
plt.figure(figsize=(12, 6))
cancel_by_segment = df.groupby('market_segment')['is_canceled'].mean().reset_index()
cancel_by_segment['is_canceled'] = cancel_by_segment['is_canceled'] * 100
cancel_by_segment = cancel_by_segment.sort_values('is_canceled', ascending=False)

ax = sns.barplot(x='is_canceled', y='market_segment', data=cancel_by_segment, hue='market_segment', palette="rocket", legend=False)
plt.title('Cancellation Rate by Market Segment', fontsize=14, fontweight='bold')
plt.xlabel('Cancellation Rate (%)')
plt.ylabel('Market Segment')

for p in ax.patches:
    ax.annotate(f'{p.get_width():.1f}%', 
                (p.get_width(), p.get_y() + p.get_height() / 2.), 
                ha='left', va='center', xytext=(5, 0), textcoords='offset points')

plt.tight_layout()
plt.savefig("images/chart3_cancel_by_segment.png", dpi=300)
print("Saved: images/chart3_cancel_by_segment.png")
plt.close()


# CHART 4: Lead Time vs Cancellation (Boxplot)
plt.figure(figsize=(8, 6))
sns.boxplot(x='is_canceled', y='lead_time', data=df, hue='is_canceled', palette="Set2", legend=False)
plt.title('Lead Time Distribution by Cancellation Status', fontsize=14, fontweight='bold')
plt.xlabel('Booking Status (0 = Not Canceled, 1 = Canceled)')
plt.ylabel('Lead Time (Days)')
plt.ylim(0, df['lead_time'].quantile(0.99))

plt.tight_layout()
plt.savefig("images/chart4_lead_time_cancellation.png", dpi=300)
print("Saved: images/chart4_lead_time_cancellation.png")
plt.close()

print("\n[SUCCESS] All 4 dashboard charts generated in the images/ folder.")c