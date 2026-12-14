import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set overall style
sns.set_theme(style="whitegrid")
os.makedirs("images", exist_ok=True)

# Load the clean dataset
df = pd.read_csv("data/processed/hotel_bookings_clean.csv")

# Create a 2x2 grid for the dashboard
fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle('What Drives Hotel Cancellations?', fontsize=22, fontweight='bold', y=1.02)


# CHART 1 (Top Left): Repeat Guests vs New Guests
repeat_rate = df.groupby('is_repeated_guest')['is_canceled'].mean() * 100
ax1 = sns.barplot(x=repeat_rate.index, y=repeat_rate.values, ax=axes[0, 0], palette="Blues_d", hue=repeat_rate.index, legend=False)
axes[0, 0].set_title('Do Repeat Guests Cancel Less?', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('0 = New, 1 = Repeat')
axes[0, 0].set_ylabel('Cancellation Rate (%)')
axes[0, 0].set_ylim(0, 35)
for i, v in enumerate(repeat_rate.values):
    axes[0, 0].text(i, v + 1, f'{v:.0f}%', ha='center', fontweight='bold')


# CHART 2 (Top Right): Special Requests vs Cancellations
req_rate = df.groupby('total_of_special_requests')['is_canceled'].mean() * 100
ax2 = sns.barplot(x=req_rate.index, y=req_rate.values, ax=axes[0, 1], palette="Blues_d", hue=req_rate.index, legend=False)
axes[0, 1].set_title('Do Special Requests Reduce Cancellations?', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Number of Special Requests')
axes[0, 1].set_ylabel('Cancellation Rate (%)')
axes[0, 1].set_ylim(0, 40)


# CHART 3 (Bottom Left): Early Bookings / Lead Time Scatter
# Create lead time buckets for cleaner scatter plot
bins = [0, 30, 90, 180, 1000]
labels = ['1) 0-30 days', '2) 31-90 days', '3) 91-180 days', '4) Over 180 days']
df['lead_time_bucket'] = pd.cut(df['lead_time'], bins=bins, labels=labels)

lead_rate = df.groupby('lead_time_bucket', observed=False)['is_canceled'].mean() * 100
ax3 = sns.scatterplot(x=lead_rate.index, y=lead_rate.values, ax=axes[1, 0], s=150, color='coral')
axes[1, 0].set_title('Do Early Bookings Get Cancelled More?', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Lead Time Bucket')
axes[1, 0].set_ylabel('Cancellation Rate (%)')
axes[1, 0].set_ylim(0, 50)
axes[1, 0].tick_params(axis='x', rotation=15)

# Add trend line (optional but good)
for i, v in enumerate(lead_rate.values):
    axes[1, 0].text(i, v + 1.5, f'{v:.0f}%', ha='center', fontweight='bold')


# CHART 4 (Bottom Right): Heatmap by Hotel and Month
heatmap_data = df.pivot_table(index='hotel', columns='arrival_date_month', values='is_canceled', aggfunc='mean') * 100
sns.heatmap(heatmap_data, annot=True, fmt=".0f", cmap="Blues", ax=axes[1, 1], cbar_kws={'label': 'Cancellation Rate (%)'})
axes[1, 1].set_title('Cancellation Rate by Hotel and Month', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Month')
axes[1, 1].set_ylabel('Hotel Type')
axes[1, 1].tick_params(axis='x', rotation=45)

# Adjust layout and save
plt.tight_layout()
plt.savefig("images/portfolio_drivers_dashboard.png", dpi=300)
print("Saved: images/portfolio_drivers_dashboard.png")
plt.close()