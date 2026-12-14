import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import os

# Load Data
df = pd.read_csv("data/processed/hotel_bookings_clean.csv")
X = df.drop(columns=['is_canceled'])
y = df['is_canceled']

numeric_features = ['lead_time', 'adults', 'children', 'babies', 'previous_cancellations', 
                    'previous_bookings_not_canceled', 'booking_changes', 'adr', 
                    'days_in_waiting_list', 'total_of_special_requests']
categorical_features = ['hotel', 'arrival_date_month', 'meal', 'country', 'market_segment', 
                        'distribution_channel', 'reserved_room_type', 'assigned_room_type', 
                        'deposit_type', 'customer_type']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'))
])

print("Training model for feature importance...")
model.fit(X_train, y_train)


# 1. Get the expanded feature names (because OneHotEncoder created new columns)
cat_encoder = model.named_steps['preprocessor'].named_transformers_['cat']
encoded_cat_features = cat_encoder.get_feature_names_out(categorical_features)
all_features = numeric_features + list(encoded_cat_features)

# 2. Get the importance scores from the Random Forest
importances = model.named_steps['classifier'].feature_importances_

# 3. Create a DataFrame for easy plotting
feat_imp_df = pd.DataFrame({'Feature': all_features, 'Importance': importances})
feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False).head(15)

# 4. Plot it
os.makedirs("images", exist_ok=True)
plt.figure(figsize=(10, 8))
sns.barplot(x='Importance', y='Feature', data=feat_imp_df, palette='viridis', hue='Feature', legend=False)
plt.title('Top 15 Features for Predicting Cancellations', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig("images/ml_feature_importance.png", dpi=300)
print("Saved: images/ml_feature_importance.png")
plt.close()