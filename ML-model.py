import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.svm import LinearSVC
import time


# 1. LOAD CLEAN DATA
print("Loading data...")
df = pd.read_csv("data/processed/hotel_bookings_clean.csv")

# Separate features (X) and target (y)
X = df.drop(columns=['is_canceled'])
y = df['is_canceled']


# 2. IDENTIFY COLUMN TYPES FOR ENCODING
numeric_features = ['lead_time', 'adults', 'children', 'babies', 'previous_cancellations', 
                    'previous_bookings_not_canceled', 'booking_changes', 'adr', 
                    'days_in_waiting_list', 'total_of_special_requests']
                    

categorical_features = ['hotel', 'arrival_date_month', 'meal', 'country', 'market_segment', 
                        'distribution_channel', 'reserved_room_type', 'assigned_room_type', 
                        'deposit_type', 'customer_type']

print(f"Encoding {len(categorical_features)} categorical features.")
print(f"Scaling {len(numeric_features)} numeric features.")


# 3. CREATE THE PREPROCESSING PIPELINE
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])


# 4. SPLIT DATA (Train/Test Split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training set: {X_train.shape[0]} rows. Test set: {X_test.shape[0]} rows.")


# 5. BUILD AND TRAIN THE MODEL
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'))
])

print("\nTraining the Random Forest model... (This might take a few seconds)")
model.fit(X_train, y_train)


# 6. EVALUATE THE MODEL
print("\n--- MODEL EVALUATION ---")
y_pred = model.predict(X_test)

print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Training Support Vector Classifier (SVC) for comparison
print("TRAINING SUPPORT VECTOR MACHINE (LinearSVC)")


# We use the exact same preprocessor and splits to make it a fair fight
svm_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LinearSVC(random_state=42, class_weight='balanced', dual=False, max_iter=2000))
])

start_time = time.time()
svm_pipeline.fit(X_train, y_train)
svm_time = time.time() - start_time

y_pred_svm = svm_pipeline.predict(X_test)
svm_acc = accuracy_score(y_test, y_pred_svm)

print(f"SVM Accuracy: {svm_acc:.4f}")
print(f"SVM Training Time: {svm_time:.2f} seconds")
print("\nSVM Classification Report:")
print(classification_report(y_test, y_pred_svm))

print("\n" + "="*50)
print("FINAL COMPARISON")
print(f"Random Forest Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"SVM Accuracy:           {svm_acc:.4f}")