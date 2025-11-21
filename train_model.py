# Cell 2: Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Cell 3: Load Dataset
file_path = r"data/House_Rent_Dataset.csv"  # Update with your path
data = pd.read_csv(file_path)
print(f"Original shape: {data.shape}")
data.head()

# Cell 4: Check Dataset Info
data.info()

# Cell 5: Check for Missing Values and Duplicates
print("Missing Values:")
print(data.isnull().sum())
print(f"\nDuplicate Rows: {data.duplicated().sum()}")

# Cell 6: Remove Duplicates if any
data = data.drop_duplicates()
print(f"Shape after removing duplicates: {data.shape}")

# Cell 7: Handle Missing Values
data = data.dropna()
print(f"Shape after removing missing values: {data.shape}")

# Cell 8: Statistical Summary
data.describe()

# Cell 9: Check for Outliers in Rent
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.boxplot(data['Rent'])
plt.title('Rent - Boxplot')
plt.ylabel('Rent')

plt.subplot(1, 2, 2)
plt.hist(data['Rent'], bins=50, edgecolor='black')
plt.title('Rent Distribution')
plt.xlabel('Rent')
plt.ylabel('Frequency')

plt.tight_layout()
plt.show()
plt.close()

# Cell 10: Remove Extreme Outliers (Rent > 3.5 Lakh)
# Keep 99% of data
Q1 = data['Rent'].quantile(0.01)
Q3 = data['Rent'].quantile(0.99)
print(f"Keeping Rent between {Q1} and {Q3}")

data = data[(data['Rent'] >= Q1) & (data['Rent'] <= Q3)]
print(f"Shape after removing outliers: {data.shape}")

# Cell 11: Clean BHK - Remove outliers (BHK > 6)
print(f"BHK distribution:\n{data['BHK'].value_counts().sort_index()}")
data = data[data['BHK'] <= 6]
print(f"Shape after BHK filtering: {data.shape}")

# Cell 12: Clean Size - Remove extreme values
print(f"\nSize stats:\n{data['Size'].describe()}")
# Remove sizes less than 100 or greater than 10000 sqft
data = data[(data['Size'] >= 100) & (data['Size'] <= 10000)]
print(f"Shape after Size filtering: {data.shape}")

# Cell 13: Clean Bathroom - Remove extreme values
print(f"\nBathroom distribution:\n{data['Bathroom'].value_counts().sort_index()}")
data = data[data['Bathroom'] <= 6]
print(f"Shape after Bathroom filtering: {data.shape}")

# Cell 14: Feature Engineering - Price per Square Foot
data['Price_per_sqft'] = data['Rent'] / data['Size']
print(f"Price per sqft stats:\n{data['Price_per_sqft'].describe()}")

# Cell 15: Feature Engineering - Room Ratio
data['Room_Bath_Ratio'] = data['BHK'] / (data['Bathroom'] + 1)
print(f"Room to Bath ratio stats:\n{data['Room_Bath_Ratio'].describe()}")

# Cell 16: Check Correlation
plt.figure(figsize=(12, 8))
numeric_cols = data.select_dtypes(include=[np.number]).columns
correlation_matrix = data[numeric_cols].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Correlation Matrix')
plt.tight_layout()
plt.show()
plt.close()

print("\nCorrelation with Rent:")
print(data[numeric_cols].corr()['Rent'].sort_values(ascending=False))

# Cell 17: Consolidate Cities (Keep top cities)
city_counts = data['City'].value_counts()
print(f"City distribution:\n{city_counts}")

top_cities = city_counts[city_counts >= 50].index.tolist()
print(f"\nTop cities (>50 listings): {top_cities}")

def consolidate_city(city):
    if city in top_cities:
        return city
    else:
        return 'Other'

data['City'] = data['City'].apply(consolidate_city)
print(f"\nCity distribution after consolidation:\n{data['City'].value_counts()}")

# Cell 18: Area Type Distribution
print(f"Area Type distribution:\n{data['Area Type'].value_counts()}")

# Cell 19: Furnishing Status Distribution
print(f"Furnishing Status distribution:\n{data['Furnishing Status'].value_counts()}")

# Cell 20: Tenant Preferred Distribution
print(f"Tenant Preferred distribution:\n{data['Tenant Preferred'].value_counts()}")

# Cell 21: Drop Unnecessary Columns
columns_to_drop = ['Posted On']
if 'Floor' in data.columns:
    columns_to_drop.append('Floor')
if 'Area Locality' in data.columns:
    columns_to_drop.append('Area Locality')

data = data.drop(columns=columns_to_drop, errors='ignore')
print(f"Shape after dropping columns: {data.shape}")

# Cell 22: One-Hot Encoding for Categorical Variables
categorical_cols = ['Area Type', 'City', 'Furnishing Status', 'Tenant Preferred', 'Point of Contact']
data_encoded = pd.get_dummies(data, columns=categorical_cols, drop_first=True).astype(int)

print(f"Shape after encoding: {data_encoded.shape}")
print(f"Columns: {list(data_encoded.columns)}")

# Cell 23: Separate Features and Target
X = data_encoded.drop('Rent', axis=1)
y = data_encoded['Rent']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Cell 24: Feature Scaling
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print("Features scaled successfully!")

# Cell 25: Train-Test Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print(f"Training set: {X_train.shape}")
print(f"Testing set: {X_test.shape}")

# Cell 26: Define Enhanced Model Evaluation Function
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def evaluate_model(model, name):
    model.fit(X_train, y_train)
    
    # Training predictions
    y_train_pred = model.predict(X_train)
    train_r2 = r2_score(y_train, y_train_pred)
    
    # Testing predictions
    y_pred = model.predict(X_test)
    test_r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    print(f"\n{name}:")
    print(f"  Train R² Score: {train_r2:.4f}")
    print(f"  Test R² Score: {test_r2:.4f}")
    print(f"  RMSE: ₹{rmse:,.2f}")
    print(f"  MAE: ₹{mae:,.2f}")
    
    return model, test_r2

# Cell 27: Train Multiple Models
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

models = {}

# Linear Regression
models['Linear Regression'], _ = evaluate_model(LinearRegression(), 'Linear Regression')

# Ridge Regression
models['Ridge'], _ = evaluate_model(Ridge(alpha=10), 'Ridge Regression')

# Lasso Regression
models['Lasso'], _ = evaluate_model(Lasso(alpha=10), 'Lasso Regression')

# Decision Tree
models['Decision Tree'], _ = evaluate_model(
    DecisionTreeRegressor(max_depth=10, random_state=42), 
    'Decision Tree'
)

# Random Forest
models['Random Forest'], _ = evaluate_model(
    RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
    'Random Forest'
)

# Gradient Boosting
models['Gradient Boosting'], _ = evaluate_model(
    GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
    'Gradient Boosting'
)

# Cell 28: Hyperparameter Tuning for Random Forest
from sklearn.model_selection import GridSearchCV

print("\nStarting GridSearchCV for Random Forest...")

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 15, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

rf = RandomForestRegressor(random_state=42, n_jobs=-1)
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print(f"\nBest Parameters: {grid_search.best_params_}")
print(f"Best CV Score: {grid_search.best_score_:.4f}")

best_rf = grid_search.best_estimator_

# Cell 29: Evaluate Best Random Forest Model
y_pred_rf = best_rf.predict(X_test)
rf_r2 = r2_score(y_test, y_pred_rf)
rf_rmse = np.sqrt(mean_squared_error(y_test, y_pred_rf))
rf_mae = mean_absolute_error(y_test, y_pred_rf)

print("\nBest Random Forest Model Performance:")
print(f"  R² Score: {rf_r2:.4f}")
print(f"  RMSE: ₹{rf_rmse:,.2f}")
print(f"  MAE: ₹{rf_mae:,.2f}")

# Cell 30: Hyperparameter Tuning for Gradient Boosting
print("\nStarting GridSearchCV for Gradient Boosting...")

param_grid_gb = {
    'n_estimators': [100, 200],
    'learning_rate': [0.05, 0.1, 0.2],
    'max_depth': [3, 5, 7],
    'min_samples_split': [2, 5]
}

gb = GradientBoostingRegressor(random_state=42)
grid_search_gb = GridSearchCV(
    estimator=gb,
    param_grid=param_grid_gb,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    verbose=1
)

grid_search_gb.fit(X_train, y_train)

print(f"\nBest Parameters: {grid_search_gb.best_params_}")
print(f"Best CV Score: {grid_search_gb.best_score_:.4f}")

best_gb = grid_search_gb.best_estimator_

# Cell 31: Evaluate Best Gradient Boosting Model
y_pred_gb = best_gb.predict(X_test)
gb_r2 = r2_score(y_test, y_pred_gb)
gb_rmse = np.sqrt(mean_squared_error(y_test, y_pred_gb))
gb_mae = mean_absolute_error(y_test, y_pred_gb)

print("\nBest Gradient Boosting Model Performance:")
print(f"  R² Score: {gb_r2:.4f}")
print(f"  RMSE: ₹{gb_rmse:,.2f}")
print(f"  MAE: ₹{gb_mae:,.2f}")

# Cell 32: Select Best Model
best_model = best_gb if gb_r2 > rf_r2 else best_rf
best_model_name = "Gradient Boosting" if gb_r2 > rf_r2 else "Random Forest"

print(f"\n{'='*50}")
print(f"BEST MODEL: {best_model_name}")
print(f"{'='*50}")

# Cell 33: Feature Importance
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': best_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 15 Important Features:")
print(feature_importance.head(15))

plt.figure(figsize=(10, 8))
feature_importance.head(15).plot(x='feature', y='importance', kind='barh')
plt.xlabel('Importance')
plt.title('Top 15 Feature Importances')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
plt.close()

# Cell 34: Visualize Predictions vs Actual
y_pred_best = best_model.predict(X_test)

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_best, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Rent (₹)')
plt.ylabel('Predicted Rent (₹)')
plt.title(f'{best_model_name} - Predicted vs Actual Rent')
plt.tight_layout()
plt.show()
plt.close()

# Cell 35: Residual Analysis
residuals = y_test - y_pred_best

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.scatter(y_pred_best, residuals, alpha=0.5)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Rent')
plt.ylabel('Residuals')
plt.title('Residual Plot')

plt.subplot(1, 2, 2)
plt.hist(residuals, bins=50, edgecolor='black')
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Residual Distribution')

plt.tight_layout()
plt.show()
plt.close()

# Cell 36: Save Best Model and Scaler
import pickle

with open('house_rent_predictor.pickle', 'wb') as file:
    pickle.dump(best_model, file)

with open('scaler.pickle', 'wb') as file:
    pickle.dump(scaler, file)

print("Model and scaler saved successfully!")

# Cell 37: Save Feature Names
feature_names = X.columns.tolist()
with open('feature_names.pickle', 'wb') as file:
    pickle.dump(feature_names, file)

print(f"Saved {len(feature_names)} feature names")

# Cell 38: Load and Test Saved Model
with open('house_rent_predictor.pickle', 'rb') as file:
    loaded_model = pickle.load(file)

with open('scaler.pickle', 'rb') as file:
    loaded_scaler = pickle.load(file)

loaded_score = loaded_model.score(X_test, y_test)
print(f"\nLoaded Model Score: {loaded_score:.4f}")

# Cell 39: Make Sample Predictions
sample_indices = np.random.choice(len(X_test), 5, replace=False)

print("\nSample Predictions:")
print("="*70)
for i, idx in enumerate(sample_indices):
    actual = y_test.iloc[idx]
    predicted = loaded_model.predict(X_test.iloc[[idx]])[0]
    error = abs(actual - predicted)
    error_pct = (error / actual) * 100
    
    print(f"Actual: ₹{actual:,.0f} | Predicted: ₹{predicted:,.0f} | Error: ₹{error:,.0f} ({error_pct:.1f}%)")

# Cell 40: Create Prediction Function
def predict_rent(bhk, size, bathroom, area_type, city, furnishing, tenant, contact):
    """
    Predict house rent based on input features
    
    Parameters:
    - bhk: Number of bedrooms (int)
    - size: Size in square feet (float)
    - bathroom: Number of bathrooms (int)
    - area_type: 'Built Area', 'Carpet Area', 'Super Area'
    - city: City name
    - furnishing: 'Furnished', 'Semi-Furnished', 'Unfurnished'
    - tenant: 'Bachelors', 'Bachelors/Family', 'Family'
    - contact: 'Contact Agent', 'Contact Builder', 'Contact Owner'
    """
    
    # Load saved objects
    with open('house_rent_predictor.pickle', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pickle', 'rb') as f:
        scaler = pickle.load(f)
    with open('feature_names.pickle', 'rb') as f:
        features = pickle.load(f)
    
    # Create feature dictionary
    input_data = {
        'BHK': bhk,
        'Size': size,
        'Bathroom': bathroom,
        'Price_per_sqft': 0,  # Will be ignored
        'Room_Bath_Ratio': bhk / (bathroom + 1)
    }
    
    # Create DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Add categorical features
    for feature in features:
        if feature not in input_df.columns:
            input_df[feature] = 0
    
    # Set categorical values
    if f'Area Type_{area_type}' in features:
        input_df[f'Area Type_{area_type}'] = 1
    if f'City_{city}' in features:
        input_df[f'City_{city}'] = 1
    if f'Furnishing Status_{furnishing}' in features:
        input_df[f'Furnishing Status_{furnishing}'] = 1
    if f'Tenant Preferred_{tenant}' in features:
        input_df[f'Tenant Preferred_{tenant}'] = 1
    if f'Point of Contact_{contact}' in features:
        input_df[f'Point of Contact_{contact}'] = 1
    
    # Ensure correct column order
    input_df = input_df[features]
    
    # Scale features
    input_scaled = scaler.transform(input_df)
    
    # Predict
    prediction = model.predict(input_scaled)[0]
    
    return prediction

# Cell 41: Test Prediction Function
print("\nTesting Prediction Function:")
print("="*70)

# Example: 3 BHK, 1500 sqft, 2 bathrooms in Mumbai, Furnished
test_rent = predict_rent(
    bhk=3,
    size=1500,
    bathroom=2,
    area_type='Super Area',
    city='Mumbai',
    furnishing='Furnished',
    tenant='Family',
    contact='Contact Owner'
)

print(f"Predicted Rent: ₹{test_rent:,.0f}")

# Cell 42: Model Summary
print("\n" + "="*70)
print("FINAL MODEL SUMMARY")
print("="*70)
print(f"Model Type: {best_model_name}")
print(f"Training Samples: {X_train.shape[0]}")
print(f"Testing Samples: {X_test.shape[0]}")
print(f"Number of Features: {X.shape[1]}")
print(f"\nPerformance Metrics:")
print(f"  R² Score: {loaded_score:.4f} ({loaded_score*100:.2f}%)")
print(f"  RMSE: ₹{np.sqrt(mean_squared_error(y_test, loaded_model.predict(X_test))):,.2f}")
print(f"  MAE: ₹{mean_absolute_error(y_test, loaded_model.predict(X_test)):,.2f}")
print("="*70)

if __name__ == "__main__":
    print("Training completed successfully!")
    print("Pickle files created: house_rent_predictor.pickle, scaler.pickle, feature_names.pickle")
    print("You can now run: streamlit run app.py") 
