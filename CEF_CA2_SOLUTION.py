# CEF CA2 Assignment - Decision Tree Classifier for Telecommunications Data
# Student: CHANTAIMAN_91234567

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("="*70)
print("CEF CA2 - Telecommunications Network Complaint Prediction")
print("="*70)

# Q1: Import the CA2 dataset
print("\n### Q1 - Import the CA2 dataset ###")
df = pd.read_csv('CA2_dataset.csv')
print(f"Dataset shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())
print(f"\nData types:\n{df.dtypes}")

# Q2: Remove Unnamed columns
print("\n### Q2 - Remove Unnamed columns ###")
unnamed_cols = [col for col in df.columns if col.startswith('Unnamed')]
if unnamed_cols:
    print(f"Found Unnamed columns: {unnamed_cols}")
    df = df.drop(columns=unnamed_cols)
    print(f"Dropped {len(unnamed_cols)} Unnamed column(s)")
else:
    print("No Unnamed columns found in the dataset")
print(f"Updated dataset shape: {df.shape}")

# Q3: Determine missing values
print("\n### Q3 - Determine missing values ###")
missing_counts = df.isnull().sum()
missing_summary = pd.DataFrame({
    'Column': missing_counts.index,
    'Missing_Count': missing_counts.values,
    'Missing_Percentage': (missing_counts / len(df) * 100).round(2).values
})
missing_summary = missing_summary[missing_summary['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)

if len(missing_summary) > 0:
    print("Missing Values Summary:")
    print(missing_summary)
    print(f"\nTotal missing values: {missing_counts.sum()}")
else:
    print("No missing values found in the dataset!")

# Q4: Filter dataframe to specified columns
print("\n### Q4 - Filter dataframe for modeling ###")
filter_columns = [
    'RACH_Setup_Completion_Success_Rate_AVG',
    'Total_RRC_Connection_Setup_Success_Ratio_AVG',
    'Total_RRC_Connection_Re_establishment_Success_Ratio_AVG',
    'Radio_Bearer_Success_Ratio_AVG',
    'ERAB_SetupSR_AVG',
    'HO_Success_Ratio_intra_eNB_AVG',
    'Average_CQI_AVG',
    'Radio_Bearer_Drop_Ratio_AVG',
    'Average_Physical_Resource_Block_Usage_UL_AVG',
    'Average_Physical_Resource_Block_Usage_DL_AVG',
    'Complete_RACH_Setup_Success_Rate_AVG',
    'AGG1_blocked_distribution_rate_AVG',
    'AGG2_blocked_distribution_rate_AVG',
    'AGG4_blocked_distribution_rate_AVG',
    'AGG8_blocked_distribution_rate_AVG',
    'ECM_failure_ratio_due_to_Rejection_by_RRM_RAC_AVG',
    'AGG_level_block_Rate_AVG',
    'ERAB_Drop_Ratio_with_UE_Lost_cause_initiated_by_eNB_AVG',
    'NumComplains'
]

missing_cols = [col for col in filter_columns if col not in df.columns]
if missing_cols:
    print(f"Warning: Missing columns: {missing_cols}")
else:
    print("All required columns found!")

df_filtered = df[filter_columns].copy()
print(f"Filtered dataset shape: {df_filtered.shape}")
print(f"Features: {len(filter_columns) - 1}, Target: NumComplains")

# Q5: Count complaint cases
print("\n### Q5 - Complaint distribution ###")
complaint_counts = df_filtered['NumComplains'].value_counts().sort_index()
print(f"Complaint Distribution:\n{complaint_counts}")

num_complaints = complaint_counts.get(1, 0) if 1 in complaint_counts.index else 0
num_non_complaints = complaint_counts.get(0, 0) if 0 in complaint_counts.index else 0
print(f"\n{'='*50}")
print(f"COMPLAINT cases (1): {num_complaints}")
print(f"NON-COMPLAINT cases (0): {num_non_complaints}")
print(f"Complaint ratio: {num_complaints/len(df_filtered)*100:.2f}%")
print(f"{'='*50}")

# Q6: Fill missing values with zeros
print("\n### Q6 - Fill missing values with zeros ###")
print(f"Missing values before: {df_filtered.isnull().sum().sum()}")
df_filtered = df_filtered.fillna(0)
print(f"Missing values after: {df_filtered.isnull().sum().sum()}")

# Q7: Train-test split
print("\n### Q7 - Train-test split (80/20) ###")
X = df_filtered.drop(columns=['NumComplains'])
y = df_filtered['NumComplains']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(df_filtered)*100:.1f}%)")
print(f"Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(df_filtered)*100:.1f}%)")
print(f"Features: {X_train.shape[1]}")
print(f"\nTrain target distribution:\n{y_train.value_counts().sort_index()}")
print(f"Test target distribution:\n{y_test.value_counts().sort_index()}")

# Q8: GridSearchCV with RFE
print("\n### Q8 - Grid Search with RFE (10-fold CV) ###")
print("Testing features: 5-10, max_depth: [None, 2, 3, 4, 5]")
print(f"{'='*70}")

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

best_score = 0
best_params = {}
best_num_features = 0
best_features = None
best_depth = None

for n_features in range(5, 11):
    print(f"\nTesting with {n_features} features...")
    
    dt_base = DecisionTreeClassifier(random_state=42)
    rfe = RFE(estimator=dt_base, n_features_to_select=n_features)
    X_train_rfe = rfe.fit_transform(X_train, y_train)
    
    param_grid = {'max_depth': [None, 2, 3, 4, 5]}
    dt_model = DecisionTreeClassifier(random_state=42)
    
    grid_search = GridSearchCV(
        estimator=dt_model,
        param_grid=param_grid,
        cv=cv,
        scoring='accuracy',
        n_jobs=-1,
        verbose=0
    )
    
    grid_search.fit(X_train_rfe, y_train)
    
    if grid_search.best_score_ > best_score:
        best_score = grid_search.best_score_
        best_params = grid_search.best_params_
        best_num_features = n_features
        best_features = X_train.columns[rfe.support_].tolist()
        best_depth = grid_search.best_params_['max_depth']
    
    print(f"  Best max_depth: {grid_search.best_params_['max_depth']}")
    print(f"  CV Accuracy: {grid_search.best_score_:.4f}")

print(f"\n{'='*70}")
print("BEST MODEL PARAMETERS:")
print(f"{'='*70}")
print(f"Number of features: {best_num_features}")
print(f"Max depth: {best_depth}")
print(f"Best CV Accuracy: {best_score:.4f}")
print(f"\nSelected features:")
for i, feature in enumerate(best_features, 1):
    print(f"  {i}. {feature}")

# Q9: Train final model
print("\n### Q9 - Train final model on entire train set ###")
dt_for_rfe = DecisionTreeClassifier(random_state=42)
final_rfe = RFE(estimator=dt_for_rfe, n_features_to_select=best_num_features)

X_train_final = final_rfe.fit_transform(X_train, y_train)
final_selected_features = X_train.columns[final_rfe.support_].tolist()
X_test_final = final_rfe.transform(X_test)

final_model = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
final_model.fit(X_train_final, y_train)

train_predictions = final_model.predict(X_train_final)
train_accuracy = accuracy_score(y_train, train_predictions)

print(f"Final model trained!")
print(f"Number of features: {best_num_features}")
print(f"Max depth: {best_depth}")
print(f"Training accuracy: {train_accuracy:.4f}")

# Q10: Test set performance
print("\n### Q10 - Final model performance on test set ###")
print("="*70)
print("FINAL MODEL PERFORMANCE")
print("="*70)

y_pred = final_model.predict(X_test_final)
test_accuracy = accuracy_score(y_test, y_pred)

print(f"\nTest Set Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"\nModel Summary:")
print(f"  - Features used: {best_num_features}")
print(f"  - Max depth: {best_depth}")
print(f"  - Training accuracy: {train_accuracy:.4f}")
print(f"  - Test accuracy: {test_accuracy:.4f}")
print(f"  - Overfitting gap: {abs(train_accuracy - test_accuracy):.4f}")

print(f"\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print(f"\nClassification Report:")
print(classification_report(y_test, y_pred))

print("="*70)
print("Analysis complete!")
print("="*70)
