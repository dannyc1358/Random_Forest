import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

df = pd.read_csv('/Users/dxnny/Downloads/D603/Task 1/medical_clean.csv')
pd.set_option('display.max_columns', None)
print(df.head())

#Cleaning dataset
print(df.isnull().sum()) #looking for missing value to impute if needed

    #filtering dataset for essential features by dropping non-essential features
df = df.drop(columns=['CaseOrder',
                      'Customer_id',
                      'Interaction',
                      'UID',
                      'City',
                      'State',
                      'County',
                      'Zip',
                      'Lat',
                      'Lng',
                      'Population',
                      'Area',
                      'TimeZone',
                      'Job',
                      'Children',
                      'Marital',
                      'Gender',
                      'Full_meals_eaten',
                      'vitD_supp',
                      'Initial_admin',
                      'Anxiety',
                      'Allergic_rhinitis',
                      'Reflux_esophagitis',
                      'Services',
                      'TotalCharge',
                      'Additional_charges',
                      'Item1',
                      'Item2',
                      'Item3',
                      'Item4',
                      'Item5',
                      'Item6',
                      'Item7',
                      'Item8',
                      ])
print(df.head())

df_cleaned = df.copy()
df_cleaned.to_csv('cleaned_data.csv', index=False)

#splitting dataset into training, validating, and testing
df = pd.read_csv('cleaned_data.csv')

    #split dataset into features and target variable
X = df.drop('ReAdmis', axis=1)
y = df['ReAdmis']

    #encode nonnumerical features and target variable
le = LabelEncoder()
for col in X.select_dtypes(include=['object']).columns:
    X[col] = le.fit_transform(X[col])

if y.dtype == 'object':
    le_y = LabelEncoder()
    y = le_y.fit_transform(y)

y = pd.Series(y, name = 'ReAdmis')

    #split dataset into 70% training and 30% temp
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size = 0.3, random_state = 42)
    #split temp dataset into 50% validating and 50% testing
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size = 0.5, random_state = 42)

    #export training, validating, and testing dataset
train_df = pd.concat([X_train, y_train], axis=1)
train_df.to_csv('train_df.csv', index=False)

val_df = pd.concat([X_val, y_val], axis=1)
val_df.to_csv('val_df.csv', index=False)

test_df = pd.concat([X_test, y_test], axis=1)
test_df.to_csv('test_df.csv', index=False)

#Initial model training using the Random Forest Classification method
rf = RandomForestClassifier(n_estimators = 100, random_state = 42)
rf.fit(X_train, y_train)

    #predict on validation dataset
y_val_pred = rf.predict(X_val)
y_val_prob = rf.predict_proba(X_val)[:, 1]

    #calculating metrics
acc = accuracy_score(y_val, y_val_pred)
precision = precision_score(y_val, y_val_pred)
recall = recall_score(y_val, y_val_pred)
f1 = f1_score(y_val, y_val_pred)
roc_auc = roc_auc_score(y_val, y_val_prob)
cm = confusion_matrix(y_val, y_val_pred)

print("\nMetrics:")
print(f"Accuracy: {acc:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall: {recall:.3f}")
print(f"F1 score: {f1:.3f}")
print(f"AUC ROC: {roc_auc:.3f}")
print("Confusion Matrix:")
print(cm)

#hyperparameter tuning on validation dataset
    #defining parameters
param_grid = {
    'n_estimators': [100, 200,],
    'max_features': ['sqrt', 'log2'],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'bootstrap': [True, False],
}

    #model for hyperparameter tuning
rf_tune = RandomForestClassifier(random_state = 42)

    #Gridsearch with 5 k-fold cross validation
grid_search = GridSearchCV(
    estimator=rf_tune,
    param_grid=param_grid,
    scoring='accuracy',
    cv=5,
    n_jobs=-1,
    verbose=2
)
    #fit on training data
grid_search.fit(X_train, y_train)

    #best parameters and score
print("Best parameters:", grid_search.best_params_)
print("Best score:", grid_search.best_score_)

    #fit best parameters and score for optimized model
best_rf = grid_search.best_estimator_
best_rf.fit(X_train, y_train)

#use optimized model from validation dataset to predict on test dataset
y_test_pred = best_rf.predict(X_test)
y_test_prob = best_rf.predict_proba(X_test)[:,1]

#calculating metrics
acc = accuracy_score(y_test, y_test_pred)
precision = precision_score(y_test, y_test_pred)
recall = recall_score(y_test, y_test_pred)
f1 = f1_score(y_test, y_test_pred)
roc_auc = roc_auc_score(y_test, y_test_prob)
cm = confusion_matrix(y_test, y_test_pred)

#Metrics for test dataset
print("\nMetrics for testing dataset:")
print(f"Accuracy: {acc:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall: {recall:.3f}")
print(f"F1 score: {f1:.3f}")
print(f"AUC ROC: {roc_auc:.3f}")
print("Confusion Matrix:")
print(cm)