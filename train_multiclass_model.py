import sys, os
sys.path.append(os.path.dirname(__file__))

import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from data_preprocessing import preprocess_multiclass_data

print("Loading and preprocessing multiclass dataset...")
X, y = preprocess_multiclass_data()

print("Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Random Forest Multiclass Model...")
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

print("Evaluating model...")
pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

print("Saving model...")
joblib.dump(model, "models/multiclass_model.pkl")

print("Multiclass model training completed ✅")