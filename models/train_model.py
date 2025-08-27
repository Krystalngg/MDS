import pandas as pd
import joblib
import os
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

def train_and_save_model():
    # Load dataset (giữ nguyên như bạn)
    df = pd.read_csv("../data/dataset_malwares.csv")
    X = df.drop(columns=["Name", "Malware"], errors="ignore")
    y = df["Malware"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Models để chọn best (DecisionTree + RandomForest)
    models = {
        "DecisionTree": DecisionTreeClassifier(max_depth=10, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=50, random_state=42),
    }

    best_name, best_model, best_acc = None, None, -1
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        acc = clf.score(X_test, y_test)
        print(f"{name} acc = {acc:.4f}")
        if acc > best_acc:
            best_name, best_model, best_acc = name, clf, acc

    # In kết quả best model
    y_pred = best_model.predict(X_test)
    print(f"\nBest model: {best_name}, Acc = {best_acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Benign", "Malware"]))
 
    os.makedirs("models", exist_ok=True)
    os.makedirs("retrained_models", exist_ok=True)

    # Save baseline (models/)
    baseline_path = os.path.join("models", "malware_classifier.pkl")
    joblib.dump(best_model, baseline_path)
    print(f"Original model saved to {baseline_path}")

    # Save retrained model có timestamp (retrained_models/)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    retrain_filename = f"malware_classifier_retrain_{timestamp}.pkl"
    retrain_path = os.path.join("retrained_models", retrain_filename)
    joblib.dump(best_model, retrain_path)
    print(f"Retrained model saved to {retrain_path}")

if __name__ == "__main__":
    train_and_save_model()
