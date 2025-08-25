import argparse, os, joblib, mlflow, mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score
import time, json

def train(csv_path, model_out, random_state=42):
    df = pd.read_csv(csv_path)
    X = df.drop(columns=["Name","Malware"], errors="ignore")
    y = df["Malware"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    models = {
        "DecisionTree": DecisionTreeClassifier(max_depth=10, random_state=random_state),
        "RandomForest": RandomForestClassifier(n_estimators=50, random_state=random_state),
    }

    with mlflow.start_run():
        best_name, best_model, best_acc = None, None, -1
        for name, clf in models.items():
            clf.fit(X_tr, y_tr)
            acc = clf.score(X_te, y_te)
            mlflow.log_metric(f"acc_{name}", acc)
            if acc > best_acc:
                best_name, best_model, best_acc = name, clf, acc

        y_pred = best_model.predict(X_te)
        mlflow.log_metric("acc_best", accuracy_score(y_te, y_pred))
        mlflow.log_param("best_model", best_name)
        mlflow.log_param("n_features", X.shape[1])

        os.makedirs(os.path.dirname(model_out), exist_ok=True)
        joblib.dump(best_model, model_out)
        mlflow.sklearn.log_model(best_model, artifact_path="model")
        mlflow.log_artifact(model_out)

        print(f"Best: {best_name}  Acc: {best_acc:.4f}")
        print(classification_report(y_te, y_pred, target_names=["Benign","Malware"]))

        # === Lưu candidate model & metrics ===
        ts = time.strftime("%Y%m%d-%H%M%S")
        os.makedirs("models/candidates", exist_ok=True)
        candidate_path = f"models/candidates/model-{ts}.pkl"
        metrics_path   = f"models/candidates/metrics-{ts}.json"

        joblib.dump(best_model, candidate_path)

        metrics = {
            "timestamp": ts,
            "accuracy": accuracy_score(y_te, y_pred),
            "f1": f1_score(y_te, y_pred, zero_division=0),
            "precision": precision_score(y_te, y_pred, zero_division=0),
            "recall": recall_score(y_te, y_pred, zero_division=0),
            "candidate_path": candidate_path
        }
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        print("Saved candidate:", candidate_path)
        print("Saved metrics:", metrics_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/dataset_malwares.csv")
    ap.add_argument("--out", default="models/malwareclassifier.pkl")
    args = ap.parse_args()
    os.environ["MLFLOW_TRACKING_URI"] = "./mlruns"  # log local
    train(args.csv, args.out)
