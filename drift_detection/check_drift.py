import pandas as pd
import numpy as np
from alibi_detect.cd import KSDrift

def check_drift(reference_data_path, new_data_path, p_val_threshold=0.05):
    # Load reference (training) data
    ref_df = pd.read_csv(reference_data_path)
    ref_X = ref_df.drop(columns=["Name", "Malware"], errors="ignore").values

    # Load new data (monitoring)
    new_df = pd.read_csv(new_data_path)
    new_X = new_df.drop(columns=["Name", "Malware"], errors="ignore").values

    # Initialize drift detector
    detector = KSDrift(ref_X, p_val=p_val_threshold)

    # Check drift
    preds = detector.predict(new_X)
    drift = preds["data"]["is_drift"]
    p_vals = preds["data"]["p_val"]

    if drift:
        print("Drift detected! p-values:", p_vals)
    else:
        print("No drift detected. p-values:", p_vals)

    return drift

if __name__ == "__main__":
    # Ví dụ: reference = training set, new = data monitoring
    drift = check_drift("../data/dataset_malwares.csv", "../data/dataset_malwares_new.csv")
