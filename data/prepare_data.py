import pandas as pd
import os
import shutil

def prepare_malware_dataset():
    src_path = "mw_data/dataset_malwares.csv"

    dst_dir = "data"
    dst_path = os.path.join(dst_dir, "dataset_malwares.csv")

    os.makedirs(dst_dir, exist_ok=True)

    shutil.copy(src_path, dst_path)

    df = pd.read_csv(dst_path)
    print(f"Malware dataset prepared with shape {df.shape}, saved to {dst_path}")

if __name__ == "__main__":
    prepare_malware_dataset()
