import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency

# Load dữ liệu
ref = pd.read_csv("../data/dataset_malwares.csv").drop(columns=["Name","Malware"], errors="ignore")
cur = pd.read_csv("../monitoring/current.csv").drop(columns=["Name","Malware"], errors="ignore")

# Kiểm tra với biến liên tục (Kolmogorov–Smirnov test)
for col in ref.select_dtypes(include="number").columns:
    stat, p_value = ks_2samp(ref[col], cur[col])
    print(f"{col}: p={p_value:.4f} {'Drift' if p_value < 0.05 else 'No drift'}")

# Kiểm tra với biến phân loại (Chi-square test)
for col in ref.select_dtypes(include="object").columns:
    contingency = pd.crosstab(ref[col], cur[col])
    chi2, p_value, _, _ = chi2_contingency(contingency)
    print(f"{col}: p={p_value:.4f} {'Drift' if p_value < 0.05 else 'No drift'}")
