
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load original dataset
input_file = Path("data/processed/kepler_lightcurve.csv")
output_file = Path("data/processed/kepler_lightcurve_clean.csv")
graph_file = Path("results/kepler_cleaned_lightcurve.png")

df = pd.read_csv(input_file)

print("Original dataset:", df.shape)

# 2. Check required columns
required_columns = [
    "time",
    "flux",
    "normalized_flux",
    "flux_error"
]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Required dataset columns are missing.")

df = df[required_columns].copy()

# 3. Convert values to numeric
for col in required_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 4. Remove missing and infinite values
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=required_columns)

# 5. Remove invalid measurements
df = df[
    (df["flux"] > 0) &
    (df["normalized_flux"] > 0) &
    (df["flux_error"] >= 0)
]

# 6. Sort observations by time
df = df.sort_values("time")

# 7. Remove duplicate timestamps
df = df.drop_duplicates(subset="time", keep="first")

# IMPORTANT:
# Do not remove brightness dips as outliers.
# They may contain genuine exoplanet transit signals.

# 8. Save cleaned dataset
output_file.parent.mkdir(parents=True, exist_ok=True)
graph_file.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_file, index=False)

# 9. Print preprocessing report
print("\nPREPROCESSING COMPLETED")
print("-----------------------")
print("Cleaned observations:", len(df))
print("Columns:", df.columns.tolist())
print("Missing values:", df.isnull().sum().sum())
print("Duplicate timestamps:", df["time"].duplicated().sum())
print("Time range:", df["time"].min(), "to", df["time"].max())
print("Mean normalized flux:", df["normalized_flux"].mean())
print("Flux standard deviation:", df["normalized_flux"].std())

# 10. Plot cleaned light curve
plt.figure(figsize=(12, 5))

plt.plot(
    df["time"],
    df["normalized_flux"],
    linewidth=0.7
)

plt.xlabel("Time")
plt.ylabel("Normalized Stellar Flux")
plt.title("LUMATRACE - Cleaned Kepler Light Curve")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(graph_file, dpi=200)
plt.close()

print("\nCleaned dataset saved:", output_file)
print("Graph saved:", graph_file)
