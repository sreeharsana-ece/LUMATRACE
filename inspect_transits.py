
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "processed" / "kepler_lightcurve_clean.csv"
RESULTS_DIR = BASE_DIR / "results"

# Candidate detection
PERIOD = 2.47074707
EPOCH = 122.76324275
DURATION = 0.052

# Load observations
df = pd.read_csv(DATA_FILE)

time = df["time"].to_numpy()
flux = df["normalized_flux"].to_numpy()

# Remove invalid observations
valid = np.isfinite(time) & np.isfinite(flux)
time = time[valid]
flux = flux[valid]

# Sort by time
order = np.argsort(time)
time = time[order]
flux = flux[order]

# Calculate expected transit centers
first_n = int(np.ceil((time.min() - EPOCH) / PERIOD))
last_n = int(np.floor((time.max() - EPOCH) / PERIOD))

transit_centers = [
    EPOCH + n * PERIOD
    for n in range(first_n, last_n + 1)
]

print("\nLUMATRACE INDIVIDUAL TRANSIT INSPECTION")
print("-" * 50)

print(f"Observation start: {time.min():.6f}")
print(f"Observation end: {time.max():.6f}")
print(f"Candidate period: {PERIOD:.6f} days")

print("\nExpected transit centers:")

for i, center in enumerate(transit_centers, start=1):
    print(f"Transit {i}: {center:.6f} days")

# Plot original light curve
plt.figure(figsize=(12, 6))

plt.scatter(
    time,
    flux,
    s=5,
    alpha=0.55,
    label="Observed brightness"
)

for i, center in enumerate(transit_centers):
    plt.axvline(
        center,
        linestyle="--",
        alpha=0.8,
        label="Predicted transit" if i == 0 else None
    )

    plt.axvspan(
        center - DURATION / 2,
        center + DURATION / 2,
        alpha=0.12
    )

plt.xlabel("Time (days)")
plt.ylabel("Normalized Flux")
plt.title("LumaTrace - Individual Transit Inspection")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "individual_transit_inspection.png",
    dpi=300
)

plt.show()

print("\nGraph saved:")
print("results/individual_transit_inspection.png")
