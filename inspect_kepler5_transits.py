
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# ==========================================
# LUMATRACE - KEPLER-5 TRANSIT INSPECTION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = (
    BASE_DIR / "data" / "processed" /
    "kepler5_lightcurve.csv"
)

RESULTS_FILE = (
    BASE_DIR / "results" /
    "kepler5_bls_results.csv"
)

OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\nLUMATRACE - KEPLER-5 TRANSIT INSPECTION")
print("=" * 55)

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(DATA_FILE)
detection = pd.read_csv(RESULTS_FILE).iloc[0]

time = df["time"].to_numpy(dtype=float)
flux = df["normalized_flux"].to_numpy(dtype=float)

valid = np.isfinite(time) & np.isfinite(flux)
time = time[valid]
flux = flux[valid]

order = np.argsort(time)
time = time[order]
flux = flux[order]

period = float(detection["period_days"])
epoch = float(detection["epoch"])
duration = float(detection["duration_days"])

print("Target: Kepler-5")
print("Period:", period)
print("Epoch:", epoch)
print("Duration:", duration * 24, "hours")

# ==========================================
# CALCULATE TRANSIT CENTERS
# ==========================================

first_cycle = int(np.ceil((time.min() - epoch) / period))
last_cycle = int(np.floor((time.max() - epoch) / period))

cycles = np.arange(first_cycle, last_cycle + 1)

centers = epoch + cycles * period

print("\nEXPECTED TRANSIT CENTERS")
print("-" * 45)

for i, center in enumerate(centers, start=1):
    print(f"Transit {i}: {center:.6f} BKJD")

# ==========================================
# FULL LIGHT CURVE WITH TRANSIT MARKERS
# ==========================================

plt.figure(figsize=(15, 6))

plt.scatter(
    time,
    flux,
    s=3,
    alpha=0.5,
    label="Observed brightness"
)

for i, center in enumerate(centers, start=1):
    plt.axvline(
        center,
        linestyle="--",
        alpha=0.7,
        label="Predicted transit" if i == 1 else None
    )

plt.xlabel("Time (BKJD)")
plt.ylabel("Normalized Flux")
plt.title("LumaTrace - Kepler-5 Individual Transit Inspection")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "kepler5_transit_inspection.png",
    dpi=200
)

plt.close()

# ==========================================
# INDIVIDUAL TRANSIT ZOOM PLOTS
# ==========================================

half_window = max(duration * 2, 0.25)

fig, axes = plt.subplots(
    len(centers),
    1,
    figsize=(12, max(4, 3 * len(centers))),
    squeeze=False
)

inspection_rows = []

for i, center in enumerate(centers):

    mask = np.abs(time - center) <= half_window

    local_time = time[mask]
    local_flux = flux[mask]

    ax = axes[i, 0]

    if len(local_time) > 0:

        ax.scatter(
            local_time,
            local_flux,
            s=8,
            alpha=0.6
        )

        ax.axvline(
            center,
            linestyle="--",
            label="Predicted center"
        )

        ax.set_title(
            f"Transit {i + 1} - Center {center:.5f} BKJD"
        )

        ax.set_ylabel("Normalized Flux")
        ax.legend()
        ax.grid(alpha=0.3)

        inspection_rows.append({
            "transit_number": i + 1,
            "predicted_center": center,
            "observations_in_window": len(local_time),
            "minimum_flux": float(np.min(local_flux)),
            "median_flux": float(np.median(local_flux))
        })

    else:
        ax.set_title(f"Transit {i + 1} - No observations in window")

axes[-1, 0].set_xlabel("Time (BKJD)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "kepler5_individual_transits.png",
    dpi=200
)

plt.close()

# ==========================================
# SAVE INSPECTION REPORT
# ==========================================

report = pd.DataFrame(inspection_rows)

report.to_csv(
    OUTPUT_DIR / "kepler5_transit_inspection.csv",
    index=False
)

print("\nINSPECTION FILES SAVED")
print("results/kepler5_transit_inspection.png")
print("results/kepler5_individual_transits.png")
print("results/kepler5_transit_inspection.csv")

print("\nLUMATRACE TRANSIT INSPECTION COMPLETED!")
