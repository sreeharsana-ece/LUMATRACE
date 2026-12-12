
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.timeseries import BoxLeastSquares
from pathlib import Path

# ==========================================
# LUMATRACE - EXOPLANET TRANSIT DETECTION
# ==========================================

print("\nLUMATRACE TRANSIT SEARCH")
print("-" * 45)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "processed" / "kepler_lightcurve_clean.csv"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned Kepler data
df = pd.read_csv(DATA_FILE)

time = df["time"].to_numpy(dtype=float)
flux = df["normalized_flux"].to_numpy(dtype=float)

# Remove invalid values
valid = np.isfinite(time) & np.isfinite(flux)
time = time[valid]
flux = flux[valid]

# Sort observations by time
order = np.argsort(time)
time = time[order]
flux = flux[order]

print(f"Observations: {len(time)}")
print(f"Observation time span: {time.min():.4f} to {time.max():.4f} days")

# ==========================================
# BOX LEAST SQUARES SEARCH
# ==========================================

model = BoxLeastSquares(time, flux)

periods = np.linspace(0.5, 5.0, 10000)

# Increased duration resolution: 100 values
durations = np.linspace(0.04, 0.12, 100)

print("\nRunning BLS search...")

result = model.power(
    periods,
    durations,
    objective="snr"
)

# Find strongest candidate
best_index = np.argmax(result.power)

best_period = float(result.period[best_index])
best_duration = float(result.duration[best_index])
best_epoch = float(result.transit_time[best_index])
best_depth = float(result.depth[best_index])
best_power = float(result.power[best_index])

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\nLUMATRACE DETECTION RESULTS")
print("-" * 45)

print(f"Best candidate period: {best_period:.8f} days")
print(f"Transit duration: {best_duration:.8f} days")
print(f"Transit epoch: {best_epoch:.8f}")
print(f"Estimated transit depth: {best_depth:.8f}")
print(f"BLS detection power: {best_power:.8f}")

print(f"Transit duration in hours: {best_duration * 24:.4f}")
print(f"Transit depth in percentage: {best_depth * 100:.4f}%")

# ==========================================
# SAVE DETECTION RESULTS
# ==========================================

detection = pd.DataFrame([{
    "period_days": best_period,
    "duration_days": best_duration,
    "epoch": best_epoch,
    "depth": best_depth,
    "bls_power": best_power,
    "observations": len(time)
}])

detection.to_csv(
    RESULTS_DIR / "bls_detection_results.csv",
    index=False
)

# ==========================================
# PERIODGRAM
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    result.period,
    result.power,
    linewidth=0.8
)

plt.axvline(
    best_period,
    linestyle="--",
    label=f"Best period: {best_period:.5f} days"
)

plt.xlabel("Orbital Period (days)")
plt.ylabel("BLS Power")
plt.title("LumaTrace - BLS Period Search")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "bls_periodogram.png",
    dpi=300
)

plt.close()

# ==========================================
# PHASE-FOLDED LIGHT CURVE
# ==========================================

phase = (
    (time - best_epoch + best_period / 2)
    % best_period
) / best_period

phase_order = np.argsort(phase)

plt.figure(figsize=(10, 5))

plt.scatter(
    phase[phase_order],
    flux[phase_order],
    s=5,
    alpha=0.5
)

plt.xlabel("Orbital Phase")
plt.ylabel("Normalized Flux")
plt.title("LumaTrace - Phase Folded Light Curve")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "folded_lightcurve.png",
    dpi=300
)

plt.close()

print("\nFiles saved successfully:")
print("results/bls_detection_results.csv")
print("results/bls_periodogram.png")
print("results/folded_lightcurve.png")

print("\nLUMATRACE TRANSIT SEARCH COMPLETED!")
