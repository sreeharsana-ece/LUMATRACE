
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from astropy.timeseries import BoxLeastSquares

# ==========================================
# LUMATRACE - KEPLER-5 TRANSIT DETECTION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = (
    BASE_DIR / "data" / "processed" /
    "kepler5_lightcurve.csv"
)

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("\nLUMATRACE - KEPLER-5 TRANSIT SEARCH")
print("=" * 50)

# ==========================================
# LOAD DATA
# ==========================================

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}"
    )

df = pd.read_csv(DATA_FILE)

time = df["time"].to_numpy(dtype=float)
flux = df["normalized_flux"].to_numpy(dtype=float)

# Remove invalid measurements
valid = np.isfinite(time) & np.isfinite(flux)

time = time[valid]
flux = flux[valid]

# Sort by observation time
order = np.argsort(time)

time = time[order]
flux = flux[order]

if len(time) < 100:
    raise ValueError("Insufficient valid observations.")

print("Target: KIC 8191672")
print("Observations:", len(time))
print(f"Time span: {time.min():.6f} to {time.max():.6f}")
print(f"Coverage: {time.max() - time.min():.4f} days")

# ==========================================
# BLS TRANSIT SEARCH
# ==========================================

print("\nRunning Box Least Squares search...")

model = BoxLeastSquares(time, flux)

# Broad initial period search
periods = np.linspace(0.5, 5.0, 20000)

# Explore a wider range of transit durations
durations = np.linspace(0.04, 0.20, 100)

result = model.power(
    periods,
    durations,
    objective="snr"
)

# Identify strongest candidate
best_index = np.argmax(result.power)

best_period = float(result.period[best_index])
best_duration = float(result.duration[best_index])
best_epoch = float(result.transit_time[best_index])
best_depth = float(result.depth[best_index])
best_power = float(result.power[best_index])

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\nKEPLER-5 DETECTION RESULTS")
print("-" * 50)

print(f"Best candidate period: {best_period:.8f} days")
print(f"Transit duration: {best_duration:.8f} days")
print(f"Transit epoch: {best_epoch:.8f}")
print(f"Transit depth: {best_depth:.8f}")
print(f"BLS detection power: {best_power:.8f}")

print(f"Duration in hours: {best_duration * 24:.4f}")
print(f"Depth in percentage: {best_depth * 100:.4f}%")

# ==========================================
# SAVE DETECTION RESULTS
# ==========================================

detection = pd.DataFrame([{
    "target": "KIC 8191672",
    "period_days": best_period,
    "duration_days": best_duration,
    "epoch": best_epoch,
    "depth": best_depth,
    "bls_power": best_power,
    "observations": len(time)
}])

detection.to_csv(
    RESULTS_DIR / "kepler5_bls_results.csv",
    index=False
)

# ==========================================
# PERIODGRAM
# ==========================================

plt.figure(figsize=(12, 5))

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
plt.title("LumaTrace - Kepler-5 BLS Period Search")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "kepler5_bls_periodogram.png",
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

plt.figure(figsize=(12, 5))

plt.scatter(
    phase[phase_order],
    flux[phase_order],
    s=5,
    alpha=0.5
)

plt.xlabel("Orbital Phase")
plt.ylabel("Normalized Flux")
plt.title("LumaTrace - Kepler-5 Phase-Folded Light Curve")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "kepler5_folded_lightcurve.png",
    dpi=300
)

plt.close()

print("\nFiles saved:")
print("results/kepler5_bls_results.csv")
print("results/kepler5_bls_periodogram.png")
print("results/kepler5_folded_lightcurve.png")

print("\nKEPLER-5 BLS SEARCH COMPLETED!")
