
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent

DATA = BASE / "data" / "processed" / "kepler5_lightcurve.csv"
RESULTS = BASE / "results"

df = pd.read_csv(DATA)

time = df["time"].to_numpy(float)
flux = df["normalized_flux"].to_numpy(float)

valid = np.isfinite(time) & np.isfinite(flux)
time, flux = time[valid], flux[valid]

order = np.argsort(time)
time, flux = time[order], flux[order]

# BLS results
bls = pd.read_csv(RESULTS / "kepler5_bls_results.csv").iloc[0]

period = float(bls["period_days"])
epoch = float(bls["epoch"])
duration = float(bls["duration_days"])

first_cycle = int(np.ceil((time.min() - epoch) / period))
last_cycle = int(np.floor((time.max() - epoch) / period))

rows = []

print("\nLUMATRACE - INDIVIDUAL EVENT MEASUREMENTS")
print("=" * 65)

for cycle in range(first_cycle, last_cycle + 1):

    center = epoch + cycle * period

    # Use a window around the predicted event
    window = 0.15

    event_mask = np.abs(time - center) <= window

    event_time = time[event_mask]
    event_flux = flux[event_mask]

    if len(event_time) < 20:
        print(f"\nEvent at {center:.5f}: insufficient observations")

        rows.append({
            "cycle": cycle,
            "predicted_center": center,
            "observations": len(event_time),
            "status": "Insufficient data",
            "observed_center": np.nan,
            "baseline_flux": np.nan,
            "minimum_flux": np.nan,
            "depth_ppm": np.nan
        })
        continue

    # Estimate baseline from the outer portions
    relative_time = event_time - center

    baseline_mask = np.abs(relative_time) >= duration * 0.75

    if baseline_mask.sum() < 10:
        print(f"\nEvent at {center:.5f}: insufficient baseline")

        status = "Insufficient baseline"
        baseline = np.nan
        minimum = np.nan
        depth_ppm = np.nan
        observed_center = np.nan

    else:
        baseline = np.median(event_flux[baseline_mask])

        # Find the observed minimum
        minimum_index = np.argmin(event_flux)
        minimum = event_flux[minimum_index]
        observed_center = event_time[minimum_index]

        depth_ppm = (baseline - minimum) / baseline * 1_000_000

        status = "Transit-like dip"

    rows.append({
        "cycle": cycle,
        "predicted_center": center,
        "observations": len(event_time),
        "status": status,
        "observed_center": observed_center,
        "baseline_flux": baseline,
        "minimum_flux": minimum,
        "depth_ppm": depth_ppm
    })

    print(f"\nPredicted center: {center:.6f}")
    print("Observations:", len(event_time))
    print("Status:", status)

    if np.isfinite(depth_ppm):
        print(f"Minimum flux: {minimum:.6f}")
        print(f"Estimated depth: {depth_ppm:.2f} ppm")
        print(f"Observed minimum time: {observed_center:.6f}")

# Save report
report = pd.DataFrame(rows)

output = RESULTS / "kepler5_event_measurements.csv"
report.to_csv(output, index=False)

print("\n" + "=" * 65)
print("EVENT MEASUREMENT COMPLETED")
print("Saved:", output)
