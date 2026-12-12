
import pandas as pd
from pathlib import Path

# ==========================================
# LUMATRACE - KEPLER-5 VALIDATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

DETECTION_FILE = RESULTS_DIR / "kepler5_bls_results.csv"

# Published Kepler-5 b reference values
reference = {
    "period": 3.548465446,
    "epoch": 122.9014315,       # BKJD
    "duration_hours": 4.56904,
    "depth_ppm": 7251.5
}

# Load detection results
if not DETECTION_FILE.exists():
    raise FileNotFoundError(
        "Run detect_kepler5.py before validation."
    )

df = pd.read_csv(DETECTION_FILE)
detected = df.iloc[0]

period = float(detected["period_days"])
epoch = float(detected["epoch"])
duration_hours = float(detected["duration_days"]) * 24
depth_ppm = float(detected["depth"]) * 1_000_000

# Period error
period_error = (
    abs(period - reference["period"])
    / reference["period"] * 100
)

# Compare epochs after accounting for whole orbital cycles
cycle_number = round(
    (epoch - reference["epoch"]) / reference["period"]
)

matched_reference_epoch = (
    reference["epoch"]
    + cycle_number * reference["period"]
)

epoch_difference_minutes = (
    abs(epoch - matched_reference_epoch) * 24 * 60
)

# Duration error
duration_error = (
    abs(duration_hours - reference["duration_hours"])
    / reference["duration_hours"] * 100
)

# Depth error
depth_error = (
    abs(depth_ppm - reference["depth_ppm"])
    / reference["depth_ppm"] * 100
)

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\nLUMATRACE - KEPLER-5 VALIDATION")
print("=" * 60)

print(f"Detected period: {period:.9f} days")
print(f"Reference period: {reference['period']:.9f} days")
print(f"Period error: {period_error:.6f}%")

print("\nEPOCH COMPARISON")
print(f"Detected epoch: {epoch:.8f} BKJD")
print(f"Reference epoch: {reference['epoch']:.8f} BKJD")
print(f"Matched orbital cycle: {cycle_number}")
print(f"Epoch difference: {epoch_difference_minutes:.4f} minutes")

print("\nDURATION COMPARISON")
print(f"Detected duration: {duration_hours:.4f} hours")
print(f"Reference duration: {reference['duration_hours']:.4f} hours")
print(f"Duration error: {duration_error:.4f}%")

print("\nDEPTH COMPARISON")
print(f"Detected depth: {depth_ppm:.2f} ppm")
print(f"Reference depth: {reference['depth_ppm']:.2f} ppm")
print(f"Depth error: {depth_error:.4f}%")

# ==========================================
# SAVE VALIDATION REPORT
# ==========================================

report = pd.DataFrame([{
    "target": "KIC 8191672",
    "detected_period_days": period,
    "reference_period_days": reference["period"],
    "period_error_percent": period_error,
    "detected_epoch_bkjd": epoch,
    "reference_epoch_bkjd": reference["epoch"],
    "matched_cycle": cycle_number,
    "epoch_difference_minutes": epoch_difference_minutes,
    "detected_duration_hours": duration_hours,
    "reference_duration_hours": reference["duration_hours"],
    "duration_error_percent": duration_error,
    "detected_depth_ppm": depth_ppm,
    "reference_depth_ppm": reference["depth_ppm"],
    "depth_error_percent": depth_error
}])

output_file = RESULTS_DIR / "kepler5_validation.csv"
report.to_csv(output_file, index=False)

print("\nValidation report saved:")
print(output_file)

print("\nKEPLER-5 VALIDATION COMPLETED!")
