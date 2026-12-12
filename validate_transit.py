
import pandas as pd
from pathlib import Path

# ==========================================
# LUMATRACE - TRANSIT VALIDATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

DETECTION_FILE = RESULTS_DIR / "bls_detection_results.csv"

# ==========================================
# PUBLISHED REFERENCE VALUES
# ==========================================

reference = {
    "period": 2.470613377,
    "epoch": 122.763305,
    "duration": 1.7426 / 24,
    "depth": 0.014186
}

# ==========================================
# LOAD LATEST DETECTION
# ==========================================

if not DETECTION_FILE.exists():
    raise FileNotFoundError(
        "Detection results not found. "
        "Run detect_transit.py first."
    )

detected_df = pd.read_csv(DETECTION_FILE)
detected = detected_df.iloc[0]

detected_period = float(detected["period_days"])
detected_epoch = float(detected["epoch"])
detected_duration = float(detected["duration_days"])
detected_depth = float(detected["depth"])

# ==========================================
# CALCULATE ERRORS
# ==========================================

period_error = (
    abs(detected_period - reference["period"])
    / reference["period"] * 100
)

epoch_difference_minutes = (
    abs(detected_epoch - reference["epoch"]) * 24 * 60
)

duration_error = (
    abs(detected_duration - reference["duration"])
    / reference["duration"] * 100
)

depth_error = (
    abs(detected_depth - reference["depth"])
    / reference["depth"] * 100
)

# ==========================================
# DISPLAY VALIDATION
# ==========================================

print("\nLUMATRACE TRANSIT VALIDATION")
print("=" * 65)

results = [
    {
        "Parameter": "Orbital period",
        "LumaTrace": detected_period,
        "Reference": reference["period"],
        "Difference": period_error,
        "Unit": "%"
    },
    {
        "Parameter": "Transit epoch",
        "LumaTrace": detected_epoch,
        "Reference": reference["epoch"],
        "Difference": epoch_difference_minutes,
        "Unit": "minutes"
    },
    {
        "Parameter": "Transit duration (hours)",
        "LumaTrace": detected_duration * 24,
        "Reference": reference["duration"] * 24,
        "Difference": duration_error,
        "Unit": "%"
    },
    {
        "Parameter": "Transit depth (%)",
        "LumaTrace": detected_depth * 100,
        "Reference": reference["depth"] * 100,
        "Difference": depth_error,
        "Unit": "%"
    }
]

validation_df = pd.DataFrame(results)

print(validation_df.to_string(index=False))

# ==========================================
# VALIDATION SUMMARY
# ==========================================

print("\nVALIDATION SUMMARY")
print("-" * 45)

print(f"Period error: {period_error:.4f}%")
print(f"Epoch difference: {epoch_difference_minutes:.2f} minutes")
print(f"Duration error: {duration_error:.2f}%")
print(f"Depth error: {depth_error:.2f}%")

# ==========================================
# SAVE VALIDATION REPORT
# ==========================================

output_file = RESULTS_DIR / "transit_validation.csv"

validation_df.to_csv(
    output_file,
    index=False
)

print("\nValidation report saved successfully!")
print(f"Location: {output_file}")

print("\nLUMATRACE VALIDATION COMPLETED!")
