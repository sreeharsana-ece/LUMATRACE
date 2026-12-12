
import lightkurve as lk
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# LUMATRACE - SECOND KEPLER TARGET
# Target: KIC 8191672 (Kepler-5)
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "KIC 8191672"

print("=" * 60)
print("       LUMATRACE - SECOND KEPLER DATA ACQUISITION")
print("=" * 60)

print("\nTarget:", TARGET)
print("Star: Kepler-5")
print("Known planet: Kepler-5 b")

try:
    # Search NASA MAST
    print("\nSearching NASA MAST...")

    search_result = lk.search_lightcurve(
        TARGET,
        mission="Kepler",
        author="Kepler"
    )

    if len(search_result) == 0:
        raise ValueError("No Kepler observations found.")

    print("\nAvailable observations:")
    print(search_result)

    # Download first available observation
    print("\nDownloading first available observation...")

    light_curve = search_result[0].download(
        download_dir=str(RAW_DIR),
        flux_column="pdcsap_flux"
    )

    if light_curve is None:
        raise ValueError("Download returned no light curve.")

    # Remove invalid measurements
    light_curve = light_curve.remove_nans()

    # Normalize brightness
    normalized = light_curve.normalize()

    # Prepare dataset
    data = {
        "time": light_curve.time.value,
        "flux": light_curve.flux.value,
        "normalized_flux": normalized.flux.value
    }

    if light_curve.flux_err is not None:
        data["flux_error"] = light_curve.flux_err.value

    df = pd.DataFrame(data)

    # Remove invalid rows
    df = df.dropna(subset=["time", "normalized_flux"])

    # Sort observations by time
    df = df.sort_values("time").reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("No valid observations after cleaning.")

    # Save separately - do not overwrite TrES-2
    csv_file = PROCESSED_DIR / "kepler5_lightcurve.csv"

    df.to_csv(csv_file, index=False)

    # Plot light curve
    plt.figure(figsize=(12, 5))

    plt.plot(
        df["time"],
        df["normalized_flux"],
        ".",
        markersize=2
    )

    plt.xlabel("Time (BKJD)")
    plt.ylabel("Normalized Stellar Brightness")
    plt.title("LumaTrace - Kepler-5 Light Curve (KIC 8191672)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    graph_file = RESULTS_DIR / "kepler5_lightcurve.png"

    plt.savefig(graph_file, dpi=200)
    plt.close()

    # Display summary
    print("\n" + "=" * 50)
    print("SECOND TARGET DOWNLOAD SUCCESSFUL")
    print("=" * 50)

    print("Target:", TARGET)
    print("Star: Kepler-5")
    print("Observations:", len(df))
    print("Start time:", round(df["time"].min(), 6))
    print("End time:", round(df["time"].max(), 6))
    print("Mean normalized flux:", round(df["normalized_flux"].mean(), 6))

    print("\nSaved files:")
    print(csv_file)
    print(graph_file)

    print("\nOriginal TrES-2 dataset remains unchanged.")
    print("LUMATRACE SECOND TARGET ACQUISITION COMPLETED!")

except Exception as error:
    print("\nDATA ACQUISITION FAILED")
    print("Error:", error)
    print("\nCheck your internet connection and try again.")
