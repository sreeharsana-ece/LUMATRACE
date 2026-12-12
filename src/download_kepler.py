
import lightkurve as lk
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Create required directories
Path("data/raw").mkdir(parents=True, exist_ok=True)
Path("data/processed").mkdir(parents=True, exist_ok=True)
Path("results").mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("       LUMATRACE - KEPLER DATA ACQUISITION")
print("=" * 55)

# Target: KIC 11446443 (TrES-2)
target = "KIC 11446443"

print("\nSearching NASA MAST for Kepler observations...")

try:
    search_result = lk.search_lightcurve(
        target,
        mission="Kepler",
        author="Kepler"
    )

    if len(search_result) == 0:
        raise ValueError("No Kepler observations found.")

    print("\nAvailable observations:")
    print(search_result)

    print("\nDownloading first available observation...")

    light_curve = search_result[0].download(
        download_dir="data/raw",
        flux_column="pdcsap_flux"
    )

    if light_curve is None:
        raise ValueError("Download returned no light curve.")

    # Remove invalid observations
    light_curve = light_curve.remove_nans()

    # Normalize stellar brightness
    normalized = light_curve.normalize()

    # Prepare dataset
    df = pd.DataFrame({
        "time": light_curve.time.value,
        "flux": light_curve.flux.value,
        "normalized_flux": normalized.flux.value
    })

    if light_curve.flux_err is not None:
        df["flux_error"] = light_curve.flux_err.value

    # Save processed observations
    output = "data/processed/kepler_lightcurve.csv"
    df.to_csv(output, index=False)

    # Plot actual light curve
    plt.figure(figsize=(12, 5))
    plt.plot(
        df["time"],
        df["normalized_flux"],
        ".",
        markersize=2
    )

    plt.xlabel("Time (BKJD)")
    plt.ylabel("Normalized Stellar Brightness")
    plt.title("LUMATRACE - Kepler Light Curve (KIC 11446443)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig("results/kepler_light_curve.png", dpi=150)
    plt.close()

    print("\nSUCCESS!")
    print("Target:", target)
    print("Observations:", len(df))
    print("Dataset:", output)
    print("Graph: results/kepler_light_curve.png")
    print("\nLUMATRACE data acquisition completed.")

except Exception as error:
    print("\nDATA ACQUISITION FAILED")
    print("Error:", error)
    print("\nCheck your internet connection and try again.")
