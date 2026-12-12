# test_env.py
import sys
print(f"Python version: {sys.version}")

try:
    import streamlit
    import pandas as pd
    import numpy as np
    import plotly
    import sklearn
    import lightkurve as lk
    print(" Core libraries imported successfully!")
    
    # Test connection to NASA MAST with Kepler-10 (first rocky planet discovered by Kepler)
    print("Testing connection to NASA MAST archive...")
    search = lk.search_lightcurve("Kepler-10", author="Kepler", cadence="long")
    print(f" Connection successful! Found {len(search)} Kepler-10 data products.")
    print("\n LUMATRACE Environment is 100% READY.")
except Exception as e:
    print(f"\n Verification failed: {e}")