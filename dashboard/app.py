
from pathlib import Path
import textwrap
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from astropy.timeseries import BoxLeastSquares

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# LUMATRACE | STELLAR SIGNAL EXPLORER
# ============================================================

st.set_page_config(
    page_title="LUMATRACE | Stellar Signal Explorer",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

TARGETS = {
    "TrES-2 b": {
        "host": "KIC 11446443",
        "file": "kepler_lightcurve.csv",
        "durations": np.linspace(0.035, 0.12, 12),
        "reference_period": 2.470613377,
        "reference_epoch": 122.763305,
        "reference_duration": 1.7426,
        "reference_depth": 14186.0,
        "color": "#65B7FF",
    },
    "Kepler-5 b": {
        "host": "KIC 8191672",
        "file": "kepler5_lightcurve.csv",
        "durations": np.linspace(0.10, 0.22, 12),
        "reference_period": 3.548465446,
        "reference_epoch": 122.9014315 + 14 * 3.548465446,
        "reference_duration": 4.56904,
        "reference_depth": 7251.5,
        "color": "#A78BFA",
    },
}

# ============================================================
# PROFESSIONAL DARK THEME
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #080D16;
    --panel: #111A28;
    --panel2: #151F30;
    --line: rgba(148,163,184,.15);
    --text: #EAF1FA;
    --muted: #91A0B5;
    --blue: #65B7FF;
    --cyan: #63D6E8;
    --green: #54D6A0;
}

html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
}

.stApp {
    background:
      radial-gradient(ellipse at 85% 0%, rgba(48,105,180,.13), transparent 35%),
      var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: rgba(8,13,22,.85);
}

[data-testid="stSidebar"] {
    background: #0B121E;
    border-right: 1px solid var(--line);
}

[data-testid="stSidebar"] > div {
    padding-top: 1.3rem;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: var(--text);
    letter-spacing: -.035em;
}

.brand {
    font-size: 1.45rem;
    font-weight: 800;
    letter-spacing: .17em;
    color: #F2F6FC;
    margin-bottom: .15rem;
}

.brand span {
    color: var(--cyan);
}

.brand-sub {
    color: #78869A;
    font-size: .67rem;
    letter-spacing: .19em;
    text-transform: uppercase;
    margin-bottom: 2rem;
}

.eyebrow {
    color: var(--cyan);
    font-size: .68rem;
    font-weight: 800;
    letter-spacing: .17em;
    text-transform: uppercase;
    margin-bottom: .55rem;
}

.page-title {
    color: #F0F5FC;
    font-size: 2.15rem;
    font-weight: 800;
    line-height: 1.15;
    letter-spacing: -.055em;
    margin: 0;
}

.page-subtitle {
    color: var(--muted);
    font-size: .9rem;
    margin-top: .55rem;
}

.topline {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    border-bottom: 1px solid var(--line);
    padding-bottom: 1.4rem;
    margin-bottom: 1.7rem;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: .45rem;
    border: 1px solid rgba(84,214,160,.25);
    color: #8AE7BC;
    background: rgba(84,214,160,.08);
    padding: .42rem .75rem;
    border-radius: 999px;
    font-size: .72rem;
    font-weight: 800;
    white-space: nowrap;
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #54D6A0;
}

.metric-card {
    background: linear-gradient(145deg, #151F30, #101824);
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 1rem 1.05rem;
    min-height: 120px;
}

.metric-label {
    color: #91A0B5;
    font-size: .67rem;
    font-weight: 800;
    letter-spacing: .12em;
    text-transform: uppercase;
}

.metric-value {
    color: #F0F5FC;
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: -.04em;
    margin-top: .45rem;
    overflow-wrap: anywhere;
}

.metric-note {
    color: #8291A5;
    font-size: .72rem;
    margin-top: .2rem;
}

.section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    margin: 1.5rem 0 .8rem 0;
}

.section-title {
    color: #EAF1FA;
    font-size: 1.02rem;
    font-weight: 800;
}

.section-note {
    color: #8291A5;
    font-size: .72rem;
}

.panel {
    background: rgba(17,26,40,.92);
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 1.1rem;
}

.info-box {
    background: rgba(99,214,232,.055);
    border: 1px solid rgba(99,214,232,.17);
    border-radius: 12px;
    padding: .9rem 1rem;
    color: #BDCCDD;
    font-size: .82rem;
    line-height: 1.6;
}

.small-caps {
    color: #8190A5;
    font-size: .65rem;
    font-weight: 800;
    letter-spacing: .14em;
    text-transform: uppercase;
}

.mono {
    font-family: 'DM Mono', monospace;
}

.stButton > button {
    background: linear-gradient(135deg, #397DDC, #285BA9);
    border: 1px solid rgba(120,169,255,.35);
    border-radius: 10px;
    color: white;
    font-weight: 800;
    min-height: 2.7rem;
}

.stButton > button:hover {
    background: #356FC8;
    border-color: #8AB8FF;
    color: white;
}

.stDownloadButton > button {
    background: #172437;
    border: 1px solid var(--line);
    color: #DCE7F5;
    border-radius: 9px;
    font-weight: 700;
}

div[data-baseweb="select"] > div {
    background: #121C2A;
    border-color: var(--line);
    border-radius: 9px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 12px;
    overflow: hidden;
}

hr {
    border-color: var(--line);
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# HTML HELPER
# IMPORTANT: dedent prevents HTML from appearing as code.
# ============================================================

def render_html(content):
    st.markdown(
        textwrap.dedent(content).strip(),
        unsafe_allow_html=True
    )


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_lightcurve(file_path):
    data = pd.read_csv(file_path)

    required = {"time", "normalized_flux"}
    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(sorted(missing))
        )

    data = data[["time", "normalized_flux"]].copy()

    data["time"] = pd.to_numeric(
        data["time"], errors="coerce"
    )

    data["normalized_flux"] = pd.to_numeric(
        data["normalized_flux"], errors="coerce"
    )

    data = data.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    data = (
        data.sort_values("time")
        .drop_duplicates(subset=["time"])
        .reset_index(drop=True)
    )

    if len(data) < 100:
        raise ValueError("Not enough valid observations in this dataset.")

    return data


# ============================================================
# BLS SEARCH
# Supports 1D and 2D Astropy result arrays.
# ============================================================

@st.cache_data(show_spinner=False)
def run_bls(time_values, flux_values, durations, min_period, max_period):

    time_values = np.asarray(time_values, dtype=float)
    flux_values = np.asarray(flux_values, dtype=float)
    durations = np.asarray(durations, dtype=float)

    model = BoxLeastSquares(time_values, flux_values)

    trial_periods = np.linspace(
        min_period, max_period, 7000
    )

    result = model.power(
        trial_periods,
        durations,
        objective="snr"
    )

    power = np.asarray(result.power)

    if power.size == 0 or not np.isfinite(power).any():
        raise ValueError("BLS returned no valid power values.")

    flat_index = int(np.nanargmax(power))

    if power.ndim == 1:
        period_index = flat_index
        duration_index = 0
        best_power = float(power[period_index])

    else:
        period_index, duration_index = np.unravel_index(
            flat_index, power.shape
        )
        best_power = float(power[period_index, duration_index])

    def get_value(array, p_index, d_index):
        array = np.asarray(array)

        if array.ndim == 0:
            return float(array)

        if array.ndim == 1:
            return float(array[p_index])

        return float(array[p_index, d_index])

    best_period = float(np.asarray(result.period)[period_index])

    best_duration = float(durations[duration_index])

    best_epoch = get_value(
        result.transit_time,
        period_index,
        duration_index
    )

    best_depth = get_value(
        result.depth,
        period_index,
        duration_index
    )

    best_depth = max(best_depth, 0.0)

    if power.ndim == 1:
        period_power = power
    else:
        period_power = np.nanmax(power, axis=1)

    return {
        "period": best_period,
        "duration": best_duration,
        "epoch": best_epoch,
        "depth": best_depth,
        "power": best_power,
        "periods": np.asarray(result.period),
        "periodogram_power": np.asarray(period_power),
    }


# ============================================================
# DISPLAY HELPERS
# ============================================================

def metric_card(label, value, note=""):
    render_html(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """)


def section_heading(title, note=""):
    render_html(f"""
    <div class="section-head">
        <div class="section-title">{title}</div>
        <div class="section-note">{note}</div>
    </div>
    """)


def style_chart(fig, height=380):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Manrope, sans-serif",
            color="#AAB7C8",
            size=11
        ),
        margin=dict(l=20, r=20, t=25, b=20),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            y=1.08,
            x=1,
            xanchor="right"
        ),
        xaxis=dict(
            gridcolor="rgba(148,163,184,.10)",
            zerolinecolor="rgba(148,163,184,.12)"
        ),
        yaxis=dict(
            gridcolor="rgba(148,163,184,.10)",
            zerolinecolor="rgba(148,163,184,.12)"
        )
    )
    return fig


def build_events(time_min, time_max, epoch, period, duration):
    first = int(np.floor((time_min - epoch) / period)) - 1
    last = int(np.ceil((time_max - epoch) / period)) + 1

    rows = []

    for cycle in range(first, last + 1):
        center = epoch + cycle * period

        if time_min <= center <= time_max:
            rows.append({
                "Cycle": cycle,
                "Predicted center (BKJD)": center,
                "Window start": center - duration / 2,
                "Window end": center + duration / 2,
            })

    return pd.DataFrame(rows)


def error_percent(measured, reference):
    if reference == 0:
        return np.nan
    return abs(measured - reference) / abs(reference) * 100


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    render_html("""
    <div class="brand">LUMA<span>TRACE</span></div>
    <div class="brand-sub">Stellar Signal Explorer</div>
    <div class="small-caps">Workspace</div>
    """)

    page = st.radio(
        "Workspace",
        [
            "Overview",
            "Signal Analysis",
            "Validation & Export",
            "About"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    render_html('<div class="small-caps">Observation target</div>')

    target_name = st.selectbox(
        "Observation target",
        list(TARGETS.keys()),
        label_visibility="collapsed"
    )

    target = TARGETS[target_name]

    st.markdown("---")

    render_html("""
    <div class="small-caps">Pipeline status</div>
    <div style="margin-top:.55rem">
        <span class="status-pill">
            <span class="status-dot"></span>
            BLS analysis ready
        </span>
    </div>
    """)

    st.caption("Round 1 build · Signal recovery")
    st.caption("Machine-learning classifier planned for Round 2.")


# ============================================================
# LOAD SELECTED TARGET
# ============================================================

data_path = DATA_DIR / target["file"]

try:
    df = load_lightcurve(str(data_path))
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.info(f"Expected file: {data_path}")
    st.stop()

time_values = df["time"].to_numpy(dtype=float)
flux_values = df["normalized_flux"].to_numpy(dtype=float)

mean_flux = float(np.mean(flux_values))
median_flux = float(np.median(flux_values))
time_span = float(time_values.max() - time_values.min())

result_key = f"bls_result_{target_name}"

if result_key not in st.session_state:
    st.session_state[result_key] = None


# ============================================================
# MAIN HEADER
# ============================================================

render_html(f"""
<div class="topline">
    <div>
        <div class="eyebrow">
            NASA KEPLER DATA · EXOPLANET SIGNAL RECOVERY
        </div>
        <div class="page-title">Stellar Signal Explorer</div>
        <div class="page-subtitle">
            Inspect stellar brightness variations and recover
            periodic transit-like signals.
        </div>
    </div>
    <div>
        <span class="status-pill">
            <span class="status-dot"></span>
            DATA LOADED
        </span>
    </div>
</div>
""")


# ============================================================
# PAGE: OVERVIEW
# ============================================================

if page == "Overview":

    section_heading(
        "Mission overview",
        f"NASA Kepler · {target_name}"
    )

    columns = st.columns(4, gap="medium")

    with columns[0]:
        metric_card("Selected target", target_name, target["host"])

    with columns[1]:
        metric_card("Observations", f"{len(df):,}", "Valid measurements")

    with columns[2]:
        metric_card("Mean normalized flux", f"{mean_flux:.6f}", "Relative brightness")

    with columns[3]:
        metric_card("Observation span", f"{time_span:.2f} d", "Time coverage · BKJD")

    section_heading("Stellar light curve", "Full observation window")

    fig = go.Figure()

    fig.add_trace(go.Scattergl(
        x=time_values,
        y=flux_values,
        mode="lines",
        name="Observed flux",
        line=dict(color=target["color"], width=1.2),
        opacity=.9
    ))

    fig.add_hline(
        y=median_flux,
        line_dash="dot",
        line_color="#718096",
        opacity=.7
    )

    fig.update_layout(
        xaxis_title="Time (BKJD)",
        yaxis_title="Normalized flux"
    )

    st.plotly_chart(
        style_chart(fig, 420),
        use_container_width=True,
        config={"displayModeBar": False}
    )

    left, right = st.columns([1.1, .9], gap="large")

    with left:
        render_html("""
        <div class="panel">
            <div class="section-title">How LUMATRACE works</div>
            <p style="color:#DCE6F3">
                <b>01 · Observe</b><br>
                <span style="color:#91A0B5">
                Load real stellar brightness measurements from NASA Kepler.
                </span>
            </p>
            <p style="color:#DCE6F3">
                <b>02 · Search</b><br>
                <span style="color:#91A0B5">
                Apply Box Least Squares to search for repeating brightness dips.
                </span>
            </p>
            <p style="color:#DCE6F3;margin-bottom:0">
                <b>03 · Validate</b><br>
                <span style="color:#91A0B5">
                Compare recovered parameters with published reference values.
                </span>
            </p>
        </div>
        """)

    with right:
        render_html(f"""
        <div class="panel">
            <div class="section-title">Dataset information</div>
            <div class="small-caps" style="margin-top:1rem">Source file</div>
            <div class="mono" style="color:#DCE7F5;margin-top:.35rem">
                {target["file"]}
            </div>
            <div class="small-caps" style="margin-top:1rem">Observation range</div>
            <div class="mono" style="color:#DCE7F5;margin-top:.35rem">
                {time_values.min():.4f} – {time_values.max():.4f}
            </div>
            <div class="small-caps" style="margin-top:1rem">Data status</div>
            <div style="color:#8AE7BC;font-weight:800;margin-top:.35rem">
                ✓ Required columns validated
            </div>
        </div>
        """)

    section_heading("Dataset preview", "First 12 observations")

    st.dataframe(
        df.head(12),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download light curve CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=f"{target_name.lower().replace(' ', '_')}_lightcurve.csv",
        mime="text/csv"
    )


# ============================================================
# PAGE: SIGNAL ANALYSIS
# ============================================================

elif page == "Signal Analysis":

    section_heading(
        "Transit signal search",
        "Box Least Squares · Period range 0.5–5.0 days"
    )

    render_html("""
    <div class="info-box">
        BLS searches for repeating reductions in stellar brightness.
        A detected pattern is a <b>transit-like candidate signal</b>;
        it is not, by itself, confirmation of a new planet.
    </div>
    """)

    st.write("")

    button_col, info_col = st.columns([.4, .6])

    with button_col:
        run_clicked = st.button(
            "▶  RUN TRANSIT DETECTION",
            use_container_width=True
        )

    with info_col:
        st.caption(
            f"Target: {target_name}  ·  "
            f"{len(df):,} observations  ·  7,000 trial periods"
        )

    if run_clicked:

        with st.spinner("Running BLS transit search..."):

            try:
                found = run_bls(
                    time_values,
                    flux_values,
                    target["durations"],
                    0.5,
                    5.0
                )

                st.session_state[result_key] = found

            except Exception as exc:
                st.error(f"BLS search could not complete: {exc}")

    result = st.session_state[result_key]

    if result is None:

        render_html("""
        <div class="panel" style="text-align:center;padding:2.4rem 1rem">
            <div style="font-size:2rem;color:#65B7FF">⌁</div>
            <div style="font-size:1.08rem;font-weight:800;margin:.5rem">
                Ready to analyse
            </div>
            <div style="font-size:.82rem;color:#91A0B5">
                Run transit detection to calculate period, duration,
                epoch and transit depth.
            </div>
        </div>
        """)

    else:

        section_heading(
            "Recovered signal parameters",
            "BLS best-fit result"
        )

        cols = st.columns(5, gap="small")

        with cols[0]:
            metric_card("Orbital period", f"{result['period']:.6f}", "Days")

        with cols[1]:
            metric_card("Duration", f"{result['duration']*24:.3f}", "Hours")

        with cols[2]:
            metric_card("Transit epoch", f"{result['epoch']:.6f}", "BKJD")

        with cols[3]:
            metric_card("Transit depth", f"{result['depth']*1e6:,.0f}", "PPM")

        with cols[4]:
            metric_card("BLS power", f"{result['power']:.4f}", "Detection statistic")

        # Periodogram

        section_heading("BLS periodogram", "Strongest periodic signal highlighted")

        period_fig = go.Figure()

        period_fig.add_trace(go.Scattergl(
            x=result["periods"],
            y=result["periodogram_power"],
            mode="lines",
            name="BLS power",
            line=dict(color="#63D6E8", width=1.5)
        ))

        period_fig.add_vline(
            x=result["period"],
            line_dash="dash",
            line_color="#F4BE65",
            line_width=1.5
        )

        period_fig.update_layout(
            xaxis_title="Trial period (days)",
            yaxis_title="BLS power"
        )

        st.plotly_chart(
            style_chart(period_fig, 340),
            use_container_width=True,
            config={"displayModeBar": False}
        )

        # Phase-folded light curve

        section_heading(
            "Phase-folded light curve",
            "Observations folded using recovered period"
        )

        phase = (
            (time_values - result["epoch"] + 0.5 * result["period"])
            % result["period"]
        ) / result["period"] - 0.5

        order = np.argsort(phase)

        phase_fig = go.Figure()

        phase_fig.add_trace(go.Scattergl(
            x=phase[order],
            y=flux_values[order],
            mode="markers",
            name="Folded observations",
            marker=dict(
                color=target["color"],
                size=3,
                opacity=.5
            )
        ))

        phase_fig.update_layout(
            xaxis_title="Orbital phase",
            yaxis_title="Normalized flux"
        )

        st.plotly_chart(
            style_chart(phase_fig, 350),
            use_container_width=True,
            config={"displayModeBar": False}
        )

        render_html("""
        <div class="info-box">
            Interpretation: BLS identifies the strongest repeating
            dip pattern in the selected period range. Review the
            validation page to compare the estimates with known
            published parameters.
        </div>
        """)


# ============================================================
# PAGE: VALIDATION & EXPORT
# ============================================================

elif page == "Validation & Export":

    section_heading(
        "Reference validation",
        "Recovered parameters vs. published reference values"
    )

    result = st.session_state[result_key]

    if result is None:

        st.warning(
            "Run Transit Detection in Signal Analysis first."
        )

    else:

        validation_rows = [
            {
                "Parameter": "Orbital period (days)",
                "Recovered": result["period"],
                "Reference": target["reference_period"],
            },
            {
                "Parameter": "Duration (hours)",
                "Recovered": result["duration"] * 24,
                "Reference": target["reference_duration"],
            },
            {
                "Parameter": "Depth (ppm)",
                "Recovered": result["depth"] * 1e6,
                "Reference": target["reference_depth"],
            },
        ]

        validation_df = pd.DataFrame(validation_rows)

        validation_df["Absolute error (%)"] = [
            error_percent(row["Recovered"], row["Reference"])
            for row in validation_rows
        ]

        st.dataframe(
            validation_df.style.format({
                "Recovered": "{:.6f}",
                "Reference": "{:.6f}",
                "Absolute error (%)": "{:.3f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

        # Epoch comparison with cycle alignment

        epoch_delta = abs(
            result["epoch"] - target["reference_epoch"]
        )

        epoch_delta = epoch_delta % target["reference_period"]

        epoch_delta = min(
            epoch_delta,
            target["reference_period"] - epoch_delta
        )

        st.caption(
            f"Cycle-aligned epoch difference: "
            f"{epoch_delta * 24 * 60:.3f} minutes."
        )

        # Predicted events

        section_heading(
            "Predicted transit events",
            "Events inside the observation window"
        )

        events = build_events(
            float(time_values.min()),
            float(time_values.max()),
            result["epoch"],
            result["period"],
            result["duration"]
        )

        if not events.empty:

            counts = []

            for _, event in events.iterrows():

                count = int(np.sum(
                    np.abs(
                        time_values
                        - event["Predicted center (BKJD)"]
                    ) <= result["duration"] / 2
                ))

                counts.append(count)

            events["Observations in window"] = counts

            events["Coverage"] = np.where(
                events["Observations in window"] > 0,
                "Available",
                "No observations"
            )

            st.dataframe(
                events.style.format({
                    "Predicted center (BKJD)": "{:.6f}",
                    "Window start": "{:.6f}",
                    "Window end": "{:.6f}"
                }),
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No predicted transit centers found in this observation window.")

        # CSV export

        section_heading("Export analysis", "Download results")

        detection_export = pd.DataFrame([{
            "target": target_name,
            "host_id": target["host"],
            "period_days": result["period"],
            "epoch_bkjd": result["epoch"],
            "duration_days": result["duration"],
            "depth_ppm": result["depth"] * 1e6,
            "bls_power": result["power"],
            "observations": len(df)
        }])

        period_export = pd.DataFrame({
            "period_days": result["periods"],
            "bls_power": result["periodogram_power"]
        })

        c1, c2, c3 = st.columns(3)

        with c1:
            st.download_button(
                "Download detection results",
                detection_export.to_csv(index=False).encode("utf-8"),
                file_name="lumatrace_detection_results.csv",
                mime="text/csv",
                use_container_width=True
            )

        with c2:
            st.download_button(
                "Download periodogram",
                period_export.to_csv(index=False).encode("utf-8"),
                file_name="lumatrace_periodogram.csv",
                mime="text/csv",
                use_container_width=True
            )

        with c3:
            st.download_button(
                "Download event table",
                events.to_csv(index=False).encode("utf-8"),
                file_name="lumatrace_predicted_events.csv",
                mime="text/csv",
                use_container_width=True
            )


# ============================================================
# PAGE: ABOUT
# ============================================================

elif page == "About":

    render_html("""
    <div class="eyebrow">PROJECT BRIEF</div>
    <div class="page-title">A clearer way to explore stellar signals.</div>
    <div class="page-subtitle">
        LUMATRACE is a data-analysis prototype for recovering
        known exoplanet transit signals from stellar photometry.
    </div>
    """)

    left, right = st.columns(2, gap="large")

    with left:
        render_html("""
        <div class="panel">
            <div class="section-title">The problem</div>
            <p style="color:#91A0B5;line-height:1.8">
                Space missions collect large volumes of stellar
                brightness measurements. A planet crossing in
                front of its host star can cause a small,
                repeating decrease in brightness. Finding and
                measuring these patterns can be time-consuming.
            </p>
            <div class="section-title" style="margin-top:1.2rem">
                The solution
            </div>
            <p style="color:#91A0B5;line-height:1.8">
                LUMATRACE applies the Box Least Squares method
                to real Kepler light-curve data, identifies the
                strongest periodic transit-like pattern, and
                presents its estimated parameters in an
                interactive dashboard.
            </p>
        </div>
        """)

    with right:
        render_html("""
        <div class="panel">
            <div class="section-title">Current prototype</div>
            <ul style="color:#91A0B5;line-height:2">
                <li>Real NASA Kepler light-curve datasets</li>
                <li>Box Least Squares periodic signal search</li>
                <li>Periodogram visualization</li>
                <li>Phase-folded light curve</li>
                <li>Reference parameter comparison</li>
                <li>Predicted event table and CSV export</li>
            </ul>
            <div class="section-title" style="margin-top:1rem">
                Future development
            </div>
            <p style="color:#91A0B5;line-height:1.8">
                A machine-learning candidate classifier is
                planned for Round 2. It is not part of the
                current Round 1 prototype.
            </p>
        </div>
        """)

    section_heading("Scientific note")

    render_html("""
    <div class="info-box">
        This prototype demonstrates the recovery and analysis
        of signals associated with known exoplanets. A periodic
        dip detected by BLS is a candidate transit signal and
        should not be described as the discovery of a new planet.
    </div>
    """)


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

render_html("""
<div style="
    display:flex;
    justify-content:space-between;
    gap:1rem;
    flex-wrap:wrap;
    color:#718096;
    font-size:.7rem;
">
    <span>
        <b style="color:#AAB7C8;letter-spacing:.12em">LUMATRACE</b>
        · Stellar Signal Explorer
    </span>
    <span>
        Round 1 prototype · BLS signal recovery · ML planned for Round 2
    </span>
</div>
""")
