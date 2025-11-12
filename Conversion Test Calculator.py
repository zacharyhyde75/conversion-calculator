# app.py
# Streamlit A/B(/n) Conversion Test Calculator — Zachary Hyde
# Estimates sample size per variant and test duration for copy-only tests
# Uses two-proportion z-test (normal approximation)

import math
import numpy as np
import streamlit as st

st.set_page_config(page_title="Conversion Test Calculator — Zachary Hyde", page_icon="🧪", layout="centered")

# ---------- Utility: inverse normal CDF (Acklam's approximation) ----------
def norm_inv(p: float) -> float:
    a = [-3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
          1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00]
    b = [-5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00]
    d = [ 7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
          3.754408661907416e+00]
    if p <= 0.0 or p >= 1.0:
        return np.nan
    plow = 0.02425
    phigh = 1 - plow
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    elif p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                 ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    else:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)

# ---------- Sample size calculator for two proportions (equal allocation) ----------
def sample_size_per_group(p1: float, p2: float, alpha: float = 0.05, power: float = 0.80) -> int:
    p1 = min(max(p1, 1e-8), 1 - 1e-8)
    p2 = min(max(p2, 1e-8), 1 - 1e-8)
    delta = max(abs(p2 - p1), 1e-8)
    pbar = 0.5 * (p1 + p2)
    z_alpha = abs(norm_inv(1 - alpha / 2.0))
    z_beta  = abs(norm_inv(power))
    term1 = z_alpha * math.sqrt(2 * pbar * (1 - pbar))
    term2 = z_beta  * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    n = ((term1 + term2) ** 2) / (delta ** 2)
    return int(math.ceil(n))

# ---------- UI ----------
st.title("🧪 Conversion Test Calculator")
st.caption("Estimate sample size per group and test duration for copy-only A/B(/n) tests. Normal approximation, equal traffic split.")

with st.expander("How to use", expanded=False):
    st.markdown("""
- Set your **baseline conversion rate** (current CR).
- Choose **uplift** as *relative* (e.g., 25% means variant = 1.25 × baseline) **or** **absolute** (e.g., +0.30pp).
- Pick **α (significance)** and **power**.
- Enter **daily visitors routed into the test**, **# of variations** (excluding control), and **% of traffic** allocated.
- Results show **sample size per group** and **estimated test duration**.
    """)

# Inputs
col1, col2 = st.columns(2)
with col1:
    baseline_cr_pct = st.number_input("Baseline conversion rate (%)", min_value=0.0001, max_value=100.0, value=1.0, step=0.05, format="%.4f")
    uplift_mode = st.radio("Uplift mode", ["Relative %", "Absolute percentage points"], horizontal=True)
    if uplift_mode == "Relative %":
        uplift_val = st.number_input("Desired uplift (relative, %)", min_value=0.01, max_value=1000.0, value=25.0, step=1.0)
    else:
        uplift_val = st.number_input("Desired uplift (absolute pp)", min_value=0.0001, max_value=100.0, value=0.30, step=0.05, format="%.4f")
    alpha = st.selectbox("Significance (α)", [0.10, 0.05, 0.01], index=1, format_func=lambda x: f"{x:.2f}")

with col2:
    power = st.selectbox("Power (1−β)", [0.80, 0.90, 0.95], index=0, format_func=lambda x: f"{x:.2f}")
    daily_visitors = st.number_input("Daily visitors to include in test (total)", min_value=1, max_value=10_000_000, value=20_000, step=100)
    variations = st.number_input("Number of variations (excluding control)", min_value=1, max_value=10, value=1, step=1)
    traffic_pct = st.number_input("Traffic allocation to test (%)", min_value=1, max_value=100, value=100, step=1)

# Compute
groups = int(variations) + 1  # control + variations
p1 = max(1e-8, baseline_cr_pct / 100.0)
if uplift_mode == "Relative %":
    p2 = p1 * (1.0 + uplift_val / 100.0)
else:
    p2 = p1 + (uplift_val / 100.0)
p2 = min(max(p2, 1e-8), 1 - 1e-8)

n_per_group = sample_size_per_group(p1, p2, alpha=float(alpha), power=float(power))
total_needed = n_per_group * groups
effective_daily = max(1, int(round(daily_visitors * (traffic_pct / 100.0))))
days = int(math.ceil(total_needed / effective_daily))
weeks = days / 7.0

# Allocation note
alloc_note = f"Equal split across {groups} groups ⇒ ~{round(100/groups, 2)}% per group."

# Output
st.markdown("---")
st.subheader("Results")

c1, c2 = st.columns(2)
with c1:
    st.metric("Variant target rate", f"{p2*100:.2f}%")
    st.metric("Sample size per group", f"{n_per_group:,}")
    st.write(alloc_note)
with c2:
    st.metric("Total sample (all groups)", f"{total_needed:,}")
    st.metric("Estimated duration", f"{days} days  (~{weeks:.2f} weeks)")
    st.caption("Assumes constant traffic, no seasonality, and equal allocation.")

# Hard stop guidance if test duration is too long
if days > 28:
    st.error(
        "This test is projected to run longer than 28 days with the current inputs. "
        "Recommendation: do not run this test as-is. Consider one or more of the following:\n"
        "• Increase traffic allocation to the test\n"
        "• Reduce the number of variations\n"
        "• Target a larger uplift (MDE)\n"
        "• Run a copy-only micro test (headline/subhead) first\n"
        "• Drive more qualified traffic before testing"
    )

st.markdown("#### Notes")
st.markdown("""
- **Model**: Two-sample test of proportions (z-test, normal approximation), equal allocation across groups.  
- **Stop rule**: Prefer ≥95% confidence and allow at least **2 full business cycles** to smooth weekday/weekend effects.  
- **Copy-only tests**: Keep layout/visuals identical so your variant isolates messaging.  
- **Speed tips**: Reduce number of variations, increase traffic allocation, or target a larger uplift to shorten duration.
""")

with st.expander("Formula"):
    st.code(r"""
n_per_group = ((z_{α/2} * sqrt(2 * p̄ * (1−p̄)) + z_{β} * sqrt(p1(1−p1) + p2(1−p2))) ** 2) / (Δ ** 2)

where:
- p1 = baseline conversion rate
- p2 = variant conversion rate (based on uplift)
- Δ  = |p2 − p1|
- p̄  = (p1 + p2) / 2
- z_{α/2}, z_{β} are standard normal quantiles for significance and power
""", language="text")

st.caption("© Zachary Hyde — Conversion testing utility.")