

import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import stats

st.set_page_config(page_title="Distribution Fitter", layout="wide")

st.markdown("""
<style>
.stApp { background: #f7f7fb; }
.block-container { padding-top: 2.2rem; padding-bottom: 2.5rem; max-width: 1100px; }
section[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e5e7eb; }
</style>
""", unsafe_allow_html=True)

plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

dist_list2 = {
    "Normal (norm)": stats.norm,
    "Exponential (expon)": stats.expon,
    "Gamma (gamma)": stats.gamma,
    "Lognormal (lognorm)": stats.lognorm,
    "Weibull min (weibull_min)": stats.weibull_min,
    "Weibull max (weibull_max)": stats.weibull_max,
    "Beta (beta)": stats.beta,
    "Uniform (uniform)": stats.uniform,
    "Student t (t)": stats.t,
    "Chi-square (chi2)": stats.chi2,
    "Triangular (triang)": stats.triang,
    "Inverse Gaussian (invgauss)": stats.invgauss,
}

def parse_nums2(text2):
    nums2 = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text2 or "")
    if len(nums2) == 0:
        return np.array([], dtype=float)
    return np.array([float(x2) for x2 in nums2], dtype=float)

def data_signature(arr: np.ndarray):
    """Cheap signature to detect data changes without hashing the whole array."""
    if arr.size == 0:
        return ("empty", 0)
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return ("empty_finite", 0)
    return (
        int(a.size),
        float(np.mean(a)),
        float(np.std(a, ddof=1)) if a.size > 1 else 0.0,
        float(np.min(a)),
        float(np.max(a)),
    )

def reset_fit_state():
    st.session_state.fit_params2 = None
    st.session_state.fit_error2 = None

st.title("Histogram Distribution Fitter")
st.caption("Paste/upload data, fit a distribution, view parameters, errors, and manual sliders.")

with st.sidebar:
    st.header("Controls")
    data_mode2 = st.radio("Data source", ["Manual entry", "CSV upload", "Demo data"], index=0)
    dist_name2 = st.selectbox("Distribution", list(dist_list2.keys()), index=0)
    dist2 = dist_list2[dist_name2]
    bins2 = st.slider("Histogram bins", 5, 80, 25)
    st.divider()
    manual_on2 = st.toggle("Enable manual sliders", value=True)




if "data2" not in st.session_state:
    st.session_state.data2 = np.array([], dtype=float)
if "data_sig2" not in st.session_state:
    st.session_state.data_sig2 = data_signature(st.session_state.data2)
if "fit_params2" not in st.session_state:
    st.session_state.fit_params2 = None
if "fit_error2" not in st.session_state:
    st.session_state.fit_error2 = None


if "fit_dist_name2" not in st.session_state:
    st.session_state.fit_dist_name2 = dist_name2


if dist_name2 != st.session_state.fit_dist_name2:
    st.session_state.fit_dist_name2 = dist_name2
    reset_fit_state()

tabA2, tabB2, tabC2, tabD2 = st.tabs(["Data", "Fit & Plot", "Manual", "About"])

with tabA2:
    col1_2, col2_2 = st.columns([1.6, 1.0], gap="large")
    msg2 = None
    data2 = np.array([], dtype=float)

    with col1_2:
        st.subheader("Input data")

        if data_mode2 == "Manual entry":
            txt2 = st.text_area(
                "Paste numbers (comma/space/newline separated)",
                height=180,
                placeholder="Example:\n1, 2, 3.5\n4.2  5.1\n6e-3",
            )
            data2 = parse_nums2(txt2)

        elif data_mode2 == "CSV upload":
            up2 = st.file_uploader("Upload CSV", type=["csv"])
            if up2 is not None:
                try:
                    df2 = pd.read_csv(up2)
                    num_cols2 = []
                    for c2 in df2.columns:
                        if pd.api.types.is_numeric_dtype(df2[c2]):
                            num_cols2.append(c2)
                    if len(num_cols2) == 0:
                        msg2 = "No numeric columns found in the CSV."
                    else:
                        pick2 = st.selectbox("Select a numeric column", num_cols2)
                        data2 = df2[pick2].to_numpy(dtype=float)
                except Exception as e2:
                    msg2 = f"CSV read error: {e2}"

        else:
            st.write("Demo data generator")
            n2 = st.slider("Sample size", 50, 3000, 800, step=50)
            seed2 = st.number_input("Random seed", value=42, step=1)
            rng2 = np.random.default_rng(int(seed2))
            demo_kind2 = st.selectbox("Demo distribution", ["Gamma", "Normal", "Weibull(min)"], index=0)
            if demo_kind2 == "Gamma":
                a2 = st.slider("shape a", 0.5, 10.0, 4.0, step=0.1)
                data2 = stats.gamma.rvs(a2, loc=0.0, scale=1.0, size=int(n2), random_state=rng2)
            elif demo_kind2 == "Normal":
                mu2 = st.slider("mean", -10.0, 10.0, 0.0, step=0.1)
                sd2 = st.slider("std", 0.1, 10.0, 1.5, step=0.1)
                data2 = stats.norm.rvs(loc=mu2, scale=sd2, size=int(n2), random_state=rng2)
            else:
                c2 = st.slider("shape c", 0.1, 5.0, 1.6, step=0.05)
                data2 = stats.weibull_min.rvs(c2, loc=0.0, scale=1.0, size=int(n2), random_state=rng2)

        data2 = np.asarray(data2, dtype=float)
        data2 = data2[np.isfinite(data2)]

        if msg2:
            st.warning(msg2)

        if data2.size == 0:
            st.info("Enter or upload data to continue.")
        else:
            new_sig = data_signature(data2)
            if new_sig != st.session_state.data_sig2:
                st.session_state.data_sig2 = new_sig
                reset_fit_state()

            st.success(f"Loaded {data2.size} data points.")
            st.session_state.data2 = data2

    with col2_2:
        st.subheader("Quick summary")
        d2 = st.session_state.data2
        if d2.size > 0:
            st.metric("n", int(d2.size))
            st.metric("mean", f"{float(np.mean(d2)):.6g}")
            if d2.size > 1:
                st.metric("std", f"{float(np.std(d2, ddof=1)):.6g}")
            else:
                st.metric("std", "—")
            st.metric("min", f"{float(np.min(d2)):.6g}")
            st.metric("max", f"{float(np.max(d2)):.6g}")
        else:
            st.write("—")

with tabB2:
    st.subheader("Fit & Plot")
    data3 = st.session_state.data2

    if data3.size < 2:
        st.info("You need at least 2 data points (go to the Data tab).")
    else:
        top3 = st.columns([1, 1, 1], gap="large")
        with top3[0]:
            do_fit3 = st.button("Fit distribution", type="primary", use_container_width=True)
        with top3[1]:
            st.write("Selected distribution:")
            st.write(dist_name2)
        with top3[2]:
            st.write("Bins:")
            st.write(bins2)

        if do_fit3:
            try:
                p3 = dist2.fit(data3)
                st.session_state.fit_params2 = tuple(float(x3) for x3 in p3)
                st.session_state.fit_error2 = None
                st.session_state.fit_dist_name2 = dist_name2
            except Exception as e3:
                st.session_state.fit_params2 = None
                st.session_state.fit_error2 = str(e3)

        if st.session_state.fit_error2:
            st.error(f"Fit failed: {st.session_state.fit_error2}")

        if st.session_state.fit_params2 is None:
            st.info("Click Fit distribution to compute parameters.")
        else:
            params3 = st.session_state.fit_params2

           
            try:
                frozen3 = dist2(*params3)
            except Exception:
                reset_fit_state()
                st.warning("Stored parameters don't match the current distribution. Please fit again.")
                st.stop()

            shapes3 = getattr(dist2, "shapes", None)
            if shapes3:
                shape_names3 = [s3.strip() for s3 in shapes3.split(",")]
            else:
                shape_names3 = []
            names3 = shape_names3 + ["loc", "scale"]

            left3, right3 = st.columns([1.0, 1.4], gap="large")

            with left3:
                st.markdown("### Parameters")
                st.dataframe(
                    pd.DataFrame({"parameter": names3, "value": list(params3)}),
                    use_container_width=True,
                    hide_index=True,
                )

                hist_y3, edges3 = np.histogram(data3, bins=bins2, density=True)
                centers3 = (edges3[:-1] + edges3[1:]) / 2.0
                pdf_y3 = frozen3.pdf(centers3)
                pdf_y3 = np.nan_to_num(pdf_y3, nan=0.0, posinf=0.0, neginf=0.0)
                err3 = hist_y3 - pdf_y3

                mae3 = float(np.mean(np.abs(err3)))
                maxe3 = float(np.max(np.abs(err3)))

                st.markdown("### Fit quality")
                st.metric("Average error (MAE)", f"{mae3:.4g}")
                st.metric("Maximum error (Max |err|)", f"{maxe3:.4g}")

            with right3:
                lo3 = float(np.min(data3))
                hi3 = float(np.max(data3))
                pad3 = 0.1 * (hi3 - lo3) if hi3 > lo3 else 1.0
                lo3 = lo3 - pad3
                hi3 = hi3 + pad3

                try:
                    a3, b3 = frozen3.support()
                    if np.isfinite(a3):
                        lo3 = max(lo3, float(a3))
                    if np.isfinite(b3):
                        hi3 = min(hi3, float(b3))
                except Exception:
                    pass

                if not np.isfinite(lo3) or not np.isfinite(hi3) or lo3 >= hi3:
                    lo3 = float(np.min(data3)) - 1.0
                    hi3 = float(np.max(data3)) + 1.0

                x3 = np.linspace(lo3, hi3, 400)
                y3 = frozen3.pdf(x3)
                y3 = np.nan_to_num(y3, nan=0.0, posinf=0.0, neginf=0.0)

                fig3, ax3 = plt.subplots(figsize=(7.5, 4.8))
                ax3.hist(data3, bins=bins2, density=True, alpha=0.35)
                ax3.plot(x3, y3, linewidth=2, label="Fitted PDF")
                ax3.set_xlabel("Value")
                ax3.set_ylabel("Density")
                ax3.grid(True, alpha=0.25)
                ax3.legend()
                fig3.tight_layout()
                st.pyplot(fig3, use_container_width=True)

with tabC2:
    st.subheader("Manual fitting (sliders)")
    data4 = st.session_state.data2

    if data4.size < 2:
        st.info("You need data first (go to Data tab).")
    elif not manual_on2:
        st.info("Enable manual sliders in the sidebar.")
    else:
        if st.session_state.fit_params2 is None:
            try:
                p4 = dist2.fit(data4)
                st.session_state.fit_params2 = tuple(float(x4) for x4 in p4)
                st.session_state.fit_error2 = None
                st.session_state.fit_dist_name2 = dist_name2
            except Exception as e4:
                st.session_state.fit_params2 = None
                st.error(f"Fit failed: {e4}")

        if st.session_state.fit_params2 is None:
            st.info("This distribution could not be initialized. Try a different distribution.")
        else:
            base4 = list(st.session_state.fit_params2)

            shapes4 = getattr(dist2, "shapes", None)
            if shapes4:
                shape_names4 = [s4.strip() for s4 in shapes4.split(",")]
            else:
                shape_names4 = []
            names4 = shape_names4 + ["loc", "scale"]

            mean4 = float(np.mean(data4))
            std4 = float(np.std(data4, ddof=1)) if data4.size > 1 else 1.0
            if not np.isfinite(std4) or std4 <= 0:
                std4 = 1.0

            cL4, cR4 = st.columns(2, gap="large")
            manual_params4 = []

            st.caption("Simple ranges: shape>0; loc around mean±3std; scale>0. (triang 'c' constrained to (0,1))")

            for i4, name4 in enumerate(names4):
                v4 = float(base4[i4]) if i4 < len(base4) and np.isfinite(base4[i4]) else 1.0

                if name4 == "loc":
                    lo4 = mean4 - 3 * std4
                    hi4 = mean4 + 3 * std4
                elif name4 == "scale":
                    lo4 = 0.001
                    hi4 = max(0.01, 5 * std4)
                else:
                    lo4 = 0.001
                    hi4 = 10.0
                    if dist2 is stats.triang and name4.strip().lower() == "c":
                        lo4, hi4 = 0.001, 0.999

                if hi4 <= lo4:
                    hi4 = lo4 + 1.0

                step4 = (hi4 - lo4) / 200.0
                if not np.isfinite(step4) or step4 <= 0:
                    step4 = 0.01

                v4 = min(max(v4, lo4), hi4)

                target4 = cL4 if (i4 % 2 == 0) else cR4
                with target4:
                    mv4 = st.slider(name4, float(lo4), float(hi4), float(v4), float(step4))
                manual_params4.append(float(mv4))

            try:
                frozen_m4 = dist2(*manual_params4)

                lo5 = float(np.min(data4))
                hi5 = float(np.max(data4))
                pad5 = 0.1 * (hi5 - lo5) if hi5 > lo5 else 1.0
                lo5 = lo5 - pad5
                hi5 = hi5 + pad5

                try:
                    a5, b5 = frozen_m4.support()
                    if np.isfinite(a5):
                        lo5 = max(lo5, float(a5))
                    if np.isfinite(b5):
                        hi5 = min(hi5, float(b5))
                except Exception:
                    pass

                if not np.isfinite(lo5) or not np.isfinite(hi5) or lo5 >= hi5:
                    lo5 = float(np.min(data4)) - 1.0
                    hi5 = float(np.max(data4)) + 1.0

                x5 = np.linspace(lo5, hi5, 400)
                y5 = frozen_m4.pdf(x5)
                y5 = np.nan_to_num(y5, nan=0.0, posinf=0.0, neginf=0.0)

                fig5, ax5 = plt.subplots(figsize=(7.5, 4.8))
                ax5.hist(data4, bins=bins2, density=True, alpha=0.35)

                frozen_fit5 = dist2(*st.session_state.fit_params2)
                yfit5 = np.nan_to_num(frozen_fit5.pdf(x5), nan=0.0, posinf=0.0, neginf=0.0)
                ax5.plot(x5, yfit5, linewidth=2, label="Fitted PDF")

                ax5.plot(x5, y5, linewidth=2, linestyle="--", label="Manual PDF")
                ax5.set_xlabel("Value")
                ax5.set_ylabel("Density")
                ax5.grid(True, alpha=0.25)
                ax5.legend()
                fig5.tight_layout()
                st.pyplot(fig5, use_container_width=True)

                st.markdown("### Manual parameters")
                st.dataframe(
                    pd.DataFrame({"parameter": names4, "value": manual_params4}),
                    use_container_width=True,
                    hide_index=True,
                )

                hist_y5, edges5 = np.histogram(data4, bins=bins2, density=True)
                centers5 = (edges5[:-1] + edges5[1:]) / 2.0
                pdf_y5 = frozen_m4.pdf(centers5)
                pdf_y5 = np.nan_to_num(pdf_y5, nan=0.0, posinf=0.0, neginf=0.0)
                err5 = hist_y5 - pdf_y5
                mae5 = float(np.mean(np.abs(err5)))
                maxe5 = float(np.max(np.abs(err5)))

                st.markdown("### Manual fit quality")
                st.metric("Average error (MAE)", f"{mae5:.4g}")
                st.metric("Maximum error (Max |err|)", f"{maxe5:.4g}")

            except Exception as e5:
                st.error(f"Manual parameters invalid: {e5}")
                st.info("Try smaller shapes or keep scale > 0.")

with tabD2:
    st.write("Built for class project (vettel in ne111).")
    st.subheader("How to run")
    st.code(
        "pip install streamlit numpy scipy pandas matplotlib\nstreamlit run app.py",
        language="bash",
    )
