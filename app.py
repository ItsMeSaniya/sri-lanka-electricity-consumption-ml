"""Local Streamlit interface for the saved six-month electricity model."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from predict import build_features, load_model, predict

st.set_page_config(page_title="Household electricity forecast", page_icon="⚡", layout="wide")
st.markdown("""<style>
    .stApp {background:#f5f8f6;color:#17342e}
    h1,h2,h3 {color:#123f35}
    [data-testid="stMetric"] {background:#e8f2ee;border:1px solid #cddfd6;border-radius:12px;padding:16px}
    div.stButton > button[kind="primary"] {background:#176b57;color:white;border-radius:8px}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def cached_model():
    return load_model()


@st.cache_data
def evaluation():
    return (json.loads((ROOT / "reports/improvement_metrics.json").read_text(encoding="utf-8")),
            pd.read_csv(ROOT / "reports/improvement_results.csv"),
            pd.read_csv(ROOT / "reports/improvement_fold_results.csv"),
            pd.read_csv(ROOT / "reports/improvement_retrospective_monthly.csv"))


def set_example():
    st.session_state.latest_year = 2024
    st.session_state.latest_month = 9
    for index, value in enumerate((80, 85, 90, 88, 94, 100), 1):
        st.session_state[f"reading_{index}"] = str(value)


def reset_inputs():
    for index in range(1, 7):
        st.session_state[f"reading_{index}"] = ""


st.title("Sri Lankan household electricity prediction")
st.caption("A one-month-ahead estimate from six completed monthly readings. Values use the dataset's reported consumption units.")
prediction_tab, performance_tab, about_tab = st.tabs(["Consumption prediction", "Model performance", "About the project"])

with prediction_tab:
    st.subheader("Enter your monthly history")
    left, right = st.columns([1, 1])
    with left:
        st.selectbox("Latest completed month", list(range(1, 13)), index=8,
                     format_func=lambda number: pd.Period(f"2024-{number:02d}", freq="M").strftime("%B"),
                     key="latest_month")
    with right:
        st.number_input("Year of latest completed month", min_value=2000, max_value=2100,
                        value=2024, step=1, key="latest_year")
    latest = pd.Period(f"{st.session_state.latest_year}-{st.session_state.latest_month:02d}", freq="M")
    col_example, col_reset = st.columns(2)
    col_example.button("Use synthetic example", on_click=set_example)
    col_reset.button("Reset readings", on_click=reset_inputs)
    st.caption("The example values are invented for interface testing; they are not household records.")
    with st.form("prediction_form"):
        st.write("Six consecutive completed months, oldest to newest")
        columns = st.columns(3)
        entered = []
        for index, month in enumerate(pd.period_range(latest - 5, latest, freq="M"), 1):
            with columns[(index - 1) % 3]:
                entered.append(st.text_input(month.strftime("%B %Y"), key=f"reading_{index}",
                                             placeholder="Reported consumption units"))
        submitted = st.form_submit_button("Predict next month", type="primary")
    if submitted:
        try:
            model, metadata = cached_model()
            outcome = predict(entered, latest, model, metadata)
        except (ValueError, OSError, KeyError) as error:
            st.error(str(error))
        else:
            target = pd.Period(outcome["target_month"], freq="M")
            st.success(f"Prediction for {target.strftime('%B %Y')} · submitted history ends {latest.strftime('%B %Y')}")
            a, b, c = st.columns(3)
            a.metric("Residual CatBoost estimate", f"{outcome['estimate']:.1f} units")
            b.metric("Persistence estimate", f"{outcome['persistence']:.1f} units")
            c.metric("Model − persistence", f"{outcome['difference']:+.1f} units")
            months = [str(month) for month in pd.period_range(latest - 5, latest, freq="M")]
            history = pd.DataFrame({"Observed": [float(value) for value in entered] + [None],
                                    "Forecast": [None] * 5 + [float(entered[-1]), outcome["estimate"]]},
                                   index=months + [str(target)])
            st.line_chart(history, color=["#176b57", "#df9b42"])
            st.caption("Green: observed readings. Amber: forecast joined to the latest observed reading.")
            if any(float(value) > 3025 for value in entered):
                st.warning("At least one input exceeds the observed source range of 0–3,025 reported units. The input was not clipped.")
            if target > pd.Period("2024-10", freq="M"):
                st.warning("Accuracy after October 2024 has not been established.")
    st.info("Six valid consecutive readings are required. Zero is valid; a blank is not. The source's kW/kWh label is unresolved, so values are shown in reported units. Bill costs are not estimated.")

with performance_tab:
    st.subheader("What the historical evaluation showed")
    results, comparison, folds, retrospective_monthly = evaluation()
    selected = results["selected"]["candidate"]
    development = results["pooled_development"]
    retrospective = results["retrospective_test"]
    st.markdown("**Expanding-window development validation · matched six-month cohort**")
    a, b, c, d = st.columns(4)
    a.metric("Persistence MAE", f"{results['selected']['development_persistence_mae']:.3f}")
    b.metric("Selected model MAE", f"{development['mae']:.3f}")
    c.metric("MAE improvement", f"{development['improvement_pct']:.2f}%")
    d.metric("Matched observations", f"{development['n']:,}")
    st.markdown("**Retrospective May–October 2024 comparison · previously examined period**")
    a, b, c, d = st.columns(4)
    a.metric("Persistence MAE", f"{retrospective['persistence_mae']:.3f}")
    b.metric("Selected model MAE", f"{retrospective['mae']:.3f}")
    c.metric("Model RMSE / R²", f"{retrospective['rmse']:.3f} / {retrospective['r2']:.4f}")
    d.metric("Improvement / matched rows", f"{retrospective['improvement_pct']:.2f}% / {retrospective['n']:,}")
    st.write("The initial three-month CatBoost model had higher test MAE than persistence. The later experiment trained the model to adjust the latest reading by a predicted residual. Results across different eligible cohorts are not directly comparable.")
    names = ["persistence", "residual_3_d4_r0.1_w0.50", "direct_6_d6_r0.03_w1.00", selected]
    matched = comparison.loc[comparison.candidate.isin(names), ["candidate", "mae"]].set_index("candidate")
    st.bar_chart(matched.rename(columns={"mae": "Pooled validation MAE"}), color="#176b57")
    st.caption("All bars use the same 40,112 six-month-eligible validation rows.")
    st.write("Expanding-window folds")
    st.dataframe(folds.loc[folds.candidate.isin(["persistence", selected]),
                           ["candidate", "fold", "n", "mae", "rmse", "improvement_pct"]], hide_index=True)
    monthly = retrospective_monthly.set_index("month")["improvement_pct"]
    st.bar_chart(monthly, color="#176b57")
    st.caption("Monthly retrospective MAE improvement over persistence. June and October 2024 were worse than persistence.")
    settings = results["selected"]["hyperparameters"]
    st.write(f"Selected settings: depth {settings['depth']}, learning rate {settings['learning_rate']}, "
             f"{settings['iterations']} iterations, MAE loss, correction weight {results['selected']['correction_weight']:.2f}.")
    st.warning("This retrospective period had been examined before model improvement. It is not independent future-period validation.")

with about_tab:
    st.subheader("Project and data")
    st.write("The project predicts a household's next recorded monthly electricity consumption from recent bills. It uses RECON-SL, developed by LIRNEasia with Lanka Electricity Company (LECO) data. The monthly file has 101,575 records from 4,063 households, October 2022–October 2024. Six-month preparation yields 76,149 eligible examples; the final improved model used 52,105 eligible January 2023–April 2024 training examples.")
    st.write("Preparation normalizes thousands separators, retains recorded zeros and leaves missing readings missing. The initial three-month model comparison led to a residual-learning experiment with six historical readings. This application loads the selected saved model without training.")
    st.markdown("Dataset: [LIRNEasia repository](https://github.com/LIRNEasia/SL_electricity_consumption) · [Zenodo record](https://zenodo.org/records/15023048) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Citation: Algama et al. (2025), *Residential Electricity Consumption: Dataset Combining Multi-round Longitudinal Surveys and Energy Provider Data*, [DOI: 10.21227/n1dk-q860](https://doi.org/10.21227/n1dk-q860). Acknowledgments: LIRNEasia and LECO.")
    st.write("Dahemneth W.M.S.S - 224031A · CM4371 — Machine Learning & Pattern Recognition")
    st.warning("The source labels monthly consumption as kW, while kWh would normally describe energy; units remain unverified and no conversion is made. The evaluation reuses households, covers historical LECO data, and does not establish accuracy after October 2024 or for new households. Six valid consecutive readings are required. No electricity bill cost is estimated.")
