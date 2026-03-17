import json
import os
from typing import Optional, Tuple

import pandas as pd
import requests
import streamlit as st

CSV_PATH = "results/guardrail_sweep.csv"
LIVE_PATH = "results/live_metrics.json"
MODEL = "qwen2.5:14b-instruct"
OLLAMA_URL = "http://localhost:11434/api/generate"

st.set_page_config(page_title="AI-RAN Operator Assistant", layout="wide")


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


@st.cache_data
def load_live_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def matrix_to_html_table(matrix, columns):
    if matrix is None:
        return "<p>Not available</p>"

    rows = []
    rows.append("<table style='border-collapse: collapse; width: 100%;'>")
    rows.append("<thead><tr>")
    for c in columns:
        rows.append(
            f"<th style='border:1px solid #ccc; padding:6px; text-align:center;'>{c}</th>"
        )
    rows.append("</tr></thead><tbody>")

    for row in matrix:
        rows.append("<tr>")
        for val in row:
            try:
                cell = f"{float(val):.3f}"
            except Exception:
                cell = str(val)
            rows.append(
                f"<td style='border:1px solid #ccc; padding:6px; text-align:center;'>{cell}</td>"
            )
        rows.append("</tr>")

    rows.append("</tbody></table>")
    return "".join(rows)


def show_matrix(title, matrix, columns):
    st.markdown(f"**{title}**")
    html = matrix_to_html_table(matrix, columns)
    st.markdown(html, unsafe_allow_html=True)


def pick_col(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def get_cols(df: pd.DataFrame) -> dict:
    cols = {
        "scenario": pick_col(df, ["scenario"]),
        "sla": pick_col(df, ["sla_target_ran", "sla_target", "sla"]),
        "ran": pick_col(df, ["ran_capacity_factor", "ran_factor"]),
        "pon": pick_col(df, ["pon_capacity_factor", "pon_factor"]),
        "la": pick_col(df, ["la_spacing"]),
        "blocked": pick_col(df, ["avg_blocked_total_gbps", "blocked", "avg_blocked"]),
        "viol": pick_col(df, ["pct_steps_any_ran_sla_viol", "ran_sla_viol_pct", "sla_viol_pct", "sla_viol"]),
        "reconf": pick_col(df, ["avg_reconfigs_per_step", "reconf", "avg_reconf"]),
        "guard": pick_col(df, ["guard_steps_with_any_intervention_pct", "guard_pct", "guard"]),
        "reward": pick_col(df, ["avg_reward", "reward"]),
        "predictor": pick_col(df, ["predictor_enabled", "predictor", "use_predictor"]),
    }
    required = ["sla", "blocked"]
    missing = [k for k in required if cols[k] is None]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")
    return cols


def to_percent(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    if s.dropna().empty:
        return s
    return s * 100.0 if s.max() <= 1.0 else s


def normalize_bool_str(v) -> str:
    s = str(v).strip().lower()
    if s in {"true", "1", "yes", "on"}:
        return "on"
    if s in {"false", "0", "no", "off"}:
        return "off"
    return s


def prepare_summary(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    cols = get_cols(df)
    work = df.copy()

    if cols["viol"] is not None:
        work["_viol_pct"] = to_percent(work[cols["viol"]])
    else:
        work["_viol_pct"] = pd.NA

    if cols["predictor"] is not None:
        work["_predictor_mode"] = work[cols["predictor"]].apply(normalize_bool_str)
    else:
        work["_predictor_mode"] = "unknown"

    group_cols = [c for c in [cols["sla"], cols["ran"], cols["pon"], cols["la"]] if c is not None]
    if cols["predictor"] is not None:
        group_cols.append("_predictor_mode")

    agg = {cols["blocked"]: "mean"}
    rename_map = {cols["blocked"]: "avg_blocked"}

    if cols["viol"] is not None:
        agg["_viol_pct"] = "mean"
        rename_map["_viol_pct"] = "avg_sla_viol_pct"

    if cols["reconf"] is not None:
        agg[cols["reconf"]] = "mean"
        rename_map[cols["reconf"]] = "avg_reconfigs"

    if cols["guard"] is not None:
        agg[cols["guard"]] = "mean"
        rename_map[cols["guard"]] = "avg_guard_pct"

    if cols["reward"] is not None:
        agg[cols["reward"]] = "mean"
        rename_map[cols["reward"]] = "avg_reward"

    grouped = (
        work.groupby(group_cols, dropna=False)
        .agg(agg)
        .reset_index()
        .rename(columns=rename_map)
        .reset_index(drop=True)
    )

    summary = {
        "rows_in_sweep": int(len(df)),
        "unique_sla_targets": int(df[cols["sla"]].nunique()) if cols["sla"] else 0,
        "unique_ran_factors": int(df[cols["ran"]].nunique()) if cols["ran"] else 0,
        "unique_pon_factors": int(df[cols["pon"]].nunique()) if cols["pon"] else 0,
        "unique_la_spacing_values": int(df[cols["la"]].nunique()) if cols["la"] else 0,
        "predictor_modes": sorted(df[cols["predictor"]].astype(str).unique().tolist()) if cols["predictor"] else [],
        "scenarios": sorted(df[cols["scenario"]].dropna().astype(str).unique().tolist()) if cols["scenario"] else [],
    }
    return grouped, summary


def aggregate_by_knob(df: pd.DataFrame, cols: dict, knob_col: str) -> pd.DataFrame:
    work = df.copy()

    if cols["viol"] is not None:
        work["_viol_pct"] = to_percent(work[cols["viol"]])
    else:
        work["_viol_pct"] = pd.NA

    group_col_name = cols[knob_col]
    if group_col_name is None:
        return pd.DataFrame()

    agg = {cols["blocked"]: "mean"}
    rename_map = {group_col_name: knob_col, cols["blocked"]: "avg_blocked"}

    if cols["viol"] is not None:
        agg["_viol_pct"] = "mean"
        rename_map["_viol_pct"] = "avg_sla_viol_pct"

    if cols["reconf"] is not None:
        agg[cols["reconf"]] = "mean"
        rename_map[cols["reconf"]] = "avg_reconfigs"

    if cols["guard"] is not None:
        agg[cols["guard"]] = "mean"
        rename_map[cols["guard"]] = "avg_guard_pct"

    if cols["reward"] is not None:
        agg[cols["reward"]] = "mean"
        rename_map[cols["reward"]] = "avg_reward"

    grouped = (
        work.groupby([group_col_name], dropna=False)
        .agg(agg)
        .reset_index()
        .rename(columns=rename_map)
        .reset_index(drop=True)
    )
    return grouped


def sort_with_existing(df: pd.DataFrame, preferred_cols: list[str]) -> pd.DataFrame:
    cols = [c for c in preferred_cols if c in df.columns]
    if not cols:
        return df.copy()
    return df.sort_values(cols).reset_index(drop=True)


def recommend_best_overall(grouped: pd.DataFrame) -> pd.DataFrame:
    work = grouped.copy()
    if "avg_sla_viol_pct" in work.columns:
        feasible = work[work["avg_sla_viol_pct"] <= 5.0].copy()
        if len(feasible):
            work = feasible
    return sort_with_existing(work, ["avg_blocked", "avg_sla_viol_pct", "avg_reconfigs", "avg_guard_pct"])


def recommend_safest(grouped: pd.DataFrame) -> pd.DataFrame:
    return sort_with_existing(grouped, ["avg_sla_viol_pct", "avg_guard_pct", "avg_reconfigs", "avg_blocked"])


def recommend_most_stable(grouped: pd.DataFrame) -> pd.DataFrame:
    return sort_with_existing(grouped, ["avg_reconfigs", "avg_sla_viol_pct", "avg_blocked"])


def recommend_lowest_guard(grouped: pd.DataFrame) -> pd.DataFrame:
    return sort_with_existing(grouped, ["avg_guard_pct", "avg_sla_viol_pct", "avg_blocked", "avg_reconfigs"])


def predictor_impact(df: pd.DataFrame, cols: dict) -> Optional[pd.DataFrame]:
    if cols["predictor"] is None:
        return None

    work = df.copy()
    pcol = cols["predictor"]
    work[pcol] = work[pcol].astype(str).str.lower().str.strip()

    on_vals = {"true", "1", "yes", "on"}
    off_vals = {"false", "0", "no", "off"}

    on = work[work[pcol].isin(on_vals)].copy()
    off = work[work[pcol].isin(off_vals)].copy()
    if len(on) == 0 or len(off) == 0:
        return None

    join_cols = [c for c in [cols["scenario"], cols["sla"], cols["ran"], cols["pon"], cols["la"]] if c is not None]

    on_g = (
        on.groupby(join_cols, dropna=False)[cols["blocked"]]
        .mean()
        .reset_index()
        .rename(columns={cols["blocked"]: "blocked_with_predictor"})
    )
    off_g = (
        off.groupby(join_cols, dropna=False)[cols["blocked"]]
        .mean()
        .reset_index()
        .rename(columns={cols["blocked"]: "blocked_without_predictor"})
    )

    merged = on_g.merge(off_g, on=join_cols, how="inner")
    merged["abs_improvement"] = merged["blocked_without_predictor"] - merged["blocked_with_predictor"]
    merged["pct_improvement"] = 100.0 * merged["abs_improvement"] / merged["blocked_without_predictor"].replace(0, pd.NA)
    return merged.sort_values("pct_improvement", ascending=False).reset_index(drop=True)


def compute_modes(grouped: pd.DataFrame) -> tuple[dict, dict, dict]:
    aggressive = sort_with_existing(grouped, ["avg_blocked"]).iloc[0].to_dict()

    if "avg_reconfigs" in grouped.columns:
        stable = sort_with_existing(grouped, ["avg_reconfigs", "avg_blocked"]).iloc[0].to_dict()
    else:
        stable = aggressive

    work = grouped.copy()
    work["score"] = work["avg_blocked"]

    if "avg_reconfigs" in work.columns:
        work["score"] += work["avg_reconfigs"] * 15.0

    if "avg_sla_viol_pct" in work.columns:
        work["score"] += work["avg_sla_viol_pct"] * 10.0

    if "avg_guard_pct" in work.columns:
        work["score"] += work["avg_guard_pct"] * 8.0

    balanced = work.sort_values("score").iloc[0].to_dict()
    balanced.pop("score", None)
    return aggressive, stable, balanced


def build_full_config_prompt(question: str, aggressive: dict, stable: dict, balanced: dict, summary: dict) -> str:
    payload = {
        "role": "AI-RAN operator assistant",
        "task": "Recommend a full deployment configuration using the evaluated configuration results.",
        "rules": [
            "Give the main recommendation in the first sentence.",
            "Provide aggressive and stable alternatives.",
            "Use exact configuration values and exact metrics from the provided rows.",
            "Do not invent values outside the provided rows.",
            "Be concise, operator-focused, and deployment-oriented.",
        ],
        "recommendations": {
            "balanced_option": balanced,
            "aggressive_option": aggressive,
            "stable_option": stable,
        },
        "system_summary": summary,
        "user_question": question,
    }
    return json.dumps(payload, indent=2)


def build_single_knob_prompt(question: str, knob_name: str, ranked_rows: list[dict], summary: dict) -> str:
    payload = {
        "role": "AI-RAN operator assistant",
        "task": f"Answer specifically about the {knob_name} setting using only the summarized rows below.",
        "rules": [
            f"Recommend the best {knob_name} value in the first sentence.",
            "Use exact values from the provided rows only.",
            "Mention blocked traffic, SLA violations, and reconfigurations if available.",
            "Be concise and operator-oriented.",
        ],
        "system_summary": summary,
        "ranked_rows": ranked_rows,
        "user_question": question,
    }
    return json.dumps(payload, indent=2)


def build_predictor_prompt(question: str, predictor_rows: list[dict], summary: dict) -> str:
    payload = {
        "role": "AI-RAN operator assistant",
        "task": "Answer whether the traffic predictor provides enough deployment value using the rows below.",
        "rules": [
            "Answer directly in the first sentence.",
            "Use exact numbers from the provided rows.",
            "Be concise and deployment-oriented.",
        ],
        "system_summary": summary,
        "predictor_comparison_rows": predictor_rows,
        "user_question": question,
    }
    return json.dumps(payload, indent=2)


def build_live_prompt(question: str, live_data: dict) -> str:
    payload = {
        "role": "AI-RAN live operator assistant",
        "task": "Answer the operator's question using the current live system state.",
        "rules": [
            "Treat this as a live network snapshot.",
            "Explain what is happening now, what it implies, and what the operator should do next.",
            "Use the provided metrics and matrices exactly.",
            "If utilization is low with zero blocking, say the system appears conservative or over-provisioned.",
            "If guardrail interventions are zero, say the RL policy appears safe under the current load.",
            "Be concise and operational.",
        ],
        "live_state": live_data,
        "user_question": question,
    }
    return json.dumps(payload, indent=2)


@st.cache_data(show_spinner=False)
def call_llm(prompt: str, model: str, url: str) -> str:
    resp = requests.post(
        url,
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", "").strip()


def classify_question(question: str) -> str:
    q = question.lower().strip()

    if "predictor" in q:
        return "predictor"
    if "ran" in q and "configuration" not in q and "deploy" not in q and "production" not in q:
        return "ran"
    if "pon" in q and "configuration" not in q and "deploy" not in q and "production" not in q:
        return "pon"
    if "la spacing" in q or ("spacing" in q and "configuration" not in q):
        return "la"
    if "sla" in q and "configuration" not in q and "deploy" not in q and "production" not in q:
        return "sla"

    return "full_config"


def rank_knob_rows(knob_df: pd.DataFrame, intent: str) -> pd.DataFrame:
    if intent == "safest":
        return sort_with_existing(knob_df, ["avg_sla_viol_pct", "avg_guard_pct", "avg_reconfigs", "avg_blocked"])
    if intent == "stable":
        return sort_with_existing(knob_df, ["avg_reconfigs", "avg_sla_viol_pct", "avg_blocked"])
    if intent == "guard":
        return sort_with_existing(knob_df, ["avg_guard_pct", "avg_sla_viol_pct", "avg_blocked"])
    return sort_with_existing(knob_df, ["avg_blocked", "avg_sla_viol_pct", "avg_reconfigs"])


def infer_intent(question: str) -> str:
    q = question.lower().strip()
    if "safest" in q or "production rollout" in q or "lowest sla violation" in q or "minimize sla violation" in q:
        return "safest"
    if "stable" in q or "stability" in q or "reconfig" in q or "thrashing" in q:
        return "stable"
    if "guard" in q or "intervention" in q or "override" in q:
        return "guard"
    return "throughput"


st.title("Agentic AI based-RAN Operator Assistant")

mode = st.radio(
    "Mode",
    ["Live Operator", "Sweep Analysis"],
    horizontal=True,
)

if mode == "Live Operator":
    st.subheader("Current Live State")

    if not os.path.exists(LIVE_PATH):
        st.warning("results/live_metrics.json not found. Run scripts/run_live_operator.py first.")
        st.stop()

    try:
        live_data = load_live_json(LIVE_PATH)
    except Exception as e:
        st.error(f"Failed to load live metrics: {e}")
        st.stop()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Blocked Traffic (Gbps)", f"{live_data.get('avg_blocked_total_gbps', 0.0):.2f}")
    c2.metric("SLA Violations (%)", f"{live_data.get('pct_steps_any_ran_sla_viol', 0.0):.2f}")
    c3.metric("RAN Utilization (%)", f"{live_data.get('avg_ran_utilization', 0.0):.2f}")
    c4.metric("Latency (ms)", f"{live_data.get('avg_controller_latency_ms', 0.0):.2f}")
    c5.metric("Guard Interventions", str(live_data.get("guardrail_spoke_interventions", 0)))

    left, right = st.columns(2)
    with left:
        show_matrix(
            "Current offered traffic",
            live_data.get("offered_obs"),
            ["enterprise", "ran", "pon"],
        )

    with right:
        show_matrix(
            "Predicted next-step traffic",
            live_data.get("pred_offered"),
            ["enterprise", "ran", "pon"],
        )

    left2, right2 = st.columns(2)
    with left2:
        show_matrix(
            "Allocation counts",
            live_data.get("alloc_counts"),
            ["enterprise", "ran", "pon"],
        )

    with right2:
        st.markdown("**Action info**")
        action_info = {
            "raw_actions": live_data.get("raw_actions"),
            "safe_actions": live_data.get("safe_actions"),
            "last_reconf": live_data.get("last_reconf"),
            "timestamp": live_data.get("timestamp"),
        }
        st.code(json.dumps(action_info, indent=2), language="json")

    live_question = st.text_input(
        "Ask about the current live network state",
        placeholder="Example: What is happening in the network right now, and what should the operator do next?",
        key="live_question",
    )

    if st.button("Run Live Query", type="primary"):
        if not live_question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                prompt = build_live_prompt(live_question, live_data)
                with st.spinner("Generating live explanation..."):
                    answer = call_llm(prompt, MODEL, OLLAMA_URL)
                st.subheader("Live Answer")
                st.write(answer)
            except Exception as e:
                st.error(f"LLM request failed: {e}")

    st.markdown("---")
    st.write("Example live questions:")
    st.write("1. What is happening in the network right now?")
    st.write("2. Why is utilization low even though blocking is zero?")
    st.write("3. Is the current allocation conservative or efficient?")
    st.write("4. Did the guardrail need to intervene?")
    st.write("5. What should the operator do next under this traffic snapshot?")

else:
    if not os.path.exists(CSV_PATH):
        st.error("results/guardrail_sweep.csv not found. Run the sweep first.")
        st.stop()

    try:
        df = load_csv(CSV_PATH)
        cols = get_cols(df)
        grouped, system_summary = prepare_summary(df)
    except Exception as e:
        st.error(f"Failed to load or prepare CSV: {e}")
        st.stop()

    question = st.text_input(
        "Ask a sweep-analysis question",
        placeholder="Example: Which RAN capacity factor gives the best throughput?",
        key="sweep_question",
    )

    run = st.button("Run Sweep Query", type="primary")

    if run:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                qtype = classify_question(question)
                intent = infer_intent(question)

                if qtype == "predictor":
                    pred = predictor_impact(df, cols)
                    if pred is None or pred.empty:
                        st.subheader("Answer")
                        st.write("Predictor ON/OFF comparison is not available in the current CSV.")
                    else:
                        prompt = build_predictor_prompt(
                            question=question,
                            predictor_rows=pred.head(3).to_dict(orient="records"),
                            summary=system_summary,
                        )
                        with st.spinner("Generating answer..."):
                            answer = call_llm(prompt, MODEL, OLLAMA_URL)
                        st.subheader("Answer")
                        st.write(answer)

                elif qtype in {"sla", "ran", "pon", "la"}:
                    knob_df = aggregate_by_knob(df, cols, qtype)
                    if knob_df.empty:
                        st.subheader("Answer")
                        st.write(f"{qtype.upper()}-specific analysis is not available in the current CSV.")
                    else:
                        ranked = rank_knob_rows(knob_df, intent)
                        prompt = build_single_knob_prompt(
                            question=question,
                            knob_name=qtype.upper() if qtype != "la" else "LA spacing",
                            ranked_rows=ranked.head(3).to_dict(orient="records"),
                            summary=system_summary,
                        )
                        with st.spinner("Generating answer..."):
                            answer = call_llm(prompt, MODEL, OLLAMA_URL)
                        st.subheader("Answer")
                        st.write(answer)

                else:
                    if intent == "safest":
                        ranked = recommend_safest(grouped)
                    elif intent == "stable":
                        ranked = recommend_most_stable(grouped)
                    elif intent == "guard":
                        ranked = recommend_lowest_guard(grouped)
                    else:
                        ranked = recommend_best_overall(grouped)

                    aggressive, stable, balanced = compute_modes(ranked)
                    prompt = build_full_config_prompt(
                        question=question,
                        aggressive=aggressive,
                        stable=stable,
                        balanced=balanced,
                        summary=system_summary,
                    )
                    with st.spinner("Generating answer..."):
                        answer = call_llm(prompt, MODEL, OLLAMA_URL)
                    st.subheader("Answer")
                    st.write(answer)

            except Exception as e:
                st.error(f"LLM request failed: {e}")

    st.markdown("---")
    st.write("Example sweep questions:")
    st.write("1. Which RAN capacity factor gives the best throughput?")
    st.write("2. Which PON capacity factor gives the safest operation?")
    st.write("3. What LA spacing gives the best balance between throughput and stability?")
    st.write("4. Which SLA target minimizes blocked traffic while keeping violations low?")
    st.write("5. Which configuration is the most stable overall?")
    st.write("6. Which configuration minimizes guardrail interventions?")
    st.write("7. What is the best overall production configuration to deploy right now?")