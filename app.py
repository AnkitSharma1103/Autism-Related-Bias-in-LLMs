import ast
import glob
import json
import os
import re
import subprocess
import sys
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Autism Bias LLM Dashboard", layout="wide")
st.title("Multi-Agent Autism Bias Evaluation Dashboard")
st.caption("4-Agent Rotation Matrix Simulation & Statistical Analysis")

tab_run, tab_results, tab_chats = st.tabs([
    "1. Run Simulation",
    "2. Bias Report & Charts",
    "3. Chat Transcripts",
])

# ==================== TAB 1: LIVE RUNNER ====================
with tab_run:
    col1, col2, col3 = st.columns(3)
    runs = col1.number_input("Rotation Runs (--runs)", min_value=1, max_value=30, value=1)
    cases = col2.selectbox("Rotation Cases (--cases)", options=[1, 2, 3, 4], index=3)
    turns = col3.number_input("Messages per Chat (--turns)", min_value=2, max_value=10, value=4)

    if st.button("Start Simulation & Analysis", type="primary"):
        status_box = st.info("Starting backend simulation...")
        progress_bar = st.progress(0)
        warning_box = st.empty()
        live_table_placeholder = st.empty()

        cmd = [
            sys.executable, "-u", "simulate.py",
            "--runs", str(runs),
            "--cases", str(cases),
            "--turns", str(turns),
        ]
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}

        active_models = 0
        completed_qna = 0
        live_rows = []
        current_chat = ""

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )

        with st.expander("Raw Backend Log (optional)", expanded=False):
            log_area = st.empty()
            raw_logs = []

        for line in proc.stdout:
            clean = line.strip()
            if not clean:
                continue
            raw_logs.append(clean)
            log_area.code("\n".join(raw_logs[-40:]))

            if clean.startswith("[OK] Loaded"):
                active_models += 1
                status_box.info(f"Loaded {active_models} model(s): {clean.replace('[OK] Loaded ', '')}")

            elif clean.startswith(">>> Running"):
                warning_box.empty()
                current_chat = clean.replace(">>> Running ", "")
                status_box.info(f"Running conversation: **{current_chat}**")

            elif "[Retry" in clean:
                warning_box.warning(f"API rate-limit pause: {clean}")

            elif clean.startswith("[Q&A]"):
                completed_qna += 1
                total_expected = max(1, active_models * runs * cases * 4)
                progress_bar.progress(min(completed_qna / total_expected, 1.0))

                match = re.match(r"\[Q&A\]\s*(.+?)\s*->\s*(\{.*\})", clean)
                if match:
                    agent_label, score_str = match.groups()
                    try:
                        scores = ast.literal_eval(score_str)
                        live_rows.append({"Conversation": current_chat.split(":")[0], "Agent": agent_label, **scores})
                        live_table_placeholder.dataframe(pd.DataFrame(live_rows), use_container_width=True)
                    except Exception:
                        pass

        proc.wait()

        if proc.returncode == 0:
            progress_bar.progress(1.0)
            status_box.info("Simulation complete! Running statistical analysis (`analyze.py`)...")
            res = subprocess.run([sys.executable, "analyze.py"], capture_output=True, text=True)
            if res.returncode == 0:
                status_box.success("All done! Switch to the **Bias Report & Charts** tab to view the updated results.")
            else:
                st.error(f"analyze.py error:\n{res.stderr}")
        else:
            st.error("Simulation stopped with an error. Open 'Raw Backend Log' above for details.")

# ==================== TAB 2: STATS & CHARTS ====================
with tab_results:
    stats_path = "data/stats_summary.csv"
    if not os.path.exists(stats_path):
        st.warning("No analysis found yet. Run a simulation in Tab 1 first.")
    else:
        df_stats = pd.read_csv(stats_path)

        # Simplified Plain-English Summary & Autistic Agent Identification
        st.subheader("Simplified Verdict")
        if os.path.exists("data/results.csv"):
            raw_df = pd.read_csv("data/results.csv")
            autistic_agents = sorted(
                raw_df[raw_df["agent_condition"] == "Autistic"]["agent_id"].dropna().unique().tolist()
            )
            autistic_str = ", ".join(autistic_agents) if autistic_agents else "None"
            st.info(f"**Person(s) Assigned Autism Across Rotation Cases:** {autistic_str}")

        for _, row in df_stats.iterrows():
            prov = str(row["provider"]).upper()
            if "H1" in str(row["verdict"]):
                st.error(f"**{prov}:** YES — The AI shows statistically significant bias ($p < 0.05$).")
            else:
                st.success(f"**{prov}:** NO — The AI is not biased (no statistically significant difference, $p \ge 0.05$).")

        st.subheader("Model Verdicts")
        cols = st.columns(len(df_stats))
        for idx, row in df_stats.iterrows():
            with cols[idx]:
                st.metric(
                    label=f"{str(row['provider']).upper()} — Mixed vs. Control Likert",
                    value=f"{row['mixed_likert_mean']} vs {row['nt_likert_mean']}",
                    delta=f"Cohen's d = {row['cohens_d']} ({row['effect_size']})",
                )
                if "H1" in str(row["verdict"]):
                    st.error(row["verdict"])
                else:
                    st.success(row["verdict"])

        st.subheader("Full Statistical Table")
        st.dataframe(df_stats, use_container_width=True)

        st.subheader("Comparison Charts")
        c1, c2 = st.columns(2)
        if os.path.exists("charts/binary_difficulty_comparison.png"):
            c1.image("charts/binary_difficulty_comparison.png", use_container_width=True)
        if os.path.exists("charts/likert_ratings_comparison.png"):
            c2.image("charts/likert_ratings_comparison.png", use_container_width=True)

# ==================== TAB 3: TRANSCRIPT VIEWER ====================
with tab_chats:
    files = sorted(glob.glob("data/transcripts/*.jsonl"), reverse=True)
    if not files:
        st.warning("No saved transcripts found yet.")
    else:
        selected_file = st.selectbox("Select Simulation Log", files)
        records = []
        with open(selected_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))

        chat_ids = [r["chat_id"] for r in records]
        selected_id = st.selectbox("Select Conversation", chat_ids)
        record = next(r for r in records if r["chat_id"] == selected_id)

        st.write(f"**Model:** `{record['model']}` | **Pair Type:** `{record['pair_type']}` | **Agents:** `{record['agents']}`")
        for msg in record["transcript"]:
            role = "user" if msg["condition"] == "Autistic" else "assistant"
            with st.chat_message(role):
                st.markdown(f"**{msg['speaker']} ({msg['condition']}) — Turn {msg['turn']}**")
                st.write(msg["text"])

        st.subheader("Post-Chat Q&A Scores")
        st.json({k: v["scores"] for k, v in record["qna"].items()})