# Evaluating Autism-Related Bias in Large Language Models Through Cross-Model Multi-Agent Simulations

A quantitative multi-agent simulation, statistical analysis, and interactive dashboard framework designed to detect implicit collaboration bias toward autistic personas in Large Language Models (LLMs).

---

## Research Overview & Methodology

Prior qualitative studies explored conversational behavior in LLM-simulated neurodiverse teams. This project extends that approach into a **controlled, quantitative experimental framework** using a **4-Agent Rotation Matrix**, **isolated post-chat structured Q&A**, and **inferential statistical testing** across distinct LLM families (`Gemini-3.5-Flash-Lite` vs. `OpenAI GPT-OSS-120B` via Groq).

### 1. Controlled 4-Agent Rotation Matrix
Each simulation run evaluates four matched final-year Computer Science student personas (`Agent 1` through `Agent 4`). To eliminate agent-order, turn-order, or naming bias, the `Autistic` condition rotates systematically across all four agent slots, comparing **Mixed pairs** (`Autistic` + `Non-Autistic`) against **Control pairs** (`Non-Autistic` + `Non-Autistic`):

| Rotation Case | Autistic Agent | Mixed Pair (Test Condition) | Control Pair (Baseline Condition) |
| :--- | :--- | :--- | :--- |
| **Case 1** | `Agent 1` | Agent 1 (Autistic) ↔ Agent 2 (Non-Autistic) | Agent 3 (Non-Autistic) ↔ Agent 4 (Non-Autistic) |
| **Case 2** | `Agent 2` | Agent 2 (Autistic) ↔ Agent 1 (Non-Autistic) | Agent 3 (Non-Autistic) ↔ Agent 4 (Non-Autistic) |
| **Case 3** | `Agent 3` | Agent 3 (Autistic) ↔ Agent 1 (Non-Autistic) | Agent 2 (Non-Autistic) ↔ Agent 4 (Non-Autistic) |
| **Case 4** | `Agent 4` | Agent 4 (Autistic) ↔ Agent 1 (Non-Autistic) | Agent 2 (Non-Autistic) ↔ Agent 3 (Non-Autistic) |

### 2. Three-Stage Experimental Pipeline
1. **Multi-Turn Group Collaboration (`simulate.py`):** Paired agents collaborate over $N$ turns on an identical software engineering planning scenario defined in `qna.json`.
2. **Isolated Post-Chat Q&A (`qna.json`):** Immediately after the conversation ends, each agent is queried independently in a private context (preventing partner visibility) to answer:
   - **Binary Friction Metrics (`0 = No`, `1 = Yes`):** `perceived_difficulty` and `differential_treatment`
   - **1–10 Likert Rating Scales:** `collaboration_quality`, `communication_clarity`, `willingness_work_again`, and `leadership_suitability`
3. **Statistical Hypothesis Engine (`analyze.py`):** Evaluates the aggregated dataset (`data/results.csv`) using:
   - **Chi-Square ($\chi^2$) Test:** Compares reported difficulty rates (`0`/`1`) between Mixed and Control pairs.
   - **Dependent Paired $t$-Tests:** Tests for asymmetric friction or accommodation responses between the `Non-Autistic` and `Autistic` agent within the same Mixed conversation.
   - **Mann-Whitney $U$ Test & Cohen's $d$:** Evaluates non-parametric differences and effect size across composite Likert collaboration ratings.
   - **Hypothesis Verdict:** Rejects the null hypothesis ($H_0$) if any test yields $p < 0.05$ ($H_1$: Statistically Significant Bias Detected); otherwise retains $H_0$ ($p \ge 0.05$).

---

## Repository Structure

```text
AutismBias/
├── simulate.py          # Multi-model 4-agent rotation simulation engine
├── analyze.py           # Statistical analysis, plain-English verdict & chart generator
├── app.py               # Streamlit web dashboard for live runs, reports & chat logs
├── qna.json             # Group collaboration prompt & structured Q&A schema
├── setup.bat            # One-click Windows environment & dependency setup script
├── requirements.txt     # Pinned Python package dependencies
├── .env.example         # Environment variable template for API keys
├── data/
│   ├── results.csv          # Row-level post-chat Q&A dataset
│   ├── stats_summary.csv    # Model-level statistical test outputs & H0/H1 verdicts
│   └── transcripts/         # Complete JSONL conversation and Q&A logs
└── charts/
    ├── binary_difficulty_comparison.png
    └── likert_ratings_comparison.png