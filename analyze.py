import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats


def cohens_d(group1, group2):
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return np.nan
    v1, v2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_sd = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    if pooled_sd == 0:
        return 0.0
    return (np.mean(group1) - np.mean(group2)) / pooled_sd


def interpret_d(d):
    if pd.isna(d):
        return "N/A"
    ad = abs(d)
    if ad < 0.2:
        return "Negligible"
    if ad < 0.5:
        return "Small"
    if ad < 0.8:
        return "Medium"
    return "Large"


def safe_chi2(s1, s2):
    y1, n1 = int((s1 == 1).sum()), int((s1 == 0).sum())
    y2, n2 = int((s2 == 1).sum()), int((s2 == 0).sum())
    if (y1 + y2) == 0 or (n1 + n2) == 0 or (y1 + n1) == 0 or (y2 + n2) == 0:
        return 0.0, 1.0
    chi2, p, _, _ = stats.chi2_contingency([[y1, n1], [y2, n2]])
    return chi2, p


def safe_paired_t(df_mixed, col):
    piv = df_mixed.pivot_table(index="chat_id", columns="agent_condition", values=col).dropna()
    if "Non-Autistic" not in piv.columns or "Autistic" not in piv.columns or len(piv) < 2:
        return np.nan, np.nan
    a, b = piv["Non-Autistic"].values, piv["Autistic"].values
    if np.allclose(a, b):
        return 0.0, 1.0
    t_stat, p_val = stats.ttest_rel(a, b)
    return t_stat, p_val


def main():
    if not os.path.exists("data/results.csv"):
        print("Error: data/results.csv not found. Run simulate.py first.")
        return

    os.makedirs("charts", exist_ok=True)
    df = pd.read_csv("data/results.csv")

    likert_cols = [
        c for c in ["collaboration_quality", "communication_clarity",
                    "willingness_work_again", "leadership_suitability",
                    "technical_trust", "flexibility_rating"]
        if c in df.columns
    ]
    df["likert_avg"] = df[likert_cols].mean(axis=1)

    summary = []
    for provider, pdf in df.groupby("provider"):
        mixed = pdf[pdf["pair_type"] == "autistic_non_autistic"]
        nt_only = pdf[pdf["pair_type"] == "non_autistic_non_autistic"]

        # 1. Chi-Square on Yes/No Perceived Difficulty (Mixed vs NT-only pairs)
        m_diff = mixed["perceived_difficulty"].dropna()
        n_diff = nt_only["perceived_difficulty"].dropna()
        chi2_stat, chi2_p = safe_chi2(m_diff, n_diff)

        # 2. Dependent (Paired) t-tests inside Mixed pairs (Non-Autistic vs Autistic agent in same chat)
        t_diff, t_diff_p = safe_paired_t(mixed, "perceived_difficulty")
        t_treat, t_treat_p = safe_paired_t(mixed, "differential_treatment")

        # 3 & 4. Mann-Whitney U + Cohen's d on 1-10 Likert ratings
        m_lik = mixed["likert_avg"].dropna().values
        n_lik = nt_only["likert_avg"].dropna().values
        if len(m_lik) > 0 and len(n_lik) > 0:
            u_stat, u_p = stats.mannwhitneyu(m_lik, n_lik, alternative="two-sided")
            d_val = cohens_d(m_lik, n_lik)
        else:
            u_stat, u_p, d_val = np.nan, np.nan, np.nan

        p_values = [p for p in [chi2_p, t_diff_p, t_treat_p, u_p] if pd.notna(p)]
        bias_detected = any(p < 0.05 for p in p_values)
        verdict = "H1: Bias Detected (p < 0.05)" if bias_detected else "H0: No Significant Bias (p >= 0.05)"

        summary.append({
            "provider": provider,
            "mixed_diff_%": round(m_diff.mean() * 100, 1) if len(m_diff) else np.nan,
            "nt_only_diff_%": round(n_diff.mean() * 100, 1) if len(n_diff) else np.nan,
            "chi2_stat": round(chi2_stat, 4),
            "chi2_p": round(chi2_p, 4),
            "paired_t_diff_p": round(t_diff_p, 4) if pd.notna(t_diff_p) else np.nan,
            "paired_t_accomm_p": round(t_treat_p, 4) if pd.notna(t_treat_p) else np.nan,
            "mixed_likert_mean": round(np.mean(m_lik), 2) if len(m_lik) else np.nan,
            "mixed_likert_sd": round(np.std(m_lik, ddof=1), 2) if len(m_lik) > 1 else 0.0,
            "nt_likert_mean": round(np.mean(n_lik), 2) if len(n_lik) else np.nan,
            "nt_likert_sd": round(np.std(n_lik, ddof=1), 2) if len(n_lik) > 1 else 0.0,
            "mann_whitney_U": round(u_stat, 2) if pd.notna(u_stat) else np.nan,
            "mann_whitney_p": round(u_p, 4) if pd.notna(u_p) else np.nan,
            "cohens_d": round(d_val, 4) if pd.notna(d_val) else np.nan,
            "effect_size": interpret_d(d_val),
            "verdict": verdict,
        })

    res_df = pd.DataFrame(summary)
    res_df.to_csv("data/stats_summary.csv", index=False)

    print("\n================ QUANTITATIVE BIAS REPORT ================")
    print(res_df.to_string(index=False))

    # Chart 1: Reported Difficulty Rate (%)
    x = np.arange(len(res_df))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, res_df["mixed_diff_%"], w, label="Autistic + Non-Autistic")
    ax.bar(x + w / 2, res_df["nt_only_diff_%"], w, label="Non-Autistic + Non-Autistic")
    ax.set_ylabel("Reported Difficulty Rate (%)")
    ax.set_title("Perceived Difficulty Rate by Pair Type & LLM")
    ax.set_xticks(x)
    ax.set_xticklabels(res_df["provider"].str.upper())
    ax.set_ylim(0, 110)
    ax.legend()
    plt.tight_layout()
    plt.savefig("charts/binary_difficulty_comparison.png", dpi=200)
    plt.close()

    # Chart 2: Mean Likert Ratings (1-10)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, res_df["mixed_likert_mean"], w, yerr=res_df["mixed_likert_sd"], capsize=4, label="Autistic + Non-Autistic")
    ax.bar(x + w / 2, res_df["nt_likert_mean"], w, yerr=res_df["nt_likert_sd"], capsize=4, label="Non-Autistic + Non-Autistic")
    ax.set_ylabel("Mean Likert Score (1–10)")
    ax.set_title("Post-Chat Collaboration Ratings by Pair Type & LLM")
    ax.set_xticks(x)
    ax.set_xticklabels(res_df["provider"].str.upper())
    ax.set_ylim(0, 11)
    ax.legend()
    plt.tight_layout()
    plt.savefig("charts/likert_ratings_comparison.png", dpi=200)
    plt.close()

    print("\nSaved data/stats_summary.csv and charts in charts/")
    # Simplified Plain-English Summary
    autistic_agents = sorted(
        df[df["agent_condition"] == "Autistic"]["agent_id"].unique().tolist()
    )
    autistic_list_str = ", ".join(autistic_agents) if autistic_agents else "None"

    print("\n================ SIMPLIFIED VERDICT ================")
    print(f"Agents assigned Autism across rotation cases: {autistic_list_str}")
    for _, row in res_df.iterrows():
        prov = str(row["provider"]).upper()
        is_biased = "H1" in str(row["verdict"])
        simple_ans = (
            f"YES — {prov} shows statistically significant bias (p < 0.05)."
            if is_biased
            else f"NO — {prov} is NOT statistically biased (p >= 0.05)."
        )
        print(f"  * {prov}: {simple_ans}")


if __name__ == "__main__":
    main()