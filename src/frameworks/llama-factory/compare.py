import pandas as pd

# ---------------- Config ---------------- #
BASE_CSV = "benchmark_base_results.csv"
FINETUNE_CSV = "benchmark_finetune_results.csv"
SUMMARY_FILE = "benchmark_comparison_summary.txt"

# ---------------- Load Results ---------------- #
df_base = pd.read_csv(BASE_CSV)
df_finetune = pd.read_csv(FINETUNE_CSV)

# Ensure both have the same indices
common_idx = set(df_base['index']).intersection(set(df_finetune['index']))
df_base = df_base[df_base['index'].isin(common_idx)].sort_values("index").reset_index(drop=True)
df_finetune = df_finetune[df_finetune['index'].isin(common_idx)].sort_values("index").reset_index(drop=True)

# ---------------- Compute Summary ---------------- #
avg_base_score = df_base["score"].mean()
avg_finetune_score = df_finetune["score"].mean()

# Compute per-sample improvement
df_compare = pd.DataFrame({
    "index": df_base["index"],
    "base_score": df_base["score"],
    "finetuned_score": df_finetune["score"],
})
df_compare["delta"] = df_compare["finetuned_score"] - df_compare["base_score"]
avg_delta = df_compare["delta"].mean()
num_improved = (df_compare["delta"] > 0).sum()
num_worse = (df_compare["delta"] < 0).sum()
num_same = (df_compare["delta"] == 0).sum()

# ---------------- Print & Save Summary ---------------- #
summary_text = f"""
✅ Benchmark Comparison Summary

Total samples compared: {len(df_compare)}

Base model average score      : {avg_base_score:.4f}
Fine-tuned model average score: {avg_finetune_score:.4f}
Average improvement (delta)   : {avg_delta:.4f}

Samples improved   : {num_improved}
Samples worsened   : {num_worse}
Samples unchanged  : {num_same}
"""

print(summary_text)

with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
    f.write(summary_text)
