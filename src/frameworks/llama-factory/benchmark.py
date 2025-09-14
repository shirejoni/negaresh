import os
import json
import pandas as pd
from vllm import LLM, SamplingParams
from tqdm import tqdm
from difflib import SequenceMatcher

# ---------------- Config ---------------- #
TEST_FILE = "./frameworks/LLaMA-Factory/data/test.json"
RESULT_CSV = "benchmark_finetune_results.csv"
SUMMARY_FILE = "benchmark_finetune_summary.txt"

BASE_MODEL = "./frameworks/LLaMA-Factory/merged"
MAX_NEW_TOKENS = 8192
BATCH_SIZE = 8
NUM_SAMPLES = 2000
RANDOM_STATE = 42
MAX_INSTRUCTION_LENGTH = 4096

# ---------------- Prompt Formatter ---------------- #
def format_prompt(instruction: str) -> str:
    formatted = (
        f"<start_of_turn>user\n{instruction}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )
    return formatted[:4096]

# ---------------- Load Test Data ---------------- #
with open(TEST_FILE, "r", encoding="utf-8") as f:
    test_data = json.load(f)

df = pd.DataFrame(test_data)
df = df[df["instruction"].str.len() <= MAX_INSTRUCTION_LENGTH].reset_index(drop=True)
df = df.sample(n=min(NUM_SAMPLES, len(df)), random_state=RANDOM_STATE).reset_index(drop=True)

# Resume if result file exists
if os.path.exists(RESULT_CSV):
    done_df = pd.read_csv(RESULT_CSV)
    done_idx = set(done_df["index"].tolist())
else:
    done_idx = set()

# ---------------- Initialize vLLM ---------------- #
llm = LLM(model=BASE_MODEL)

sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=MAX_NEW_TOKENS
)

# ---------------- Inference ---------------- #
total_samples = len(df)
pbar = tqdm(total=total_samples, desc="Benchmarking", unit="sample")

for start in range(0, total_samples, BATCH_SIZE):
    batch = df.iloc[start:start + BATCH_SIZE]
    batch_prompts = [format_prompt(inst) for inst in batch["instruction"]]

    outputs = llm.generate(batch_prompts, sampling_params)

    batch_results = []
    for i, output in enumerate(outputs):
        idx = start + i
        if idx in done_idx:
            pbar.update(1)
            continue

        pred_text = output.outputs[0].text if output.outputs else ""
        gold_text = batch.iloc[i]["output"]
        score = SequenceMatcher(None, gold_text, pred_text).ratio()

        batch_results.append({
            "index": idx,
            "expected": gold_text,
            "predicted": pred_text,
            "score": score
        })

        pbar.update(1)

    # Save batch immediately
    if batch_results:
        pd.DataFrame(batch_results).to_csv(
            RESULT_CSV,
            mode="a",
            index=False,
            header=not os.path.exists(RESULT_CSV),
            encoding="utf-8"
        )
    # Print progress
    done_so_far = min(start + BATCH_SIZE, total_samples)
    remaining = total_samples - done_so_far
    print(f"Batch finished. {remaining} samples remaining.")

pbar.close()

# ---------------- Summary ---------------- #
df_res = pd.read_csv(RESULT_CSV)
avg_score = df_res["score"].mean()
summary_text = f"Total samples: {len(df_res)}\nAverage similarity score: {avg_score:.4f}"
with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
    f.write(summary_text)

print("✅ Benchmark finished.")
print(summary_text)
