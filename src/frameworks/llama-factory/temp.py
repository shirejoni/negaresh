import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from difflib import SequenceMatcher

import pandas as pd
from tqdm import tqdm
from rapidfuzz import fuzz

# Load CSV files
MAX_NEW_TOKENS = 8192
BATCH_SIZE = 8
NUM_SAMPLES = 2000
RANDOM_STATE = 42
MAX_INSTRUCTION_LENGTH = 4096

# Threshold for similarity (0.0 to 1.0, 1.0 = exact match)
SIMILARITY_THRESHOLD = 0.9

# Prepare list for merged results
merged_rows = []

SIMILARITY_THRESHOLD = 90  # RapidFuzz returns 0-100

# ---------------- Load Test Data ---------------- #
with open("./frameworks/LLaMA-Factory/data/test.json", "r", encoding="utf-8") as f:
    test_data = json.load(f)

df = pd.DataFrame(test_data)
df = df[df["instruction"].str.len() <= MAX_INSTRUCTION_LENGTH].reset_index(drop=True)
df = df.sample(n=min(NUM_SAMPLES, len(df)), random_state=RANDOM_STATE).reset_index(drop=True)



# Create merged DataFrame
df.to_csv("merged_similarity_parallel.csv", index=True)

