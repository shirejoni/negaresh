import pandas as pd
import json

def preprocess_csvs(base_dir, dest_dir, filenames, output_filename):
    all_data = []

    for filename in filenames:
        df = pd.read_csv(f"{base_dir}/{filename}")
        for _, row in df.iterrows():
            if pd.isna(row["normalized"]) or pd.isna(row["wrong"]):
                continue  # skip empty rows
            instruction_prompt = (
                "You are an expert Farsi copy editor. Your task is to correct and normalize the "
                "given Farsi text based on a strict set of rules. Your response must contain *only* "
                "the normalized Farsi text and nothing else.\n\n"
                "**Rules:**\n"
                "1. Convert all numerals to Farsi numerals (e.g., 123 becomes ۱۲۳).\n"
                "2. Correct all spacing issues, including the use of 'نیم فاصله' (zero-width non-joiner) "
                "where appropriate (e.g., between a word and the plural sign 'ها').\n"
                "3. Ensure there is a single space after all punctuation marks such as periods (.), "
                "commas (،), and semicolons (;).\n"
                "4. Replace Arabic characters with their Farsi equivalents (e.g., ي becomes ی).\n\n"
                "**Text to Normalize:**\n"
                f"{row['wrong']}"
            )

            conversation = {
                "instruction": instruction_prompt,
                "input": "",
                "output": row["normalized"].strip(),
            }
            all_data.append(conversation)

    with open(f"{dest_dir}/{output_filename}", "w", encoding="utf-8") as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)
    print(f"Conversion complete. Saved to {dest_dir}/{output_filename}")


# Merge train.csv and eval.csv into one file
preprocess_csvs(
    "./datasets/ensani/dist",
    "./frameworks/LLaMA-Factory/data",
    ["train.csv", "eval.csv"],
    "train_eval_merged.json"
)

# Convert test.csv separately
preprocess_csvs(
    "./datasets/ensani/dist",
    "./frameworks/LLaMA-Factory/data",
    ["test.csv"],
    "test.json"
)
