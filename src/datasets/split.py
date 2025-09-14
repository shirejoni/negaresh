import pandas as pd
from datasets import Dataset, DatasetDict

df = pd.read_csv("./datasets/ensani/wrong.csv")

df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

dataset = Dataset.from_pandas(df)

split_1 = dataset.train_test_split(test_size=0.3, seed=42)
train_ds = split_1['train']
temp_ds = split_1['test']

split_2 = temp_ds.train_test_split(test_size=1/3, seed=42)
eval_ds = split_2['train']
test_ds = split_2['test']

train_ds.to_pandas().to_csv("./datasets/ensani/dist/train.csv", index=False)
eval_ds.to_pandas().to_csv("./datasets/ensani/dist/eval.csv", index=False)
test_ds.to_pandas().to_csv("./datasets/ensani/dist/test.csv", index=False)

print(f"Train: {len(train_ds)}, Eval: {len(eval_ds)}, Test: {len(test_ds)}")
