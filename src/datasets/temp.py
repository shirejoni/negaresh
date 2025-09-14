import pandas as pd

df = pd.read_csv("./datasets/ensani/wrong.csv")  # replace with your CSV file path

# Calculate length of each row in "wrong" column
df["len"] = df["wrong"].astype(str).str.len()

# Maximum length
max_len = df["len"].max()
print("Maximum length:", max_len)

# Count rows above 4096
above_4096 = (df["len"] > 4096).sum()
below_4096 = (df["len"] <= 4096).sum()

print("Rows longer than 4096:", above_4096)
print("Rows 4096 or shorter:", below_4096)
