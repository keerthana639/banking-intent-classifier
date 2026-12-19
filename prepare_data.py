import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

# 1. Fetch raw dataset directly from Hugging Face
print("Downloading raw dataset...")
raw_ds = load_dataset("PolyAI/banking77", split="train")
df = raw_ds.to_pandas()

# 2. Refine: Keep 5 specific, practical banking intents and map them to readable names
target_intents = {
    11: "card_payment_not_recognised",
    16: "declined_card_payment",
    25: "exchange_rate_inquiry",
    34: "lost_or_stolen_card",
    63: "transfer_not_received"
}

if not isinstance(df, pd.DataFrame):
    df = pd.concat(df, ignore_index=True)
df = df[df["label"].isin(target_intents.keys())].copy()
df["label_name"] = df["label"].map(target_intents)

# 3. Clean: Remove missing values, exact duplicates, and short/noisy rows
df = df.dropna(subset=["text", "label_name"])
df["text"] = df["text"].str.strip()
df = df[df["text"].str.len() > 10]
df = df.drop_duplicates(subset=["text"])

# Keep only clean columns
clean_df = df[["text", "label_name"]].rename(columns={"label_name": "label"})

# 4. Split into Train (80%), Validation (10%), and Test (10%)
train_df, temp_df = train_test_split(clean_df, test_size=0.2, stratify=clean_df["label"], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["label"], random_state=42)

# 5. Save to your local folder
train_df.to_csv("train.csv", index=False)
val_df.to_csv("val.csv", index=False)
test_df.to_csv("test.csv", index=False)

print(f"Done! Created train.csv ({len(train_df)}), val.csv ({len(val_df)}), test.csv ({len(test_df)})")
