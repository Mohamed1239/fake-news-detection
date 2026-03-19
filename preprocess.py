import pandas as pd

def load_and_preprocess_data():
    # Load datasets
    true_df = pd.read_csv("True.csv")
    fake_df = pd.read_csv("Fake.csv")

    # Assign correct labels (Real = 1, Fake = 0)
    true_df["label"] = 1  # Real News = 1
    fake_df["label"] = 0  # Fake News = 0

    # Keep only necessary columns
    true_df = true_df[["title", "text", "label"]]
    fake_df = fake_df[["title", "text", "label"]]

    # Combine datasets & shuffle
    df = pd.concat([true_df, fake_df], axis=0).sample(frac=1, random_state=42).reset_index(drop=True)

    # Save processed dataset
    df.to_csv("combined.csv", index=False)

    print("✅ Data Preprocessing Completed. Saved as 'combined.csv'.")
    return df

if __name__ == "__main__":
    load_and_preprocess_data()

