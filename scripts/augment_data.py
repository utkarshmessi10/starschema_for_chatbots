import pandas as pd
import numpy as np

# Load base dataset
df = pd.read_csv("data/superstore_base.csv")
df["Order Date"] = pd.to_datetime(df["Order Date"])

TARGET_ROWS = 50000
augmented_rows = []

np.random.seed(42)

while len(augmented_rows) < TARGET_ROWS:
    row = df.sample(1).iloc[0].copy()

    # Generate new unique Order ID
    row["Order ID"] = f"ORD-{np.random.randint(10000000, 99999999)}"

    # Spread order dates across years
    row["Order Date"] = row["Order Date"] + pd.to_timedelta(
        np.random.randint(1, 1500), unit="D"
    )

    # Adjust quantity realistically
    new_qty = max(1, int(row["Quantity"] + np.random.choice([-1, 0, 1, 2])))
    unit_price = row["Sales"] / row["Quantity"]

    row["Quantity"] = new_qty
    row["Sales"] = round(unit_price * new_qty, 2)

    # Recalculate profit with noise
    profit_margin = np.random.uniform(0.05, 0.30)
    row["Profit"] = round(row["Sales"] * profit_margin, 2)

    augmented_rows.append(row)

# Create final augmented DataFrame
augmented_df = pd.DataFrame(augmented_rows)

# Save augmented dataset
augmented_df.to_csv("data/superstore_augmented_50k.csv", index=False)

print("✅ Dataset successfully generated with", len(augmented_df), "interactions")