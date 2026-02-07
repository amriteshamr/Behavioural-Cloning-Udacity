import pandas as pd
import os

# Path to your original driving log
csv_path = r"data\driving_log.csv"

# Load the CSV (no header)
df = pd.read_csv(csv_path, header=None)

# New folder where IMG exists
NEW_IMG_PATH = r"data\IMG"

def fix_path(old_path):
    old_path = str(old_path).strip()
    filename = os.path.basename(old_path)
    return os.path.join(NEW_IMG_PATH, filename)

# Apply to center, left, right image columns
df[0] = df[0].apply(fix_path)
df[1] = df[1].apply(fix_path)
df[2] = df[2].apply(fix_path)

# Save back
df.to_csv(r"data\driving_log_fixed.csv", header=False, index=False)

print("✔ All paths updated. New file: data/driving_log_fixed.csv")
