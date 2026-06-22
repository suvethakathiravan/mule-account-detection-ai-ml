import pandas as pd

df = pd.read_csv("data/cleaned_dataset.csv")

print("First 50 Columns:")
print(df.columns[:50])

print("\nLast 50 Columns:")
print(df.columns[-50:])