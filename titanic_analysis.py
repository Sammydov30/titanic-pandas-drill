"""
Titanic dataset exercise.

Run with the project venv:
    cd /Users/mac/Documents/data-science-course
    source .venv/bin/activate
    python titanic/titanic_analysis.py

Tasks:
  - "HIDIV" first look: .Head() / .Info() / .DescrIbe() + missing-Value check
  - Survival rate per passenger class (groupby)
  - Fill missing ages with the median
  - Create an is_child column (age < 12)
"""

from pathlib import Path
import pandas as pd

# Load the CSV sitting next to this script, so it works from any directory.
CSV_PATH = Path(__file__).with_name("titanic.csv")
df = pd.read_csv(CSV_PATH)


def banner(text):
    print("\n" + "=" * 60)
    print(text)
    print("=" * 60)


# ----------------------------------------------------------------------
# 1. "HIDIV" — the standard first look at any new dataset
#    H = head, I = info, D = describe, (I)snull, (V)alue of shape
# ----------------------------------------------------------------------
banner("HEAD  (first 5 rows)")
print(df.head())

banner("INFO  (columns, dtypes, non-null counts)")
df.info()

banner("DESCRIBE  (summary stats for numeric columns)")
print(df.describe())

banner("SHAPE / MISSING VALUES per column")
print("shape:", df.shape)
print(df.isnull().sum())


# ----------------------------------------------------------------------
# 2. Survival rate per passenger class (groupby)
#    Survived is 0/1, so the mean == proportion that survived.
# ----------------------------------------------------------------------
banner("SURVIVAL RATE PER PASSENGER CLASS")
survival_by_class = df.groupby("Pclass")["Survived"].mean()
print(survival_by_class)
# Same thing, formatted as a percentage for readability:
print("\nAs percentages:")
print((survival_by_class * 100).round(1).astype(str) + " %")


# ----------------------------------------------------------------------
# 3. Fill missing ages with the median age
# ----------------------------------------------------------------------
banner("FILL MISSING AGES WITH THE MEDIAN")
missing_before = df["Age"].isnull().sum()
median_age = df["Age"].median()
# Assign back explicitly (avoids the inplace / chained-assignment pitfalls
# that pandas 3.x warns about).
df["Age"] = df["Age"].fillna(median_age)
missing_after = df["Age"].isnull().sum()
print(f"median age used : {median_age}")
print(f"missing before  : {missing_before}")
print(f"missing after   : {missing_after}")


# ----------------------------------------------------------------------
# 4. Create an is_child column (age < 12)
# ----------------------------------------------------------------------
banner("CREATE is_child COLUMN (Age < 12)")
df["is_child"] = df["Age"] < 12
print(df[["Name", "Age", "is_child"]].head(10))
print(f"\nnumber of children (< 12): {df['is_child'].sum()}")
print("\nSurvival rate: children vs adults")
print(df.groupby("is_child")["Survived"].mean())


# ----------------------------------------------------------------------
# Save the cleaned/enriched dataset next to the script.
# ----------------------------------------------------------------------
out_path = CSV_PATH.with_name("titanic_clean.csv")
df.to_csv(out_path, index=False)
banner(f"Saved cleaned dataset -> {out_path.name}")
