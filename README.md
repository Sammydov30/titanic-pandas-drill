# Titanic Drill

Pandas practice on the classic Titanic dataset: first-look EDA, groupby,
missing-value handling, and a derived column.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python titanic_analysis.py
```

The dataset `titanic.csv` (891 passengers) is committed in this folder, so
no download is needed. The script reads it with `pd.read_csv`, then:

- **First look** — `head()`, `info()`, `describe()`, missing-value counts
- **Survival rate per passenger class** — `groupby`
- **Fill missing ages** with the median
- **Add an `is_child` column** (age < 12)

It writes the cleaned result to `titanic_clean.csv` (git-ignored — rerun to
regenerate).
