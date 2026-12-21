import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "01_Raw_Data"

FILES = ["v0.csv", "v1.csv"]

frames = []

for filename in FILES:
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    print(f"Loading {filename} ...")

    df = pd.read_csv(path, sep="\t", low_memory=False)

    if df.shape[1] <= 1:
        df = pd.read_csv(path, low_memory=False)

    df["dataset_version"] = filename.replace(".csv", "")
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

manual_cols = [
    c for c in data.columns
    if c.startswith("emotion_manual_")
]

affectiva_cols = [
    c for c in data.columns
    if c.startswith("emotion_affectiva_")
]

def analyse(columns, source):

    rows = []

    for col in columns:
        values = pd.to_numeric(data[col], errors="coerce")

        rows.append({
            "Source": source,
            "Label": col,
            "Total_Rows": len(values),
            "Non_Missing": int(values.notna().sum()),
            "Missing": int(values.isna().sum()),
            "Zero": int((values == 0).sum()),
            "Positive": int((values > 0).sum()),
            "Negative": int((values < 0).sum()),
            "Unique_Values": int(values.nunique()),
            "Minimum": values.min(),
            "Maximum": values.max(),
            "Mean": values.mean()
        })

    return pd.DataFrame(rows)

manual_report = analyse(manual_cols, "Manual")
affectiva_report = analyse(affectiva_cols, "Affectiva")

summary = pd.concat(
    [manual_report, affectiva_report],
    ignore_index=True
)

out = BASE_DIR / "08_Emotion_Labels_Audit"
out.mkdir(exist_ok=True)

summary.to_csv(out / "emotion_label_summary.csv", index=False)

version_rows = []

for version, group in data.groupby("dataset_version"):

    for col in manual_cols + affectiva_cols:
        values = pd.to_numeric(group[col], errors="coerce")

        version_rows.append({
            "Version": version,
            "Label": col,
            "Rows": len(group),
            "Non_Missing": int(values.notna().sum()),
            "Zero": int((values == 0).sum()),
            "Positive": int((values > 0).sum()),
            "Missing": int(values.isna().sum())
        })

pd.DataFrame(version_rows).to_csv(
    out / "emotion_labels_by_version.csv",
    index=False
)

session_rows = []

for col in manual_cols:
    temp = data[["session", col]].copy()
    temp[col] = pd.to_numeric(temp[col], errors="coerce")

    for session, group in temp.groupby("session"):
        values = group[col]

        session_rows.append({
            "Label": col,
            "Session": session,
            "Positive": int((values > 0).sum()),
            "Zero": int((values == 0).sum()),
            "Missing": int(values.isna().sum())
        })

pd.DataFrame(session_rows).to_csv(
    out / "manual_labels_by_session.csv",
    index=False
)

affectiva_report.to_csv(
    out / "affectiva_value_summary.csv",
    index=False
)

print("\nAUDIT COMPLETED")
print(summary.to_string(index=False))
print(f"\nReports saved to: {out}")

