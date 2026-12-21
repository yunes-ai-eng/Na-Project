import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "01_Raw_Data"
OUT = ROOT / "08_Emotion_Labels_Audit"

label = "emotion_manual_Confusion"
all_results = []

for version in ["v0", "v1"]:
    path = RAW / f"{version}.csv"

    print(f"\nReading {version}...")
    df = pd.read_csv(path, sep="\t")

    original_rows = len(df)
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    df[label] = pd.to_numeric(df[label], errors="coerce")

    grouped = df.groupby("session", dropna=False)[label]

    report = grouped.agg(
        Total_Rows="size",
        Non_Missing="count",
        Positive=lambda x: (x > 0).sum(),
        Zero=lambda x: (x == 0).sum(),
        Negative=lambda x: (x < 0).sum()
    ).reset_index()

    report.insert(0, "Version", version)
    report["Missing"] = report["Total_Rows"] - report["Non_Missing"]
    report["Positive_Rate_%"] = (
        100 * report["Positive"] / report["Total_Rows"]
    ).round(4)

    report["Original_Rows"] = original_rows
    report["Duplicates_Removed"] = duplicates

    all_results.append(report)

    print(
        f"{version}: {original_rows:,} original rows, "
        f"{len(df):,} after deduplication, "
        f"{duplicates:,} duplicates removed."
    )

final = pd.concat(all_results, ignore_index=True)

final = final.sort_values(
    ["Version", "Positive"],
    ascending=[True, False]
)

output = OUT / "confusion_by_version_session.csv"
final.to_csv(output, index=False)

summary = final.groupby("Version").agg(
    Sessions=("session", "nunique"),
    Total_Rows=("Total_Rows", "sum"),
    Positive=("Positive", "sum"),
    Zero=("Zero", "sum"),
    Missing=("Missing", "sum")
).reset_index()

summary["Positive_Rate_%"] = (
    100 * summary["Positive"] / summary["Total_Rows"]
).round(4)

summary.to_csv(OUT / "confusion_version_summary.csv", index=False)

print("\nSESSION-LEVEL RESULTS:")
print(final.to_string(index=False))

print("\nVERSION SUMMARY:")
print(summary.to_string(index=False))

print(f"\nReports saved in: {OUT}")
