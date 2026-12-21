
from pathlib import Path
import shutil

# ============================================================
# 1. PROJECT DIRECTORY
# ============================================================

BASE_DIR = Path(r"C:\Users\a\Downloads\Na Project")

if not BASE_DIR.exists():
    raise FileNotFoundError(f"Project folder not found: {BASE_DIR}")

# ============================================================
# 2. CREATE NEW PROJECT STRUCTURE
# ============================================================

FOLDERS = [
    "01_Raw_Data",
    "02_Processed_Data",
    "03_Notebooks",
    "04_Models",
    "05_Results",
    "06_Reports",
    "07_Documentation",
    "08_Emotion_Labels_Audit",
    "09_Archive",
    "09_Archive/Old_Notebooks",
    "09_Archive/Old_Reports",
    "09_Archive/Old_Scripts",
]

for folder in FOLDERS:
    (BASE_DIR / folder).mkdir(parents=True, exist_ok=True)

print("Project folders created successfully.")

# ============================================================
# 3. SAFE COPY FUNCTION
# ============================================================

def safe_copy(filename, destination_folder):

    source = BASE_DIR / filename
    destination_dir = BASE_DIR / destination_folder

    if not source.exists():
        print(f"[NOT FOUND] {filename}")
        return

    destination = destination_dir / filename

    if destination.exists():
        print(f"[SKIPPED - ALREADY EXISTS] {filename}")
        return

    shutil.copy2(source, destination)

    print(f"[COPIED] {filename} -> {destination_folder}")

# ============================================================
# 4. RAW DATA
# ============================================================

raw_files = [
    "v0.csv",
    "v1.csv",
]

for filename in raw_files:
    safe_copy(filename, "01_Raw_Data")

# ============================================================
# 5. PROCESSED DATA
# ============================================================

processed_files = [
    "dux_5s_windows_exploratory.tsv",
]

for filename in processed_files:
    safe_copy(filename, "02_Processed_Data")

# ============================================================
# 6. NOTEBOOKS
# ============================================================

notebook_files = [
    "DUX_Confusion_VSCode_Notebook.ipynb",
    "XBoost Model.ipynb",
    "DUX_Confusion_Visual_Only.ipynb",
]

for filename in notebook_files:
    safe_copy(filename, "03_Notebooks")

# ============================================================
# 7. OLD NOTEBOOKS - ARCHIVE
# ============================================================

archive_notebooks = [
    "Untitled23.ipynb",
]

for filename in archive_notebooks:
    safe_copy(filename, "09_Archive/Old_Notebooks")

# ============================================================
# 8. HTML REPORTS
# ============================================================

html_files = [
    "DUX_Confusion_Visual_Only.html",
]

for filename in html_files:
    safe_copy(filename, "06_Reports")

# ============================================================
# 9. OLD SCRIPTS
# ============================================================

old_scripts = [
    "Pasted text(2).txt",
    "Pasted text(3).txt",
]

for filename in old_scripts:
    safe_copy(filename, "09_Archive/Old_Scripts")

# ============================================================
# 10. CREATE EMOTION AUDIT SCRIPT
# ============================================================

audit_script = BASE_DIR / "emotion_labels_audit.py"

if not audit_script.exists():

    audit_code = r'''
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
'''

    audit_script.write_text(audit_code.strip() + "\n", encoding="utf-8")
    print("[CREATED] emotion_labels_audit.py")

else:
    print("[EXISTS] emotion_labels_audit.py - original file preserved")

# ============================================================
# 11. CREATE README
# ============================================================

readme = BASE_DIR / "README.md"

if not readme.exists():

    readme.write_text(
        """# DUX Confusion Detection Research Project

## Project objective
Investigate confusion detection using mouse and keyboard behavioural data.

## Folder structure
- 01_Raw_Data: Original datasets
- 02_Processed_Data: Processed datasets
- 03_Notebooks: Research notebooks
- 04_Models: Saved models
- 05_Results: Experimental results
- 06_Reports: HTML and visual reports
- 07_Documentation: Research documentation
- 08_Emotion_Labels_Audit: Emotion label analysis
- 09_Archive: Older experiments and scripts

## Important
Original files are preserved in the project root.
The organization script copies files; it does not delete originals.

## Emotion label audit
Run:
python emotion_labels_audit.py
""",
        encoding="utf-8"
    )

    print("[CREATED] README.md")

# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("PROJECT ORGANIZATION COMPLETED")
print("=" * 65)

print("Project location:", BASE_DIR)
print("Original files have NOT been deleted or moved.")
print("Review copied files before removing any originals.")





from pathlib import Path
import hashlib
import shutil

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "09_Archive" / "Original_Root_Files"

# الملفات التي نعرف أن لها نسخاً منظمة
FILES = {
    "v0.csv": "01_Raw_Data",
    "v1.csv": "01_Raw_Data",
    "dux_5s_windows_exploratory.tsv": "02_Processed_Data",
    "DUX_Confusion_VSCode_Notebook.ipynb": "03_Notebooks",
    "XBoost Model.ipynb": "03_Notebooks",
    "DUX_Confusion_Visual_Only.ipynb": "03_Notebooks",
    "Untitled23.ipynb": "09_Archive/Old_Notebooks",
    "DUX_Confusion_Visual_Only.html": "06_Reports",
}

def file_hash(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()

print("=" * 60)
print("SAFE DUPLICATE CLEANUP")
print("=" * 60)

for filename, folder in FILES.items():
    original = ROOT / filename
    organized = ROOT / folder / filename

    if not original.exists():
        print(f"[SKIP] Root copy not found: {filename}")
        continue

    if not organized.exists():
        print(f"[KEEP] Organized copy not found: {filename}")
        continue

    if file_hash(original) == file_hash(organized):
        original.unlink()
        print(f"[REMOVED DUPLICATE] {filename}")
    else:
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        backup = ARCHIVE / filename

        if backup.exists():
            backup = ARCHIVE / f"{original.stem}_root_original{original.suffix}"

        shutil.move(str(original), str(backup))
        print(f"[PRESERVED DIFFERENT ORIGINAL] {backup.name}")

print("\n" + "=" * 60)
print("CLEANUP FINISHED")
print("No organized copy was deleted.")
print("The rf_final folder was not touched.")
print("=" * 60)



# ============================================================
# 13. ORGANIZE RANDOM FOREST MODEL AND RESULTS
# ============================================================

print("\nORGANIZING RF_FINAL FILES...")

MODEL_DIR = BASE_DIR / "04_Models"
RESULTS_DIR = BASE_DIR / "05_Results" / "RF_Final"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# rf_final may be in the project root or inside the archive
rf_candidates = [
    BASE_DIR / "rf_final",
    BASE_DIR / "09_Archive" / "rf_final",
]

rf_source = next(
    (folder for folder in rf_candidates if folder.is_dir()),
    None
)

if rf_source is None:
    print("[INFO] No rf_final source folder found.")
else:
    print(f"[FOUND] {rf_source}")

    for file in rf_source.iterdir():

        if not file.is_file():
            print(f"[SKIPPED - SUBFOLDER] {file.name}")
            continue

        if file.name == "rf_final_model.joblib":
            destination = MODEL_DIR / file.name
        else:
            destination = RESULTS_DIR / file.name

        if destination.exists():
            print(f"[SKIPPED - DESTINATION EXISTS] {file.name}")
            continue

        shutil.move(str(file), str(destination))
        print(f"[MOVED] {file.name} -> {destination.parent}")

    # Remove the source folder only if it is completely empty
    if not any(rf_source.iterdir()):
        rf_source.rmdir()
        print("[REMOVED EMPTY FOLDER] rf_final")


# ============================================================
# 14. CREATE DOCUMENTATION FILES IF MISSING
# ============================================================

print("\nCHECKING DOCUMENTATION FILES...")

DOCS_DIR = BASE_DIR / "07_Documentation"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

documents = {
    "Data_Quality_Audit.md":
        "# Data Quality Audit\n\nDocumentation of dataset quality checks.\n",

    "Research_Methodology.md":
        "# Research Methodology\n\nResearch methodology and data processing steps.\n",

    "Model_Experiments.md":
        "# Model Experiments\n\nDocumentation of model experiments and evaluation.\n",
}

for filename, content in documents.items():

    path = DOCS_DIR / filename

    if path.exists():
        print(f"[PRESERVED] {filename}")
    else:
        path.write_text(content, encoding="utf-8")
        print(f"[CREATED] {filename}")


# ============================================================
# 15. FINAL PROJECT STRUCTURE
# ============================================================

print("\n" + "=" * 65)
print("FINAL PROJECT ORGANIZATION COMPLETED")
print("=" * 65)

print("Models folder:", MODEL_DIR)
print("Results folder:", RESULTS_DIR)
print("Documentation folder:", DOCS_DIR)
print("Existing files were preserved where destination conflicts occurred.")
