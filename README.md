# DUX Confusion Detection Research Project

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



## Data Quality Audit – Duplicate Records

An exact duplicate-record audit was conducted on the raw DUX datasets.

- **v0:** 146,119 rows; no exact duplicate records detected.
- **v1:** 590,738 original rows; 5 exact duplicate records removed, leaving 590,733 rows.
- The five duplicate groups consisted of identical MouseMovement records.
- Four duplicate groups had `emotion_manual_Confusion = 0`.
- One duplicate group in Session 14 had `emotion_manual_Confusion = 33`.

Only exact duplicates across all columns were removed. The original raw files were preserved.

After deduplication, the combined dataset contained 736,852 rows, including 42,384 rows with a positive `emotion_manual_Confusion` value.

### Confusion Label Distribution

After removing exact duplicates:

| Dataset | Sessions | Total Rows | Positive Confusion | Zero | Positive Rate |
|---|---:|---:|---:|---:|---:|
| v0 | 10 | 146,119 | 4,202 | 141,917 | 2.8757% |
| v1 | 36 | 590,733 | 38,182 | 552,551 | 6.4635% |
| **Total** | **46** | **736,852** | **42,384** | **694,468** | **5.7521%** |

**Important observation:** The positive Confusion rate differs between v0 and v1. This difference requires further investigation and should not be attributed to a specific cause without additional evidence.

### Session Identification

Session numbers must be interpreted together with their dataset version. For example, `v0__7` and `v1__7` must be treated as separate session identifiers unless their identity is independently established.

### Audit Status

- Raw datasets preserved.
- Exact duplicates identified and documented.
- Session-level Confusion audit generated.
- Window-level label assignment still requires verification.
