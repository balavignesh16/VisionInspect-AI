# VisionInspect AI — Phase 2: Evaluation Report

This report presents the quantitative evaluation of Phase 2 (`src/evaluation.py`) against the manually documented ground truth in [GROUND_TRUTH.md](file:///D:/VisionInspect-AI/docs/GROUND_TRUTH.md). All `UNVERIFIABLE` components are excluded from binary `PRESENT`/`ABSENT` accuracy metrics. All numbers are sourced from [evaluation_summary.json](file:///D:/VisionInspect-AI/outputs/phase2/evaluation_summary.json).

---

## 1. Overall Metrics (All 5 Real-Image Samples)

| Metric | Value |
| :--- | :---: |
| Evaluable Ground-Truth Components | **56** |
| Decided (`PRESENT` or `ABSENT`) | **47** |
| Uncertain / Other | **9** |
| Evaluable Coverage | **83.93%** |
| Confusion Matrix (`TP / FP / TN / FN`) | **34 / 0 / 3 / 10** |
| Precision | **1.0000** |
| Recall | **0.7727** |
| F1 Score | **0.8718** |

---

## 2. Per-Category Performance

| Category | Evaluable GT | Decided | Uncertain | Coverage | TP | FP | TN | FN | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BOLT` | 6 | 4 | 2 | 66.67% | 3 | 0 | 1 | 0 | **1.0000** | **1.0000** | **1.0000** |
| `NUT` | 24 | 24 | 0 | 100.00% | 23 | 0 | 1 | 0 | **1.0000** | **1.0000** | **1.0000** |
| `PLATE` | 6 | 6 | 0 | 100.00% | 6 | 0 | 0 | 0 | **1.0000** | **1.0000** | **1.0000** |
| `WASHER` | 20 | 13 | 7 | 65.00% | 2 | 0 | 1 | 10 | **1.0000** | **0.1667** | **0.2857** |

---

## 3. Per-Sample Performance

| Case | Sample | Evaluable | Decided | Uncertain | TP | FP | TN | FN | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TestCase1 | `BG_00.png` | 12 | 10 | 2 | 8 | 0 | 0 | 2 | 1.0000 | 0.8000 | 0.8889 |
| TestCase1 | `BG_00_TestImage.png` | 12 | 11 | 1 | 6 | 0 | 2 | 3 | 1.0000 | 0.6667 | 0.8000 |
| TestCase1 | `BG_00_TestImage2.png` | 12 | 9 | 3 | 7 | 0 | 0 | 2 | 1.0000 | 0.7778 | 0.8750 |
| TestCase1 | `BG_00_TestImage3.png` | 12 | 11 | 1 | 8 | 0 | 0 | 3 | 1.0000 | 0.7273 | 0.8421 |
| TestCase2 | `BG_00.png` | 8 | 6 | 2 | 5 | 0 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 |

---

## 4. Key Observations, Remaining FPs & FNs, and Limitations

1. **Zero False Positives (`FP = 0`)**: Across all 56 evaluable components, Phase 2 never falsely reported a missing component as `PRESENT`. Both `large_washer_1` + `hex nut...021` in `TestCase1/BG_00_TestImage.png` and `Bolts_M8_1` (`31`) in `TestCase2/BG_00.png` were correctly detected as `ABSENT` (`TN = 3`), while `Bolts_M8_2` (`30`) was conservatively flagged `UNCERTAIN`.
2. **`BOLT`, `NUT`, and `PLATE` = 1.00 F1**: Isolating the primary connected component and adding inner-core vs. outer-rim structural evidence resolved the `TestCase2` multi-fragment issue (`29: Bolts_M8_3` improved from `0.57` to `0.69`, `31: Bolts_M8_1` empty hole dropped to `0.28 ABSENT`).
3. **Remaining False Negatives (`FN = 10`, all `WASHER`)**: All 10 false negatives occur on `TestCase1` large washers (`large_washer_2..5`), which are thin gray metallic rings resting directly on a gray metallic box face, producing low contrast and sparse edge recall (`0.24–0.49`).
4. **Remaining `UNCERTAIN` Cases (`9`)**: `TestCase2` `28: Bolts_M8_4` (`0.51`, just below `0.52` threshold) and `30: Bolts_M8_2` (`0.51`), plus 7 `WASHER` observations in `TestCase1`.
