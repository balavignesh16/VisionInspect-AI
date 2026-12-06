# VisionInspect AI — Phase 2.1: Evaluation & Regression Comparison

This report compares Phase 2 ([evaluation_summary.json](file:///D:/VisionInspect-AI/outputs/phase2/evaluation_summary.json)) and Phase 2.1 ([phase2_1/evaluation_summary.json](file:///D:/VisionInspect-AI/outputs/phase2_1/evaluation_summary.json)) against the unchanged ground truth in [GROUND_TRUTH.md](file:///D:/VisionInspect-AI/docs/GROUND_TRUTH.md).

---

## 1. Evaluation Methodology Audit

`compute_classification_metrics()` in [evaluation.py](file:///D:/VisionInspect-AI/src/evaluation.py) now explicitly separates:
- **Selective Precision / Recall / F1**: Computed strictly among decided (`PRESENT` / `ABSENT`) predictions (`TP / (TP + FP)`, `TP / (TP + FN)`).
- **Coverage**: `decided_count / evaluable_gt_count`.
- **All-GT Recall & Accuracy**: `TP / gt_present_count` and `(TP + TN) / evaluable_gt_count`, where `UNCERTAIN` predictions are **never** counted as successful detections.
- **Category Sample Sizes**: Reported explicitly (`gt_present_count`, `gt_absent_count`, `evaluable_gt_count`).

---

## 2. Phase 2 vs. Phase 2.1 Comparison

### Overall Metrics (56 Evaluable GT Components: 52 `PRESENT`, 4 `ABSENT`)
| Metric | Phase 2 | Phase 2.1 | Delta |
| :--- | :---: | :---: | :---: |
| Coverage (`decided / 56`) | 83.93% (`47/56`) | **89.29% (`50/56`)** | **+5.36%** |
| `TP / FP / TN / FN` | `34 / 0 / 3 / 10` | **`38 / 0 / 3 / 9`** | **+4 TP, -1 FN** |
| Uncertain Predictions | 9 | **6** | **-3** |
| Selective Precision | 1.0000 | **1.0000** | 0.0000 |
| Selective Recall | 0.7727 | **0.8085** | **+0.0358** |
| Selective F1 | 0.8718 | **0.8941** | **+0.0223** |
| All-GT Recall (`TP / 52`) | 0.6538 | **0.7308** | **+0.0770** |
| All-GT Accuracy (`(TP+TN) / 56`) | 0.6607 | **0.7321** | **+0.0714** |

### Washer Category (`20` Evaluable GT: `19 PRESENT`, `1 ABSENT`)
| Metric | Phase 2 | Phase 2.1 | Delta |
| :--- | :---: | :---: | :---: |
| Washer Coverage | 65.00% (`13/20`) | **80.00% (`16/20`)** | **+15.00%** |
| `TP / FP / TN / FN` | `2 / 0 / 1 / 10` | **`6 / 0 / 1 / 9`** | **+4 TP, -1 FN** |
| Washer Selective Precision | 1.0000 | **1.0000** | 0.0000 |
| Washer Selective Recall | 0.1667 | **0.4000** | **+0.2333** |
| Washer Selective F1 | 0.2857 | **0.5714** | **+0.2857** |
| Washer All-GT Recall (`TP / 19`) | 0.1053 | **0.3158** | **+0.2105** |

### Non-Washer Categories (Zero Regression)
- **`BOLT`** (`n=6`, `4 PRESENT, 2 ABSENT`): `Selective P=1.000, R=1.000, F1=1.000`, `Coverage=66.67%` (`TP=3, TN=1, FP=0, FN=0, UNC=2`) — identical to Phase 2.
- **`NUT`** (`n=24`, `23 PRESENT, 1 ABSENT`): `Selective P=1.000, R=1.000, F1=1.000`, `Coverage=100.00%` (`TP=23, TN=1, FP=0, FN=0`) — identical to Phase 2.
- **`PLATE`** (`n=6`, `6 PRESENT, 0 ABSENT`): `Selective P=1.000, R=1.000, F1=1.000`, `Coverage=100.00%` (`TP=6, FP=0, FN=0`) — identical to Phase 2.

---

## 3. Remaining Limitations
- `9` washer false negatives remain (`large_washer_5` across all 4 samples, `large_washer_2` & `large_washer_3` in `BG_00_TestImage` / `TestImage3`, and `large_washer_1` in `BG_00_TestImage2` where alpha compositing overlapped the top-right bolt).
- In `BG_00_TestImage.png` and `BG_00_TestImage3.png`, global registration fell back to `ecc_affine`, leaving ~8–12 px residual corner perspective offset that shifts the thin `5-px` outer boundary band slightly off thin crescent washers (`6, 8, 9`).
