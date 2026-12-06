# VisionInspect AI — Phase 2: Manual Ground Truth

This document records manual visual ground truth for all 5 real-image samples. Components are labeled `PRESENT` or `ABSENT` **only** where visual inspection of the real photograph provides clear, unambiguous evidence. All occluded (`0` px in CAD mask), tiny edge-sliver, or shadow-obscured components are labeled `UNVERIFIABLE` and excluded from binary present/absent accuracy metrics.

---

## 1. TestCase1 Ground Truth (32 Components × 4 Real Images)

### Evaluable Components (12 per sample)
| Stencil | Component Name | `BG_00.png` | `BG_00_TestImage.png` | `BG_00_TestImage2.png` | `BG_00_TestImage3.png` | Visual Notes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 2 | `box` | `PRESENT` | `PRESENT` | `PRESENT` | `PRESENT` | Main metal enclosure |
| 6 | `large_washer_5` | `PRESENT` | `PRESENT` | `PRESENT` | `PRESENT` | Bottom-right front washer |
| 7 | `large_washer_4` | `PRESENT` | `PRESENT` | `PRESENT` | `PRESENT` | Bottom-left front washer |
| 8 | `large_washer_3` | `PRESENT` | `PRESENT` | `PRESENT` | `PRESENT` | Center front washer |
| 9 | `large_washer_2` | `PRESENT` | `PRESENT` | `PRESENT` | `PRESENT` | Top-left front washer |
| 10 | `large_washer_1` | `PRESENT` | `ABSENT` | `PRESENT` | `PRESENT` | Top-right front washer (missing in `TestImage`) |
| 22 | `hex nut style 1 gradeab_iso-7_BRep_1.019` | `PRESENT` | `PRESENT` | `PRESENT` | `PRESENT` | Bottom-right front bolt/nut |
| 23 | `hex nut style 1 gradeab_iso-7_BRep_1.020` | `PRESENT` | `PRESENT` | `PRESENT` | `PRESENT` | Center front bolt/nut |
| 24 | `hex nut style 1 gradeab_iso-7_BRep_1.021` | `PRESENT` | `ABSENT` | `PRESENT` | `PRESENT` | Top-right front bolt/nut (missing in `TestImage`) |
| 25 | `hex nut style 1 gradeab_iso-7_BRep_1.017` | `PRESENT` | `PRESENT` | `PRESENT` | `PRESENT` | Top-left front bolt/nut |
| 26 | `hex nut style 1 gradeab_iso-7_BRep_1.018` | `PRESENT` | `PRESENT` | `PRESENT` | `PRESENT` | Bottom-left front bolt/nut |
| 32 | `hex nut style 1 gradeab_iso-7_BRep_1.028` | `PRESENT` | `PRESENT` | `PRESENT` | `PRESENT` | Inner-right protruding bolt/nut |

### Unverifiable Components (20 per sample)
- Stencils `1, 3, 4, 5, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 27, 28, 29, 30, 31`: labeled `UNVERIFIABLE` across all 4 TestCase1 samples (`0` px occluded in CAD view, `<150` px slivers, or obscured behind the front plate / dark box interior).

---

## 2. TestCase2 Ground Truth (`BG_00.png`, 32 Components)

### Evaluable Components (8)
| Stencil | Component Name | `BG_00.png` | Visual Notes |
| :---: | :--- | :---: | :--- |
| 2 | `Side cover-1` | `PRESENT` | Rectangular side cover plate |
| 15 | `Bolts_M10_5` | `PRESENT` | Bottom-left protruding edge bolt |
| 19 | `Bolts_M10_1` | `PRESENT` | Top-left protruding edge bolt |
| 28 | `Bolts_M8_4` | `PRESENT` | Bottom-left side-cover bolt (installed) |
| 29 | `Bolts_M8_3` | `PRESENT` | Bottom-right side-cover bolt (installed) |
| 30 | `Bolts_M8_2` | `ABSENT` | Top-left side-cover bolt (empty circular hole) |
| 31 | `Bolts_M8_1` | `ABSENT` | Top-right side-cover bolt (empty circular hole) |
| 32 | `Box` | `PRESENT` | Main metal enclosure |

### Unverifiable Components (24)
- Stencils `1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27`: labeled `UNVERIFIABLE` (`0` px occluded in CAD view or tiny edge slivers behind the box/cover).
