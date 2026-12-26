# Adaptive, Uncertainty-Aware FMA-UE Assessment from Wearable Sensors

![Overview: clinic-based assessment, wearable sensing, and this work](figures/overview.jpg)

## Problem statement

The Fugl-Meyer Assessment for the Upper Extremity (FMA-UE) is scored by a therapist, which takes time and limits how often it is done. Wearable-sensor models can score movements automatically, but usually need the full protocol, give no confidence estimate, and may not notice a failed sensor.

This project asks: **how few movements are enough, and how far can we trust the result?**

## Data

REHAB-120 post-stroke dataset: 222 sessions × 27 movements, each scored 0/1/2 (total 0–54). This is a 27-item subset, not the full 66-point FMA-UE. Signals come from two IMUs (12 and 13 channels) and a data glove (5 channels).

## Model architecture

![Model architecture](figures/architecture.jpg)

1. **Preprocessing:** each movement is a 150 × 30 tensor with inactive channels masked, plus 3 timing features from the raw 50 Hz recordings.
2. **Item scorer:** a 50/50 average of
   - a wavelet transformer (5-member ensemble; 4-level Daubechies 4-tap transform, 2 layers, 4 heads, d = 64), and
   - per-item histogram gradient boosting on time and FFT features,

   followed by temperature scaling.
3. **Latent ability model:** a hierarchical graded response model (one global ability, 7 domain offsets) combines item evidence into a total score, domain sub-scores, and estimates for movements not performed.
4. **Adaptive assessment:** picks the movement expected to reduce total-score variance the most, accounting for scorer errors, and stops when the posterior SD is small enough.
5. **Uncertainty:** conformal intervals for the total score, and conformal item sets for deferring unclear items to a clinician.

## What was done

- Audited the data (file integrity, inactive channels, very short recordings).
- Ran 5-fold cross-validation, 3 repeats, with separate train, validation, calibration and test sessions.
- Used two split types: severity-stratified **random**, and contiguous **block** (a sensitivity check for leakage).
- Compared against majority, duration-only, logistic regression, gradient boosting, MiniRocket, 1D CNN, GRU, patch transformer, InceptionTime and a re-implementation in the style of Zhou et al. (2025).
- Tested adaptive item selection, conformal uncertainty, signal perturbations and sensor loss.

## Key results

Mean over 3 repeats. QWK: quadratic weighted kappa per item. MAE: error of the total score in points.

| Model (all 27 movements) | QWK random / block | Total MAE random / block |
|---|---|---|
| MiniRocket | 0.880 / 0.874 | 2.90 / 2.94 |
| Gradient boosting | 0.897 / 0.893 | 2.18 / 2.18 |
| Wavelet transformer | 0.875 / 0.870 | 2.93 / 3.02 |
| Blend | 0.905 / 0.900 | 2.37 / 2.46 |
| **Blend + latent model** | **0.929 / 0.927** | **1.33 / 1.37** |

- The transformer alone does not beat gradient boosting; the gain comes from blending and latent-model fusion.
- **Shorter assessment (random split):** total MAE ≤ 3 needed 6.3 movements with adaptive selection, against 9.0 in random order.
- **Stopping at SD ≤ 2.5 (random split):** about 12.5 movements, MAE 2.05, 93% coverage for a 90% conformal interval.
- **Item sets at 90% target (random split):** the LAC variant gave 90.1% coverage with 94.8% single-score sets; the ordinal variant gave 90.5% coverage with 49.4% single-score sets.
- **Sensor loss:** QWK fell to 0.38 (upper-arm IMU) and 0.54 (glove). Treating the affected movements as not performed restored it to about 0.80 and 0.84.

## Limitations

- The dataset files used here have no patient IDs, so sessions from one patient may appear in both training and test data. Results are **not** patient-independent.
- Adaptive testing is simulated by replaying recorded sessions; it has not been run prospectively.
- Under sensor loss or heavy corruption, conformal coverage can fall far below 90% (35% with the upper-arm IMU lost).
- The sensor-loss recovery assumes the failure is detected perfectly.
- There is no external validation. This is research code, not a clinical tool.

## Repository structure

| File | Contents |
|---|---|
| `REHAB_Notebook_1.ipynb` | Data exploration and audit |
| `REHAB_Notebook_2.ipynb` | Preprocessing, baselines, model, latent model, adaptive and uncertainty experiments |
| `REHAB_Notebook_3.ipynb` | Result figures (no retraining) |
| `figures/` | README images |

## How to run

The notebooks were written for Kaggle (a GPU is needed for training).

1. Attach the [REHAB-120 dataset](https://www.kaggle.com/datasets/mahjabinoyshi/rehab-120-post-stroke-imu-kinematics-dataset).
2. Run Notebook 1, then Notebook 2, then Notebook 3, in order.
3. Each stage reads earlier outputs (`stage1_outputs`, `stage2_outputs`, …). If you start a new session, attach those outputs as inputs first.

Main libraries: NumPy, pandas, SciPy, scikit-learn, PyTorch, Matplotlib, seaborn, aeon.

## Reference

Zhou et al. (2025), *Journal of NeuroEngineering and Rehabilitation*, 22:84. Uses the same data; its protocol differs, so compare numbers with care.
