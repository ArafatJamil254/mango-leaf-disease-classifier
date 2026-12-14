# Experiment diary

Goal: make the model work on real online field photos, not only dataset images.

## Round 1 — 224px input
Fixed inconsistent normalisation, raised input from 64px to 224px, realistic augmentation.
- MLDID validation: 98.67%
- MLD24 external: 70.99% (old model 63.20%)

## Round 2 — combined datasets
Trained on MLDID + MLD24 matching classes.
- Validation: 98.97%
- MLD24 held-out: 100% — suspicious, likely near-duplicate photos. Not proof of real-world performance.

## Round 3 — field data
Added MangoLeafDS2025 field photos + field-style augmentation.
- MLDID validation: 98.78%
- FIELD dev: 96.71%
- Online field photos (23, evaluation only): 6/23 (26%)

## Round 3A — crop inference
Centre crop, multi-crop, leaf-region crop and tiling tested without retraining.
- Best: centre-50 crop, 7/23. One extra photo is not a meaningful improvement, and picking the best of 10 strategies on the same 23 photos is selection-biased.

## What I learned
High validation accuracy is not real-world accuracy. Dataset photos are mostly single detached leaves on plain backgrounds; field photos have clusters, complex backgrounds, varied light and framing. This domain shift is the main unresolved problem.

The model is a learning prototype, not a reliable diagnosis tool. Next step would be a fresh, properly labelled field dataset and evaluation on independent photos never used for training or tuning.
