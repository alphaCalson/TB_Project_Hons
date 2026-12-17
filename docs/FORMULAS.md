# The formulas in plain words, and where they are in the code

Use this to prepare for questions. The numbers match the equation numbers in the paper.

| Eq. | What it does, in plain words | Where in `src` |
|---|---|---|
| 1 | Stretches each image so its darkest pixel is 0 and its brightest is 1 | `step2_extract_features.py`, `load_images` |
| 2 | Marks a pixel as lung if the network is at least 50% sure | `step2`, `lung_masks` |
| 3 | Measures how much two masks overlap: 1 is perfect, 0 is none | Done once by Claude on 40 images. Not part of this project |
| 4 | Makes the four inputs by keeping or blacking out the lungs | `step2`, `main` |
| 5 | Shifts and scales pixel values to what each network expects | `step2`, `features` |
| 6 | Turns the image into numbers, then puts all numbers on the same scale | `step2`, `features`; `study_tools.py`, `classifier` |
| 7 | Turns a weighted sum of those numbers into a probability of TB | `study_tools.py`, `classifier` |
| 8 | Finds the weights that fit the labels while keeping the weights small | `study_tools.py`, `classifier` |
| 9 | Makes each TB image count more, because TB images are rare | `study_tools.py`, `class_weight="balanced"` |
| 10 | Picks the regularisation setting with the best average AUC in development data | `study_tools.py`, `choose_and_train` |
| 11 | Sets the cut-off so that 90% of development TB images are found | `study_tools.py`, `threshold_for_sensitivity` |
| 12 | Share of very dark and very bright pixels outside the lungs | `step4_exploratory.py`, `image_statistics` |
| 13, 14 | Sharpness: how much each pixel differs from its four neighbours | `step4`, `image_statistics` |
| 15 | How different the left and right lung areas are | `step4`, `image_statistics` |
| 16 | How much results improve falsely when rows of one image are split | `step3_main_analysis.py`, `repeated_rows` |
| 17 | Chance that a TB image scores higher than a non-TB image | `roc_auc_score` in steps 3 and 4 |
| 18 | Share of TB images found, and share of non-TB images cleared | `step3`, `evaluate` |
| 19 | Range of results when the test images are redrawn 2,000 times | `study_tools.py`, `bootstrap_indices` and `ci95` |
| 20 | Difference between two classifiers on the same redrawn images | `step3`, `differences` |
| 21 | How close the predicted probabilities are to the truth | `step4`, `calibration` |
| 22, 23 | What would happen if 1,000 people were screened | `step4`, `screening` |
| 24 | Finds test images that look almost the same as a development image | `step3`, `near_duplicates` |
