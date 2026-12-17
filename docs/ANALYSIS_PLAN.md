# Analysis plan (written before any model result was seen), 2026-12-16
Data: TBX11K, one row per unique image file. Development = published training list (6,600; 600 TB).
Internal test = published validation list (1,800; 200 TB), used once. External test = Montgomery+Shenzhen images in the same download (400).
Task: TB vs non-TB (healthy + sick non-TB).
Inputs: whole image; lung-only image (public PSPNet from TorchXRayVision, left+right lung, threshold 0.5).
Features: frozen ImageNet ViT-B/16, ResNet50, EfficientNet-B0 (final pooled features). Classifier: standardise + L2 logistic regression, class_weight=balanced.
Selection: C in {1e-4,1e-3,1e-2,1e-1,1} by mean AUC, stratified 5-fold CV in development data only.
Threshold: highest threshold giving >=90% sensitivity on pooled out-of-fold development predictions; then locked.
Primary: ViT-B/16 on lung-only images, AUC on internal test. Secondary: sensitivity/specificity at locked threshold, specificity in sick vs healthy, external AUC, other backbones, whole vs lung-only.
Uncertainty: 2,000 stratified bootstrap resamples; paired differences on same resamples. No correction for multiple comparisons (secondary = exploratory).
Duplicate experiment: development+test TB images repeated once per lesion box as in data.csv; record-level vs image-grouped 5-fold CV with the same classifier.
Amendment 1 (during feature extraction, before any classifier was fitted): byte-identical files (126 pairs, all sick non-TB) reduced to one copy; where a pair spans the development and test lists the test copy is removed. Segmentation run at 320 px for speed (Dice 0.957 vs 512 px on 40 images). Duplicate experiment also run on thesis-like balanced subsets (1,105 records per class).
Amendment 2 (AFTER seeing main results; post hoc): two control inputs, (a) lungs removed (pixels outside the mask only), (b) lung silhouette only (binary mask), same pipeline, to test whether labels are predictable without lung tissue. Sensitivity analysis excluding near-duplicate test images (ViT feature cosine >0.95).
Amendment 3 (post hoc, exploratory; added while extending the paper): (a) calibration (Brier, intercept/slope); (b) training and testing within the external collections by 5-fold CV, as a ceiling for what the features can do there; (c) learning curve by development-set size; (d) 22 simple non-lung image statistics: classifier and single-feature AUCs; (e) per-class separability with lungs removed; (f) sensitivity by lesion type/area; (g) screening consequences per 1,000 people.
