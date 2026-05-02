# KYC Document Image Triage: Final Report

## 1. Executive summary

This project implements a reproducible PyTorch computer-vision pipeline for document image classification, image-quality gating, confidence-based routing, manual-review escalation, statistical validation, benchmark reporting, and Grad-CAM error analysis.

Best full-test CNN by macro F1: `resnet18_finetune` with macro F1 `0.783663`, accuracy `0.822180`, and weighted F1 `0.819837`.

All configured CNN prediction files are full-split artifacts.

## 2. Business problem

KYC operations require document images to be triaged before downstream processing. The system classifies document type, estimates confidence, computes image-quality features, and routes each document to either `auto_process` or `manual_review`.

## 3. Methodology

Pipeline stages:

1. prepare Tobacco3482 data;
2. create reproducible train/validation/test splits;
3. train HOG + LinearSVC baseline;
4. train CNN transfer-learning models;
5. evaluate on the complete test split;
6. compute quality features;
7. apply quality gate and confidence routing;
8. benchmark CPU inference latency and throughput;
9. run paired statistical validation;
10. generate Grad-CAM diagnostics for the selected CNN.

Dataset classes: `ADVE, Email, Form, Letter, Memo, News, Note, Report, Resume, Scientific`.

Expected split counts:

| split | expected rows |
| --- | ---: |
| train | 2437 |
| validation | 522 |
| test | 523 |

## 4. Artifact checklist

| artifact | path | exists |
| --- | --- | --- |
| Splits CSV | data\processed\splits.csv | True |
| SQLite experiment DB | artifacts\experiments.sqlite | True |
| Canonical statistical validation report | reports\statistical_validation.md | True |
| Grad-CAM directory | reports\gradcam | True |
| Final report output | reports\final_report.md | True |
| Predictions: hog_svc | artifacts\predictions\test_predictions_hog_svc.csv | True |
| Predictions: resnet18_frozen | artifacts\predictions\test_predictions_resnet18_frozen.csv | True |
| Predictions: resnet18_finetune | artifacts\predictions\test_predictions_resnet18_finetune.csv | True |
| Predictions: mobilenetv3_finetune | artifacts\predictions\test_predictions_mobilenetv3_finetune.csv | True |

## 5. Model inventory

| approach | status | notes |
| --- | --- | --- |
| HOG + LinearSVC | Full test evaluation complete; macro F1 0.561564 | Classical baseline; confidence is pseudo-confidence from decision_function scores. |
| ResNet18 frozen backbone | Full test evaluation complete; macro F1 0.627352 | Only classifier head trainable. |
| ResNet18 partial fine-tuning | Full test evaluation complete; macro F1 0.783663 | Backbone partially trainable according to config. |
| MobileNetV3-Small partial fine-tuning | Full test evaluation complete; macro F1 0.620904 | Lower-latency CNN candidate. |

## 6. Full test metrics

Prediction artifacts are final because all configured CNN prediction files match the expected test split size.

| model | split | rows | expected_rows | status | accuracy | macro_f1 | weighted_f1 | top2_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hog_svc | test | 523 | 523 | full_split | 0.600382 | 0.561564 | 0.606956 | TBD |
| resnet18_frozen | test | 523 | 523 | full_split | 0.671128 | 0.627352 | 0.660394 | 0.814532 |
| resnet18_finetune | test | 523 | 523 | full_split | 0.822180 | 0.783663 | 0.819837 | 0.919694 |
| mobilenetv3_finetune | test | 523 | 523 | full_split | 0.663480 | 0.620904 | 0.670035 | 0.801147 |

### Classification report artifacts

| model | path | exists |
| --- | --- | --- |
| hog_svc | reports\classification_report_hog_svc.csv | True |
| resnet18_frozen | reports\classification_report_resnet18_frozen.csv | True |
| resnet18_finetune | reports\classification_report_resnet18_finetune.csv | True |
| mobilenetv3_finetune | reports\classification_report_mobilenetv3_finetune.csv | True |

### Confusion matrix artifacts

| model | path | exists |
| --- | --- | --- |
| hog_svc | reports\figures\confusion_matrix_hog_svc.png | True |
| resnet18_frozen | reports\figures\confusion_matrix_resnet18_frozen.png | True |
| resnet18_finetune | reports\figures\confusion_matrix_resnet18_finetune.png | True |
| mobilenetv3_finetune | reports\figures\confusion_matrix_mobilenetv3_finetune.png | True |

## 7. Quality gate and confidence routing

Routing rules are applied in this order: image sharpness, brightness lower bound, brightness upper bound, contrast, model confidence, then accepted auto-processing.

| model | split | num_samples | coverage | manual_review_rate | accepted_accuracy | error_rate_after_routing | overall_accuracy | auto_process_count | manual_review_count | accepted | low_model_confidence | too_bright | too_dark | low_image_sharpness | low_contrast |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet18_frozen | test | 523 | 0.080306 | 0.919694 | 0.928571 | 0.071429 | 0.671128 | 42 | 481 | 42 | 70 | 411 | TBD | TBD | TBD |
| resnet18_finetune | test | 523 | 0.187380 | 0.812620 | 0.887755 | 0.112245 | 0.822180 | 98 | 425 | 98 | 14 | 411 | TBD | TBD | TBD |
| mobilenetv3_finetune | test | 523 | 0.137667 | 0.862333 | 0.888889 | 0.111111 | 0.663480 | 72 | 451 | 72 | 40 | 411 | TBD | TBD | TBD |

## 8. Inference benchmark

Benchmark values are hardware-specific. When duplicate SQLite benchmark rows exist, the latest row per `(experiment_id, device, batch_size)` is used. When `reports/latency_report_*.csv` files are present, those CSV files are used as the benchmark source of truth.

| model | device | batch_size | latency_ms_mean | latency_ms_p50 | latency_ms_p95 | throughput_images_per_sec | model_size_mb | source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mobilenetv3_finetune | cpu | 1 | 8.960827 | 8.641400 | 10.960820 | 111.596843 | 15.471491 | latency_csv |
| mobilenetv3_finetune | cpu | 8 | 27.866079 | 27.366850 | 30.290215 | 287.087394 | 15.471491 | latency_csv |
| mobilenetv3_finetune | cpu | 32 | 128.069605 | 126.649250 | 136.131565 | 249.864127 | 15.471491 | latency_csv |
| resnet18_finetune | cpu | 1 | 23.318387 | 22.786400 | 28.167855 | 42.884613 | 106.815197 | latency_csv |
| resnet18_finetune | cpu | 8 | 180.208499 | 182.114850 | 193.760340 | 44.393023 | 106.815197 | latency_csv |
| resnet18_finetune | cpu | 32 | 723.781555 | 722.558150 | 733.806850 | 44.212235 | 106.815197 | latency_csv |
| resnet18_frozen | cpu | 1 | 26.624807 | 23.652200 | 34.448875 | 37.558958 | 42.765424 | latency_csv |
| resnet18_frozen | cpu | 8 | 134.056118 | 131.677100 | 143.963150 | 59.676501 | 42.765424 | latency_csv |
| resnet18_frozen | cpu | 32 | 726.786038 | 737.923700 | 775.720745 | 44.029464 | 42.765424 | latency_csv |

## 9. Statistical validation

Statistical validation includes bootstrap confidence intervals for macro-F1 differences and McNemar tests on paired predictions. A comparison is report-ready only when both prediction files are aligned on the full test split.

### Statistical validation artifacts

| report | exists |
| --- | --- |
| reports\statistical_validation.md | True |
| reports\statistical_validation_mobilenetv3_finetune_vs_hog_svc.md | True |
| reports\statistical_validation_mobilenetv3_finetune_vs_resnet18_finetune.md | True |
| reports\statistical_validation_resnet18_finetune_vs_hog_svc.md | True |
| reports\statistical_validation_resnet18_finetune_vs_resnet18_frozen.md | True |
| reports\statistical_validation_resnet18_frozen_vs_hog_svc.md | True |

### Canonical statistical validation excerpt

> # Statistical Validation
>
> This report compares two model prediction files on their overlapping `sample_id` values.
>
> > Important: if one of the prediction files comes from a smoke-test checkpoint or a truncated evaluation run, the results are only useful for validating the pipeline, not for making final model-quality claims.
>
> ## Inputs
>
> - Model A: `resnet18_finetune`
> - Model B: `hog_svc`
> - Predictions A: `artifacts\predictions\test_predictions_resnet18_finetune.csv`
> - Predictions B: `artifacts\predictions\test_predictions_hog_svc.csv`
> - Paired samples used: `523`
> - Bootstrap resamples: `1000`
> - Confidence level: `0.95`
>
> ## Basic metrics on aligned samples
>
> | model | accuracy | macro_f1 | weighted_f1 |
> | --- | --- | --- | --- |
> | resnet18_finetune | 0.822180 | 0.783663 | 0.819837 |
> | hog_svc | 0.600382 | 0.561564 | 0.606956 |
>
> ## Bootstrap CI for Macro F1 difference
>
> Delta definition: `resnet18_finetune macro_f1 - hog_svc macro_f1`.
>
> | n_samples | n_bootstrap | confidence_level | macro_f1_a | macro_f1_b | delta_observed | delta_mean | ci_low | ci_high | p_value |
> | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
> | 523 | 1000 | 0.950000 | 0.783663 | 0.561564 | 0.222100 | 0.222254 | 0.167931 | 0.276486 | 0.000000 |
>
> Interpretation:
>
> - If the CI includes `0`, the observed Macro F1 difference is not stable under this bootstrap procedure.
> - If the CI is entirely above `0`, Model A is consistently better by Macro F1 on this paired sample.
> - If the CI is entirely below `0`, Model B is consistently better by Macro F1 on this paired sample.
>
> ## McNemar test
>
> Contingency table layout:
>
> ```text
> [[both_correct, model_a_correct_model_b_wrong],
>  [model_a_wrong_model_b_correct, both_wrong]]
> ```
>
> - both_correct: `280`
> - resnet18_finetune correct / hog_svc wrong: `150`
> - resnet18_finetune wrong / hog_svc correct: `34`
> - both_wrong: `59`
> - statistic: `71.875000`
> - p_value: `0.000000`
>
> Interpretation:
>
> - McNemar focuses on paired disagreements, not absolute F1.
> - A small p-value suggests the two models make significantly different paired errors.
>
> ## Bootstrap CI for routing metrics
>
> ### resnet18_finetune
>
> | min_confidence | n_samples | n_bootstrap | confidence_level | coverage_mean | coverage_ci_low | coverage_ci_high | manual_review_rate_mean | manual_review_rate_ci_low | manual_review_rate_ci_high | accepted_accuracy_mean | accepted_accuracy_ci_low | accepted_accuracy_ci_high | error_rate_after_routing_mean | error_rate_after_routing_ci_low | error_rate_after_routing_ci_high |
> | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
> | 0.500000 | 523 | 1000 | 0.950000 | 0.213585 | 0.177820 | 0.248614 | 0.786415 | 0.751386 | 0.822180 | 0.838738 | 0.765205 | 0.901786 | 0.161262 | 0.098214 | 0.234795 |
> | 0.600000 | 523 | 1000 | 0.950000 | 0.199977 | 0.168212 | 0.235182 | 0.800023 | 0.764818 | 0.831788 | 0.857306 | 0.791272 | 0.921066 | 0.142694 | 0.078934 | 0.208728 |
> | 0.700000 | 523 | 1000 | 0.950000 | 0.186908 | 0.151052 | 0.221797 | 0.813092 | 0.778203 | 0.848948 | 0.889593 | 0.824728 | 0.947920 | 0.110407 | 0.052080 | 0.175272 |
> | 0.800000 | 523 | 1000 | 0.950000 | 0.173843 | 0.143403 | 0.208461 | 0.826157 | 0.791539 | 0.856597 | 0.933427 | 0.877778 | 0.979167 | 0.066573 | 0.020833 | 0.122222 |
> | 0.900000 | 523 | 1000 | 0.950000 | 0.160413 | 0.130019 | 0.193117 | 0.839587 | 0.806883 | 0.869981 | 0.976502 | 0.940472 | 1.000000 | 0.023498 | 0.000000 | 0.059528 |
>
> ### hog_svc
>
> | min_confidence | n_samples | n_bootstrap | confidence_level | coverage_mean | coverage_ci_low | coverage_ci_high | manual_review_rate_mean | manual_review_rate_ci_low | manual_review_rate_ci_high | accepted_accuracy_mean | accepted_accuracy_ci_low | accepted_accuracy_ci_high | error_rate_after_routing_mean | error_rate_after_routing_ci_low | error_rate_after_routing_ci_high |
> | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
> | 0.500000 | 523 | 1000 | 0.950000 | 0.111222 | 0.084130 | 0.139579 | 0.888778 | 0.860421 | 0.915870 | 0.690592 | 0.557684 | 0.819680 | 0.309408 | 0.180320 | 0.442316 |
> | 0.600000 | 523 | 1000 | 0.950000 | 0.079941 | 0.059273 | 0.105163 | 0.920059 | 0.894837 | 0.940727 | 0.737512 | 0.594502 | 0.861135 | 0.262488 | 0.138865 | 0.405498 |
> | 0.700000 | 523 | 1000 | 0.950000 | 0.061432 | 0.042065 | 0.084130 | 0.938568 | 0.915870 | 0.957935 | 0.750170 | 0.593721 | 0.888889 | 0.249830 | 0.111111 | 0.406279 |
> | 0.800000 | 523 | 1000 | 0.950000 | 0.042365 | 0.026769 | 0.059273 | 0.957635 | 0.940727 | 0.973231 | 0.814295 | 0.646954 | 0.958333 | 0.185705 | 0.041667 | 0.353046 |
> | 0.900000 | 523 | 1000 | 0.950000 | 0.015042 | 0.005736 | 0.026769 | 0.984958 | 0.973231 | 0.994264 | 0.872353 | 0.571429 | 1.000000 | 0.127647 | 0.000000 | 0.428571 |
>
> ## Limitations
>
> - Bootstrap intervals depend on the available paired test samples.
> - McNemar uses correct/incorrect outcomes and does not measure calibration or routing quality.
> - Routing CIs depend on the configured quality thresholds and confidence threshold grid.
> - Do not use smoke-test predictions for final model claims.

## 10. Grad-CAM error analysis

Grad-CAM examples are selected from the predictions CSV and grouped into `correct_high_confidence`, `wrong_high_confidence`, `low_confidence`, and `top_confused_pair`.

| model | directory | png_files | groups |
| --- | --- | --- | --- |
| resnet18_finetune | reports\gradcam\resnet18_finetune | 8 | correct_high_confidence: 2, low_confidence: 2, top_confused_pair: 2, wrong_high_confidence: 2 |

Grad-CAM visualizations are qualitative diagnostics. They depend on the trained checkpoint and should be used for error analysis rather than causal claims about model reasoning.

## 11. Recommendations

- Use `resnet18_finetune` as the accuracy-first CNN candidate based on full-test macro F1 `0.783663`.
- Review quality-gate brightness thresholds: `too_bright` accounts for `411` routed samples across available model reports.
- Grad-CAM has been generated for `resnet18_finetune` and can be used as qualitative error analysis.
- Add confidence calibration before treating confidence as probability.
- Validate on external KYC-like document images before production use.
- Keep raw data, checkpoints, SQLite DBs, and large generated artifacts out of Git.

## 12. Limitations

- Tobacco3482 is not a regulated production KYC corpus; domain transfer must be validated separately.
- HOG + LinearSVC confidence is pseudo-confidence, not calibrated probability.
- LinearSVC convergence warnings should be disclosed for the MVP baseline.
- Routing thresholds are heuristic and should be tuned against business risk and review capacity.
- Grad-CAM is qualitative diagnostic evidence, not causal proof of model reasoning.
- Benchmarks are CPU-local and hardware-specific; CUDA is not available in the logged local environment.
