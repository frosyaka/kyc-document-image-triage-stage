# Statistical Validation

This report compares two model prediction files on their overlapping `sample_id` values.

> Important: if one of the prediction files comes from a smoke-test checkpoint or a truncated evaluation run, the results are only useful for validating the pipeline, not for making final model-quality claims.

## Inputs

- Model A: `resnet18_finetune`
- Model B: `hog_svc`
- Predictions A: `artifacts\predictions\test_predictions_resnet18_finetune.csv`
- Predictions B: `artifacts\predictions\test_predictions_hog_svc.csv`
- Paired samples used: `523`
- Bootstrap resamples: `1000`
- Confidence level: `0.95`

## Basic metrics on aligned samples

| model | accuracy | macro_f1 | weighted_f1 |
| --- | --- | --- | --- |
| resnet18_finetune | 0.822180 | 0.783663 | 0.819837 |
| hog_svc | 0.600382 | 0.561564 | 0.606956 |

## Bootstrap CI for Macro F1 difference

Delta definition: `resnet18_finetune macro_f1 - hog_svc macro_f1`.

| n_samples | n_bootstrap | confidence_level | macro_f1_a | macro_f1_b | delta_observed | delta_mean | ci_low | ci_high | p_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 523 | 1000 | 0.950000 | 0.783663 | 0.561564 | 0.222100 | 0.222254 | 0.167931 | 0.276486 | 0.000000 |

Interpretation:

- If the CI includes `0`, the observed Macro F1 difference is not stable under this bootstrap procedure.
- If the CI is entirely above `0`, Model A is consistently better by Macro F1 on this paired sample.
- If the CI is entirely below `0`, Model B is consistently better by Macro F1 on this paired sample.

## McNemar test

Contingency table layout:

```text
[[both_correct, model_a_correct_model_b_wrong],
 [model_a_wrong_model_b_correct, both_wrong]]
```

- both_correct: `280`
- resnet18_finetune correct / hog_svc wrong: `150`
- resnet18_finetune wrong / hog_svc correct: `34`
- both_wrong: `59`
- statistic: `71.875000`
- p_value: `0.000000`

Interpretation:

- McNemar focuses on paired disagreements, not absolute F1.
- A small p-value suggests the two models make significantly different paired errors.

## Bootstrap CI for routing metrics

### resnet18_finetune

| min_confidence | n_samples | n_bootstrap | confidence_level | coverage_mean | coverage_ci_low | coverage_ci_high | manual_review_rate_mean | manual_review_rate_ci_low | manual_review_rate_ci_high | accepted_accuracy_mean | accepted_accuracy_ci_low | accepted_accuracy_ci_high | error_rate_after_routing_mean | error_rate_after_routing_ci_low | error_rate_after_routing_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.500000 | 523 | 1000 | 0.950000 | 0.213585 | 0.177820 | 0.248614 | 0.786415 | 0.751386 | 0.822180 | 0.838738 | 0.765205 | 0.901786 | 0.161262 | 0.098214 | 0.234795 |
| 0.600000 | 523 | 1000 | 0.950000 | 0.199977 | 0.168212 | 0.235182 | 0.800023 | 0.764818 | 0.831788 | 0.857306 | 0.791272 | 0.921066 | 0.142694 | 0.078934 | 0.208728 |
| 0.700000 | 523 | 1000 | 0.950000 | 0.186908 | 0.151052 | 0.221797 | 0.813092 | 0.778203 | 0.848948 | 0.889593 | 0.824728 | 0.947920 | 0.110407 | 0.052080 | 0.175272 |
| 0.800000 | 523 | 1000 | 0.950000 | 0.173843 | 0.143403 | 0.208461 | 0.826157 | 0.791539 | 0.856597 | 0.933427 | 0.877778 | 0.979167 | 0.066573 | 0.020833 | 0.122222 |
| 0.900000 | 523 | 1000 | 0.950000 | 0.160413 | 0.130019 | 0.193117 | 0.839587 | 0.806883 | 0.869981 | 0.976502 | 0.940472 | 1.000000 | 0.023498 | 0.000000 | 0.059528 |

### hog_svc

| min_confidence | n_samples | n_bootstrap | confidence_level | coverage_mean | coverage_ci_low | coverage_ci_high | manual_review_rate_mean | manual_review_rate_ci_low | manual_review_rate_ci_high | accepted_accuracy_mean | accepted_accuracy_ci_low | accepted_accuracy_ci_high | error_rate_after_routing_mean | error_rate_after_routing_ci_low | error_rate_after_routing_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.500000 | 523 | 1000 | 0.950000 | 0.111222 | 0.084130 | 0.139579 | 0.888778 | 0.860421 | 0.915870 | 0.690592 | 0.557684 | 0.819680 | 0.309408 | 0.180320 | 0.442316 |
| 0.600000 | 523 | 1000 | 0.950000 | 0.079941 | 0.059273 | 0.105163 | 0.920059 | 0.894837 | 0.940727 | 0.737512 | 0.594502 | 0.861135 | 0.262488 | 0.138865 | 0.405498 |
| 0.700000 | 523 | 1000 | 0.950000 | 0.061432 | 0.042065 | 0.084130 | 0.938568 | 0.915870 | 0.957935 | 0.750170 | 0.593721 | 0.888889 | 0.249830 | 0.111111 | 0.406279 |
| 0.800000 | 523 | 1000 | 0.950000 | 0.042365 | 0.026769 | 0.059273 | 0.957635 | 0.940727 | 0.973231 | 0.814295 | 0.646954 | 0.958333 | 0.185705 | 0.041667 | 0.353046 |
| 0.900000 | 523 | 1000 | 0.950000 | 0.015042 | 0.005736 | 0.026769 | 0.984958 | 0.973231 | 0.994264 | 0.872353 | 0.571429 | 1.000000 | 0.127647 | 0.000000 | 0.428571 |

## Limitations

- Bootstrap intervals depend on the available paired test samples.
- McNemar uses correct/incorrect outcomes and does not measure calibration or routing quality.
- Routing CIs depend on the configured quality thresholds and confidence threshold grid.
- Do not use smoke-test predictions for final model claims.