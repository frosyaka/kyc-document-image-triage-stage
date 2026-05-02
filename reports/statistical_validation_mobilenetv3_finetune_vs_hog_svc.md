# Statistical Validation

This report compares two model prediction files on their overlapping `sample_id` values.

> Important: if one of the prediction files comes from a smoke-test checkpoint or a truncated evaluation run, the results are only useful for validating the pipeline, not for making final model-quality claims.

## Inputs

- Model A: `mobilenetv3_finetune`
- Model B: `hog_svc`
- Predictions A: `artifacts\predictions\test_predictions_mobilenetv3_finetune.csv`
- Predictions B: `artifacts\predictions\test_predictions_hog_svc.csv`
- Paired samples used: `523`
- Bootstrap resamples: `1000`
- Confidence level: `0.95`

## Basic metrics on aligned samples

| model | accuracy | macro_f1 | weighted_f1 |
| --- | --- | --- | --- |
| mobilenetv3_finetune | 0.663480 | 0.620904 | 0.670035 |
| hog_svc | 0.600382 | 0.561564 | 0.606956 |

## Bootstrap CI for Macro F1 difference

Delta definition: `mobilenetv3_finetune macro_f1 - hog_svc macro_f1`.

| n_samples | n_bootstrap | confidence_level | macro_f1_a | macro_f1_b | delta_observed | delta_mean | ci_low | ci_high | p_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 523 | 1000 | 0.950000 | 0.620904 | 0.561564 | 0.059340 | 0.059726 | 0.001537 | 0.115102 | 0.044000 |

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

- both_correct: `232`
- mobilenetv3_finetune correct / hog_svc wrong: `115`
- mobilenetv3_finetune wrong / hog_svc correct: `82`
- both_wrong: `94`
- statistic: `5.197970`
- p_value: `0.022613`

Interpretation:

- McNemar focuses on paired disagreements, not absolute F1.
- A small p-value suggests the two models make significantly different paired errors.

## Bootstrap CI for routing metrics

### mobilenetv3_finetune

| min_confidence | n_samples | n_bootstrap | confidence_level | coverage_mean | coverage_ci_low | coverage_ci_high | manual_review_rate_mean | manual_review_rate_ci_low | manual_review_rate_ci_high | accepted_accuracy_mean | accepted_accuracy_ci_low | accepted_accuracy_ci_high | error_rate_after_routing_mean | error_rate_after_routing_ci_low | error_rate_after_routing_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.500000 | 523 | 1000 | 0.950000 | 0.188744 | 0.154876 | 0.223709 | 0.811256 | 0.776291 | 0.845124 | 0.818302 | 0.739562 | 0.888889 | 0.181698 | 0.111111 | 0.260438 |
| 0.600000 | 523 | 1000 | 0.950000 | 0.161746 | 0.130019 | 0.195029 | 0.838254 | 0.804971 | 0.869981 | 0.859459 | 0.784308 | 0.927083 | 0.140541 | 0.072917 | 0.215692 |
| 0.700000 | 523 | 1000 | 0.950000 | 0.137314 | 0.108987 | 0.168260 | 0.862686 | 0.831740 | 0.891013 | 0.889140 | 0.808824 | 0.957761 | 0.110860 | 0.042239 | 0.191176 |
| 0.800000 | 523 | 1000 | 0.950000 | 0.099101 | 0.074570 | 0.126195 | 0.900899 | 0.873805 | 0.925430 | 0.904742 | 0.811276 | 0.980392 | 0.095258 | 0.019608 | 0.188724 |
| 0.900000 | 523 | 1000 | 0.950000 | 0.059262 | 0.040153 | 0.078394 | 0.940738 | 0.921606 | 0.959847 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |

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