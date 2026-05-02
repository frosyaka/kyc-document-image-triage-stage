# Statistical Validation

This report compares two model prediction files on their overlapping `sample_id` values.

> Important: if one of the prediction files comes from a smoke-test checkpoint or a truncated evaluation run, the results are only useful for validating the pipeline, not for making final model-quality claims.

## Inputs

- Model A: `resnet18_frozen`
- Model B: `hog_svc`
- Predictions A: `artifacts\predictions\test_predictions_resnet18_frozen.csv`
- Predictions B: `artifacts\predictions\test_predictions_hog_svc.csv`
- Paired samples used: `523`
- Bootstrap resamples: `1000`
- Confidence level: `0.95`

## Basic metrics on aligned samples

| model | accuracy | macro_f1 | weighted_f1 |
| --- | --- | --- | --- |
| resnet18_frozen | 0.671128 | 0.627352 | 0.660394 |
| hog_svc | 0.600382 | 0.561564 | 0.606956 |

## Bootstrap CI for Macro F1 difference

Delta definition: `resnet18_frozen macro_f1 - hog_svc macro_f1`.

| n_samples | n_bootstrap | confidence_level | macro_f1_a | macro_f1_b | delta_observed | delta_mean | ci_low | ci_high | p_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 523 | 1000 | 0.950000 | 0.627352 | 0.561564 | 0.065788 | 0.064705 | 0.009141 | 0.123397 | 0.026000 |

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

- both_correct: `242`
- resnet18_frozen correct / hog_svc wrong: `109`
- resnet18_frozen wrong / hog_svc correct: `72`
- both_wrong: `100`
- statistic: `7.160221`
- p_value: `0.007454`

Interpretation:

- McNemar focuses on paired disagreements, not absolute F1.
- A small p-value suggests the two models make significantly different paired errors.

## Bootstrap CI for routing metrics

### resnet18_frozen

| min_confidence | n_samples | n_bootstrap | confidence_level | coverage_mean | coverage_ci_low | coverage_ci_high | manual_review_rate_mean | manual_review_rate_ci_low | manual_review_rate_ci_high | accepted_accuracy_mean | accepted_accuracy_ci_low | accepted_accuracy_ci_high | error_rate_after_routing_mean | error_rate_after_routing_ci_low | error_rate_after_routing_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.500000 | 523 | 1000 | 0.950000 | 0.129394 | 0.101338 | 0.158700 | 0.870606 | 0.841300 | 0.898662 | 0.853436 | 0.758065 | 0.930568 | 0.146564 | 0.069432 | 0.241935 |
| 0.600000 | 523 | 1000 | 0.950000 | 0.104491 | 0.080306 | 0.131931 | 0.895509 | 0.868069 | 0.919694 | 0.891617 | 0.805943 | 0.963012 | 0.108383 | 0.036988 | 0.194057 |
| 0.700000 | 523 | 1000 | 0.950000 | 0.080478 | 0.059273 | 0.103250 | 0.919522 | 0.896750 | 0.940727 | 0.930235 | 0.846154 | 1.000000 | 0.069765 | 0.000000 | 0.153846 |
| 0.800000 | 523 | 1000 | 0.950000 | 0.061184 | 0.042065 | 0.082218 | 0.938816 | 0.917782 | 0.957935 | 0.969053 | 0.899914 | 1.000000 | 0.030947 | 0.000000 | 0.100086 |
| 0.900000 | 523 | 1000 | 0.950000 | 0.043954 | 0.026769 | 0.061233 | 0.956046 | 0.938767 | 0.973231 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |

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