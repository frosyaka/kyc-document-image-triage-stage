# Statistical Validation

This report compares two model prediction files on their overlapping `sample_id` values.

> Important: if one of the prediction files comes from a smoke-test checkpoint or a truncated evaluation run, the results are only useful for validating the pipeline, not for making final model-quality claims.

## Inputs

- Model A: `mobilenetv3_finetune`
- Model B: `resnet18_finetune`
- Predictions A: `artifacts\predictions\test_predictions_mobilenetv3_finetune.csv`
- Predictions B: `artifacts\predictions\test_predictions_resnet18_finetune.csv`
- Paired samples used: `523`
- Bootstrap resamples: `1000`
- Confidence level: `0.95`

## Basic metrics on aligned samples

| model | accuracy | macro_f1 | weighted_f1 |
| --- | --- | --- | --- |
| mobilenetv3_finetune | 0.663480 | 0.620904 | 0.670035 |
| resnet18_finetune | 0.822180 | 0.783663 | 0.819837 |

## Bootstrap CI for Macro F1 difference

Delta definition: `mobilenetv3_finetune macro_f1 - resnet18_finetune macro_f1`.

| n_samples | n_bootstrap | confidence_level | macro_f1_a | macro_f1_b | delta_observed | delta_mean | ci_low | ci_high | p_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 523 | 1000 | 0.950000 | 0.620904 | 0.783663 | -0.162759 | -0.162527 | -0.210018 | -0.114804 | 0.000000 |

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

- both_correct: `328`
- mobilenetv3_finetune correct / resnet18_finetune wrong: `19`
- mobilenetv3_finetune wrong / resnet18_finetune correct: `102`
- both_wrong: `74`
- statistic: `55.570248`
- p_value: `0.000000`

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

### resnet18_finetune

| min_confidence | n_samples | n_bootstrap | confidence_level | coverage_mean | coverage_ci_low | coverage_ci_high | manual_review_rate_mean | manual_review_rate_ci_low | manual_review_rate_ci_high | accepted_accuracy_mean | accepted_accuracy_ci_low | accepted_accuracy_ci_high | error_rate_after_routing_mean | error_rate_after_routing_ci_low | error_rate_after_routing_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.500000 | 523 | 1000 | 0.950000 | 0.214430 | 0.179732 | 0.250478 | 0.785570 | 0.749522 | 0.820268 | 0.840599 | 0.769216 | 0.906022 | 0.159401 | 0.093978 | 0.230784 |
| 0.600000 | 523 | 1000 | 0.950000 | 0.200428 | 0.168212 | 0.235182 | 0.799572 | 0.764818 | 0.831788 | 0.853784 | 0.780214 | 0.916667 | 0.146216 | 0.083333 | 0.219786 |
| 0.700000 | 523 | 1000 | 0.950000 | 0.187115 | 0.152964 | 0.218021 | 0.812885 | 0.781979 | 0.847036 | 0.888635 | 0.825243 | 0.947917 | 0.111365 | 0.052083 | 0.174757 |
| 0.800000 | 523 | 1000 | 0.950000 | 0.174564 | 0.143403 | 0.206501 | 0.825436 | 0.793499 | 0.856597 | 0.933877 | 0.880424 | 0.977790 | 0.066123 | 0.022210 | 0.119576 |
| 0.900000 | 523 | 1000 | 0.950000 | 0.159518 | 0.128107 | 0.189293 | 0.840482 | 0.810707 | 0.871893 | 0.977213 | 0.938252 | 1.000000 | 0.022787 | 0.000000 | 0.061748 |

## Limitations

- Bootstrap intervals depend on the available paired test samples.
- McNemar uses correct/incorrect outcomes and does not measure calibration or routing quality.
- Routing CIs depend on the configured quality thresholds and confidence threshold grid.
- Do not use smoke-test predictions for final model claims.