# KYC Document Image Triage

A reproducible PyTorch computer vision project for document image classification and manual-review routing. The system simulates a fintech KYC/back-office document intake pipeline: uploaded document images are classified by type, low-confidence or low-quality samples are routed to manual review, and model behavior is analyzed through per-class metrics, confusion matrices, Grad-CAM visualizations, statistical validation, and inference benchmarks.

The project compares classical ML baselines against CNN transfer learning models and evaluates the trade-off between model quality, latency, and model size.

## Project overview

This repository implements a portfolio-grade ML/DL pipeline for document image triage:

- document type classification;
- image quality feature extraction;
- confidence-based manual-review routing;
- classical baseline comparison;
- PyTorch transfer learning;
- experiment tracking in SQLite;
- evaluation, benchmark, and reporting artifacts.

## Business problem

In a KYC/back-office workflow, not every uploaded document image should go directly to automated processing. The system should classify the document type and route uncertain or low-quality inputs to manual review.

## Dataset

MVP dataset: Tobacco3482.

Target classes:

- ADVE
- Email
- Form
- Letter
- Memo
- News
- Note
- Report
- Resume
- Scientific

The pipeline creates a stable stratified train/validation/test split and saves it to:

```text
data/processed/splits.csv
```

## Methodology

The MVP compares:

1. flattened pixels + LogisticRegression;
2. HOG + LinearSVC;
3. ResNet18 frozen backbone;
4. ResNet18 partial fine-tuning;
5. MobileNetV3-Small partial fine-tuning.

## Models

Planned model families:

- classical ML baselines from scikit-learn;
- torchvision ResNet18;
- torchvision MobileNetV3-Small.

## Experiments

Experiments are configured through YAML files in:

```text
configs/
```

Main configs:

```text
configs/baseline_hog_svc.yaml
configs/resnet18_frozen.yaml
configs/resnet18_finetune.yaml
configs/mobilenetv3_finetune.yaml
configs/benchmark.yaml
```

## Results

Results will be generated after training and evaluation. Metrics will include:

- accuracy;
- macro F1;
- weighted F1;
- per-class precision/recall/F1;
- confusion matrix.

## Error analysis

Error analysis will include:

- most confused classes;
- high-confidence wrong predictions;
- low-confidence predictions;
- Grad-CAM examples.

## Confidence/manual review routing

Routing logic:

```python
if confidence < min_confidence:
    route = "manual_review"
elif blur_score < min_blur_score:
    route = "manual_review"
else:
    route = "auto_process"
```

Routing metrics will include:

- coverage;
- accepted accuracy;
- manual review rate;
- error rate after routing.

## Inference benchmark

The benchmark will measure:

- latency mean;
- latency p50;
- latency p95;
- throughput;
- model size.

Output:

```text
reports/latency_report.csv
```

## Statistical validation

The statistical validation step will compare models using:

- bootstrap confidence interval for macro F1 difference;
- McNemar test.

Output:

```text
reports/statistical_validation.md
```

## Reproducibility

The project uses:

- YAML configs;
- fixed random seed;
- stable stratified split;
- checkpointing;
- SQLite experiment logging.

## Repository structure

```text
kyc-document-image-triage/
├── configs/
├── data/
├── src/
├── scripts/
├── notebooks/
├── reports/
├── artifacts/
└── tests/
```

## How to run

Create environment on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check current Python files:

```powershell
python -m py_compile src\utils\config.py src\utils\seed.py src\utils\device.py src\data\download.py src\data\make_splits.py scripts\download_data.py scripts\make_splits.py
```

Current stage commands:

```powershell
python scripts\download_data.py --dataset tobacco3482

python scripts\make_splits.py `
  --input data\raw\tobacco3482 `
  --output data\processed\splits.csv `
  --seed 42
```

Expected future pipeline commands:

```powershell
python scripts\train_baseline.py --config configs\baseline_hog_svc.yaml
python scripts\train_cnn.py --config configs\resnet18_frozen.yaml
python scripts\train_cnn.py --config configs\resnet18_finetune.yaml
python scripts\train_cnn.py --config configs\mobilenetv3_finetune.yaml
python scripts\evaluate.py --checkpoint artifacts\models\resnet18_finetune\best.pt --split test
python scripts\benchmark_inference.py --checkpoint artifacts\models\resnet18_finetune\best.pt --device cpu --batch-sizes 1 8 32
python scripts\run_statistical_tests.py --predictions-a artifacts\predictions\test_predictions_resnet18_finetune.csv --predictions-b artifacts\predictions\test_predictions_hog_svc.csv --output reports\statistical_validation.md
python scripts\generate_report.py --db artifacts\experiments.sqlite --output reports\final_report.md
```

## Limitations

This project is a local research/portfolio MVP, not a production KYC system. Tobacco3482 contains scanned business documents but does not represent private banking documents. The dataset is small and may contain noisy or ambiguous labels. Therefore, the results should be interpreted as a demonstration of a reproducible CV/DL pipeline rather than a deployable document verification product.

## Future work

Potential extensions after the MVP is stable:

- model calibration;
- OCR-assisted error analysis;
- ONNX export;
- quantization;
- API or UI demo;
- larger document datasets.
