PYTHON ?= python
PIP ?= pip

.PHONY: install check-structure test clean download-data make-splits train-baseline train-resnet18-frozen train-resnet18-finetune train-mobilenetv3 benchmark report

install:
	$(PIP) install -r requirements.txt

check-structure:
	@test -f README.md
	@test -f requirements.txt
	@test -f pyproject.toml
	@test -f .gitignore
	@test -f configs/baseline_hog_svc.yaml
	@test -f configs/resnet18_frozen.yaml
	@test -f configs/resnet18_finetune.yaml
	@test -f configs/mobilenetv3_finetune.yaml
	@test -f configs/benchmark.yaml
	@test -f src/utils/config.py
	@test -f src/utils/seed.py
	@test -f src/utils/device.py
	@echo "Repository structure OK"

test:
	$(PYTHON) -m pytest tests/

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

download-data:
	$(PYTHON) scripts/download_data.py --dataset tobacco3482

make-splits:
	$(PYTHON) scripts/make_splits.py --input data/raw/tobacco3482 --output data/processed/splits.csv --seed 42

train-baseline:
	$(PYTHON) scripts/train_baseline.py --config configs/baseline_hog_svc.yaml

train-resnet18-frozen:
	$(PYTHON) scripts/train_cnn.py --config configs/resnet18_frozen.yaml

train-resnet18-finetune:
	$(PYTHON) scripts/train_cnn.py --config configs/resnet18_finetune.yaml

train-mobilenetv3:
	$(PYTHON) scripts/train_cnn.py --config configs/mobilenetv3_finetune.yaml

benchmark:
	$(PYTHON) scripts/benchmark_inference.py --config configs/benchmark.yaml

report:
	$(PYTHON) scripts/generate_report.py --db artifacts/experiments.sqlite --output reports/final_report.md
