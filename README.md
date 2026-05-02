# KYC Document Image Triage

Проект для классификации изображений документов, контроля качества входных изображений и маршрутизации сомнительных случаев на ручную проверку.

## 1. Краткое описание проекта

**KYC Document Image Triage** — это ML/DL-пайплайн на PyTorch для задач, похожих на первичную обработку документов в KYC-сценариях. Система принимает изображение документа, определяет его тип, оценивает уверенность модели, рассчитывает признаки качества изображения и решает, можно ли отправить документ в автоматическую обработку или его нужно передать на ручную проверку.

Проект построен вокруг публичного датасета **Tobacco3482**, который используется как воспроизводимый benchmark для классификации изображений документов. Это инженерный исследовательский проект, а не готовая production-система для регулируемого KYC. Перед применением в реальном процессе требуется внешняя валидация на настоящих KYC-документах.

Ключевые особенности проекта:

- классификация документов по 10 классам: `ADVE`, `Email`, `Form`, `Letter`, `Memo`, `News`, `Note`, `Report`, `Resume`, `Scientific`;
- подготовка датасета и воспроизводимых train/validation/test-разбиений;
- baseline-модель на HOG + LinearSVC;
- CNN-модели на базе `resnet18` и `mobilenet_v3_small`;
- обучение frozen-backbone и fine-tuning вариантов моделей;
- оценка качества на полном test split;
- расчет confidence score для каждого предсказания;
- извлечение признаков качества изображения: резкость, яркость, контраст, размер и aspect ratio;
- маршрутизация документов в `auto_process` или `manual_review`;
- расчет метрик покрытия, доли ручной проверки и accuracy среди автоматически принятых документов;
- CPU-бенчмарки latency, throughput и размера моделей;
- парная статистическая проверка различий между моделями;
- Grad-CAM анализ ошибок и уверенных предсказаний;
- генерация итогового отчета по экспериментам.

Основной вывод по текущим полным экспериментам: лучшая модель по macro F1 на test split — `resnet18_finetune`. Она заметно превосходит classical baseline `hog_svc`, но более тяжелая по размеру и latency. `mobilenetv3_finetune` работает быстрее и занимает меньше места, однако уступает по качеству.

## 2. Команды для работы с проектом

Проект рассчитан на запуск из **Windows PowerShell** с локальным Python virtual environment.

Перед запуском скриптов установите `PYTHONPATH`, чтобы импорты из проекта корректно находились:

```powershell
$env:PYTHONPATH="."
```

Используйте такой формат запуска Python:

```powershell
.\.venv\Scripts\python.exe ...
```

Не используйте `make` и Linux-команды активации окружения вроде `source .venv/bin/activate`.

### 2.1. Скачать Tobacco3482

```powershell
.\.venv\Scripts\python.exe scripts\download_data.py --dataset tobacco3482
```

Ожидаемая структура после скачивания:

```text
data\raw\tobacco3482\
├── ADVE\
├── Email\
├── Form\
├── Letter\
├── Memo\
├── News\
├── Note\
├── Report\
├── Resume\
├── Scientific\
└── manifest.csv
```

### 2.2. Создать train/validation/test split

```powershell
.\.venv\Scripts\python.exe scripts\make_splits.py `
  --input data\raw\tobacco3482 `
  --output data\processed\splits.csv `
  --seed 42
```

Ожидаемое количество строк:

| split | rows |
| --- | ---: |
| train | 2437 |
| validation | 522 |
| test | 523 |

Схема `splits.csv`:

```text
sample_id, image_path, label, label_id, split
```

### 2.3. Обучить baseline HOG + LinearSVC

```powershell
.\.venv\Scripts\python.exe scripts\train_baseline.py `
  --config configs\baseline_hog_svc.yaml
```

Важно: `LinearSVC` может выдавать `ConvergenceWarning: Liblinear failed to converge`. В этом проекте это зафиксировано как ограничение MVP-baseline. Кроме того, baseline не возвращает настоящие калиброванные вероятности: confidence считается как pseudo-confidence на основе `decision_function`.

### 2.4. Обучить ResNet18 с frozen backbone

```powershell
.\.venv\Scripts\python.exe scripts\train_cnn.py `
  --config configs\resnet18_frozen.yaml `
  --device cpu
```

### 2.5. Обучить ResNet18 fine-tune

```powershell
.\.venv\Scripts\python.exe scripts\train_cnn.py `
  --config configs\resnet18_finetune.yaml `
  --device cpu
```

### 2.6. Обучить MobileNetV3 fine-tune

```powershell
.\.venv\Scripts\python.exe scripts\train_cnn.py `
  --config configs\mobilenetv3_finetune.yaml `
  --device cpu
```

Для полноценных экспериментов не передавайте `--max-train-batches`, `--max-val-batches` и `--max-batches`. Эти параметры нужны только для smoke tests.

### 2.7. Оценить CNN-модели на test split

ResNet18 frozen:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate.py `
  --checkpoint artifacts\models\resnet18_frozen\best.pt `
  --split test `
  --device cpu
```

ResNet18 fine-tune:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate.py `
  --checkpoint artifacts\models\resnet18_finetune\best.pt `
  --split test `
  --device cpu
```

MobileNetV3 fine-tune:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate.py `
  --checkpoint artifacts\models\mobilenetv3_finetune\best.pt `
  --split test `
  --device cpu
```

Результаты сохраняются в:

```text
artifacts\predictions\test_predictions_<experiment>.csv
```

Файл с test-предсказаниями считается полным, только если содержит ровно `523` строки.

### 2.8. Запустить статистическую проверку

Пример основной проверки `resnet18_finetune` против `hog_svc`:

```powershell
.\.venv\Scripts\python.exe scripts\run_statistical_tests.py `
  --predictions-a artifacts\predictions\test_predictions_resnet18_finetune.csv `
  --predictions-b artifacts\predictions\test_predictions_hog_svc.csv `
  --model-a-name resnet18_finetune `
  --model-b-name hog_svc `
  --n-bootstrap 1000 `
  --output reports\statistical_validation_resnet18_finetune_vs_hog_svc.md
```

Канонический отчет:

```text
reports\statistical_validation.md
```

### 2.9. Построить Grad-CAM для лучшей CNN

```powershell
.\.venv\Scripts\python.exe scripts\run_gradcam.py `
  --checkpoint artifacts\models\resnet18_finetune\best.pt `
  --predictions artifacts\predictions\test_predictions_resnet18_finetune.csv `
  --split test `
  --device cpu `
  --max-examples-per-group 2
```

Результаты сохраняются в:

```text
reports\gradcam\resnet18_finetune
```

### 2.10. Сгенерировать финальный отчет

```powershell
.\.venv\Scripts\python.exe scripts\generate_report.py `
  --db artifacts\experiments.sqlite `
  --output reports\final_report.md
```

Проверить наличие ключевых секций:

```powershell
Select-String -Path .\reports\final_report.md -Pattern "Business problem"
Select-String -Path .\reports\final_report.md -Pattern "Methodology"
Select-String -Path .\reports\final_report.md -Pattern "Confusion matrix"
Select-String -Path .\reports\final_report.md -Pattern "Quality gate"
Select-String -Path .\reports\final_report.md -Pattern "Inference benchmark"
Select-String -Path .\reports\final_report.md -Pattern "Statistical validation"
Select-String -Path .\reports\final_report.md -Pattern "Grad-CAM"
Select-String -Path .\reports\final_report.md -Pattern "Limitations"
```

### 2.11. Проверить Python-скрипты

```powershell
.\.venv\Scripts\python.exe -m py_compile `
  scripts\generate_report.py `
  scripts\train_cnn.py `
  scripts\evaluate.py `
  scripts\benchmark_inference.py `
  scripts\run_statistical_tests.py `
  scripts\run_gradcam.py
```

### 2.12. Запустить тесты

```powershell
.\.venv\Scripts\python.exe -m pytest tests\ -v
```

### 2.13. Проверить количество строк в prediction-файлах

```powershell
.\.venv\Scripts\python.exe -c "import pandas as pd; files=['artifacts/predictions/test_predictions_hog_svc.csv','artifacts/predictions/test_predictions_resnet18_frozen.csv','artifacts/predictions/test_predictions_resnet18_finetune.csv','artifacts/predictions/test_predictions_mobilenetv3_finetune.csv']; [print(f, len(pd.read_csv(f))) for f in files]"
```

Ожидаемый результат:

```text
523 rows for each test prediction file
```

### 2.14. Проверить обязательные колонки prediction-файлов

```powershell
.\.venv\Scripts\python.exe -c "import pandas as pd; required={'experiment_id','sample_id','split','true_label','predicted_label','confidence','is_correct','blur_score','brightness_mean','brightness_std','route','route_reason'}; files=['artifacts/predictions/test_predictions_resnet18_frozen.csv','artifacts/predictions/test_predictions_resnet18_finetune.csv','artifacts/predictions/test_predictions_mobilenetv3_finetune.csv'];\nfor f in files:\n    cols=set(pd.read_csv(f,nrows=1).columns)\n    missing=required-cols\n    print(f, 'OK' if not missing else f'MISSING: {sorted(missing)}')"
```

### 2.15. Проверить `.gitignore` для тяжелых артефактов

```powershell
git check-ignore -v data\raw\tobacco3482\manifest.csv
git check-ignore -v artifacts\models\resnet18_frozen\best.pt
git check-ignore -v artifacts\models\resnet18_finetune\best.pt
git check-ignore -v artifacts\models\mobilenetv3_finetune\best.pt
git check-ignore -v artifacts\experiments.sqlite
git check-ignore -v artifacts\predictions\test_predictions_resnet18_finetune.csv
```

### 2.16. Найти крупные файлы перед commit

```powershell
Get-ChildItem -Recurse -File |
  Where-Object { $_.Length -gt 10MB } |
  Select-Object FullName, @{Name="SizeMB";Expression={[math]::Round($_.Length / 1MB, 2)}} |
  Sort-Object SizeMB -Descending
```

## 3. Полное описание функционала

### 3.1. Назначение пайплайна

Пайплайн моделирует triage-процесс для изображений документов. Его задача — не просто предсказать класс документа, а принять техническое решение о дальнейшей обработке.

В полном сценарии работа выглядит так:

1. изображение документа поступает в систему;
2. модель классифицирует документ по одному из поддерживаемых классов;
3. для изображения рассчитываются признаки качества;
4. система объединяет confidence модели и quality features;
5. router применяет набор правил;
6. документ отправляется либо в `auto_process`, либо в `manual_review`.

Такой подход полезен там, где высокая точность автоматической обработки важнее максимального покрытия. Система может автоматически обрабатывать только уверенные и достаточно качественные изображения, а спорные, темные, пересвеченные, размытые или низкоконтрастные документы передавать человеку.

### 3.2. Структура репозитория

```text
kyc-document-image-triage
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── scripts/
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── inference/
│   ├── models/
│   └── training/
├── tests/
├── artifacts/
└── reports/
```

Назначение основных директорий:

| директория | назначение |
| --- | --- |
| `configs/` | YAML-конфиги экспериментов и моделей |
| `data/raw/` | исходные данные, включая Tobacco3482 |
| `data/processed/` | подготовленные split-файлы и производные данные |
| `scripts/` | CLI-скрипты для скачивания данных, обучения, оценки, отчетов и диагностики |
| `src/data/` | код работы с датасетом и подготовкой данных |
| `src/evaluation/` | расчет метрик и оценка моделей |
| `src/inference/` | inference-логика, quality gate и routing |
| `src/models/` | model factory и архитектуры |
| `src/training/` | training loop и вспомогательные функции обучения |
| `tests/` | автоматические тесты |
| `artifacts/` | runtime-артефакты: модели, prediction-файлы, базы экспериментов |
| `reports/` | сгенерированные отчеты, Grad-CAM и статистическая валидация |

Тяжелые runtime-артефакты не должны попадать в Git: raw data, checkpoints, SQLite-базы, prediction-файлы и другие сгенерированные результаты должны оставаться локально.

### 3.3. Данные и классы документов

Проект использует **Tobacco3482** как публичный proxy dataset для document image classification. Датасет удобен для воспроизводимых экспериментов, но он не является реальным KYC-набором данных.

Поддерживаемые классы:

```text
ADVE, Email, Form, Letter, Memo, News, Note, Report, Resume, Scientific
```

После подготовки создается единый split CSV со следующими колонками:

```text
sample_id, image_path, label, label_id, split
```

Ожидаемое разбиение:

| split | rows |
| --- | ---: |
| train | 2437 |
| validation | 522 |
| test | 523 |

Это фиксированное разбиение важно для воспроизводимости экспериментов и для корректного сравнения моделей между собой.

### 3.4. Признаки качества изображения

Quality gate использует набор простых и интерпретируемых признаков изображения. Они нужны не для классификации типа документа, а для решения, можно ли доверять автоматической обработке.

Реализованные признаки:

| feature | смысл |
| --- | --- |
| `blur_score` | оценка резкости / размытия |
| `brightness_mean` | средняя яркость изображения |
| `brightness_std` | proxy для контраста |
| `width` | ширина изображения |
| `height` | высота изображения |
| `aspect_ratio` | отношение ширины к высоте |

Основные функции:

```text
compute_blur_score
compute_brightness_stats
compute_aspect_ratio
compute_resolution
compute_quality_features
is_low_quality
```

Эти признаки позволяют выявлять изображения, которые технически выглядят проблемными: слишком размытые, слишком темные, пересвеченные или низкоконтрастные. В текущих отчетах именно quality gate сильно ограничивает coverage: большое число изображений отправляется на ручную проверку из-за правила `too_bright`.

### 3.5. Routing logic

Routing — это слой принятия решения после inference. Он не меняет предсказание модели, а определяет, можно ли использовать его автоматически.

Доступные маршруты:

```text
auto_process
manual_review
```

Возможные причины маршрутизации:

```text
accepted
low_image_sharpness
too_dark
too_bright
low_contrast
low_model_confidence
```

Правила применяются строго по порядку:

1. `blur_score < min_blur_score` → `manual_review`, причина `low_image_sharpness`;
2. `brightness_mean < min_brightness` → `manual_review`, причина `too_dark`;
3. `brightness_mean > max_brightness` → `manual_review`, причина `too_bright`;
4. `brightness_std < min_contrast` → `manual_review`, причина `low_contrast`;
5. `confidence < min_confidence` → `manual_review`, причина `low_model_confidence`;
6. иначе → `auto_process`, причина `accepted`.

Код маршрутизации находится в:

```text
src\inference\router.py
```

Ключевые функции:

```text
route_prediction
add_routing_columns
compute_routing_metrics
compute_threshold_routing_table
```

Практический смысл router в том, что система может быть консервативной. Она не обязана автоматически принимать все изображения. Вместо этого она повышает надежность auto-processing за счет того, что часть документов уходит на manual review.

### 3.6. Модели

Проект поддерживает две CNN-архитектуры:

```text
resnet18
mobilenet_v3_small
```

Также реализован classical baseline:

| model | роль |
| --- | --- |
| `hog_svc` | классический baseline на HOG + LinearSVC |
| `resnet18_frozen` | transfer-learning CNN с замороженным backbone |
| `resnet18_finetune` | частично fine-tuned ResNet18 |
| `mobilenetv3_finetune` | более легкая и быстрая MobileNetV3-Small |

Model factory:

```python
build_model(
    architecture,
    num_classes,
    pretrained=True,
    freeze_backbone=True,
    unfreeze_layers=None,
    unfreeze_last_n_blocks=None,
    dropout=0.2,
)
```

`resnet18_finetune` — accuracy-first кандидат. Он дает лучшую macro F1 среди текущих моделей, но требует больше ресурсов. `mobilenetv3_finetune` — latency/size-first кандидат: она заметно быстрее и меньше, но уступает по качеству.

### 3.7. Prediction-файлы

Оценка моделей формирует CSV-файлы с предсказаниями. Ожидаемая схема:

```text
experiment_id
sample_id
split
true_label
predicted_label
confidence
is_correct
blur_score
brightness_mean
brightness_std
route
route_reason
```

Эти файлы являются центральным артефактом для последующего анализа. На их основе считаются classification metrics, routing metrics, статистические сравнения и Grad-CAM выборки.

Для test split полный prediction-файл должен содержать ровно `523` строки. Если строк меньше, это означает, что оценка была запущена не на полном test split или была ограничена smoke-test параметрами.

### 3.8. Результаты классификации

Ниже приведены результаты полных test-прогонов на `523 / 523` строках.

| model | accuracy | macro F1 | weighted F1 | top-2 accuracy |
| --- | ---: | ---: | ---: | ---: |
| `hog_svc` | 0.600382 | 0.561564 | 0.606956 | TBD |
| `resnet18_frozen` | 0.671128 | 0.627352 | 0.660394 | 0.814532 |
| `resnet18_finetune` | 0.822180 | 0.783663 | 0.819837 | 0.919694 |
| `mobilenetv3_finetune` | 0.663480 | 0.620904 | 0.670035 | 0.801147 |

Лучшая CNN по macro F1:

```text
resnet18_finetune
```

Macro F1 здесь особенно важен, потому что он показывает качество по классам без доминирования крупных классов. Для document classification это полезнее, чем смотреть только на accuracy.

### 3.9. Результаты routing

Routing metrics показывают, какую часть документов система готова обработать автоматически и насколько точны эти auto-accepted случаи.

| model | coverage | manual review rate | accepted accuracy | overall accuracy | auto process | manual review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet18_frozen` | 0.080306 | 0.919694 | 0.928571 | 0.671128 | 42 | 481 |
| `resnet18_finetune` | 0.187380 | 0.812620 | 0.887755 | 0.822180 | 98 | 425 |
| `mobilenetv3_finetune` | 0.137667 | 0.862333 | 0.888889 | 0.663480 | 72 | 451 |

Текущий quality gate настроен консервативно. В полных CNN-отчетах причина `too_bright` доминирует среди manual-review решений: `411` samples были отправлены на ручную проверку из-за brightness threshold. Это означает, что coverage сейчас ограничивается не только confidence модели, но и порогами качества изображения.

### 3.10. CPU inference benchmark

Бенчмарки выполнялись локально на CPU с синтетическими тензорами формы `(batch_size, 3, image_size, image_size)`. Они не читают весь датасет и не измеряют end-to-end preprocessing или расчет quality features.

Зафиксированная среда:

```text
torch_version: 2.11.0+cpu
cuda_available: False
cuda_version: None
device_count: 0
gpu_name: None
```

Последний полный CPU benchmark:

| model | batch size | mean latency ms | p50 ms | p95 ms | throughput img/s | model size MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet18_frozen` | 1 | 26.624807 | 23.652200 | 34.448875 | 37.558958 | 42.765424 |
| `resnet18_frozen` | 8 | 134.056118 | 131.677100 | 143.963150 | 59.676501 | 42.765424 |
| `resnet18_frozen` | 32 | 726.786038 | 737.923700 | 775.720745 | 44.029464 | 42.765424 |
| `resnet18_finetune` | 1 | 23.318387 | 22.786400 | 28.167855 | 42.884613 | 106.815197 |
| `resnet18_finetune` | 8 | 180.208499 | 182.114850 | 193.760340 | 44.393023 | 106.815197 |
| `resnet18_finetune` | 32 | 723.781555 | 722.558150 | 733.806850 | 44.212235 | 106.815197 |
| `mobilenetv3_finetune` | 1 | 8.960827 | 8.641400 | 10.960820 | 111.596843 | 15.471491 |
| `mobilenetv3_finetune` | 8 | 27.866079 | 27.366850 | 30.290215 | 287.087394 | 15.471491 |
| `mobilenetv3_finetune` | 32 | 128.069605 | 126.649250 | 136.131565 | 249.864127 | 15.471491 |

Интерпретация:

- `resnet18_finetune` — лучший выбор, если приоритетом является качество классификации;
- `mobilenetv3_finetune` — лучший выбор, если критичны latency, throughput и размер модели;
- `mobilenetv3_finetune` значительно быстрее и компактнее, но заметно проигрывает `resnet18_finetune` по macro F1.

### 3.11. Статистическая валидация

Для сравнения моделей используются парные тесты на одних и тех же `523` test samples. Это важнее, чем сравнивать агрегированные метрики без учета того, что модели ошибаются на конкретных одинаковых объектах.

Полные результаты:

| comparison | paired samples | delta macro F1 | 95% CI | bootstrap p-value | McNemar p-value |
| --- | ---: | ---: | --- | ---: | ---: |
| `resnet18_frozen` vs `hog_svc` | 523 | +0.065788 | [0.009141, 0.123397] | 0.026 | 0.007454 |
| `resnet18_finetune` vs `hog_svc` | 523 | +0.222100 | [0.167931, 0.276486] | 0.000 | 2.292703e-17 |
| `mobilenetv3_finetune` vs `hog_svc` | 523 | +0.059340 | [0.001537, 0.115102] | 0.044 | 0.022613 |
| `resnet18_finetune` vs `resnet18_frozen` | 523 | +0.156311 | [0.112044, 0.203468] | 0.000 | 3.025553e-12 |
| `mobilenetv3_finetune` vs `resnet18_finetune` | 523 | -0.162759 | [-0.210018, -0.114804] | 0.000 | 9.017818e-14 |

Главное сравнение проекта — `resnet18_finetune` против `hog_svc`. По нему CNN улучшает macro F1 примерно на `+0.2221` на полном paired test split.

### 3.12. Grad-CAM анализ

Grad-CAM используется как качественный diagnostic tool. Он помогает посмотреть, на какие области изображения модель опирается при уверенных и ошибочных предсказаниях.

Текущая директория результатов:

```text
reports\gradcam\resnet18_finetune
```

Сгенерированные группы:

| group | files |
| --- | ---: |
| `correct_high_confidence` | 2 |
| `wrong_high_confidence` | 2 |
| `low_confidence` | 2 |
| `top_confused_pair` | 2 |

Самая частая confused pair в полном Grad-CAM прогоне для `resnet18_finetune`:

```text
Memo_as_Letter
```

Grad-CAM не доказывает причинность рассуждений модели. Это визуальная диагностика, которую стоит использовать вместе с confusion matrix, метриками и ручным анализом ошибок.

### 3.13. Финальный отчет

Финальный отчет собирается из базы экспериментов и сохраняется в:

```text
reports\final_report.md
```

Он должен покрывать основные части проекта:

- постановку бизнес-задачи;
- методологию;
- confusion matrix;
- quality gate;
- inference benchmark;
- statistical validation;
- Grad-CAM;
- ограничения.

Отчет нужен как единый документ, который связывает код, эксперименты, результаты и выводы.

### 3.14. Ограничения проекта

Проект имеет несколько важных ограничений:

- Tobacco3482 не является production KYC dataset;
- результаты нельзя напрямую переносить на реальные KYC-документы без внешней валидации;
- `hog_svc` использует pseudo-confidence, а не калиброванные вероятности;
- `LinearSVC` может выдавать convergence warning, что допустимо для MVP-baseline, но должно быть явно раскрыто;
- routing thresholds являются эвристическими и требуют настройки под бизнес-емкость ручной проверки и риск-профиль;
- CPU benchmark зависит от конкретного железа;
- Grad-CAM подходит для error analysis, но не является строгим доказательством логики модели;
- перед использованием в регулируемом KYC-сценарии нужна полноценная validation procedure на релевантных данных.

### 3.15. Практическая интерпретация текущего состояния

Текущая версия проекта показывает работающий end-to-end контур: данные можно подготовить, модели обучить, результаты оценить, routing применить, статистически сравнить эксперименты и собрать отчет.

С инженерной точки зрения наиболее сильная модель сейчас — `resnet18_finetune`. Она дает лучший баланс classification quality и статистически значимое улучшение над baseline. Однако текущий quality gate слишком консервативен: manual review rate остается высоким, а coverage низким. Следующий практический шаг — отдельно настроить thresholds качества и confidence под целевую долю ручной проверки, не теряя accepted accuracy на автоматически обработанных документах.
