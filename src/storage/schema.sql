CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    model_name TEXT NOT NULL,
    backbone TEXT,
    training_strategy TEXT,
    image_size INTEGER,
    batch_size INTEGER,
    optimizer TEXT,
    learning_rate REAL,
    weight_decay REAL,
    scheduler TEXT,
    augmentations TEXT,
    seed INTEGER,
    device TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS metrics (
    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    split TEXT NOT NULL,
    accuracy REAL,
    macro_f1 REAL,
    weighted_f1 REAL,
    top2_accuracy REAL,
    loss REAL,
    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
);

CREATE TABLE IF NOT EXISTS class_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    split TEXT NOT NULL,
    class_name TEXT NOT NULL,
    precision REAL,
    recall REAL,
    f1 REAL,
    support INTEGER,
    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    sample_id TEXT NOT NULL,
    split TEXT NOT NULL,
    true_label TEXT NOT NULL,
    predicted_label TEXT NOT NULL,
    confidence REAL NOT NULL,
    is_correct INTEGER NOT NULL,
    blur_score REAL,
    brightness_mean REAL,
    brightness_std REAL,
    route TEXT,
    route_reason TEXT,
    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
);

CREATE TABLE IF NOT EXISTS inference_benchmarks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    device TEXT NOT NULL,
    batch_size INTEGER NOT NULL,
    num_samples INTEGER NOT NULL,
    latency_ms_mean REAL,
    latency_ms_p50 REAL,
    latency_ms_p95 REAL,
    throughput_images_per_sec REAL,
    model_size_mb REAL,
    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
);
