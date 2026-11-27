# Web Attack Detection System

A modular Python data-science project for parsing JSON-array server logs,
applying heuristic attack labels, engineering behavioral features, exploring
traffic patterns, and comparing baseline classification models.


## Overview


The command-line workflow can:

1. Load and validate JSON-array log records.
2. Recover multiple adjacent JSON arrays on a line and report malformed input.
3. Convert timestamps and ports, clean user-agent strings, and derive numeric
   IPv4 representations.
4. Assign heuristic labels for SQL injection, path traversal, XSS, and
   brute-force-related keywords.
5. Add request-count, inter-request time, field-frequency, bot, and entropy
   features.
6. Split data into training and test partitions, then balance training data.
7. Train Logistic Regression, Random Forest, and RBF SVM baselines.
8. Save processed data, model artifacts, evaluation results, and charts.

## Repository layout

```text
.
├── data/
│   └── processed/             # Generated processed data (git-ignored)
├── models/                    # Serialized model files
├── reports/                   # Evaluation report and generated charts
├── src/
│   ├── attack_detection.py    # Rule-based labels
│   ├── balancing.py           # Train/test split and training resampling
│   ├── evaluate.py            # Metrics and evaluation report
│   ├── feature_engineering.py # Behavioral and user-agent features
│   ├── load_logs.py           # JSON-array ingestion and validation
│   ├── pipeline.py            # End-to-end workflow
│   ├── preprocessing.py       # Timestamp, port, string, and IP handling
│   ├── train_model.py         # Baseline model training and serialization
│   └── visualization.py       # Aggregations and chart generation
├── cj.log                     # Input data (provide locally)
├── main.py                    # Command-line entry point
├── requirements.txt
└── Practical_Log_Analysis_ipynbd.ipynb
```

## Requirements

- Python 3.10 or later
- pip
- A compatible `cj.log` file, or another input file in the documented format

Python packages are listed in [`requirements.txt`](requirements.txt).

## Installation

Open PowerShell, move to the project directory, and install the dependencies:

```powershell
cd "C:\Users\meetp\Desktop\log & internship project\log"
python --version
python -m pip install -r requirements.txt
```

If `python` is not recognized on Windows, try using the Python launcher:

```powershell
py --version
py -m pip install -r requirements.txt
```

## Input data contract

The parser expects one or more JSON arrays per non-empty line. Each valid
record must contain exactly eight positional values:

| Position | DataFrame column |
|---:|---|
| 1 | `col1_unknown` |
| 2 | `col2_unknown` |
| 3 | `timestamp` |
| 4 | `ip_address` |
| 5 | `port` |
| 6 | `user_agent` |
| 7 | `language` |
| 8 | `referrer_ip` |

The meanings of `col1_unknown`, `col2_unknown`, and `referrer_ip` have not
been verified. The implementation preserves these names and does not treat
them as confirmed status, request, or URL fields. Malformed lines and arrays
with an unexpected number of values are reported in the load summary.

Place the input file in the project root as `cj.log`, or provide its path with
`--log`.

## Run the project

### Full workflow

From the project directory:

```powershell
python main.py --log "cj.log"
```

The full workflow writes processed data, generates charts, trains the three
baseline models, and creates an evaluation report. Processing the full dataset
can take a while and requires enough memory for the records and intermediate
DataFrames.

### Process data without training or charts

```powershell
python main.py --log "cj.log" --skip-visualizations --skip-training
```

### Skip training but generate charts

```powershell
python main.py --log "cj.log" --skip-training
```

### Configure output directories

```powershell
python main.py `
  --log "C:\path\to\cj.log" `
  --processed "data\processed" `
  --models "models" `
  --reports "reports"
```

### Progress output

By default, the loader prints progress every 50,000 lines. Change the interval
or disable it with:

```powershell
python main.py --log "cj.log" --progress-interval 100000
python main.py --log "cj.log" --progress-interval 0
```

See all options with:

```powershell
python main.py --help
```

## Generated outputs

| Output | Description |
|---|---|
| `data/processed/processed_logs.csv` | Parsed, preprocessed, labeled, and feature-engineered records |
| `models/logisticregression_model.pkl` | Logistic Regression pipeline |
| `models/randomforest_model.pkl` | Random Forest classifier |
| `models/svm_model.pkl` | Scaled RBF SVM pipeline |
| `reports/model_evaluation.txt` | Accuracy, confusion matrices, and classification reports |
| `reports/hourly_traffic.png` | Hourly request volume |
| `reports/hourly_sqli_activity.png` | Hourly SQLi-labeled record counts |
| `reports/top_attacking_ips.png` | IPs with the highest heuristic attack counts |
| `reports/top_col1_unknown_values.png` | Most frequent values of `col1_unknown` |
| `reports/ip_request_heatmap.png` | Top IPs versus frequent `col1_unknown` values |

Generated processed data and chart images are excluded from Git by
[`.gitignore`](.gitignore). Model files are binary artifacts and are not
intended to be opened in a text editor.

## How labels and features should be interpreted

The label rules search selected fields for string signatures:

- `sqli`: SQL-injection-like signatures.
- `path_traversal`: path traversal-like signatures.
- `xss`: cross-site-scripting-like signatures.
- `brute_force`: login-related keywords such as `login`, `auth`, or
  `password`.
- `benign`: no configured signature matched.

These are heuristic pseudo-labels. In particular, the `brute_force` label
does **not** establish repeated authentication failures. A `benign` label
means only that the configured rules did not match.

Feature interpretation also depends on the available fields:

- `status_code_freq` counts `col1_unknown`; it is not a verified status-code
  feature.
- `url_entropy` calculates character entropy on `referrer_ip`; the field has
  not been verified to contain URLs.
- `is_bot` is based on user-agent parsing, with a simple substring fallback.
- `ip_address_numeric` is a numeric encoding for analysis; it should not be
  interpreted as a meaningful linear distance between IPs.

## Model and evaluation notes

The project compares Logistic Regression, Random Forest, and RBF SVM. Scaling
is included in the Logistic Regression and SVM pipelines. Undersampling and
oversampling are applied after the train/test split, to training data only.
Evaluation is performed against the original, unresampled test partition.

The evaluation report includes accuracy, confusion matrices, and per-class
precision, recall, and F1-score. Results measure agreement with the
rule-generated labels, not independently verified attack detection.

Python pickle files should only be loaded from a trusted source. Loading an
untrusted `.pkl` file can execute arbitrary code.

## Limitations

- The input schema is positional and specific to the source dataset.
- Three field meanings remain unknown and must be confirmed before assigning
  business meaning to related charts or features.
- Rule-generated labels can produce false positives and false negatives.
- The log loader currently accumulates records in memory; very large inputs
  may require a future chunked-loading implementation.
- Resampling and trained model quality depend on the class distribution and
  numeric engineered features.
- No production monitoring, alerting, authentication, web interface, or
  deployment integration is included.


