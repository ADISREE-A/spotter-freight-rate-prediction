# Spotter Freight Rate Prediction Assessment

## Contents
- `data/`: supplied development, validation, template and December input CSVs.
- `train_model.py`: feature engineering, chronological validation, CatBoost training and prediction generation.
- `models/freight_rate_catboost.cbm`: trained final model.
- `outputs/`: generated validation predictions, December predictions and validation metrics.
- `score.py`: assessment-format validation and December chart generator.

## Setup
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run
```bash
python train_model.py
python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs_completed.csv --output-dir outputs/scorer_results
```

The prediction CSV contains exactly `load_id,predicted_rate` and preserves template ID order.

## Validation design
The labelled development data covers January-October 2025. January-September is used to fit the validation model and October is held out as a later-period test. The selected iteration count is then used to refit on all labelled rows before predicting the November-December validation set.

## Data handling and assumptions
- 300 training weights are missing; CatBoost can handle missing numeric values and a missingness flag is included.
- 292 weights are negative. The implementation uses absolute weight as a correction assumption and retains the missingness indicator. This assumption should be disclosed and reviewed with the assessment owner if possible.
- 374 market-index values are missing. Market index and quote signal are excluded from the model because the fixed December inputs do not provide these fields; this keeps one consistent feature set for both prediction tasks.
- Coordinates supplied in validation are used when present. For the December template, city coordinates are looked up from the labelled development data.
- Eight validation city names are unseen in the training city vocabulary; CatBoost handles unseen categorical values, while supplied validation coordinates still provide geographic information.

## Important
The supplied scorer checks formatting and positive values but does not calculate the hidden final prediction metric. The holdout metrics in `outputs/metrics.json` are the model's local October results, not Spotter's final score.
