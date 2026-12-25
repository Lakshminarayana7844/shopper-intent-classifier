# Shopper intent classifier

Predicting whether an online shopping session ends in a purchase, using the UCI Online Shoppers Purchasing Intention dataset (12,330 sessions, 17 features, one true/false target).

## What it does

Each row is one browsing session: page counts and time spent, bounce and exit rates, page value, month, visitor type, traffic source and similar. The task is binary classification: did the session end with a purchase? About 15.5% of sessions did, so this is an imbalanced problem and accuracy is a misleading measure.

The pipeline:

- `src/shopper_intent/data.py` loads the CSV and checks the columns and the target.
- `src/shopper_intent/features.py` scales the numeric columns and one-hot encodes the categorical ones, then makes a stratified 80/20 split.
- `src/shopper_intent/model.py` trains gradient-boosted trees, picks a probability cut-off on a validation slice, then refits on the full training set and scores the held-out 20%.
- `src/shopper_intent/cli.py` runs the whole thing and writes `metrics.json`.

## Results

Held-out test set: 2,466 sessions never seen during training or threshold tuning.

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| Gradient-boosted trees, cut-off 0.30 | 0.928 | 0.734 | 0.668 | 0.622 | 0.720 |
| Always predict "no purchase" | 0.500 | 0.155 | 0.000 | 0.000 | 0.000 |

The baseline row is the honest floor: 15.5% of sessions convert, so a model that never predicts a purchase gets PR-AUC equal to that base rate and an F1 of zero. The model lifts PR-AUC from 0.155 to 0.734 and catches 72% of real purchases at 62% precision. The cut-off is tuned for F1; if a use case cares more about precision, raise it, and recall drops.

The number that matters least here is accuracy: predicting "no purchase" every time would already be about 84.5% accurate.

## Run it

```bash
python -m pip install -r requirements.txt
make test      # 10 tests
make train     # writes metrics.json
make docker    # builds the image and trains inside it
```

The tests cover loading and validation, the feature pipeline, threshold selection, the metric helper, and one end-to-end check that the model beats the baseline on the held-out split.

## Data

`data/online_shoppers_intention.csv` is the published file, unmodified. Source and citation are in `data/Readme.txt`. UCI Machine Learning Repository, dataset 468.

## Notes and limits

- This is session-level data from one retailer's traffic, not a general model of shopper behaviour.
- The split is random, not time-based, because the dataset has no timestamps. A real deployment would need to be validated on later sessions.
- Threshold selection uses 20% of the training data, so the test score is not tuned on the test set.
