"""
Supervised detector. Trains XGBoost on the labeled (non-adversarial)
training split. Evaluates precision/recall/F1 on the regular held-out
test set and the adversarial test set.
Saves: ml/artifacts/xgb_model.json, ml/artifacts/xgb_predictions.csv

TODO: implement
"""
