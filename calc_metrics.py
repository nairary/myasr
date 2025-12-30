import argparse
import os
from pathlib import Path
from src.metrics.utils import calc_cer, calc_wer

def main(config):
    pred_dir = Path(config.predicted)
    target_dir = Path(config.target) if config.target else None
    
    # Collect predictions
    predictions = {}
    if pred_dir.is_dir():
        for pred_file in pred_dir.glob("*.txt"):
            utterance_id = pred_file.stem
            with open(pred_file, "r", encoding="utf-8") as f:
                predictions[utterance_id] = f.read().strip()
    else:
        print(f"Error: Predictions path {pred_dir} is not a directory.")
        return
    
    # Collect targets
    targets = {}
    if target_dir and target_dir.is_dir():
        for target_file in target_dir.glob("*.txt"):
            utterance_id = target_file.stem
            with open(target_file, "r", encoding="utf-8") as f:
                targets[utterance_id] = f.read().strip()
    elif target_dir and target_dir.is_file():
        with open(target_dir, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    utterance_id, text = parts
                    targets[utterance_id] = text
                else:
                    print(f"Warning: Malformed line in targets: {line}")
    else:
        print("Warning: No target file/directory provided or it doesn't exist.")
    
    if not predictions:
        print("Error: No predictions found.")
        return
    
    # Match predictions with targets by utterance ID
    matched_predictions = []
    matched_targets = []
    
    # Only process utterances that exist in BOTH predictions and targets
    # or all predictions if no targets provided
    if targets:
        common_ids = set(predictions.keys()) & set(targets.keys())
        
        if len(common_ids) < len(predictions):
            missing_in_targets = set(predictions.keys()) - set(targets.keys())
            print(f"Warning: {len(missing_in_targets)} predictions have no matching targets: {sorted(missing_in_targets)}")
        
        if len(common_ids) < len(targets):
            missing_in_preds = set(targets.keys()) - set(predictions.keys())
            print(f"Warning: {len(missing_in_preds)} targets have no matching predictions: {sorted(missing_in_preds)}")
        
        for utterance_id in sorted(common_ids):
            matched_predictions.append(predictions[utterance_id])
            matched_targets.append(targets[utterance_id])
    else:
        # No targets provided, just use empty strings
        for utterance_id in sorted(predictions.keys()):
            matched_predictions.append(predictions[utterance_id])
            matched_targets.append("")  # empty target
    
    if not matched_predictions:
        print("Error: No matching prediction-target pairs found.")
        return
    
    # Calculate metrics
    wer = calc_wer(matched_targets, matched_predictions) * 100
    cer = calc_cer(matched_targets, matched_predictions) * 100
    
    print(f"\nTotal matched utterances: {len(matched_predictions)}")
    print(f"WER: {wer:.2f}%")
    print(f"CER: {cer:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate WER/CER from predictions directory")
    parser.add_argument("--predicted", type=str, required=True, help="Path to directory with prediction .txt files (one per utterance)")
    parser.add_argument("--target", type=str, default=None, help="Path to directory with ground truth .txt files OR a single file with 'utterance_id text' per line")
    args = parser.parse_args()
    main(args)
