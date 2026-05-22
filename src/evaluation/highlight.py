from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_curve

from src.evaluation.moment_retrieval import build_ground_truth_index
from src.evaluation.predictions import make_sample_key


def make_gt_saliency_matrix(gt_sample: dict[str, Any], clip_length: int = 2) -> np.ndarray:
    num_clips = int(float(gt_sample["duration"]) / clip_length)
    scores = np.zeros((num_clips, 3), dtype=float)
    clip_ids = gt_sample.get("relevant_clip_ids") or []
    saliency_scores = gt_sample.get("saliency_scores") or []

    for clip_id, clip_scores in zip(clip_ids, saliency_scores):
        clip_idx = int(clip_id)
        if 0 <= clip_idx < num_clips:
            scores[clip_idx] = np.asarray(clip_scores, dtype=float)
    return scores


def average_precision(y_true: np.ndarray, y_predict: np.ndarray) -> float:
    if len(y_true) < len(y_predict):
        y_predict = y_predict[: len(y_true)]
    elif len(y_true) > len(y_predict):
        padded = np.zeros(len(y_true), dtype=float)
        padded[: len(y_predict)] = y_predict
        y_predict = padded

    unique_labels = set(float(value) for value in y_true)
    if len(unique_labels) == 1:
        return 1.0 if 1.0 in unique_labels else 0.0

    precision, recall, _ = precision_recall_curve(y_true, y_predict)
    recall = recall.astype(np.float32)
    for idx in range(1, len(precision)):
        precision[idx] = max(precision[idx - 1], precision[idx])

    diff_indices = np.where(np.diff(recall))[0]
    if len(diff_indices) == 0:
        return 0.0
    return float(np.mean(precision[diff_indices]))


def evaluate_highlight_detection(
    predictions: list[dict[str, Any]],
    ground_truth_samples: list[dict[str, Any]],
    thresholds: tuple[tuple[int, str], ...] = ((2, "Fair"), (3, "Good"), (4, "VeryGood")),
) -> dict[str, Any]:
    gt_index = build_ground_truth_index(ground_truth_samples)
    matched = []
    missing_ground_truth = []

    for prediction in predictions:
        key = prediction.get("sample_id") or make_sample_key(
            prediction["qid"], prediction["video_id"]
        )
        gt_sample = gt_index.get(key)
        if gt_sample is None:
            missing_ground_truth.append(key)
            continue
        if not gt_sample.get("saliency_scores"):
            continue
        matched.append((prediction, gt_sample))

    metrics: dict[str, Any] = {
        "num_predictions": len(predictions),
        "num_ground_truth": len(ground_truth_samples),
        "num_evaluated": len(matched),
        "num_missing_ground_truth": len(missing_ground_truth),
        "missing_ground_truth_examples": missing_ground_truth[:10],
        "scores": {},
    }

    for min_score, score_name in thresholds:
        hit_values = []
        ap_values = []
        for prediction, gt_sample in matched:
            pred_scores = np.asarray(prediction.get("pred_saliency_scores") or [], dtype=float)
            gt_scores = make_gt_saliency_matrix(gt_sample)
            gt_binary = (gt_scores >= min_score).astype(float)

            if len(pred_scores) > 0:
                best_clip_idx = int(np.argmax(pred_scores))
                if best_clip_idx < len(gt_binary):
                    hit_values.append(float(np.max(gt_binary[best_clip_idx])))
                else:
                    hit_values.append(0.0)
            else:
                hit_values.append(0.0)

            for worker_idx in range(gt_binary.shape[1]):
                ap_values.append(average_precision(gt_binary[:, worker_idx], pred_scores))

        hit_at_one = 100 * float(np.mean(hit_values)) if hit_values else 0.0
        mean_ap = 100 * float(np.mean(ap_values)) if ap_values else 0.0
        metrics["scores"][f"HL-min-{score_name}"] = {
            "HL-mAP": round(mean_ap, 2),
            "HL-Hit1": round(hit_at_one, 2),
        }

    metrics["brief"] = {
        f"{metric_name}-{sub_name.split('-')[1]}": value
        for metric_name, score_values in metrics["scores"].items()
        for sub_name, value in score_values.items()
    }
    return metrics
