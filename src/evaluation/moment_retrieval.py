from collections.abc import Iterable
from copy import deepcopy
from typing import Any

from src.evaluation.predictions import make_sample_key


DEFAULT_IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * idx, 2) for idx in range(10))
LENGTH_RANGES = {
    "short": (0.0, 10.0),
    "middle": (10.0, 30.0),
    "long": (30.0, 150.0),
    "full": (0.0, 150.0),
}


def temporal_iou(window_a: Iterable[float], window_b: Iterable[float]) -> float:
    a_start, a_end = [float(value) for value in list(window_a)[:2]]
    b_start, b_end = [float(value) for value in list(window_b)[:2]]

    intersection = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    if union <= 0:
        return 0.0
    return intersection / union


def max_temporal_iou(pred_window: Iterable[float], gt_windows: list[list[float]]) -> float:
    if not gt_windows:
        return 0.0
    return max(temporal_iou(pred_window, gt_window) for gt_window in gt_windows)


def recall_at_k(
    pred_windows: list[list[float]],
    gt_windows: list[list[float]],
    k: int,
    iou_threshold: float,
) -> bool:
    if not pred_windows or not gt_windows:
        return False
    top_windows = pred_windows[:k]
    return any(
        max_temporal_iou(pred_window, gt_windows) >= iou_threshold
        for pred_window in top_windows
    )


def build_ground_truth_index(samples: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index = {}
    for sample in samples:
        key = sample.get("sample_id") or make_sample_key(sample["qid"], sample["video_id"])
        index[key] = sample
    return index


def match_prediction_ground_truth(
    predictions: list[dict[str, Any]],
    ground_truth_samples: list[dict[str, Any]],
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[str]]:
    gt_index = build_ground_truth_index(ground_truth_samples)
    valid_pairs = []
    missing_ground_truth = []

    for prediction in predictions:
        key = prediction.get("sample_id") or make_sample_key(
            prediction["qid"], prediction["video_id"]
        )
        gt_sample = gt_index.get(key)
        if gt_sample is None:
            missing_ground_truth.append(key)
            continue
        if not gt_sample.get("gt_windows"):
            continue
        valid_pairs.append((prediction, gt_sample))

    return valid_pairs, missing_ground_truth


def evaluate_recall_at_k(
    predictions: list[dict[str, Any]],
    ground_truth_samples: list[dict[str, Any]],
    ks: tuple[int, ...] = (1, 5),
    iou_thresholds: tuple[float, ...] = (0.5, 0.7),
) -> dict[str, Any]:
    valid_pairs, missing_ground_truth = match_prediction_ground_truth(
        predictions, ground_truth_samples
    )

    metrics: dict[str, Any] = {
        "num_predictions": len(predictions),
        "num_ground_truth": len(ground_truth_samples),
        "num_evaluated": len(valid_pairs),
        "num_missing_ground_truth": len(missing_ground_truth),
        "missing_ground_truth_examples": missing_ground_truth[:10],
        "recall": {},
    }

    for k in ks:
        for threshold in iou_thresholds:
            hits = sum(
                recall_at_k(
                    prediction["pred_windows"],
                    gt_sample["gt_windows"],
                    k=k,
                    iou_threshold=threshold,
                )
                for prediction, gt_sample in valid_pairs
            )
            rate = hits / len(valid_pairs) if valid_pairs else 0.0
            metrics["recall"][f"R@{k},IoU={threshold:g}"] = {
                "hits": hits,
                "total": len(valid_pairs),
                "rate": rate,
                "percent": round(rate * 100, 2),
            }

    return metrics


def interpolated_precision_recall(precision: list[float], recall: list[float]) -> float:
    mprecision = [0.0] + precision + [0.0]
    mrecall = [0.0] + recall + [1.0]
    for idx in range(len(mprecision) - 2, -1, -1):
        mprecision[idx] = max(mprecision[idx], mprecision[idx + 1])

    ap = 0.0
    for idx in range(1, len(mrecall)):
        if mrecall[idx] != mrecall[idx - 1]:
            ap += (mrecall[idx] - mrecall[idx - 1]) * mprecision[idx]
    return ap


def average_precision_for_query(
    pred_windows: list[list[float]],
    gt_windows: list[list[float]],
    iou_thresholds: tuple[float, ...] = DEFAULT_IOU_THRESHOLDS,
    max_pred_windows: int | None = 10,
) -> list[float]:
    if not gt_windows:
        return [0.0 for _ in iou_thresholds]

    windows = pred_windows[:max_pred_windows] if max_pred_windows is not None else pred_windows
    windows = sorted(windows, key=lambda window: float(window[2]) if len(window) > 2 else 0.0, reverse=True)
    if not windows:
        return [0.0 for _ in iou_thresholds]

    ap_scores = []
    for threshold in iou_thresholds:
        locked_gt = set()
        tp = []
        fp = []

        for pred_window in windows:
            ious = [temporal_iou(pred_window, gt_window) for gt_window in gt_windows]
            sorted_gt_indices = sorted(range(len(ious)), key=lambda idx: ious[idx], reverse=True)
            matched = False
            for gt_idx in sorted_gt_indices:
                if ious[gt_idx] < threshold:
                    break
                if gt_idx in locked_gt:
                    continue
                locked_gt.add(gt_idx)
                matched = True
                break

            tp.append(1.0 if matched else 0.0)
            fp.append(0.0 if matched else 1.0)

        precision = []
        recall = []
        tp_total = 0.0
        fp_total = 0.0
        for tp_value, fp_value in zip(tp, fp):
            tp_total += tp_value
            fp_total += fp_value
            precision.append(tp_total / (tp_total + fp_total))
            recall.append(tp_total / len(gt_windows))
        ap_scores.append(interpolated_precision_recall(precision, recall))

    return ap_scores


def recall_at_one_by_threshold(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    iou_thresholds: tuple[float, ...] = DEFAULT_IOU_THRESHOLDS,
) -> dict[str, float]:
    values = {}
    for threshold in iou_thresholds:
        hits = 0
        for prediction, gt_sample in pairs:
            pred_windows = prediction.get("pred_windows") or []
            if pred_windows and max_temporal_iou(pred_windows[0], gt_sample["gt_windows"]) >= threshold:
                hits += 1
        values[f"{threshold:g}"] = round(100 * hits / len(pairs), 2) if pairs else 0.0
    return values


def filter_pairs_by_gt_length(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    length_range: tuple[float, float],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    min_length, max_length = length_range
    if min_length == 0 and max_length == 150:
        return pairs

    filtered_pairs = []
    for prediction, gt_sample in pairs:
        gt_windows = [
            window
            for window in gt_sample["gt_windows"]
            if min_length < (float(window[1]) - float(window[0])) <= max_length
        ]
        if not gt_windows:
            continue
        filtered_gt = deepcopy(gt_sample)
        filtered_gt["gt_windows"] = gt_windows
        filtered_pairs.append((prediction, filtered_gt))
    return filtered_pairs


def evaluate_moment_map(
    predictions: list[dict[str, Any]],
    ground_truth_samples: list[dict[str, Any]],
    iou_thresholds: tuple[float, ...] = DEFAULT_IOU_THRESHOLDS,
    max_pred_windows: int | None = 10,
) -> dict[str, Any]:
    pairs, missing_ground_truth = match_prediction_ground_truth(predictions, ground_truth_samples)
    metrics: dict[str, Any] = {
        "num_predictions": len(predictions),
        "num_ground_truth": len(ground_truth_samples),
        "num_evaluated": len(pairs),
        "num_missing_ground_truth": len(missing_ground_truth),
        "missing_ground_truth_examples": missing_ground_truth[:10],
        "ranges": {},
    }

    for range_name, length_range in LENGTH_RANGES.items():
        range_pairs = filter_pairs_by_gt_length(pairs, length_range)
        ap_by_query = [
            average_precision_for_query(
                prediction["pred_windows"],
                gt_sample["gt_windows"],
                iou_thresholds=iou_thresholds,
                max_pred_windows=max_pred_windows,
            )
            for prediction, gt_sample in range_pairs
        ]

        map_by_threshold = {}
        for threshold_idx, threshold in enumerate(iou_thresholds):
            if ap_by_query:
                threshold_map = sum(scores[threshold_idx] for scores in ap_by_query) / len(ap_by_query)
            else:
                threshold_map = 0.0
            map_by_threshold[f"{threshold:g}"] = round(100 * threshold_map, 2)

        average_map = (
            sum(map_by_threshold.values()) / len(map_by_threshold)
            if map_by_threshold
            else 0.0
        )
        map_by_threshold["average"] = round(average_map, 2)

        metrics["ranges"][range_name] = {
            "length_range": list(length_range),
            "num_evaluated": len(range_pairs),
            "MR-mAP": map_by_threshold,
            "MR-R1": recall_at_one_by_threshold(range_pairs, iou_thresholds=iou_thresholds),
        }

    full = metrics["ranges"]["full"]
    metrics["brief"] = {
        "MR-full-mAP": full["MR-mAP"]["average"],
        "MR-full-mAP@0.5": full["MR-mAP"].get("0.5", 0.0),
        "MR-full-mAP@0.75": full["MR-mAP"].get("0.75", 0.0),
        "MR-long-mAP": metrics["ranges"]["long"]["MR-mAP"]["average"],
        "MR-middle-mAP": metrics["ranges"]["middle"]["MR-mAP"]["average"],
        "MR-short-mAP": metrics["ranges"]["short"]["MR-mAP"]["average"],
        "MR-full-R1@0.5": full["MR-R1"].get("0.5", 0.0),
        "MR-full-R1@0.7": full["MR-R1"].get("0.7", 0.0),
    }
    return metrics
