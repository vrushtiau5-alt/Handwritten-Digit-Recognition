"""
Model Analytics & Statistical Aggregation Engine for Handwritten Digit Recognition.

Computes total prediction counts, average confidence percentages, average processing latency,
most predicted digit, 10-digit class distribution arrays, and confidence tier distributions.

Author: AI/ML Engineering Team
License: MIT
"""

from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from src.history import PredictionHistoryManager
from src.utils import logger, NUM_CLASSES


class AnalyticsEngine:
    """Encapsulates statistical aggregation of prediction history for dashboard metrics and Chart.js visuals."""

    def __init__(self, history_manager: Optional[PredictionHistoryManager] = None) -> None:
        """Initialize AnalyticsEngine.

        Args:
            history_manager (Optional[PredictionHistoryManager]): Prediction history manager instance.
        """
        self.history_manager = (
            history_manager if history_manager is not None else PredictionHistoryManager()
        )

    def get_analytics_summary(self) -> Dict[str, Any]:
        """Compute full statistical summary across all historical prediction records.

        Returns:
            Dict[str, Any]: Analytics metrics dictionary:
                - total_predictions (int)
                - avg_confidence (float)
                - avg_latency_ms (float)
                - most_predicted_digit (int or str)
                - class_distribution (List[int])
                - confidence_distribution (Dict[str, int])
                - recent_predictions (List[Dict[str, Any]])
        """
        records = self.history_manager.load_records()
        total_count = len(records)

        if total_count == 0:
            return {
                "total_predictions": 0,
                "avg_confidence": 0.0,
                "avg_latency_ms": 0.0,
                "most_predicted_digit": "N/A",
                "class_distribution": [0] * NUM_CLASSES,
                "confidence_distribution": {"high": 0, "medium": 0, "low": 0},
                "recent_predictions": [],
            }

        # Calculate Averages
        confidences = [r["confidence"] for r in records if "confidence" in r]
        latencies = [r["latency_ms"] for r in records if "latency_ms" in r]
        predictions = [r["prediction"] for r in records if "prediction" in r]

        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        avg_lat = sum(latencies) / len(latencies) if latencies else 0.0

        # Compute Most Predicted Digit
        most_common_digit = "N/A"
        if predictions:
            counts = Counter(predictions)
            most_common_digit = counts.most_common(1)[0][0]

        # Compute 10-Digit Class Distribution
        class_dist = [0] * NUM_CLASSES
        for p in predictions:
            if 0 <= p < NUM_CLASSES:
                class_dist[p] += 1

        # Compute Confidence Tiers
        high_conf = sum(1 for c in confidences if c >= 95.0)
        med_conf = sum(1 for c in confidences if 80.0 <= c < 95.0)
        low_conf = sum(1 for c in confidences if c < 80.0)

        recent = records[:10]

        summary = {
            "total_predictions": total_count,
            "avg_confidence": round(avg_conf, 2),
            "avg_latency_ms": round(avg_lat, 2),
            "most_predicted_digit": most_common_digit,
            "class_distribution": class_dist,
            "confidence_distribution": {
                "high": high_conf,
                "medium": med_conf,
                "low": low_conf,
            },
            "recent_predictions": recent,
        }

        logger.info(f"Generated analytics summary across {total_count} prediction records.")
        return summary


if __name__ == "__main__":
    from typing import Optional
    engine = AnalyticsEngine()
    summary = engine.get_analytics_summary()
    logger.info(f"Analytics summary: Total={summary['total_predictions']}, Avg Conf={summary['avg_confidence']}%")
