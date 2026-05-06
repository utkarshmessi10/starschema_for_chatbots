from typing import Dict, List, Tuple, Optional, Any
import statistics
from dataclasses import dataclass
from enum import Enum


class ComparisonDimension(Enum):
    SPEED = "speed"
    ACCURACY = "accuracy"
    CONSISTENCY = "consistency"
    RELIABILITY = "reliability"


class PerformanceLevel(Enum):
    EXCELLENT = "excellent"
    GOOD = "good"
    MODERATE = "moderate"
    POOR = "poor"


@dataclass
class ModelMetrics:
    name: str
    value: float
    deviation: float  # Percentage deviation from actual answer
    execution_time_ms: float
    is_correct: bool = True  # Whether query result is considered correct
    
    def __post_init__(self):
        if self.execution_time_ms < 0:
            raise ValueError("Execution time cannot be negative")
        if self.deviation < 0:
            raise ValueError("Deviation cannot be negative")


@dataclass
class ComparisonResult:
    dimension: ComparisonDimension
    winner: Optional[str]
    is_tie: bool
    rankings: List[Tuple[str, float]]  # List of (model_name, score) sorted by performance
    relative_differences: Dict[str, float]  # Percentage differences from best
    statistical_significance: bool
    confidence_level: float


class ComparisonMetrics:
    # Default threshold for considering a result "correct" (5% deviation)
    CORRECTNESS_THRESHOLD = 0.05
    
    @staticmethod
    def calculate_deviation(predicted: Any, actual: Any) -> float:
        """
        Calculate percentage deviation from actual answer.
        Returns deviation as a decimal (0.05 = 5% deviation).
        Lower is better.
        """
        try:
            actual_val = float(actual)
            pred_val = float(predicted)

            if actual_val == 0 and pred_val == 0:
                return 0.0  # No deviation
            if actual_val == 0:
                return 1.0  # 100% deviation if actual is 0 but predicted isn't
            
            deviation = abs(pred_val - actual_val) / abs(actual_val)
            return deviation
        except (ValueError, TypeError, ZeroDivisionError):
            return 0.0 if str(predicted) == str(actual) else 1.0
    
    @staticmethod
    def is_result_correct(predicted: Any, actual: Any, threshold: float = None) -> bool:
        """
        Determine if a result is considered correct based on deviation threshold.
        A result is correct if deviation is within the threshold.
        """
        if threshold is None:
            threshold = ComparisonMetrics.CORRECTNESS_THRESHOLD
        
        deviation = ComparisonMetrics.calculate_deviation(predicted, actual)
        return deviation <= threshold
    
    @staticmethod
    def calculate_accuracy_rate(correct_count: int, total_count: int) -> float:
        """
        Calculate accuracy as the rate of correct queries out of total queries.
        Returns value between 0.0 and 1.0 (or 0% to 100%).
        """
        if total_count == 0:
            return 0.0
        return correct_count / total_count
    
    @staticmethod
    def calculate_accuracy(predicted: Any, actual: Any) -> float:
        """
        DEPRECATED: Use calculate_deviation instead.
        Kept for backward compatibility - now returns (1 - deviation).
        """
        deviation = ComparisonMetrics.calculate_deviation(predicted, actual)
        return max(0.0, 1.0 - deviation)
    
    @staticmethod
    def determine_tie_threshold(values: List[float]) -> float:
        if not values or len(values) < 2:
            return 0.0
        
        try:
            mean_val = statistics.mean(values)
            if abs(mean_val) < 1e-6:
                stdev = statistics.stdev(values) if len(values) > 1 else 0.0
                return stdev if stdev > 0 else 0.01
            stdev = statistics.stdev(values) if len(values) > 1 else 0.0
            cv = stdev / abs(mean_val)
            if cv < 0.05:  # Very similar values
                return 0.005  # 0.5% threshold
            elif cv < 0.1:  # Somewhat similar
                return 0.01   # 1% threshold
            elif cv < 0.2:  # Moderate variation
                return 0.02   # 2% threshold
            else:  # High variation
                return 0.03   # 3% threshold
        except statistics.StatisticsError:
            return 0.01
    
    @staticmethod
    def rank_by_metric(
        models: List[ModelMetrics],
        metric_name: str,
        higher_is_better: bool = True
    ) -> List[Tuple[str, float]]:
        if not models:
            return []
        
        metric_values = []
        for model in models:
            if metric_name == 'deviation':
                value = model.deviation
            elif metric_name == 'execution_time_ms':
                value = model.execution_time_ms
            else:
                raise ValueError(f"Unknown metric: {metric_name}")
            
            metric_values.append((model.name, value))

        return sorted(metric_values, key=lambda x: x[1], reverse=higher_is_better)
    
    @staticmethod
    def calculate_relative_differences(
        rankings: List[Tuple[str, float]],
        higher_is_better: bool = True
    ) -> Dict[str, float]:
        if not rankings:
            return {}

        best_value = rankings[0][1]
        differences = {}

        for model_name, value in rankings:
            if best_value == 0:
                differences[model_name] = 0.0 if value == 0 else float('inf')
            else:
                if higher_is_better:
                    diff_pct = ((best_value - value) / best_value) * 100
                else:
                    diff_pct = ((value - best_value) / best_value) * 100
                differences[model_name] = max(0.0, diff_pct)  # Ensure non-negative

        return differences
    
    @staticmethod
    def compare_models(
        models: List[ModelMetrics],
        dimension: ComparisonDimension
    ) -> ComparisonResult:
        if not models:
            return ComparisonResult(
                dimension=dimension,
                winner=None,
                is_tie=False,
                rankings=[],
                relative_differences={},
                statistical_significance=False,
                confidence_level=0.0
            )

        if dimension == ComparisonDimension.SPEED:
            metric_name = 'execution_time_ms'
            higher_is_better = False  # Lower time is better
        elif dimension == ComparisonDimension.ACCURACY:
            # For deviation, lower is better (0% deviation = perfect)
            metric_name = 'deviation'
            higher_is_better = False
        else:
            raise ValueError(f"Unsupported comparison dimension: {dimension}")

        rankings = ComparisonMetrics.rank_by_metric(models, metric_name, higher_is_better)

        values = [value for _, value in rankings]

        tie_threshold = ComparisonMetrics.determine_tie_threshold(values)

        best_value = rankings[0][1]
        winners = []

        for model_name, value in rankings:
            if best_value == 0:
                rel_diff = 0.0 if value == 0 else 1.0
            else:
                rel_diff = abs(value - best_value) / abs(best_value)
            
            if rel_diff <= tie_threshold:
                winners.append(model_name)

        relative_diffs = ComparisonMetrics.calculate_relative_differences(
            rankings, higher_is_better
        )
        try:
            cv = statistics.stdev(values) / statistics.mean(values) if len(values) > 1 else 0
            is_significant = len(winners) == 1 and cv > 0.01
            confidence = min(1.0, 1.0 - cv) if is_significant else 0.5
        except (statistics.StatisticsError, ZeroDivisionError):
            is_significant = False
            confidence = 0.5

        return ComparisonResult(
            dimension=dimension,
            winner=winners[0] if len(winners) == 1 else None,
            is_tie=len(winners) > 1,
            rankings=rankings,
            relative_differences=relative_diffs,
            statistical_significance=is_significant,
            confidence_level=confidence
        )
    
    @staticmethod
    def categorize_performance_by_deviation(
        deviation: float,
        all_deviations: Optional[List[float]] = None
    ) -> PerformanceLevel:
        """
        Categorize performance based on deviation percentage.
        Lower deviation = better performance.
        """
        if deviation <= 0.01:  # Within 1% deviation = excellent
            return PerformanceLevel.EXCELLENT
        if all_deviations and len(all_deviations) > 1:
            try:
                median = statistics.median(all_deviations)
                q1 = statistics.quantiles(all_deviations, n=4)[0] if len(all_deviations) >= 4 else median
                
                if deviation <= q1:  # Best quartile
                    return PerformanceLevel.EXCELLENT
                elif deviation <= median:
                    return PerformanceLevel.GOOD
                elif deviation <= median * 1.5:
                    return PerformanceLevel.MODERATE
                else:
                    return PerformanceLevel.POOR
            except statistics.StatisticsError:
                pass
        # Default thresholds based on deviation
        if deviation <= 0.05:  # Within 5%
            return PerformanceLevel.EXCELLENT
        elif deviation <= 0.15:  # Within 15%
            return PerformanceLevel.GOOD
        elif deviation <= 0.30:  # Within 30%
            return PerformanceLevel.MODERATE
        else:
            return PerformanceLevel.POOR
    
    @staticmethod
    def categorize_performance(
        accuracy: float,
        all_accuracies: Optional[List[float]] = None
    ) -> PerformanceLevel:
        """
        DEPRECATED: Use categorize_performance_by_deviation.
        Kept for backward compatibility.
        """
        # Convert accuracy to deviation for the new method
        deviation = 1.0 - accuracy
        all_deviations = [1.0 - a for a in all_accuracies] if all_accuracies else None
        return ComparisonMetrics.categorize_performance_by_deviation(deviation, all_deviations)
    
    @staticmethod
    def calculate_aggregate_score(
        model: ModelMetrics,
        speed_weight: float = 0.5,
        deviation_weight: float = 0.5
    ) -> float:
        total_weight = speed_weight + deviation_weight
        if abs(total_weight - 1.0) > 1e-6:
            raise ValueError("Weights must sum to 1.0")
        
        # Convert deviation to score (lower deviation = higher score)
        # deviation of 0 = score of 1, deviation of 1 = score of 0
        deviation_score = max(0.0, 1.0 - model.deviation)
        
        k = 0.01  # Decay constant (adjustable based on typical time ranges)
        import math
        speed_score = math.exp(-k * model.execution_time_ms)
        
        aggregate = (speed_weight * speed_score) + (deviation_weight * deviation_score)
        return aggregate
    
    @staticmethod
    def generate_insights(
        models: List[ModelMetrics],
        ground_truth_value: Optional[Any] = None
    ) -> Dict[str, Any]:
        if not models:
            return {"error": "No models to analyze"}

        insights = {}

        speed_comparison = ComparisonMetrics.compare_models(
            models, ComparisonDimension.SPEED
        )
        insights['speed'] = {
            'winner': speed_comparison.winner,
            'is_tie': speed_comparison.is_tie,
            'rankings': speed_comparison.rankings,
            'differences': speed_comparison.relative_differences,
            'significant': speed_comparison.statistical_significance
        }

        # Deviation comparison (lower is better)
        deviation_comparison = ComparisonMetrics.compare_models(
            models, ComparisonDimension.ACCURACY
        )
        insights['deviation'] = {
            'winner': deviation_comparison.winner,
            'is_tie': deviation_comparison.is_tie,
            'rankings': deviation_comparison.rankings,
            'differences': deviation_comparison.relative_differences,
            'significant': deviation_comparison.statistical_significance
        }
        # Keep 'accuracy' key for backward compatibility
        insights['accuracy'] = insights['deviation']

        all_deviations = [m.deviation for m in models]
        insights['performance_levels'] = {
            model.name: ComparisonMetrics.categorize_performance_by_deviation(
                model.deviation, all_deviations
            ).value
            for model in models
        }
        aggregate_scores = {
            model.name: ComparisonMetrics.calculate_aggregate_score(model)
            for model in models
        }
        best_balanced = max(aggregate_scores.items(), key=lambda x: x[1])
        insights['best_balanced'] = {
            'model': best_balanced[0],
            'score': best_balanced[1],
            'all_scores': aggregate_scores
        }

        insights['statistics'] = {
            'avg_deviation': statistics.mean(all_deviations),
            'median_deviation': statistics.median(all_deviations),
            'deviation_stdev': statistics.stdev(all_deviations) if len(all_deviations) > 1 else 0.0,
            'avg_time_ms': statistics.mean([m.execution_time_ms for m in models]),
            'median_time_ms': statistics.median([m.execution_time_ms for m in models]),
        }
        return insights
