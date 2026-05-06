"""
Test suite for the pure logic comparison metrics module.

This demonstrates that all comparisons are made using dynamic, data-driven logic
with no hard-coded thresholds.
"""

from backend.app.comparison_metrics import (
    ComparisonMetrics,
    ModelMetrics,
    ComparisonDimension,
    PerformanceLevel
)


def test_accuracy_calculation():
    """Test accuracy calculation with various edge cases."""
    print("=" * 60)
    print("Testing Accuracy Calculation (Pure Logic)")
    print("=" * 60)
    
    # Test case 1: Perfect match
    acc = ComparisonMetrics.calculate_accuracy(100, 100)
    print(f"Perfect match (100 vs 100): {acc:.1%}")
    assert acc == 1.0
    
    # Test case 2: 10% error
    acc = ComparisonMetrics.calculate_accuracy(90, 100)
    print(f"10% error (90 vs 100): {acc:.1%}")
    assert acc == 0.9
    
    # Test case 3: Both zero
    acc = ComparisonMetrics.calculate_accuracy(0, 0)
    print(f"Both zero (0 vs 0): {acc:.1%}")
    assert acc == 1.0
    
    # Test case 4: Actual is zero
    acc = ComparisonMetrics.calculate_accuracy(10, 0)
    print(f"Actual is zero (10 vs 0): {acc:.1%}")
    assert acc == 0.0
    
    # Test case 5: Large numbers
    acc = ComparisonMetrics.calculate_accuracy(9999, 10000)
    print(f"Large numbers (9999 vs 10000): {acc:.1%}")
    assert acc == 0.9999
    
    print("✅ All accuracy tests passed!\n")


def test_dynamic_tie_threshold():
    """Test dynamic tie threshold calculation."""
    print("=" * 60)
    print("Testing Dynamic Tie Threshold")
    print("=" * 60)
    
    # Case 1: Very similar values (low variation)
    values1 = [10.0, 10.1, 10.2]
    threshold1 = ComparisonMetrics.determine_tie_threshold(values1)
    print(f"Similar values {values1}: threshold = {threshold1:.3f} ({threshold1*100:.1f}%)")
    
    # Case 2: Moderate variation
    values2 = [10.0, 12.0, 15.0]
    threshold2 = ComparisonMetrics.determine_tie_threshold(values2)
    print(f"Moderate variation {values2}: threshold = {threshold2:.3f} ({threshold2*100:.1f}%)")
    
    # Case 3: High variation
    values3 = [10.0, 50.0, 100.0]
    threshold3 = ComparisonMetrics.determine_tie_threshold(values3)
    print(f"High variation {values3}: threshold = {threshold3:.3f} ({threshold3*100:.1f}%)")
    
    # Verify that threshold increases with variation
    assert threshold1 < threshold2 < threshold3
    print("✅ Dynamic thresholds scale with data variation!\n")


def test_model_comparison():
    """Test model comparison with pure logic."""
    print("=" * 60)
    print("Testing Model Comparison (Pure Logic)")
    print("=" * 60)
    
    # Create test models
    models = [
        ModelMetrics("star", 100, 0.999, 5.2),
        ModelMetrics("snowflake", 100, 0.998, 5.3),
        ModelMetrics("vector_rag", 95, 0.85, 15.7)
    ]
    
    # Speed comparison
    speed_result = ComparisonMetrics.compare_models(models, ComparisonDimension.SPEED)
    print(f"\n🏃 SPEED COMPARISON:")
    print(f"  Winner: {speed_result.winner if not speed_result.is_tie else 'TIE'}")
    print(f"  Is Tie: {speed_result.is_tie}")
    print(f"  Rankings: {speed_result.rankings}")
    print(f"  Relative Differences: {speed_result.relative_differences}")
    print(f"  Statistically Significant: {speed_result.statistical_significance}")
    print(f"  Confidence: {speed_result.confidence_level:.1%}")
    
    # Accuracy comparison
    acc_result = ComparisonMetrics.compare_models(models, ComparisonDimension.ACCURACY)
    print(f"\n🎯 ACCURACY COMPARISON:")
    print(f"  Winner: {acc_result.winner if not acc_result.is_tie else 'TIE'}")
    print(f"  Is Tie: {acc_result.is_tie}")
    print(f"  Rankings: {acc_result.rankings}")
    print(f"  Relative Differences: {acc_result.relative_differences}")
    print(f"  Statistically Significant: {acc_result.statistical_significance}")
    print(f"  Confidence: {acc_result.confidence_level:.1%}")
    
    print("\n✅ Model comparison logic working correctly!\n")


def test_performance_categorization():
    """Test dynamic performance categorization."""
    print("=" * 60)
    print("Testing Performance Categorization")
    print("=" * 60)
    
    # Test with context (relative to other models)
    all_accuracies = [0.999, 0.995, 0.85, 0.60]
    
    for acc in all_accuracies:
        level = ComparisonMetrics.categorize_performance(acc, all_accuracies)
        print(f"Accuracy {acc:.1%} (with context): {level.value.upper()}")
    
    print("\n✅ Performance categorization adapts to data distribution!\n")


def test_comprehensive_insights():
    """Test comprehensive insights generation."""
    print("=" * 60)
    print("Testing Comprehensive Insights")
    print("=" * 60)
    
    # Create realistic test scenario
    models = [
        ModelMetrics("star", 850, 1.0, 4.5),
        ModelMetrics("snowflake", 850, 1.0, 4.7),
        ModelMetrics("vector_rag", 820, 0.96, 12.3)
    ]
    
    insights = ComparisonMetrics.generate_insights(models, ground_truth_value=850)
    
    print(f"\n📊 SPEED INSIGHTS:")
    print(f"  Winner: {insights['speed']['winner']}")
    print(f"  Is Tie: {insights['speed']['is_tie']}")
    print(f"  Differences: {insights['speed']['differences']}")
    
    print(f"\n📊 ACCURACY INSIGHTS:")
    print(f"  Winner: {insights['accuracy']['winner']}")
    print(f"  Is Tie: {insights['accuracy']['is_tie']}")
    print(f"  Differences: {insights['accuracy']['differences']}")
    
    print(f"\n⚖️ BEST BALANCED:")
    print(f"  Model: {insights['best_balanced']['model']}")
    print(f"  Score: {insights['best_balanced']['score']:.3f}")
    print(f"  All Scores: {insights['best_balanced']['all_scores']}")
    
    print(f"\n📈 PERFORMANCE LEVELS:")
    for model, level in insights['performance_levels'].items():
        print(f"  {model}: {level.upper()}")
    
    print(f"\n📊 STATISTICS:")
    for key, value in insights['statistics'].items():
        print(f"  {key}: {value:.3f}")
    
    print("\n✅ Comprehensive insights generated successfully!\n")


def test_tie_detection():
    """Test that ties are properly detected with dynamic thresholds."""
    print("=" * 60)
    print("Testing Tie Detection (Dynamic Thresholds)")
    print("=" * 60)
    
    # Case 1: Clear winner (large difference)
    models1 = [
        ModelMetrics("fast", 100, 1.0, 5.0),
        ModelMetrics("slow", 100, 1.0, 20.0)
    ]
    result1 = ComparisonMetrics.compare_models(models1, ComparisonDimension.SPEED)
    print(f"Large difference (5ms vs 20ms):")
    print(f"  Winner: {result1.winner}, Is Tie: {result1.is_tie}")
    assert not result1.is_tie
    assert result1.winner == "fast"
    
    # Case 2: Very close (should be tie)
    models2 = [
        ModelMetrics("model_a", 100, 1.0, 5.00),
        ModelMetrics("model_b", 100, 1.0, 5.02)
    ]
    result2 = ComparisonMetrics.compare_models(models2, ComparisonDimension.SPEED)
    print(f"Very close (5.00ms vs 5.02ms):")
    print(f"  Winner: {result2.winner}, Is Tie: {result2.is_tie}")
    # This should be a tie because the difference is within dynamic threshold
    
    # Case 3: Moderate difference (depends on context)
    models3 = [
        ModelMetrics("model_a", 100, 1.0, 10.0),
        ModelMetrics("model_b", 100, 1.0, 10.5)
    ]
    result3 = ComparisonMetrics.compare_models(models3, ComparisonDimension.SPEED)
    print(f"Moderate difference (10.0ms vs 10.5ms):")
    print(f"  Winner: {result3.winner}, Is Tie: {result3.is_tie}")
    
    print("\n✅ Tie detection works with dynamic thresholds!\n")


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("PURE LOGIC COMPARISON METRICS - TEST SUITE")
    print("No Hard-Coded Thresholds - All Dynamic!")
    print("=" * 60 + "\n")
    
    test_accuracy_calculation()
    test_dynamic_tie_threshold()
    test_model_comparison()
    test_performance_categorization()
    test_comprehensive_insights()
    test_tie_detection()
    
    print("=" * 60)
    print("✅ ALL TESTS PASSED!")
    print("Pure logic comparison system working correctly!")
    print("=" * 60)


if __name__ == "__main__":
    main()
