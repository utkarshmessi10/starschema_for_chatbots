from typing import TypedDict, Any
from langgraph.graph import StateGraph

class GraphState(TypedDict):
    question: str
    intent: dict
    ground_truth: Any
    star_result: Any
    star_time_ms: float
    star_deviation: float  # Changed from accuracy to deviation
    star_is_correct: bool
    snowflake_result: Any
    snowflake_time_ms: float
    snowflake_deviation: float  # Changed from accuracy to deviation
    snowflake_is_correct: bool
    unstructured_result: Any
    unstructured_time_ms: float
    unstructured_deviation: float  # Changed from accuracy to deviation
    unstructured_is_correct: bool
    predicted_answer: Any
    execution_time_ms: float
    deviation: float  # Changed from accuracy to deviation
    is_correct: bool


from backend.app.intent_extractor import extract_intent
def intent_node(state: GraphState):
    question = state["question"].lower()

    if any(word in question for word in ["highest", "lowest", "top", "maximum", "minimum", "best", "worst"]):
        raise ValueError(
            "Ranking queries (e.g., highest, top, best) are not supported. "
            "Please ask aggregate questions like total sales, total profit, or customer count."
        )

    state["intent"] = extract_intent(state["question"])
    return state


from backend.app.query_executor import execute_query
from backend.app.performance_logger import log_performance
import time

def ground_truth_node(state: GraphState):
    """
    Compute ground truth from RAW source data.
    This is the INDEPENDENT truth - not favoring any model.
    """
    from backend.app.sql_generator import normalize_metric, normalize_category
    
    intent = state["intent"]
    metric = normalize_metric(intent.get("metric"))
    filters = intent.get("filters", {})
    
    if metric == "customers":
        select_clause = 'COUNT(DISTINCT "Customer ID")'
    elif metric == "sales":
        select_clause = "SUM(Sales)"
    elif metric == "profit":
        select_clause = "SUM(Profit)"
    else:
        raise ValueError(f"Unsupported metric: {metric}")
    
    where_conditions = []
    
    year_filter = filters.get("year")
    if year_filter:
        if isinstance(year_filter, int):
            val = year_filter
        elif isinstance(year_filter, dict):
            val = year_filter.get("value")
        else:
            val = year_filter
        where_conditions.append(f'EXTRACT(YEAR FROM "Order Date") = {val}')
    
    if "category" in filters:
        category_val = filters["category"]
        if isinstance(category_val, list):
            category_val = category_val[0]
        category_val = normalize_category(category_val)
        where_conditions.append(f"Category = '{category_val}'")
    
    where_sql = ""
    if where_conditions:
        where_sql = "WHERE " + " AND ".join(where_conditions)
    
    sql = f"""
    SELECT {select_clause}
    FROM raw_superstore
    {where_sql}
    """
    
    out = execute_query(sql)
    state["ground_truth"] = out["result"][0][0]
    
    # Ground truth is the reference - it doesn't have deviation
    # Only log execution time, not deviation
    log_performance(
        state["question"],
        "raw_ground_truth",
        out["execution_time_ms"],
        out["result"],
        accuracy=None,  # Deprecated, kept for compatibility
        deviation=None,  # Ground truth is the reference, not a prediction
        is_correct=None
    )
    
    return state


from backend.app.sql_generator import generate_sql

def star_node(state: GraphState):
    sql = generate_sql(state["intent"], "star")
    out = execute_query(sql)
    
    star_result = out["result"][0][0]
    state["star_result"] = star_result
    state["star_time_ms"] = out["execution_time_ms"]
    
    ground_truth = state["ground_truth"]
    deviation = calculate_deviation(star_result, ground_truth)
    is_correct = check_correctness(star_result, ground_truth)
    state["star_deviation"] = deviation
    state["star_is_correct"] = is_correct
    
    state["ground_truth"] = ground_truth
    state["execution_time_ms"] = out["execution_time_ms"]

    log_performance(
        state["question"],
        "star",
        out["execution_time_ms"],
        out["result"],
        accuracy=1.0 - deviation,  # Deprecated, kept for compatibility
        deviation=deviation,
        is_correct=is_correct
    )

    return state


def snowflake_node(state: GraphState):
    sql = generate_sql(state["intent"], "snowflake")
    out = execute_query(sql)
    
    snowflake_result = out["result"][0][0]
    state["snowflake_result"] = snowflake_result
    state["snowflake_time_ms"] = out["execution_time_ms"]
    
    ground_truth = state["ground_truth"]
    deviation = calculate_deviation(snowflake_result, ground_truth)
    is_correct = check_correctness(snowflake_result, ground_truth)
    state["snowflake_deviation"] = deviation
    state["snowflake_is_correct"] = is_correct

    log_performance(
        state["question"],
        "snowflake",
        out["execution_time_ms"],
        out["result"],
        accuracy=1.0 - deviation,  # Deprecated, kept for compatibility
        deviation=deviation,
        is_correct=is_correct
    )

    return state


from backend.app.unstructured_rag import unstructured_query

def unstructured_node(state: GraphState):
    out = unstructured_query(state["question"], state["intent"])
    
    unstructured_result = out["result"][0][0]
    state["unstructured_result"] = unstructured_result
    state["unstructured_time_ms"] = out["execution_time_ms"]
    
    state["predicted_answer"] = unstructured_result
    state["execution_time_ms"] = out["execution_time_ms"]

    return state


from backend.app.comparison_metrics import ComparisonMetrics

def calculate_deviation(predicted, actual):
    """
    Calculate deviation from actual answer using pure logic from ComparisonMetrics.
    Returns value between 0.0 (perfect) and higher (more deviation).
    """
    return ComparisonMetrics.calculate_deviation(predicted, actual)


def check_correctness(predicted, actual):
    """
    Check if result is correct (within acceptable deviation threshold).
    Returns True if deviation is within threshold, False otherwise.
    """
    return ComparisonMetrics.is_result_correct(predicted, actual)


def calculate_accuracy(predicted, actual):
    """
    DEPRECATED: Use calculate_deviation instead.
    Kept for backward compatibility.
    """
    return ComparisonMetrics.calculate_accuracy(predicted, actual)


def accuracy_node(state: GraphState):
    ground_truth = state["ground_truth"]
    predicted = state["unstructured_result"]
    
    deviation = calculate_deviation(predicted, ground_truth)
    is_correct = check_correctness(predicted, ground_truth)
    
    state["unstructured_deviation"] = deviation
    state["unstructured_is_correct"] = is_correct
    state["deviation"] = deviation
    state["is_correct"] = is_correct
    return state


def log_accuracy_node(state: GraphState):
    deviation = state["unstructured_deviation"]
    is_correct = state["unstructured_is_correct"]
    
    log_performance(
        state["question"],
        "unstructured",
        state["unstructured_time_ms"],
        state["unstructured_result"],
        accuracy=1.0 - deviation,  # Deprecated, kept for compatibility
        deviation=deviation,
        is_correct=is_correct
    )

    return state

def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("intent", intent_node)
    graph.add_node("ground_truth", ground_truth_node)  # NEW: Independent ground truth
    graph.add_node("star", star_node)
    graph.add_node("snowflake", snowflake_node)
    graph.add_node("unstructured", unstructured_node)
    graph.add_node("accuracy", accuracy_node)
    graph.add_node("log_accuracy", log_accuracy_node)

    graph.set_entry_point("intent")
    graph.add_edge("intent", "ground_truth")
    graph.add_edge("ground_truth", "star")
    graph.add_edge("star", "snowflake")
    graph.add_edge("snowflake", "unstructured")
    graph.add_edge("unstructured", "accuracy")
    graph.add_edge("accuracy", "log_accuracy")

    return graph.compile()

