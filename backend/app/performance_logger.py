import duckdb
from datetime import datetime

DB_PATH = "warehouse.duckdb"


def log_performance(question, schema_type, execution_time_ms, result, accuracy=None, deviation=None, is_correct=None):
    """
    Log performance metrics for a query.
    
    Args:
        question: The query question
        schema_type: Type of schema used (star, snowflake, unstructured, raw_ground_truth)
        execution_time_ms: Query execution time in milliseconds
        result: Query result value
        accuracy: DEPRECATED - kept for backward compatibility
        deviation: Percentage deviation from actual answer (0.0 = perfect, 0.1 = 10% off)
        is_correct: Whether the result is considered correct (within threshold)
    """
    con = duckdb.connect(DB_PATH)
    try:
        con.execute(
            """
            INSERT INTO performance_logs
            (question, schema_type, execution_time_ms, result_value, accuracy, deviation, is_correct)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (question, schema_type, execution_time_ms, str(result), accuracy, deviation, is_correct)
        )
    finally:
        con.close()


def get_accuracy_rate(schema_type: str = None) -> dict:
    """
    Calculate accuracy rate (correct queries / total queries) for each schema type.
    
    Returns:
        Dictionary with schema_type as key and accuracy_rate info as value.
    """
    con = duckdb.connect(DB_PATH)
    try:
        if schema_type:
            query = """
                SELECT 
                    schema_type,
                    COUNT(*) as total_queries,
                    SUM(CASE WHEN COALESCE(is_correct, CASE WHEN accuracy >= 0.95 THEN TRUE ELSE FALSE END) = TRUE THEN 1 ELSE 0 END) as correct_queries,
                    CAST(SUM(CASE WHEN COALESCE(is_correct, CASE WHEN accuracy >= 0.95 THEN TRUE ELSE FALSE END) = TRUE THEN 1 ELSE 0 END) AS DOUBLE) / COUNT(*) as accuracy_rate,
                    AVG(COALESCE(deviation, 1.0 - COALESCE(accuracy, 1.0))) as avg_deviation
                FROM performance_logs
                WHERE schema_type = ? AND schema_type != 'raw_ground_truth'
                GROUP BY schema_type
            """
            result = con.execute(query, [schema_type]).fetchdf()
        else:
            query = """
                SELECT 
                    schema_type,
                    COUNT(*) as total_queries,
                    SUM(CASE WHEN COALESCE(is_correct, CASE WHEN accuracy >= 0.95 THEN TRUE ELSE FALSE END) = TRUE THEN 1 ELSE 0 END) as correct_queries,
                    CAST(SUM(CASE WHEN COALESCE(is_correct, CASE WHEN accuracy >= 0.95 THEN TRUE ELSE FALSE END) = TRUE THEN 1 ELSE 0 END) AS DOUBLE) / COUNT(*) as accuracy_rate,
                    AVG(COALESCE(deviation, 1.0 - COALESCE(accuracy, 1.0))) as avg_deviation
                FROM performance_logs
                WHERE schema_type != 'raw_ground_truth'
                GROUP BY schema_type
            """
            result = con.execute(query).fetchdf()
        
        accuracy_dict = {}
        for _, row in result.iterrows():
            accuracy_dict[row['schema_type']] = {
                'total_queries': int(row['total_queries']),
                'correct_queries': int(row['correct_queries']) if row['correct_queries'] else 0,
                'accuracy_rate': float(row['accuracy_rate']) if row['accuracy_rate'] else 0.0,
                'avg_deviation': float(row['avg_deviation']) if row['avg_deviation'] else 0.0
            }
        
        return accuracy_dict
    finally:
        con.close()
