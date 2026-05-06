import time
import duckdb

DB_PATH = "warehouse.duckdb"

def execute_query(sql: str) -> dict:
    con = duckdb.connect(DB_PATH)
    
    try:
        start_time = time.perf_counter()
        result = con.execute(sql).fetchall()
        end_time = time.perf_counter()

        execution_time_ms = (end_time - start_time) * 1000

        return {
            "result": result,
            "execution_time_ms": execution_time_ms
        }
    finally:
        con.close()