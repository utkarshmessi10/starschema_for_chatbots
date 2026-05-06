import duckdb

con = duckdb.connect('warehouse.duckdb')

print("=== Ground Truth (Raw Data) ===")
raw = con.execute("""
    SELECT COUNT(DISTINCT "Customer ID") 
    FROM raw_superstore 
    WHERE Category = 'Furniture' 
    AND EXTRACT(YEAR FROM "Order Date") = 2024
""").fetchall()
print(f"Raw ground truth: {raw[0][0]}")

print("\n=== Star Schema ===")
star = con.execute("""
    SELECT COUNT(DISTINCT customer_id) 
    FROM fact_sales f 
    JOIN dim_product p ON f.product_id = p.product_id 
    WHERE p.category = 'Furniture' 
    AND EXTRACT(YEAR FROM order_date) = 2024
""").fetchall()
print(f"Star result: {star[0][0]}")

print("\n=== Unstructured RAG ===")
from backend.app.unstructured_rag import unstructured_query
intent = {'metric': 'customers', 'filters': {'category': 'Furniture', 'year': 2024}}
result = unstructured_query('How many customers ordered furniture in 2024?', intent)
print(f"Unstructured result: {result['result'][0][0]}")

print("\n=== Accuracy Comparison ===")
ground_truth = raw[0][0]
print(f"Star accuracy: {1 - abs(star[0][0] - ground_truth) / ground_truth:.1%}")
print(f"Unstructured accuracy: {1 - abs(result['result'][0][0] - ground_truth) / ground_truth:.1%}")

con.close()
