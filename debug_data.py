import duckdb

con = duckdb.connect('warehouse.duckdb')

print("=== RAW DATA ===")
raw_sales = con.execute("""
    SELECT SUM(Sales) FROM raw_superstore WHERE Category = 'Technology'
""").fetchone()[0]
print(f"Raw Technology Sales: {raw_sales:,.2f}")

print("\n=== STAR SCHEMA (FIXED - with DISTINCT) ===")
star_sales_fixed = con.execute("""
    SELECT SUM(f.sales) 
    FROM fact_sales f 
    JOIN (
        SELECT DISTINCT product_id, category 
        FROM dim_product
    ) p ON f.product_id = p.product_id 
    WHERE p.category = 'Technology'
""").fetchone()[0]
print(f"Star Technology Sales (fixed): {star_sales_fixed:,.2f}")

print("\n=== COMPARISON ===")
print(f"Difference: {abs(star_sales_fixed - raw_sales):,.2f}")
print(f"Match: {abs(star_sales_fixed - raw_sales) < 0.01}")

con.close()
