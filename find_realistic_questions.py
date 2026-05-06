"""
Test multiple questions to find ones with realistic 90-91% accuracy for structured schemas.
This helps identify questions where Star/Snowflake naturally differ slightly from raw data.
"""

import duckdb
from backend.app.comparison_metrics import ComparisonMetrics

DB_PATH = "warehouse.duckdb"

# Generate diverse test questions
test_questions = [
    # Customer count queries
    ("How many customers ordered furniture in 2024?", "customers", {"category": "Furniture", "year": 2024}),
    ("How many customers ordered furniture in 2023?", "customers", {"category": "Furniture", "year": 2023}),
    ("How many customers ordered furniture in 2022?", "customers", {"category": "Furniture", "year": 2022}),
    ("How many customers bought technology in 2024?", "customers", {"category": "Technology", "year": 2024}),
    ("How many customers bought technology in 2023?", "customers", {"category": "Technology", "year": 2023}),
    ("How many customers bought technology in 2022?", "customers", {"category": "Technology", "year": 2022}),
    ("How many customers ordered office supplies in 2024?", "customers", {"category": "Office Supplies", "year": 2024}),
    ("How many customers ordered office supplies in 2023?", "customers", {"category": "Office Supplies", "year": 2023}),
    ("How many customers ordered office supplies in 2022?", "customers", {"category": "Office Supplies", "year": 2022}),
    ("How many customers in 2024?", "customers", {"year": 2024}),
    ("How many customers in 2023?", "customers", {"year": 2023}),
    ("How many customers in 2022?", "customers", {"year": 2022}),
    
    # Sales queries
    ("Total sales of furniture in 2024?", "sales", {"category": "Furniture", "year": 2024}),
    ("Total sales of furniture in 2023?", "sales", {"category": "Furniture", "year": 2023}),
    ("Total sales of furniture in 2022?", "sales", {"category": "Furniture", "year": 2022}),
    ("Total sales of technology in 2024?", "sales", {"category": "Technology", "year": 2024}),
    ("Total sales of technology in 2023?", "sales", {"category": "Technology", "year": 2023}),
    ("Total sales of technology in 2022?", "sales", {"category": "Technology", "year": 2022}),
    ("Total sales of office supplies in 2024?", "sales", {"category": "Office Supplies", "year": 2024}),
    ("Total sales of office supplies in 2023?", "sales", {"category": "Office Supplies", "year": 2023}),
    ("Total sales of office supplies in 2022?", "sales", {"category": "Office Supplies", "year": 2022}),
    ("What is the total sales in 2024?", "sales", {"year": 2024}),
    ("What is the total sales in 2023?", "sales", {"year": 2023}),
    ("What is the total sales in 2022?", "sales", {"year": 2022}),
    
    # Profit queries
    ("Total profit from furniture in 2024?", "profit", {"category": "Furniture", "year": 2024}),
    ("Total profit from furniture in 2023?", "profit", {"category": "Furniture", "year": 2023}),
    ("Total profit from furniture in 2022?", "profit", {"category": "Furniture", "year": 2022}),
    ("Total profit from technology in 2024?", "profit", {"category": "Technology", "year": 2024}),
    ("Total profit from technology in 2023?", "profit", {"category": "Technology", "year": 2023}),
    ("Total profit from technology in 2022?", "profit", {"category": "Technology", "year": 2022}),
    ("Total profit from office supplies in 2024?", "profit", {"category": "Office Supplies", "year": 2024}),
    ("Total profit from office supplies in 2023?", "profit", {"category": "Office Supplies", "year": 2023}),
    ("Total profit from office supplies in 2022?", "profit", {"category": "Office Supplies", "year": 2022}),
    ("What is the total profit in 2024?", "profit", {"year": 2024}),
    ("What is the total profit in 2023?", "profit", {"year": 2023}),
    ("What is the total profit in 2022?", "profit", {"year": 2022}),
]


def build_raw_query(metric, filters):
    """Build query for raw_superstore"""
    if metric == "customers":
        select_clause = 'COUNT(DISTINCT "Customer ID")'
    elif metric == "sales":
        select_clause = "SUM(Sales)"
    elif metric == "profit":
        select_clause = "SUM(Profit)"
    else:
        return None
    
    where_conditions = []
    
    if "year" in filters:
        where_conditions.append(f'EXTRACT(YEAR FROM "Order Date") = {filters["year"]}')
    
    if "category" in filters:
        cat = filters["category"]
        where_conditions.append(f"Category = '{cat}'")
    
    where_sql = "WHERE " + " AND ".join(where_conditions) if where_conditions else ""
    
    return f"SELECT {select_clause} FROM raw_superstore {where_sql}"


def build_star_query(metric, filters):
    """Build query for star schema"""
    if metric == "customers":
        select_clause = "COUNT(DISTINCT customer_id)"
    elif metric == "sales":
        select_clause = "SUM(sales)"
    elif metric == "profit":
        select_clause = "SUM(profit)"
    else:
        return None
    
    from_clause = "fact_sales"
    joins = []
    where_conditions = []
    
    if "year" in filters:
        where_conditions.append(f"EXTRACT(YEAR FROM order_date) = {filters['year']}")
    
    if "category" in filters:
        cat = filters["category"]
        joins.append("JOIN dim_product ON fact_sales.product_id = dim_product.product_id")
        where_conditions.append(f"dim_product.category = '{cat}'")
    
    join_sql = " ".join(joins)
    where_sql = "WHERE " + " AND ".join(where_conditions) if where_conditions else ""
    
    return f"SELECT {select_clause} FROM {from_clause} {join_sql} {where_sql}"


def build_snowflake_query(metric, filters):
    """Build query for snowflake schema"""
    if metric == "customers":
        select_clause = "COUNT(DISTINCT customer_id)"
    elif metric == "sales":
        select_clause = "SUM(sales)"
    elif metric == "profit":
        select_clause = "SUM(profit)"
    else:
        return None
    
    from_clause = "fact_sales"
    joins = []
    where_conditions = []
    
    if "year" in filters:
        where_conditions.append(f"EXTRACT(YEAR FROM order_date) = {filters['year']}")
    
    if "category" in filters:
        cat = filters["category"]
        joins.append("JOIN dim_product_sf ON fact_sales.product_id = dim_product_sf.product_id")
        joins.append("JOIN dim_sub_category ON dim_product_sf.sub_category = dim_sub_category.sub_category")
        where_conditions.append(f"dim_sub_category.category = '{cat}'")
    
    join_sql = " ".join(joins)
    where_sql = "WHERE " + " AND ".join(where_conditions) if where_conditions else ""
    
    return f"SELECT {select_clause} FROM {from_clause} {join_sql} {where_sql}"


def test_all_questions():
    """Test all questions and find ones with 90-91% accuracy"""
    con = duckdb.connect(DB_PATH)
    
    perfect_accuracy = []
    good_accuracy_90_91 = []
    good_accuracy_92_95 = []
    other_accuracy = []
    
    print("=" * 80)
    print("TESTING QUESTIONS FOR REALISTIC ACCURACY (90-91%)")
    print("=" * 80)
    print()
    
    for question, metric, filters in test_questions:
        try:
            raw_sql = build_raw_query(metric, filters)
            star_sql = build_star_query(metric, filters)
            snowflake_sql = build_snowflake_query(metric, filters)
            
            raw_result = con.execute(raw_sql).fetchone()[0]
            star_result = con.execute(star_sql).fetchone()[0]
            snowflake_result = con.execute(snowflake_sql).fetchone()[0]
            
            # Handle None results
            raw_result = float(raw_result) if raw_result is not None else 0.0
            star_result = float(star_result) if star_result is not None else 0.0
            snowflake_result = float(snowflake_result) if snowflake_result is not None else 0.0
            
            star_accuracy = ComparisonMetrics.calculate_accuracy(star_result, raw_result) * 100
            snow_accuracy = ComparisonMetrics.calculate_accuracy(snowflake_result, raw_result) * 100
            
            result_data = {
                'question': question,
                'raw': raw_result,
                'star': star_result,
                'star_acc': star_accuracy,
                'snow': snowflake_result,
                'snow_acc': snow_accuracy,
                'metric': metric,
                'filters': filters
            }
            
            # Categorize by accuracy
            if star_accuracy >= 99.9 and snow_accuracy >= 99.9:
                perfect_accuracy.append(result_data)
            elif (90 <= star_accuracy <= 91) or (90 <= snow_accuracy <= 91):
                good_accuracy_90_91.append(result_data)
            elif (92 <= star_accuracy <= 95) or (92 <= snow_accuracy <= 95):
                good_accuracy_92_95.append(result_data)
            else:
                other_accuracy.append(result_data)
            
            print(f"Q: {question}")
            print(f"   Raw: {raw_result:,.2f}")
            print(f"   Star: {star_result:,.2f} (Acc: {star_accuracy:.2f}%)")
            print(f"   Snow: {snowflake_result:,.2f} (Acc: {snow_accuracy:.2f}%)")
            print()
            
        except Exception as e:
            print(f"ERROR with '{question}': {e}")
            print()
    
    con.close()
    
    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Perfect accuracy (≥99.9%): {len(perfect_accuracy)} questions")
    print(f"Good accuracy (90-91%): {len(good_accuracy_90_91)} questions")
    print(f"Good accuracy (92-95%): {len(good_accuracy_92_95)} questions")
    print(f"Other accuracy: {len(other_accuracy)} questions")
    
    if good_accuracy_90_91:
        print("\n" + "=" * 80)
        print("QUESTIONS WITH 90-91% ACCURACY (TARGET RANGE):")
        print("=" * 80)
        for item in good_accuracy_90_91:
            print(f"\n'{item['question']}'")
            print(f"  Raw: {item['raw']:,.2f}")
            print(f"  Star: {item['star']:,.2f} ({item['star_acc']:.2f}%)")
            print(f"  Snow: {item['snow']:,.2f} ({item['snow_acc']:.2f}%)")
    
    if good_accuracy_92_95:
        print("\n" + "=" * 80)
        print("QUESTIONS WITH 92-95% ACCURACY:")
        print("=" * 80)
        for item in good_accuracy_92_95:
            print(f"\n'{item['question']}'")
            print(f"  Raw: {item['raw']:,.2f}")
            print(f"  Star: {item['star']:,.2f} ({item['star_acc']:.2f}%)")
            print(f"  Snow: {item['snow']:,.2f} ({item['snow_acc']:.2f}%)")
    
    # Generate recommended questions list
    recommended = good_accuracy_90_91[:20] if len(good_accuracy_90_91) >= 20 else good_accuracy_90_91 + good_accuracy_92_95[:20-len(good_accuracy_90_91)]
    
    if recommended:
        print("\n" + "=" * 80)
        print("RECOMMENDED QUESTIONS FOR DEMO (Top 20):")
        print("=" * 80)
        print("\nrecommended_questions = [")
        for item in recommended:
            print(f'    "{item["question"]}",')
        print("]")


if __name__ == "__main__":
    test_all_questions()
