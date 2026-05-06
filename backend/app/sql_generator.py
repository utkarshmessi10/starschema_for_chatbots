def normalize_metric(metric: str) -> str:
    if not metric:
        return ""

    metric = metric.lower().strip()

    if "customer" in metric or "count" in metric:
        return "customers"
    if "sale" in metric or "revenue" in metric:
        return "sales"
    if "profit" in metric:
        return "profit"

    return metric


def normalize_category(category: str) -> str:
    mapping = {
        "furniture": "Furniture",
        "office supplies": "Office Supplies",
        "office": "Office Supplies",
        "technology": "Technology",
        "tech": "Technology",
    }
    return mapping.get(category.lower().strip(), category)


def generate_sql(intent: dict, schema_type: str) -> str:
    metric = normalize_metric(intent.get("metric"))
    filters = intent.get("filters", {})

    if metric == "customers":
        select_clause = "COUNT(DISTINCT f.customer_id)"
    elif metric == "sales":
        select_clause = "SUM(f.sales)"
    elif metric == "profit":
        select_clause = "SUM(f.profit)"
    else:
        raise ValueError("Unsupported metric")

    where_conditions = []

    year_filter = filters.get("year")
    if year_filter:
        if isinstance(year_filter, int):
            op = "="
            val = year_filter
        elif isinstance(year_filter, dict):
            op = year_filter.get("op", "=")
            val = year_filter.get("value")
        else:
            raise ValueError("Invalid year filter format")

        where_conditions.append(
            f"EXTRACT(YEAR FROM f.order_date) {op} {val}"
        )

    if "category" in filters:
        category_val = filters["category"]

        if isinstance(category_val, list):
            category_val = category_val[0]

        category_val = normalize_category(category_val)

        if schema_type == "star":
            where_conditions.append(f"p.category = '{category_val}'")
        else:
            where_conditions.append(f"c.category = '{category_val}'")

    where_sql = ""
    if where_conditions:
        where_sql = "WHERE " + " AND ".join(where_conditions)

    if schema_type == "star":
        sql = f"""
        SELECT {select_clause}
        FROM fact_sales f
        JOIN (
            SELECT DISTINCT product_id, category, sub_category, product_name
            FROM dim_product
        ) p ON f.product_id = p.product_id
        {where_sql}
        """

    elif schema_type == "snowflake":
        sql = f"""
        SELECT {select_clause}
        FROM fact_sales f
        JOIN (
            SELECT DISTINCT product_id, sub_category, product_name
            FROM dim_product_sf
        ) p ON f.product_id = p.product_id
        JOIN dim_sub_category sc ON p.sub_category = sc.sub_category
        JOIN dim_category c ON sc.category = c.category
        {where_sql}
        """
    else:
        raise ValueError("Invalid schema type")

    return sql.strip()
