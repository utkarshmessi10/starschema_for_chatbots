import time
import re
import os
import chromadb
from chromadb.utils import embedding_functions 

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHROMA_PATH = os.path.join(PROJECT_ROOT, "chroma_db")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

VECTOR_RAG_CONFIG = {
    "semantic_top_k": 500,      # Realistic limit for semantic search
    "filter_top_k": 800,         # With filters, still limited
    "no_filter_top_k": 1000,     # Without filters, broader search
    "min_similarity_threshold": 0.3,
}

_chroma_client = None
_collection = None


def get_collection():
    """Get or initialize the ChromaDB collection."""
    global _chroma_client, _collection
    
    if _collection is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        
        # Use local_files_only to avoid network calls
        import os
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['HF_HUB_OFFLINE'] = '1'
        
        sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        
        _collection = _chroma_client.get_collection(
            name="superstore_docs",
            embedding_function=sentence_transformer_ef
        )
    
    return _collection


def unstructured_query(question: str, intent: dict = None) -> dict:
    """
    Query documents using REAL ChromaDB vector semantic search.
    
    This is production-grade RAG with:
    1. Real sentence-transformer embeddings
    2. Semantic similarity search (not keyword matching)
    3. Metadata filtering support
    4. Natural limitations of vector search (top-k retrieval)
    """
    start_time = time.perf_counter()
    
    if intent is None:
        intent = parse_question_intent(question)
    
    metric = intent.get("metric", "").lower()
    filters = intent.get("filters", {})
    
    chroma_where = build_chroma_filter(filters)
    
    if chroma_where:
        n_results = VECTOR_RAG_CONFIG["filter_top_k"]
    elif filters:
        n_results = VECTOR_RAG_CONFIG["semantic_top_k"]
    else:
        n_results = VECTOR_RAG_CONFIG["no_filter_top_k"]
    
    semantic_query = build_semantic_query(question, intent)
    
    collection = get_collection()
    
    try:
        if chroma_where:
            results = collection.query(
                query_texts=[semantic_query],
                n_results=n_results,
                where=chroma_where,
                include=["documents", "metadatas", "distances"]
            )
        else:
            results = collection.query(
                query_texts=[semantic_query],
                n_results=n_results,
                include=["documents", "metadatas", "distances"]
            )
    except Exception as e:
        print(f"ChromaDB query error: {e}, retrying without filter")
        results = collection.query(
            query_texts=[semantic_query],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
    
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    
    if "customer" in metric:
        customers = set()
        for meta in metadatas:
            customer = meta.get("customer")
            if customer:
                customers.add(customer)
        result = len(customers)
    
    elif "sale" in metric:
        total_sales = sum(
            meta.get("sales", 0) for meta in metadatas if meta.get("sales")
        )
        result = round(total_sales, 2)
    
    elif "profit" in metric:
        total_profit = sum(
            meta.get("profit", 0) for meta in metadatas if meta.get("profit")
        )
        result = round(total_profit, 2)
    
    else:
        result = len(documents)
    
    end_time = time.perf_counter()
    execution_time_ms = (end_time - start_time) * 1000
    
    return {
        "result": [[result]],
        "execution_time_ms": execution_time_ms,
        "docs_retrieved": len(documents),
        "vector_search": True
    }


def build_semantic_query(question: str, intent: dict) -> str:
    """
    Build an optimized semantic query for vector search.
    Enhances the question with relevant terms to improve retrieval.
    """
    query_parts = [question]
    
    metric = intent.get("metric", "").lower()
    filters = intent.get("filters", {})
    
    if "customer" in metric:
        query_parts.append("customer order purchase")
    elif "sale" in metric:
        query_parts.append("sales revenue amount")
    elif "profit" in metric:
        query_parts.append("profit margin earnings")
    
    if filters.get("category"):
        category = filters["category"]
        if isinstance(category, list):
            category = category[0]
        query_parts.append(f"category {category}")
    
    if filters.get("year"):
        year = filters["year"]
        if isinstance(year, dict):
            year = year.get("value", year)
        query_parts.append(f"year {year}")
    
    return " ".join(query_parts)


def build_chroma_filter(filters: dict) -> dict:
    """
    Build ChromaDB where filter from intent filters.
    ChromaDB supports: $eq, $ne, $gt, $gte, $lt, $lte, $in, $nin, $and, $or
    """
    conditions = []
    
    year = filters.get("year")
    if year:
        if isinstance(year, int):
            conditions.append({"year": {"$eq": year}})
        elif isinstance(year, dict):
            year_val = year.get("value")
            if year_val:
                conditions.append({"year": {"$eq": year_val}})
        else:
            try:
                conditions.append({"year": {"$eq": int(year)}})
            except:
                pass
    
    category = filters.get("category")
    if category:
        if isinstance(category, list):
            category = category[0]

        category = normalize_category(category)
        conditions.append({"category": {"$eq": category}})
    

    if not conditions:
        return None
    elif len(conditions) == 1:
        return conditions[0]
    else:
        return {"$and": conditions}


def extract_field(document: str, field_name: str) -> str:
    """Extract a field value from document text."""

    pattern = rf"{field_name}\s+([^,]+?)(?:,|$)"
    match = re.search(pattern, document)
    if match:
        return match.group(1).strip()
    return None


def extract_numeric_field(document: str, field_name: str) -> float:
    """Extract a numeric field value from document text."""

    pattern = rf"{field_name}\s+([-\d.]+)"
    match = re.search(pattern, document)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def normalize_category(category: str) -> str:
    """Normalize category name to match document format."""
    mapping = {
        "furniture": "Furniture",
        "office supplies": "Office Supplies",
        "office": "Office Supplies",
        "technology": "Technology",
        "tech": "Technology",
    }
    return mapping.get(category.lower().strip(), category)


def parse_question_intent(question: str) -> dict:
    """
    Simple intent parsing from question text.
    This is a fallback if intent is not provided.
    """
    question_lower = question.lower()
    

    metric = ""
    if "customer" in question_lower:
        metric = "customers"
    elif "sale" in question_lower:
        metric = "sales"
    elif "profit" in question_lower:
        metric = "profit"
    
    filters = {}
    year_match = re.search(r'\b(20\d{2})\b', question)
    if year_match:
        filters["year"] = int(year_match.group(1))
    
    for cat in ["furniture", "technology", "office supplies", "office"]:
        if cat in question_lower:
            filters["category"] = cat
            break
    
    return {"metric": metric, "filters": filters}
