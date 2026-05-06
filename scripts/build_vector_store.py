"""
Build ChromaDB Vector Store with Real Embeddings

This script:
1. Loads documents from DuckDB unstructured_docs table
2. Generates embeddings using sentence-transformers
3. Stores them in ChromaDB for semantic search
"""

import chromadb
from chromadb.utils import embedding_functions
import duckdb
import os
import time
from tqdm import tqdm

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(PROJECT_ROOT, "warehouse.duckdb")
CHROMA_PATH = os.path.join(PROJECT_ROOT, "chroma_db")

# Embedding model - lightweight but effective
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384 dimensions, fast inference
BATCH_SIZE = 500  # Process documents in batches


def build_vector_store():
    """Build ChromaDB vector store from unstructured documents."""
    
    print("=" * 60)
    print("Building Vector Store with Real Embeddings")
    print("=" * 60)
    
    # 1. Load documents from DuckDB
    print("\n[1/4] Loading documents from DuckDB...")
    con = duckdb.connect(DB_PATH)
    
    # Get all documents with their row IDs
    docs_df = con.execute("""
        SELECT ROW_NUMBER() OVER () as doc_id, document 
        FROM unstructured_docs
    """).fetchdf()
    
    total_docs = len(docs_df)
    print(f"   Loaded {total_docs:,} documents")
    con.close()
    
    # 2. Initialize ChromaDB with persistent storage
    print("\n[2/4] Initializing ChromaDB...")
    
    # Remove existing database if present for clean rebuild
    if os.path.exists(CHROMA_PATH):
        import shutil
        shutil.rmtree(CHROMA_PATH)
        print("   Removed existing vector store")
    
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    
    # Create embedding function using sentence-transformers
    print(f"\n[3/4] Loading embedding model: {EMBEDDING_MODEL}")
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    
    # Create collection
    collection = client.create_collection(
        name="superstore_docs",
        embedding_function=sentence_transformer_ef,
        metadata={"description": "Superstore order documents for RAG"}
    )
    print(f"   Created collection 'superstore_docs'")
    
    # 3. Process documents in batches
    print(f"\n[4/4] Generating embeddings and storing in ChromaDB...")
    print(f"   Batch size: {BATCH_SIZE}")
    
    start_time = time.time()
    
    # Process in batches for memory efficiency
    for i in tqdm(range(0, total_docs, BATCH_SIZE), desc="   Processing batches"):
        batch_end = min(i + BATCH_SIZE, total_docs)
        batch_df = docs_df.iloc[i:batch_end]
        
        # Prepare batch data
        ids = [f"doc_{row.doc_id}" for _, row in batch_df.iterrows()]
        documents = batch_df["document"].tolist()
        
        # Extract metadata from documents for filtering
        metadatas = []
        for doc in documents:
            meta = extract_metadata(doc)
            metadatas.append(meta)
        
        # Add to collection (ChromaDB auto-generates embeddings)
        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )
    
    elapsed_time = time.time() - start_time
    
    print(f"\n{'='*60}")
    print("Vector Store Build Complete!")
    print(f"{'='*60}")
    print(f"   Total documents: {total_docs:,}")
    print(f"   Embedding model: {EMBEDDING_MODEL}")
    print(f"   Embedding dimension: 384")
    print(f"   Build time: {elapsed_time:.1f} seconds")
    print(f"   Storage location: {CHROMA_PATH}")
    print(f"{'='*60}")
    
    # Verify
    print(f"\nVerification:")
    print(f"   Collection count: {collection.count()}")
    
    # Test query
    test_results = collection.query(
        query_texts=["furniture sales profit"],
        n_results=3
    )
    print(f"   Test query returned: {len(test_results['documents'][0])} documents")
    
    return True


def extract_metadata(document: str) -> dict:
    """Extract metadata from document text for ChromaDB filtering."""
    import re
    
    metadata = {}
    
    # Extract Year
    year_match = re.search(r'Year\s+(\d{4})', document)
    if year_match:
        metadata["year"] = int(year_match.group(1))
    
    # Extract Category
    category_match = re.search(r'Category\s+([^,]+)', document)
    if category_match:
        metadata["category"] = category_match.group(1).strip()
    
    # Extract Sub-Category
    subcat_match = re.search(r'Sub-Category\s+([^,]+)', document)
    if subcat_match:
        metadata["sub_category"] = subcat_match.group(1).strip()
    
    # Extract Sales value
    sales_match = re.search(r'Sales\s+([\d.]+)', document)
    if sales_match:
        try:
            metadata["sales"] = float(sales_match.group(1))
        except:
            pass
    
    # Extract Profit value  
    profit_match = re.search(r'Profit\s+([-\d.]+)', document)
    if profit_match:
        try:
            metadata["profit"] = float(profit_match.group(1))
        except:
            pass
    
    # Extract Customer
    customer_match = re.search(r'Customer\s+([^,]+)', document)
    if customer_match:
        metadata["customer"] = customer_match.group(1).strip()
    
    return metadata


if __name__ == "__main__":
    build_vector_store()
