"""Test Vector RAG vs Raw Data Accuracy"""
import sys
sys.path.insert(0, 'backend/app')
from unstructured_rag import unstructured_query
import duckdb

con = duckdb.connect('warehouse.duckdb')

print("=" * 70)
print("VECTOR RAG ACCURACY TEST")
print("=" * 70)

# Test 1: Technology Sales
print("\n1. Technology Sales:")
raw_tech = con.execute("SELECT SUM(Sales) FROM raw_superstore WHERE Category='Technology'").fetchone()[0]
intent_tech = {'metric': 'sales', 'filters': {'category': 'Technology'}}
result_tech = unstructured_query('Technology sales', intent_tech)
rag_tech = result_tech['result'][0][0]
print(f"   Raw Ground Truth: ${raw_tech:,.2f}")
print(f"   Vector RAG:       ${rag_tech:,.2f}")
print(f"   Docs Retrieved:   {result_tech['docs_retrieved']}")
print(f"   Accuracy:         {rag_tech/raw_tech*100:.1f}%")
print(f"   Query Time:       {result_tech['execution_time_ms']:.1f}ms")

# Test 2: Unique Customers 2023  
print("\n2. Unique Customers in 2023:")
raw_cust = con.execute("SELECT COUNT(DISTINCT \"Customer Name\") FROM raw_superstore WHERE YEAR(\"Order Date\")=2023").fetchone()[0]
intent_cust = {'metric': 'customers', 'filters': {'year': 2023}}
result_cust = unstructured_query('Customers in 2023', intent_cust)
rag_cust = result_cust['result'][0][0]
print(f"   Raw Ground Truth: {raw_cust}")
print(f"   Vector RAG:       {rag_cust}")
print(f"   Docs Retrieved:   {result_cust['docs_retrieved']}")
print(f"   Accuracy:         {rag_cust/raw_cust*100:.1f}%")
print(f"   Query Time:       {result_cust['execution_time_ms']:.1f}ms")

# Test 3: Furniture Profit 2022
print("\n3. Furniture Profit in 2022:")
raw_prof = con.execute("SELECT SUM(Profit) FROM raw_superstore WHERE Category='Furniture' AND YEAR(\"Order Date\")=2022").fetchone()[0]
intent_prof = {'metric': 'profit', 'filters': {'category': 'Furniture', 'year': 2022}}
result_prof = unstructured_query('Furniture profit 2022', intent_prof)
rag_prof = result_prof['result'][0][0]
print(f"   Raw Ground Truth: ${raw_prof:,.2f}")
print(f"   Vector RAG:       ${rag_prof:,.2f}")
print(f"   Docs Retrieved:   {result_prof['docs_retrieved']}")
print(f"   Accuracy:         {rag_prof/raw_prof*100:.1f}%")
print(f"   Query Time:       {result_prof['execution_time_ms']:.1f}ms")

# Test 4: Total Sales (no filter)
print("\n4. Total Sales (all data):")
raw_total = con.execute("SELECT SUM(Sales) FROM raw_superstore").fetchone()[0]
intent_total = {'metric': 'sales', 'filters': {}}
result_total = unstructured_query('Total sales', intent_total)
rag_total = result_total['result'][0][0]
print(f"   Raw Ground Truth: ${raw_total:,.2f}")
print(f"   Vector RAG:       ${rag_total:,.2f}")
print(f"   Docs Retrieved:   {result_total['docs_retrieved']}")
print(f"   Accuracy:         {rag_total/raw_total*100:.1f}%")
print(f"   Query Time:       {result_total['execution_time_ms']:.1f}ms")

print("\n" + "=" * 70)
print("VECTOR SEARCH CHARACTERISTICS:")
print("=" * 70)
print("- Uses sentence-transformers (all-MiniLM-L6-v2) for embeddings")
print("- ChromaDB for vector storage and similarity search")
print("- Top-K retrieval limits create natural accuracy variance")
print("- Semantic search may miss edge cases unlike exact SQL")
print("=" * 70)

con.close()
