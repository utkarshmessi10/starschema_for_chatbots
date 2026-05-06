import json
import ollama

SYSTEM_PROMPT = """
You are an analytics assistant.

Return ONLY ONE valid JSON object.
Do NOT include explanations, notes, or extra text.

Required JSON format:
{
  "metric": "sales | customers | profit",
  "aggregation": "SUM | COUNT",
  "dimensions": [],
  "filters": { "year": 2024 }
}
"""

def extract_first_json(text: str) -> str:
    """Extract the first complete JSON object using brace matching."""
    brace_count = 0
    start = None

    for i, ch in enumerate(text):
        if ch == "{":
            if brace_count == 0:
                start = i
            brace_count += 1
        elif ch == "}":
            brace_count -= 1
            if brace_count == 0 and start is not None:
                return text[start:i+1]

    raise ValueError("No valid JSON object found")

def normalize_year_filter(filters: dict) -> dict:
    if "year" not in filters:
        return filters

    year = filters["year"]

    if isinstance(year, int):
        filters["year"] = {"op": "=", "value": year}

    elif isinstance(year, str):
        year = year.strip()
        if year.startswith(">="):
            filters["year"] = {"op": ">=", "value": int(year[2:])}
        elif year.startswith(">"):
            filters["year"] = {"op": ">", "value": int(year[1:])}
        elif year.startswith("<="):
            filters["year"] = {"op": "<=", "value": int(year[2:])}
        elif year.startswith("<"):
            filters["year"] = {"op": "<", "value": int(year[1:])}
        else:
            filters["year"] = {"op": "=", "value": int(year)}

    return filters


def rule_based_fallback(question: str) -> dict:
    """Fallback intent if LLM output is unusable."""
    q = question.lower()

    intent = {
        "metric": "sales",
        "aggregation": "SUM",
        "dimensions": [],
        "filters": {}
    }

    if "customer" in q:
        intent["metric"] = "customers"
        intent["aggregation"] = "COUNT"
    elif "profit" in q:
        intent["metric"] = "profit"

    for year in ["2021", "2022", "2023", "2024"]:
        if year in q:
            intent["filters"]["year"] = int(year)

    return intent


def extract_intent(question: str) -> dict:
    response = ollama.chat(
        model="qwen:1.8b",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}
        ]
    )

    content = response["message"]["content"]

    try:
        json_text = extract_first_json(content)
        intent = json.loads(json_text)
        intent["filters"] = normalize_year_filter(intent.get("filters", {}))
        
        intent = normalize_intent(intent, question)
        
        return intent
    except Exception:
        return rule_based_fallback(question)



def normalize_intent(intent: dict, question: str) -> dict:
    q = question.lower()
    
    if "filters" not in intent or intent["filters"] is None:
        intent["filters"] = {}


    if "customer" in q or "how many" in q or "count" in q or "total customers" in q:
        intent["metric"] = "customers"
        intent["aggregation"] = "COUNT"

    elif "sale" in q or "revenue" in q:
        intent["metric"] = "sales"
        intent["aggregation"] = "SUM"
    elif "profit" in q:
        intent["metric"] = "profit"
        intent["aggregation"] = "SUM"
    
    if "category" not in intent.get("filters", {}):
        for cat in ["furniture", "technology", "office supplies", "office"]:
            if cat in q:
                intent["filters"]["category"] = cat
                break
    
    if "year" not in intent.get("filters", {}):
        import re
        year_match = re.search(r'\b(20\d{2})\b', q)
        if year_match:
            intent["filters"]["year"] = {"op": "=", "value": int(year_match.group(1))}
    
    return intent
