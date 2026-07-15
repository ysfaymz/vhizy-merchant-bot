from ddgs import DDGS


def search_web(query, max_results=3):
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception:
        return []

    formatted = []
    for r in results:
        formatted.append({
            "content": r.get("body", ""),
            "category": "web",
            "score": None,
        })
    return formatted