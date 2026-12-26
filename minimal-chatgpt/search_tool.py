from duckduckgo_search import DDGS

# Tool schema passed to the Euron model
SEARCH_TOOL = [{
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the web for current events, live facts, or recent"
            " information."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query string",
                }
            },
            "required": ["query"],
        },
    },
}]


def web_search(query: str, max_results: int = 5) -> str:
  try:
    with DDGS() as ddgs:
      results = list(ddgs.text(query, max_results=max_results))
    if not results:
      return "No results found."
    formatted = []
    for r in results:
      formatted.append(
          f"Title: {r['title']}\nSnippet: {r['body']}\nURL: {r['href']}"
      )
    return "\n\n".join(formatted)
  except Exception as e:
    return f"Search error: {e}"
