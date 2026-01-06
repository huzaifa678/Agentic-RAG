from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from langchain_community.utilities.wikipedia import WikipediaAPIWrapper
from langchain_community.retrievers.wikipedia import WikipediaRetriever
from typing import List, TypedDict
from config.env import TAVILY_API_KEY

tavily = TavilySearch(
    max_results=5,
    search_depth="advanced",
    api_key=TAVILY_API_KEY
)

wiki_api = WikipediaRetriever(
    api_wrapper=WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=2000)
)

class SearchResult(TypedDict):
    source: str
    title: str
    url: str
    content: str


@tool
def web_search(query: str) -> List[SearchResult]:
    """
    Performs a web search using Tavily and wiki then returns a list of search results.
    """
    
    results = List[SearchResult] = []
    
    try:
        tavily_results = tavily.invoke(query)
        for r in tavily_results:
            results.append({
                "source": "tavily",
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "content": r.get("content", "")
            })
    except Exception:
        pass

    try:
        wiki_text = wiki_api.invoke(query)
        results.append({
            "source": "wikipedia",
            "title": query,
            "url": f"https://en.wikipedia.org/wiki/{query.replace(' ', '_')}",
            "content": wiki_text
        })
    except Exception:
        pass

    return results

@tool
def search_by_rag(query: str) -> str:
    """
    Performs a search using RAG vectorstore and returns the relevant information.
    """
    from utils.chroma_utils import vectorstore

    try:
        docs = vectorstore.similarity_search(query, k=3)
        combined_content = "\n\n".join([doc.page_content for doc in docs])
        return combined_content
    except Exception as e:
        return f"Error during RAG search: {e}"


    
    




