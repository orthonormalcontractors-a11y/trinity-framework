"""
Web search integration for Linda AI.

Enables Linda to search the internet for additional information.
"""

import requests
from typing import List, Dict, Optional
import time
import re


class WebSearchAgent:
    """
    Web search agent for gathering information from the internet.
    """
    
    def __init__(self, provider: str = "duckduckgo", max_results: int = 5):
        """
        Initialize web search agent.
        
        Args:
            provider: Search provider ('duckduckgo' or 'google')
            max_results: Maximum number of results to return
        """
        self.provider = provider
        self.max_results = max_results
    
    def search(self, query: str) -> List[Dict[str, str]]:
        """
        Search the web for information.
        
        Args:
            query: Search query
            
        Returns:
            List of search results with 'title', 'url', 'snippet'
        """
        if self.provider == "duckduckgo":
            return self._search_duckduckgo(query)
        elif self.provider == "google":
            return self._search_google(query)
        else:
            return []
    
    def _search_duckduckgo(self, query: str) -> List[Dict[str, str]]:
        """
        Search using DuckDuckGo (no API key required).
        
        Args:
            query: Search query
            
        Returns:
            List of search results
        """
        try:
            # Use DuckDuckGo HTML search
            url = "https://html.duckduckgo.com/html/"
            params = {"q": query}
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
            
            response = requests.get(url, params=params, headers=headers, timeout=10)
            
            if response.status_code != 200:
                return []
            
            # Parse HTML results (simplified)
            results = []
            html = response.text
            
            # Extract results using regex (simplified parsing)
            # DuckDuckGo HTML structure
            pattern = r'<a class="result__a".*?href="([^"]+)".*?>(.*?)</a>.*?<a class="result__snippet".*?>(.*?)</a>'
            matches = re.findall(pattern, html, re.DOTALL)
            
            for i, (url, title, snippet) in enumerate(matches[:self.max_results]):
                # Clean HTML tags
                title = re.sub(r'<[^>]+>', '', title).strip()
                snippet = re.sub(r'<[^>]+>', '', snippet).strip()
                
                results.append({
                    "title": title,
                    "url": url,
                    "snippet": snippet
                })
            
            return results
            
        except Exception as e:
            # Fallback: return empty results
            return []
    
    def _search_google(self, query: str) -> List[Dict[str, str]]:
        """
        Search using Google (requires API key).
        
        Args:
            query: Search query
            
        Returns:
            List of search results
        """
        # Placeholder for Google Custom Search API
        # Requires API key and search engine ID
        return []
    
    def search_arxiv(self, query: str) -> List[Dict[str, str]]:
        """
        Search arXiv for research papers.
        
        Args:
            query: Search query
            
        Returns:
            List of paper results
        """
        try:
            url = "http://export.arxiv.org/api/query"
            params = {
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": self.max_results
            }
            
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code != 200:
                return []
            
            # Parse XML response
            import xml.etree.ElementTree as ET
            root = ET.fromstring(response.content)
            
            results = []
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            
            for entry in root.findall("atom:entry", ns):
                title = entry.find("atom:title", ns).text if entry.find("atom:title", ns) is not None else ""
                summary = entry.find("atom:summary", ns).text if entry.find("atom:summary", ns) is not None else ""
                link = entry.find("atom:id", ns).text if entry.find("atom:id", ns) is not None else ""
                
                results.append({
                    "title": title,
                    "url": link,
                    "snippet": summary[:200] + "..." if len(summary) > 200 else summary
                })
            
            return results
            
        except Exception as e:
            return []
    
    def search_wikipedia(self, query: str) -> Optional[Dict[str, str]]:
        """
        Search Wikipedia for general knowledge.
        
        Args:
            query: Search query
            
        Returns:
            Wikipedia article information or None
        """
        try:
            url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + query.replace(" ", "_")
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                return {
                    "title": data.get("title", ""),
                    "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                    "snippet": data.get("extract", "")
                }
            
        except Exception as e:
            pass
        
        return None
    
    def aggregate_search(self, query: str) -> Dict[str, List[Dict]]:
        """
        Aggregate search results from multiple sources.
        
        Args:
            query: Search query
            
        Returns:
            Dictionary with results from different sources
        """
        results = {
            "web": self.search(query),
            "arxiv": self.search_arxiv(query),
            "wikipedia": []
        }
        
        wiki_result = self.search_wikipedia(query)
        if wiki_result:
            results["wikipedia"] = [wiki_result]
        
        return results

