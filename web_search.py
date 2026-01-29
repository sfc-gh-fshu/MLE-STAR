"""
Web Search module for MLE-STAR using Serper API.
Retrieves state-of-the-art models and Kaggle solutions.
"""

import os
import json
import logging
import requests
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

logger = logging.getLogger("mle-star.search")


@dataclass
class SearchResult:
    """A single search result."""
    title: str
    link: str
    snippet: str
    position: int = 0
    
    def __str__(self) -> str:
        return f"[{self.position}] {self.title}\n    URL: {self.link}\n    {self.snippet}"


@dataclass
class SearchResponse:
    """Collection of search results."""
    query: str
    results: List[SearchResult] = field(default_factory=list)
    
    def to_text(self) -> str:
        """Convert search results to readable text."""
        if not self.results:
            return f"No results found for: {self.query}"
        
        lines = [f"Search results for: {self.query}\n"]
        for result in self.results:
            lines.append(str(result))
            lines.append("")
        return "\n".join(lines)


@dataclass 
class WebSearchConfig:
    """Configuration for web search."""
    enabled: bool = True
    api_key: str = ""
    num_results: int = 10
    
    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> "WebSearchConfig":
        return cls(
            enabled=config.get("enabled", True),
            api_key=config.get("api_key", ""),
            num_results=config.get("num_results", 10),
        )


class SerperSearch:
    """
    Web search client using Serper API.
    https://serper.dev/
    """
    
    API_URL = "https://google.serper.dev/search"
    
    def __init__(self, config: WebSearchConfig):
        self.config = config
        self.api_key = config.api_key or os.environ.get("SERPER_API_KEY", "")
        
        if not self.api_key and config.enabled:
            logger.warning("Serper API key not found. Set SERPER_API_KEY environment variable.")
    
    def search(
        self,
        query: str,
        num_results: Optional[int] = None,
        search_type: str = "search",
    ) -> SearchResponse:
        """
        Perform a web search.
        
        Args:
            query: Search query
            num_results: Number of results to return
            search_type: Type of search ("search", "news", "images")
            
        Returns:
            SearchResponse with results
        """
        if not self.config.enabled:
            logger.info("Web search disabled, returning empty results")
            return SearchResponse(query=query, results=[])
        
        if not self.api_key:
            logger.error("No Serper API key available")
            return SearchResponse(query=query, results=[])
        
        num_results = num_results or self.config.num_results
        
        headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json",
        }
        
        payload = {
            "q": query,
            "num": num_results,
        }
        
        try:
            logger.info(f"Searching: {query}")
            response = requests.post(
                self.API_URL,
                headers=headers,
                json=payload,
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
            
            results = []
            organic = data.get("organic", [])
            
            for i, item in enumerate(organic[:num_results]):
                results.append(SearchResult(
                    title=item.get("title", ""),
                    link=item.get("link", ""),
                    snippet=item.get("snippet", ""),
                    position=i + 1,
                ))
            
            logger.info(f"Found {len(results)} results for: {query}")
            return SearchResponse(query=query, results=results)
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Search request failed: {e}")
            return SearchResponse(query=query, results=[])
        except Exception as e:
            logger.error(f"Search error: {e}")
            return SearchResponse(query=query, results=[])
    
    def search_kaggle_solutions(
        self,
        competition_name: str,
        task_type: str = "",
    ) -> SearchResponse:
        """
        Search for Kaggle competition solutions.
        
        Args:
            competition_name: Name of the Kaggle competition
            task_type: Optional task type (classification, regression, etc.)
            
        Returns:
            SearchResponse with Kaggle solutions
        """
        query_parts = [
            f"kaggle {competition_name}",
            "winning solution",
            "gold medal",
            "top solution",
        ]
        if task_type:
            query_parts.append(task_type)
        
        query = " ".join(query_parts)
        return self.search(query)
    
    def search_ml_models(
        self,
        task_description: str,
        model_type: str = "",
    ) -> SearchResponse:
        """
        Search for state-of-the-art ML models for a task.
        
        Args:
            task_description: Description of the ML task
            model_type: Optional model type filter
            
        Returns:
            SearchResponse with ML models
        """
        query_parts = [
            task_description,
            "state of the art",
            "best model",
            "2024 2025",  # Recent results
        ]
        if model_type:
            query_parts.append(model_type)
        
        query = " ".join(query_parts)
        return self.search(query)
    
    def search_code_examples(
        self,
        model_name: str,
        task_type: str = "",
    ) -> SearchResponse:
        """
        Search for code examples for a specific model.
        
        Args:
            model_name: Name of the model
            task_type: Optional task type
            
        Returns:
            SearchResponse with code examples
        """
        query_parts = [
            model_name,
            "python code example",
            "implementation",
            "github",
        ]
        if task_type:
            query_parts.append(task_type)
        
        query = " ".join(query_parts)
        return self.search(query)


def create_search_client(config: Dict[str, Any]) -> SerperSearch:
    """Create search client from configuration dictionary."""
    search_config = WebSearchConfig.from_dict(config.get("web_search", {}))
    return SerperSearch(search_config)


# Convenience function for quick searches
def quick_search(query: str, num_results: int = 5) -> str:
    """
    Quick search utility function.
    Uses SERPER_API_KEY from environment.
    """
    config = WebSearchConfig(
        enabled=True,
        api_key=os.environ.get("SERPER_API_KEY", ""),
        num_results=num_results,
    )
    client = SerperSearch(config)
    response = client.search(query)
    return response.to_text()





