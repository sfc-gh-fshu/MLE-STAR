"""
Base Agent class for MLE-STAR.
All agents inherit from this class.
"""

import logging
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Dict, Any, List, TYPE_CHECKING

# Add parent to path for imports when running standalone
if __name__ != "__main__":
    parent_dir = Path(__file__).parent.parent
    if str(parent_dir) not in sys.path:
        sys.path.insert(0, str(parent_dir))

if TYPE_CHECKING:
    from llm import LLMClient
    from web_search import SerperSearch
    from code_executor import CodeExecutor

logger = logging.getLogger("mle-star.agent")


class BaseAgent(ABC):
    """
    Base class for all MLE-STAR agents.
    
    Each agent has:
    - A specific role/duty
    - Access to LLM, search, and code executor
    - A run() method that executes its task
    """
    
    name: str = "BaseAgent"
    description: str = "Base agent class"
    
    def __init__(
        self,
        llm: "LLMClient",
        search: Optional["SerperSearch"] = None,
        executor: Optional["CodeExecutor"] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the agent.
        
        Args:
            llm: LLM client for generation
            search: Optional search client for web search
            executor: Optional code executor for running code
            config: Optional configuration dictionary
        """
        self.llm = llm
        self.search = search
        self.executor = executor
        self.config = config or {}
        
        logger.info(f"Initialized {self.name}")
    
    @abstractmethod
    def run(self, **kwargs) -> Any:
        """
        Execute the agent's task.
        
        Args:
            **kwargs: Task-specific arguments
            
        Returns:
            Task-specific output
        """
        pass
    
    def log(self, message: str, level: str = "info"):
        """Log a message with agent name prefix."""
        log_func = getattr(logger, level, logger.info)
        log_func(f"[{self.name}] {message}")
    
    def format_prompt(self, template: str, **kwargs) -> str:
        """
        Format a prompt template with provided arguments.
        Handles missing keys gracefully.
        """
        try:
            return template.format(**kwargs)
        except KeyError as e:
            logger.warning(f"Missing key in prompt template: {e}")
            # Return template with missing keys left as-is
            return template.format_map(DefaultDict(kwargs))


class DefaultDict(dict):
    """Dict that returns {key} for missing keys (for safe string formatting)."""
    def __missing__(self, key):
        return f"{{{key}}}"


class AgentResult:
    """
    Standard result container for agent outputs.
    """
    
    def __init__(
        self,
        success: bool,
        output: Any = None,
        error: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.success = success
        self.output = output
        self.error = error
        self.metadata = metadata or {}
    
    def __bool__(self):
        return self.success
    
    def __repr__(self):
        status = "Success" if self.success else "Failed"
        return f"AgentResult({status}, output_type={type(self.output).__name__})"

