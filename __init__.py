"""
MLE-STAR: Machine Learning Engineering via Search and Targeted Refinement

A re-implementation of the MLE-STAR methodology from arXiv:2506.15692.

MLE-STAR is a systematic approach to ML engineering that:
1. SEARCHES for state-of-the-art approaches via web search
2. TARGETS specific code blocks for optimization via ablation studies  
3. REFINES high-impact components iteratively
4. ENSEMBLES multiple solutions intelligently
5. VALIDATES with robustness checks (debugging, data leakage, data usage)

Usage:
    from mle_star import MLEStarOrchestrator
    
    orchestrator = MLEStarOrchestrator(config, work_dir, log_dir)
    results = orchestrator.run(task_description)

Or via command line:
    python -m mle_star.run --task spaceship-titanic --data_dir ./data
"""

__version__ = "0.1.0"
__author__ = "MLE-STAR Re-implementation"

import sys
from pathlib import Path

# Add current directory to path for imports
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from llm import LLMClient, create_llm_client
from web_search import SerperSearch, create_search_client
from code_executor import CodeExecutor, create_executor
from orchestrator import MLEStarOrchestrator, create_orchestrator

__all__ = [
    # Main orchestrator
    "MLEStarOrchestrator",
    "create_orchestrator",
    # Components
    "LLMClient",
    "create_llm_client",
    "SerperSearch", 
    "create_search_client",
    "CodeExecutor",
    "create_executor",
]

