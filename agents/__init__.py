"""
MLE-STAR Agents Module
Based on arXiv:2506.15692

This module contains all agents used in the MLE-STAR workflow:
- Phase 1 (Initialization): Retriever, CandidateEvaluator, Merger
- Phase 2 (Refinement): AblationStudy, AblationSummarizer, Extractor, Coder, Planner
- Phase 3 (Ensemble): EnsembleStrategyPlanner, Ensembler
- Phase 4 (Robustness): Debugger, DataLeakageChecker, DataUsageChecker
- Phase 5 (Submission): TestSubmission, SubsamplingRemover
"""

import sys
from pathlib import Path

# Add parent to path for imports
parent_dir = Path(__file__).parent.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from agents.base_agent import BaseAgent
from agents.initialization import RetrieverAgent, CandidateEvaluatorAgent, MergerAgent
from agents.refinement import (
    AblationStudyAgent,
    AblationSummarizerAgent,
    ExtractorAgent,
    CoderAgent,
    PlannerAgent,
)
from agents.ensemble import EnsembleStrategyPlannerAgent, EnsemblerAgent
from agents.robustness import DebuggingAgent, DataLeakageCheckerAgent, DataUsageCheckerAgent
from agents.submission import TestSubmissionAgent, SubsamplingRemoverAgent

__all__ = [
    # Base
    "BaseAgent",
    # Phase 1
    "RetrieverAgent",
    "CandidateEvaluatorAgent", 
    "MergerAgent",
    # Phase 2
    "AblationStudyAgent",
    "AblationSummarizerAgent",
    "ExtractorAgent",
    "CoderAgent",
    "PlannerAgent",
    # Phase 3
    "EnsembleStrategyPlannerAgent",
    "EnsemblerAgent",
    # Phase 4
    "DebuggingAgent",
    "DataLeakageCheckerAgent",
    "DataUsageCheckerAgent",
    # Phase 5
    "TestSubmissionAgent",
    "SubsamplingRemoverAgent",
]

