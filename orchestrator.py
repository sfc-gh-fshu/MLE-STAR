"""
MLE-STAR Main Orchestrator.
Coordinates all phases of the MLE-STAR workflow.

EXACT workflow from arXiv:2506.15692:

Phase 1: Initialization
  1.1 Retriever → M models via web search
  1.2 CandidateEvaluator → evaluate each model
  1.3 Merger → sequential merge → initial_solution
  1.4 DataUsageChecker(initial_solution) → ensure all data used
  1.5 DataLeakageChecker(solution) → fix leakage if detected

Phase 2: Code Block Refinement (L parallel solutions)
  FOR l = 1 to L (parallel):
    FOR t = 1 to T (outer: code block selection):
      2.1 AblationStudy → ablation code
      2.2 Execute & Summarize
      2.3 Extractor → (code_block, plan)
      FOR k = 1 to K (inner: refinement):
        2.4 Coder → refined_block
        2.5 Execute (debug if error)
        2.6 Planner → next_plan

Phase 3: Ensemble
  FOR r = 1 to R:
    3.1 EnsembleStrategyPlanner → plan
    3.2 Ensembler → ensemble_code
    3.3 Execute (debug if error)

Phase 4: Submission
  4.1 SubsamplingRemover → full_data_solution
  4.2 TestSubmissionAgent → submission.csv
"""

import os
import sys
import logging
import time
import json
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add current directory to path for imports
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from llm import LLMClient, create_llm_client
from web_search import SerperSearch, create_search_client
from code_executor import CodeExecutor, create_executor, ExecutionResult
from agents.initialization import RetrieverAgent, CandidateEvaluatorAgent, MergerAgent
from agents.refinement import (
    AblationStudyAgent,
    AblationSummarizerAgent,
    ExtractorAgent,
    CoderAgent,
    PlannerAgent,
)
from agents.ensemble import (
    EnsembleStrategyPlannerAgent,
    EnsemblerAgent,
)
from agents.robustness import (
    DebuggingAgent,
    DataLeakageCheckerAgent,
    DataUsageCheckerAgent,
)
from agents.submission import (
    TestSubmissionAgent,
    SubsamplingRemoverAgent,
)

logger = logging.getLogger("mle-star.orchestrator")


@dataclass
class MLEStarConfig:
    """Configuration for MLE-STAR workflow."""
    # Phase 1: Initialization
    num_models_to_retrieve: int = 5  # M in paper
    max_merge_iterations: int = 3
    
    # Phase 2: Code Block Refinement
    num_parallel_solutions: int = 2  # L in paper
    max_ablation_iterations: int = 3  # T in paper (outer loop)
    max_refinement_iterations: int = 5  # K in paper (inner loop)
    
    # Phase 3: Ensemble
    max_ensemble_iterations: int = 3  # R in paper
    
    # Phase 4: Robustness
    max_debug_attempts: int = 3
    
    # Global
    max_total_time: int = 10800  # 3 hours
    
    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> "MLEStarConfig":
        mle_config = config.get("mle_star", {})
        return cls(
            num_models_to_retrieve=mle_config.get("num_models_to_retrieve", 5),
            max_merge_iterations=mle_config.get("max_merge_iterations", 3),
            num_parallel_solutions=mle_config.get("num_parallel_solutions", 2),
            max_ablation_iterations=mle_config.get("max_ablation_iterations", 3),
            max_refinement_iterations=mle_config.get("max_refinement_iterations", 5),
            max_ensemble_iterations=mle_config.get("max_ensemble_iterations", 3),
            max_debug_attempts=mle_config.get("max_debug_attempts", 3),
            max_total_time=mle_config.get("max_time", 10800),
        )


@dataclass
class WorkflowState:
    """State of the MLE-STAR workflow."""
    phase: str = "initialization"
    start_time: float = field(default_factory=time.time)
    
    # Phase 1 state
    retrieved_models: List[Dict] = field(default_factory=list)
    evaluated_models: List[Dict] = field(default_factory=list)
    initial_solution: str = ""
    initial_score: Optional[float] = None
    
    # Phase 2 state (L parallel solutions)
    refined_solutions: List[str] = field(default_factory=list)
    refined_scores: List[float] = field(default_factory=list)
    
    # Phase 3 state
    ensemble_solution: str = ""
    ensemble_score: Optional[float] = None
    
    # Final state
    final_solution: str = ""
    final_score: Optional[float] = None
    submission_file: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    def elapsed_time(self) -> float:
        return time.time() - self.start_time


class MLEStarOrchestrator:
    """
    Main orchestrator for MLE-STAR workflow.
    Implements EXACT flow from arXiv:2506.15692.
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        work_dir: str,
        log_dir: str,
    ):
        self.config = config
        self.work_dir = Path(work_dir)
        self.log_dir = Path(log_dir)
        self.mle_config = MLEStarConfig.from_dict(config)
        
        # Create directories
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.llm = create_llm_client(config)
        self.search = create_search_client(config)
        self.executor = create_executor(config, str(self.work_dir))
        
        # Initialize all agents
        self._init_agents()
        
        # State
        self.state = WorkflowState()
        self.task_description = ""
        
        logger.info(f"MLE-STAR Orchestrator initialized (exact paper flow)")
        logger.info(f"Config: M={self.mle_config.num_models_to_retrieve}, "
                   f"L={self.mle_config.num_parallel_solutions}, "
                   f"T={self.mle_config.max_ablation_iterations}, "
                   f"K={self.mle_config.max_refinement_iterations}, "
                   f"R={self.mle_config.max_ensemble_iterations}")
    
    def _init_agents(self):
        """Initialize all agents."""
        # Phase 1: Initialization
        self.retriever = RetrieverAgent(self.llm, self.search, self.executor, self.config)
        self.evaluator = CandidateEvaluatorAgent(self.llm, self.search, self.executor, self.config)
        self.merger = MergerAgent(self.llm, self.search, self.executor, self.config)
        
        # Phase 1 (continued): Robustness checks on initial solution
        self.usage_checker = DataUsageCheckerAgent(self.llm, self.search, self.executor, self.config)
        self.leakage_checker = DataLeakageCheckerAgent(self.llm, self.search, self.executor, self.config)
        
        # Phase 2: Refinement
        self.ablation = AblationStudyAgent(self.llm, self.search, self.executor, self.config)
        self.summarizer = AblationSummarizerAgent(self.llm, self.search, self.executor, self.config)
        self.extractor = ExtractorAgent(self.llm, self.search, self.executor, self.config)
        self.coder = CoderAgent(self.llm, self.search, self.executor, self.config)
        self.planner = PlannerAgent(self.llm, self.search, self.executor, self.config)
        
        # Debugging agent (used throughout)
        self.debugger = DebuggingAgent(self.llm, self.search, self.executor, self.config)
        
        # Phase 3: Ensemble
        self.ensemble_planner = EnsembleStrategyPlannerAgent(self.llm, self.search, self.executor, self.config)
        self.ensembler = EnsemblerAgent(self.llm, self.search, self.executor, self.config)
        
        # Phase 4: Submission
        self.subsampling_remover = SubsamplingRemoverAgent(self.llm, self.search, self.executor, self.config)
        self.submission_agent = TestSubmissionAgent(self.llm, self.search, self.executor, self.config)
    
    def _execute_with_debug(self, code: str, script_name: str = "train.py") -> Tuple[str, ExecutionResult]:
        """
        Execute code and automatically debug if there's an error.
        This is called after EVERY code execution per the paper.
        
        Returns:
            Tuple of (possibly_fixed_code, execution_result)
        """
        current_code = code
        
        for attempt in range(self.mle_config.max_debug_attempts + 1):
            result = self.executor.execute(current_code, script_name)
            
            if result.success:
                return current_code, result
            
            if result.error and attempt < self.mle_config.max_debug_attempts:
                logger.info(f"Execution error, debugging (attempt {attempt + 1})...")
                debug_result = self.debugger.run(current_code, result.error)
                
                if debug_result.success:
                    current_code = debug_result.output
                else:
                    logger.warning(f"Debug failed: {debug_result.error}")
                    break
            else:
                break
        
        return current_code, result
    
    def run(self, task_description: str) -> Dict[str, Any]:
        """
        Run the full MLE-STAR workflow (exact paper flow).
        """
        logger.info("=" * 60)
        logger.info("MLE-STAR: Starting Workflow (arXiv:2506.15692)")
        logger.info("=" * 60)
        logger.info(f"Sandbox calls limit: {self.executor._max_calls}")
        
        self.state = WorkflowState()
        self.task_description = task_description
        
        try:
            # ============================================
            # PHASE 1: INITIALIZATION
            # ============================================
            logger.info("\n" + "=" * 60)
            logger.info("PHASE 1: INITIALIZATION")
            logger.info(f"[Sandbox calls: {self.executor.call_count}/{self.executor._max_calls}]")
            logger.info("=" * 60)
            self.state.phase = "initialization"
            
            # 1.1-1.3: Retrieve, Evaluate, Merge
            self._phase1_retrieve_evaluate_merge()
            
            # 1.4: Data Usage Check (on initial solution!)
            if self.executor.calls_remaining >= 2:  # Need calls for check + re-execute
                logger.info("\nStep 1.4: Data Usage Check")
                usage_result = self.usage_checker.run(
                    self.state.initial_solution,
                    task_description,
                )
                if usage_result.success and usage_result.output != self.state.initial_solution:
                    logger.info("Data usage improved, updating solution")
                    self.state.initial_solution = usage_result.output
                    # Re-execute to get new score
                    _, exec_result = self._execute_with_debug(self.state.initial_solution)
                    if exec_result.validation_score:
                        self.state.initial_score = exec_result.validation_score
            else:
                logger.info("\nStep 1.4: Data Usage Check (SKIPPED - low sandbox budget)")
            
            # 1.5: Data Leakage Check (on initial solution!)
            if self.executor.calls_remaining >= 2:
                logger.info("\nStep 1.5: Data Leakage Check")
                leakage_result = self.leakage_checker.run(self.state.initial_solution)
                if leakage_result.success:
                    self.state.initial_solution = leakage_result.output
                    # Re-execute to get new score
                    _, exec_result = self._execute_with_debug(self.state.initial_solution)
                    if exec_result.validation_score:
                        self.state.initial_score = exec_result.validation_score
            else:
                logger.info("\nStep 1.5: Data Leakage Check (SKIPPED - low sandbox budget)")
            
            self.executor.save_code(self.state.initial_solution, "initial_solution.py")
            self._save_state()
            
            # ============================================
            # PHASE 2: CODE BLOCK REFINEMENT (L parallel)
            # ============================================
            logger.info("\n" + "=" * 60)
            logger.info(f"PHASE 2: CODE BLOCK REFINEMENT (L={self.mle_config.num_parallel_solutions} solutions)")
            logger.info(f"[Sandbox calls: {self.executor.call_count}/{self.executor._max_calls}, remaining: {self.executor.calls_remaining}]")
            logger.info("=" * 60)
            self.state.phase = "refinement"
            
            if self.executor.calls_remaining >= 3:  # Need at least 3 calls for refinement
                self._phase2_refinement_parallel()
            else:
                logger.warning("Skipping Phase 2 refinement - insufficient sandbox budget")
                self.state.refined_solutions = [self.state.initial_solution]
                self.state.refined_scores = [self.state.initial_score]
            self._save_state()
            
            # ============================================
            # PHASE 3: ENSEMBLE
            # ============================================
            if len(self.state.refined_solutions) >= 2 and self.executor.calls_remaining >= 2:
                logger.info("\n" + "=" * 60)
                logger.info("PHASE 3: ENSEMBLE")
                logger.info(f"[Sandbox calls: {self.executor.call_count}/{self.executor._max_calls}]")
                logger.info("=" * 60)
                self.state.phase = "ensemble"
                
                self._phase3_ensemble()
            else:
                if len(self.state.refined_solutions) < 2:
                    logger.info("\nPHASE 3: ENSEMBLE (SKIPPED - only 1 solution)")
                else:
                    logger.info("\nPHASE 3: ENSEMBLE (SKIPPED - low sandbox budget)")
                self.state.ensemble_solution = self.state.refined_solutions[0] if self.state.refined_solutions else self.state.initial_solution
                self.state.ensemble_score = self.state.refined_scores[0] if self.state.refined_scores else self.state.initial_score
            
            self._save_state()
            
            # ============================================
            # PHASE 4: SUBMISSION
            # ============================================
            logger.info("\n" + "=" * 60)
            logger.info("PHASE 4: SUBMISSION")
            logger.info(f"[Sandbox calls: {self.executor.call_count}/{self.executor._max_calls}]")
            logger.info("(TestSubmissionAgent uses uncounted calls - not limited)")
            logger.info("=" * 60)
            self.state.phase = "submission"
            
            # Always run Phase 4 - TestSubmissionAgent uses execute_uncounted
            # so it's not limited by sandbox call count
            self._phase4_submission()
            self._save_state()
            
            # Done!
            self.state.phase = "completed"
            logger.info("\n" + "=" * 60)
            logger.info("MLE-STAR Workflow Completed!")
            logger.info(f"Final Score: {self.state.final_score}")
            logger.info(f"Submission: {self.state.submission_file}")
            logger.info(f"Sandbox Calls: {self.executor.call_count}/{self.executor._max_calls}")
            logger.info(f"Time: {self.state.elapsed_time():.1f}s")
            logger.info("=" * 60)
            
        except Exception as e:
            logger.exception(f"Workflow failed: {e}")
            self.state.phase = "failed"
            self._save_state()
            raise
        
        return self._get_results()
    
    # ========================================
    # PHASE 1: INITIALIZATION
    # ========================================
    
    def _phase1_retrieve_evaluate_merge(self):
        """Phase 1: Steps 1.1-1.3"""
        
        # Step 1.1: Retrieve M models via web search
        logger.info(f"\nStep 1.1: Retrieving {self.mle_config.num_models_to_retrieve} models via web search")
        retrieval_result = self.retriever.run(
            self.task_description,
            self.mle_config.num_models_to_retrieve,
        )
        
        if not retrieval_result.success:
            raise RuntimeError(f"Retrieval failed: {retrieval_result.error}")
        
        self.state.retrieved_models = [m.to_dict() for m in retrieval_result.output]
        logger.info(f"Retrieved {len(self.state.retrieved_models)} models")
        
        # Step 1.2: Evaluate each candidate model
        logger.info(f"\nStep 1.2: Evaluating candidate models")
        evaluated = []
        
        for model in retrieval_result.output:
            logger.info(f"  Evaluating: {model.model_name}")
            eval_result = self.evaluator.run(self.task_description, model)
            
            # Get the generated code (even if execution failed)
            code = None
            if eval_result.metadata:
                code = eval_result.metadata.get("code")
            if not code:
                code = model.example_code
            
            if eval_result.success:
                # Already executed successfully
                model.score = eval_result.metadata.get("score")
                model.example_code = code
                evaluated.append(model)
                logger.info(f"    Score: {model.score}")
            elif code:
                # Execution failed but we have code - try to fix with DebuggingAgent
                logger.info(f"    Initial execution failed, attempting debug fix...")
                fixed_code, exec_result = self._execute_with_debug(code, f"eval_{model.model_name}.py")
                
                if exec_result.validation_score is not None:
                    model.score = exec_result.validation_score
                    model.example_code = fixed_code
                    evaluated.append(model)
                    logger.info(f"    Fixed! Score: {model.score}")
                else:
                    logger.warning(f"    Could not fix code: {exec_result.error}")
            else:
                logger.warning(f"    Evaluation failed (no code): {eval_result.error}")
        
        # Sort by score
        evaluated.sort(key=lambda m: m.score if m.score else float('-inf'), reverse=True)
        self.state.evaluated_models = [m.to_dict() for m in evaluated]
        
        if not evaluated:
            raise RuntimeError("No models were successfully evaluated")
        
        logger.info(f"Best model: {evaluated[0].model_name} (score: {evaluated[0].score})")
        
        # Step 1.3: Sequential merge
        logger.info(f"\nStep 1.3: Merging models (max {self.mle_config.max_merge_iterations} iterations)")
        
        current_code = evaluated[0].example_code
        best_score = evaluated[0].score
        
        for i, model in enumerate(evaluated[1:self.mle_config.max_merge_iterations + 1], 1):
            logger.info(f"  Merging model {i}: {model.model_name}")
            
            merge_result = self.merger.run(current_code, model.example_code)
            
            if merge_result.success:
                # Execute with debug
                merged_code, exec_result = self._execute_with_debug(merge_result.output, "merged.py")
                
                if exec_result.validation_score and (best_score is None or exec_result.validation_score > best_score):
                    current_code = merged_code
                    best_score = exec_result.validation_score
                    logger.info(f"    Merge improved score to: {best_score}")
                else:
                    logger.info(f"    Merge did not improve, keeping previous")
            else:
                logger.warning(f"    Merge failed: {merge_result.error}")
        
        self.state.initial_solution = current_code
        self.state.initial_score = best_score
        logger.info(f"\nInitial solution score: {self.state.initial_score}")
    
    # ========================================
    # PHASE 2: CODE BLOCK REFINEMENT
    # ========================================
    
    def _phase2_refinement_parallel(self):
        """
        Phase 2: Generate L refined solutions.
        Paper says "in parallel" - we use ThreadPoolExecutor.
        """
        L = self.mle_config.num_parallel_solutions
        
        # Run L refinement processes (can be parallelized)
        # For simplicity and determinism, we run sequentially but the logic allows parallel
        for l in range(L):
            logger.info(f"\n--- Refining Solution {l + 1}/{L} ---")
            
            refined_code, best_score = self._refine_single_solution(
                self.state.initial_solution,
                solution_id=l + 1,
            )
            
            self.state.refined_solutions.append(refined_code)
            self.state.refined_scores.append(best_score if best_score else 0.0)
            
            self.executor.save_code(refined_code, f"refined_solution_{l + 1}.py")
            logger.info(f"Solution {l + 1} final score: {best_score}")
    
    def _refine_single_solution(
        self,
        initial_solution: str,
        solution_id: int,
    ) -> Tuple[str, Optional[float]]:
        """
        Refine a single solution following paper's nested loop:
        - Outer loop (T iterations): Ablation → Extract code block
        - Inner loop (K iterations): Plan → Code → Execute
        """
        T = self.mle_config.max_ablation_iterations
        K = self.mle_config.max_refinement_iterations
        
        current_solution = initial_solution
        best_score = self.state.initial_score
        
        ablation_summaries = []
        refined_blocks = []
        
        # Outer loop: T iterations of ablation → extract
        for t in range(T):
            logger.info(f"\n  [Solution {solution_id}] Ablation iteration {t + 1}/{T}")
            
            # Step 2.1: Ablation Study
            abl_result = self.ablation.run(current_solution, ablation_summaries)
            if not abl_result.success:
                logger.warning(f"    Ablation failed: {abl_result.error}")
                continue
            
            # Step 2.2: Execute ablation code and summarize
            ablation_code = abl_result.output.get("code", "")
            _, abl_exec = self._execute_with_debug(ablation_code, f"ablation_{solution_id}_{t}.py")
            
            sum_result = self.summarizer.run(ablation_code, abl_exec.output)
            if sum_result.success:
                ablation_summaries.append(sum_result.output.summary)
                logger.info(f"    Ablation summary: {sum_result.output.summary[:100]}...")
            
            # Step 2.3: Extract code block
            ext_result = self.extractor.run(
                current_solution,
                sum_result.output.summary if sum_result.success else "",
                refined_blocks,
            )
            if not ext_result.success:
                logger.warning(f"    Extraction failed: {ext_result.error}")
                continue
            
            code_block = ext_result.output.code_block
            current_plan = ext_result.output.plan
            refined_blocks.append(code_block)
            
            logger.info(f"    Extracted code block ({len(code_block)} chars)")
            logger.info(f"    Initial plan: {current_plan[:100]}...")
            
            # Inner loop: K iterations of plan → code
            attempt_history = []
            block_best_code = current_solution
            block_best_score = best_score
            
            for k in range(K):
                logger.info(f"    Refinement {k + 1}/{K}")
                
                # Step 2.4: Coder generates refined block
                code_result = self.coder.run(code_block, current_plan)
                if not code_result.success:
                    logger.warning(f"      Coder failed: {code_result.error}")
                    continue
                
                # Step 2.5: Replace code block in solution
                refined_solution = current_solution.replace(code_block, code_result.output)
                
                # Step 2.6: Execute (with debug if error!)
                fixed_solution, exec_result = self._execute_with_debug(
                    refined_solution,
                    f"refined_{solution_id}_{t}_{k}.py"
                )
                
                score = exec_result.validation_score
                if score is not None:
                    attempt_history.append((current_plan, score))
                    logger.info(f"      Score: {score}")
                    
                    if block_best_score is None or score > block_best_score:
                        block_best_code = fixed_solution
                        block_best_score = score
                        logger.info(f"      New best score!")
                else:
                    attempt_history.append((current_plan, 0.0))
                    logger.info(f"      No score obtained")
                
                # Step 2.7: Planner generates next plan
                if k < K - 1:
                    plan_result = self.planner.run(code_block, attempt_history)
                    if plan_result.success:
                        current_plan = plan_result.output
                        logger.info(f"      Next plan: {current_plan[:80]}...")
            
            # Keep best from this code block's refinement
            if block_best_score and (best_score is None or block_best_score > best_score):
                current_solution = block_best_code
                best_score = block_best_score
        
        return current_solution, best_score
    
    # ========================================
    # PHASE 3: ENSEMBLE
    # ========================================
    
    def _phase3_ensemble(self):
        """
        Phase 3: Ensemble L solutions.
        R iterations of: Plan → Implement → Execute
        """
        R = self.mle_config.max_ensemble_iterations
        
        solutions = self.state.refined_solutions
        L = len(solutions)
        
        best_code = solutions[0]
        best_score = self.state.refined_scores[0] if self.state.refined_scores else None
        
        attempt_history = []
        
        for r in range(R):
            logger.info(f"\nEnsemble iteration {r + 1}/{R}")
            
            # Step 3.1: Plan ensemble strategy
            plan_result = self.ensemble_planner.run(solutions, attempt_history)
            if not plan_result.success:
                logger.warning(f"  Planning failed: {plan_result.error}")
                continue
            
            plan = plan_result.output
            logger.info(f"  Plan: {plan[:100]}...")
            
            # Step 3.2: Implement ensemble
            ens_result = self.ensembler.run(solutions, plan)
            if not ens_result.success:
                logger.warning(f"  Ensemble failed: {ens_result.error}")
                attempt_history.append((plan, 0.0))
                continue
            
            # Step 3.3: Execute (with debug!)
            fixed_code, exec_result = self._execute_with_debug(ens_result.output, "ensemble.py")
            
            score = exec_result.validation_score
            if score is not None:
                attempt_history.append((plan, score))
                logger.info(f"  Score: {score}")
                
                if best_score is None or score > best_score:
                    best_code = fixed_code
                    best_score = score
                    logger.info(f"  New best ensemble!")
            else:
                attempt_history.append((plan, 0.0))
        
        self.state.ensemble_solution = best_code
        self.state.ensemble_score = best_score
        self.executor.save_code(best_code, "ensemble_solution.py")
        logger.info(f"\nFinal ensemble score: {self.state.ensemble_score}")
    
    # ========================================
    # PHASE 4: SUBMISSION
    # ========================================
    
    def _phase4_submission(self):
        """
        Phase 4: Generate final submission.
        4.1 Remove subsampling
        4.2 Generate submission file (with 3 retry attempts, not counted against sandbox limit)
        """
        solution = self.state.ensemble_solution or self.state.initial_solution
        
        # Step 4.1: Remove subsampling
        logger.info("\nStep 4.1: Removing subsampling")
        remove_result = self.subsampling_remover.run(solution)
        
        if remove_result.success:
            solution = remove_result.output
            logger.info("  Subsampling removed")
        else:
            logger.info("  No subsampling found or removal failed")
        
        # Step 4.2: Generate submission (with 3 attempts, NOT counted against sandbox limit)
        logger.info("\nStep 4.2: Generating submission (3 attempts allowed, not counted)")
        
        max_submission_attempts = 3
        submission_success = False
        last_error = None
        
        for attempt in range(max_submission_attempts):
            logger.info(f"  Submission attempt {attempt + 1}/{max_submission_attempts}")
            
            submit_result = self.submission_agent.run(self.task_description, solution)
            
            if not submit_result.success:
                logger.warning(f"    LLM failed to generate submission code: {submit_result.error}")
                last_error = submit_result.error
                continue
            
            submission_code = submit_result.output
            
            # Execute using uncounted sandbox call
            exec_result = self.executor.execute_uncounted(submission_code, "final_submission.py")
            
            if exec_result.success or exec_result.files_created:
                # Success or at least got some output files
                self.state.final_solution = submission_code
                self.state.final_score = exec_result.validation_score
                self.state.submission_file = self.executor.get_output_file()
                self.executor.save_code(submission_code, "final_solution.py")
                logger.info(f"    ✓ Submission successful! File: {self.state.submission_file}")
                submission_success = True
                break
            else:
                # Execution failed, try debugging
                logger.warning(f"    Execution failed: {exec_result.error}")
                last_error = exec_result.error
                
                # Try to debug the code (also uncounted)
                if attempt < max_submission_attempts - 1:
                    logger.info(f"    Attempting to debug submission code...")
                    debug_result = self.debugger.run(submission_code, exec_result.error or "Unknown error")
                    if debug_result.success:
                        # Try the debugged code
                        debugged_code = debug_result.output
                        exec_result2 = self.executor.execute_uncounted(debugged_code, "final_submission.py")
                        if exec_result2.success or exec_result2.files_created:
                            self.state.final_solution = debugged_code
                            self.state.final_score = exec_result2.validation_score
                            self.state.submission_file = self.executor.get_output_file()
                            self.executor.save_code(debugged_code, "final_solution.py")
                            logger.info(f"    ✓ Debug fixed submission! File: {self.state.submission_file}")
                            submission_success = True
                            break
        
        if not submission_success:
            logger.error(f"  ✗ Submission generation failed after {max_submission_attempts} attempts: {last_error}")
            # Save the best solution we have
            self.state.final_solution = solution
            self.executor.save_code(solution, "final_solution.py")
    
    # ========================================
    # UTILITIES
    # ========================================
    
    def _save_state(self):
        """Save current workflow state to disk."""
        state_file = self.log_dir / "workflow_state.json"
        with open(state_file, 'w') as f:
            json.dump(self.state.to_dict(), f, indent=2, default=str)
    
    def _get_results(self) -> Dict[str, Any]:
        """Get final results dictionary."""
        return {
            "success": self.state.phase == "completed",
            "final_solution": self.state.final_solution,
            "final_score": self.state.final_score,
            "submission_file": self.state.submission_file,
            "elapsed_time": self.state.elapsed_time(),
            "sandbox_calls": {
                "used": self.executor.call_count,
                "limit": self.executor._max_calls,
            },
            "config": {
                "M": self.mle_config.num_models_to_retrieve,
                "L": self.mle_config.num_parallel_solutions,
                "T": self.mle_config.max_ablation_iterations,
                "K": self.mle_config.max_refinement_iterations,
                "R": self.mle_config.max_ensemble_iterations,
            },
            "phases": {
                "initialization": {
                    "models_retrieved": len(self.state.retrieved_models),
                    "models_evaluated": len(self.state.evaluated_models),
                    "initial_score": self.state.initial_score,
                },
                "refinement": {
                    "num_solutions": len(self.state.refined_solutions),
                    "scores": self.state.refined_scores,
                },
                "ensemble": {
                    "score": self.state.ensemble_score,
                },
            },
        }


def create_orchestrator(config: Dict[str, Any], work_dir: str, log_dir: str) -> MLEStarOrchestrator:
    """Create MLE-STAR orchestrator from configuration."""
    return MLEStarOrchestrator(config, work_dir, log_dir)
