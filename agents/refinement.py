"""
Phase 2: Code Block Refinement Agents for MLE-STAR.
- AblationStudyAgent: Performs ablation studies to identify important components
- AblationSummarizerAgent: Summarizes ablation study results
- ExtractorAgent: Extracts code blocks to refine
- CoderAgent: Implements code improvements
- PlannerAgent: Plans refinement strategies
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field

# Add parent to path for imports
parent_dir = Path(__file__).parent.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from agents.base_agent import BaseAgent, AgentResult
from prompts import mle_star_prompts

logger = logging.getLogger("mle-star.agent.refine")


@dataclass
class AblationResult:
    """Result of an ablation study."""
    summary: str
    component_impacts: Dict[str, float] = field(default_factory=dict)
    raw_output: str = ""


@dataclass
class RefinementPlan:
    """Plan for refining a code block."""
    code_block: str
    plan: str
    previous_attempts: List[Dict[str, Any]] = field(default_factory=list)


class AblationStudyAgent(BaseAgent):
    """
    Ablation Study Agent (A_abl): Performs ablation studies on current solution.
    Identifies which components contribute most to performance.
    """
    
    name = "AblationStudyAgent"
    description = "Performs ablation studies to identify important components"
    
    def run(
        self,
        solution_code: str,
        previous_ablations: List[str] = None,
    ) -> AgentResult:
        """
        Generate and run ablation study code.
        
        Args:
            solution_code: Current solution code
            previous_ablations: Summaries of previous ablation studies
            
        Returns:
            AgentResult with ablation study output
        """
        self.log("Generating ablation study")
        
        previous_ablations = previous_ablations or []
        
        # Format previous ablations
        prev_ablations_text = ""
        for i, ablation in enumerate(previous_ablations):
            prev_ablations_text += f"\n## Previous ablation study result ({i})\n{ablation}\n"
        
        prompt = mle_star_prompts["Ablation_Study_Agent"].format(
            solution_script=solution_code,
            previous_ablations_0=previous_ablations[0] if previous_ablations else "None",
            previous_ablations_t_minus_1=previous_ablations[-1] if previous_ablations else "None",
        )
        
        # Add all previous ablations if more than 2
        if len(previous_ablations) > 2:
            prompt = prompt.replace(
                "...\n## Previous ablation study result (t-1)",
                prev_ablations_text
            )
        
        try:
            response = self.llm.complete(prompt)
            ablation_code = self.llm.extract_code(response)
            
            if not ablation_code:
                return AgentResult(
                    success=False,
                    error="Failed to generate ablation study code",
                )
            
            # Execute ablation study
            if self.executor:
                result = self.executor.execute(ablation_code, "ablation_study.py")
                
                return AgentResult(
                    success=result.success or bool(result.output),  # Some output is success
                    output={
                        "code": ablation_code,
                        "raw_output": result.output,
                    },
                    error=result.error,
                    metadata={"exec_time": result.exec_time},
                )
            else:
                return AgentResult(
                    success=True,
                    output={"code": ablation_code, "raw_output": ""},
                )
                
        except Exception as e:
            self.log(f"Ablation study failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))


class AblationSummarizerAgent(BaseAgent):
    """
    Ablation Summarization Agent (A_sum): Summarizes ablation study results.
    Parses raw output to identify component impacts.
    """
    
    name = "AblationSummarizerAgent"
    description = "Summarizes ablation study results"
    
    def run(
        self,
        ablation_code: str,
        raw_result: str,
    ) -> AgentResult:
        """
        Summarize ablation study results.
        
        Args:
            ablation_code: The ablation study code that was run
            raw_result: Raw output from ablation study execution
            
        Returns:
            AgentResult with AblationResult
        """
        self.log("Summarizing ablation study results")
        
        prompt = mle_star_prompts["Ablation_Summarization_Agent"].format(
            code_for_ablation_study=ablation_code,
            raw_result=raw_result,
        )
        
        try:
            summary = self.llm.complete(prompt)
            
            return AgentResult(
                success=True,
                output=AblationResult(
                    summary=summary,
                    raw_output=raw_result,
                ),
            )
            
        except Exception as e:
            self.log(f"Summarization failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))


class ExtractorAgent(BaseAgent):
    """
    Extractor Agent (A_ext): Extracts code blocks that need improvement.
    Based on ablation study results, identifies high-impact components.
    """
    
    name = "ExtractorAgent"
    description = "Extracts code blocks to refine based on ablation results"
    
    def run(
        self,
        solution_code: str,
        ablation_summary: str,
        previous_code_blocks: List[str] = None,
    ) -> AgentResult:
        """
        Extract code block to refine.
        
        Args:
            solution_code: Current solution code
            ablation_summary: Summary of ablation study results
            previous_code_blocks: Previously refined code blocks
            
        Returns:
            AgentResult with RefinementPlan
        """
        self.log("Extracting code block for refinement")
        
        previous_code_blocks = previous_code_blocks or []
        
        # Format previous code blocks
        prev_blocks_text = ""
        for i, block in enumerate(previous_code_blocks):
            prev_blocks_text += f"\n## Code block ({i})\n```python\n{block}\n```\n"
        
        prompt = mle_star_prompts["Extractor_Agent"].format(
            solution_script=solution_code,
            summary_of_ablation_study=ablation_summary,
            prev_code_blocks_0=previous_code_blocks[0] if previous_code_blocks else "None",
            prev_code_blocks_t_minus_1=previous_code_blocks[-1] if previous_code_blocks else "None",
        )
        
        # Add all previous blocks if more than 2
        if len(previous_code_blocks) > 2:
            prompt = prompt.replace(
                "...\n## Code block (t-1)",
                prev_blocks_text
            )
        
        try:
            response = self.llm.complete_json(prompt)
            
            # Parse response
            if isinstance(response, list) and len(response) > 0:
                plan_data = response[0]
            elif isinstance(response, dict):
                plan_data = response
            else:
                return AgentResult(
                    success=False,
                    error="Invalid response format",
                )
            
            refinement_plan = RefinementPlan(
                code_block=plan_data.get("code_block", ""),
                plan=plan_data.get("plan", ""),
            )
            
            return AgentResult(
                success=bool(refinement_plan.code_block),
                output=refinement_plan,
            )
            
        except Exception as e:
            self.log(f"Extraction failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))


class CoderAgent(BaseAgent):
    """
    Coder Agent (A_code): Implements code block improvements.
    Takes a code block and improvement plan, outputs refined code.
    """
    
    name = "CoderAgent"
    description = "Implements code improvements based on plan"
    
    def run(
        self,
        code_block: str,
        plan: str,
    ) -> AgentResult:
        """
        Implement improvement plan on code block.
        
        Args:
            code_block: Code block to improve
            plan: Improvement plan
            
        Returns:
            AgentResult with improved code block
        """
        self.log("Implementing code improvement")
        
        prompt = mle_star_prompts["Coder_Agent"].format(
            code_block=code_block,
            plan=plan,
        )
        
        try:
            response = self.llm.complete(prompt)
            improved_code = self.llm.extract_code(response)
            
            if not improved_code:
                return AgentResult(
                    success=False,
                    error="Failed to generate improved code",
                )
            
            return AgentResult(
                success=True,
                output=improved_code,
            )
            
        except Exception as e:
            self.log(f"Code improvement failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))


class PlannerAgent(BaseAgent):
    """
    Planner Agent (A_plan): Proposes refinement strategies.
    Generates novel plans based on previous attempts.
    """
    
    name = "PlannerAgent"
    description = "Plans refinement strategies"
    
    def run(
        self,
        code_block: str,
        previous_attempts: List[Tuple[str, float]] = None,
    ) -> AgentResult:
        """
        Generate a new refinement plan.
        
        Args:
            code_block: Code block to refine
            previous_attempts: List of (plan, score) tuples from previous attempts
            
        Returns:
            AgentResult with new plan string
        """
        self.log("Generating refinement plan")
        
        previous_attempts = previous_attempts or []
        
        # Format previous attempts
        prev_attempts_text = ""
        for i, (plan, score) in enumerate(previous_attempts):
            prev_attempts_text += f"## Plan: {plan}\n## Score: {score}\n"
        
        prompt = mle_star_prompts["Planner_Agent"].format(
            code_block=code_block,
            plans_0=previous_attempts[0][0] if previous_attempts else "None",
            scores_0=previous_attempts[0][1] if previous_attempts else "N/A",
            plans_k_minus_1=previous_attempts[-1][0] if previous_attempts else "None",
            scores_k_minus_1=previous_attempts[-1][1] if previous_attempts else "N/A",
        )
        
        # Add all previous attempts if more than 2
        if len(previous_attempts) > 2:
            prompt = prompt.replace(
                "...\n## Plan:",
                "\n" + prev_attempts_text + "## Plan:"
            )
        
        try:
            plan = self.llm.complete(prompt)
            
            return AgentResult(
                success=bool(plan),
                output=plan.strip(),
            )
            
        except Exception as e:
            self.log(f"Planning failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))


class RefinementOrchestrator:
    """
    Orchestrates the code block refinement phase.
    Coordinates AblationStudy -> Summarizer -> Extractor -> (Planner -> Coder) loop.
    """
    
    def __init__(
        self,
        ablation_agent: AblationStudyAgent,
        summarizer_agent: AblationSummarizerAgent,
        extractor_agent: ExtractorAgent,
        coder_agent: CoderAgent,
        planner_agent: PlannerAgent,
        executor,
        max_ablation_iterations: int = 3,
        max_refinement_iterations: int = 5,
    ):
        self.ablation = ablation_agent
        self.summarizer = summarizer_agent
        self.extractor = extractor_agent
        self.coder = coder_agent
        self.planner = planner_agent
        self.executor = executor
        self.max_ablation_iterations = max_ablation_iterations
        self.max_refinement_iterations = max_refinement_iterations
        
        self.logger = logging.getLogger("mle-star.refinement")
    
    def refine(
        self,
        solution_code: str,
        task_description: str,
    ) -> Tuple[str, float]:
        """
        Run the full refinement loop.
        
        Args:
            solution_code: Initial solution code
            task_description: Task description for context
            
        Returns:
            Tuple of (refined_code, best_score)
        """
        current_code = solution_code
        best_score = None
        
        # Get initial score
        result = self.executor.execute(current_code, "train.py")
        if result.validation_score is not None:
            best_score = result.validation_score
        
        ablation_summaries = []
        refined_blocks = []
        
        for abl_iter in range(self.max_ablation_iterations):
            self.logger.info(f"Ablation iteration {abl_iter + 1}/{self.max_ablation_iterations}")
            
            # Run ablation study
            abl_result = self.ablation.run(current_code, ablation_summaries)
            if not abl_result.success:
                self.logger.warning(f"Ablation study failed: {abl_result.error}")
                continue
            
            # Summarize results
            sum_result = self.summarizer.run(
                abl_result.output["code"],
                abl_result.output["raw_output"],
            )
            if sum_result.success:
                ablation_summaries.append(sum_result.output.summary)
            
            # Extract code block
            ext_result = self.extractor.run(
                current_code,
                sum_result.output.summary if sum_result.success else "",
                refined_blocks,
            )
            if not ext_result.success:
                self.logger.warning(f"Extraction failed: {ext_result.error}")
                continue
            
            refinement_plan = ext_result.output
            refined_blocks.append(refinement_plan.code_block)
            
            # Refine the extracted code block
            refined_code, new_score = self._refine_code_block(
                current_code,
                refinement_plan,
                best_score,
            )
            
            if new_score is not None and (best_score is None or new_score > best_score):
                current_code = refined_code
                best_score = new_score
                self.logger.info(f"Refinement improved score to {best_score}")
        
        return current_code, best_score
    
    def _refine_code_block(
        self,
        solution_code: str,
        refinement_plan: RefinementPlan,
        current_best_score: float,
    ) -> Tuple[str, float]:
        """
        Refine a single code block with multiple attempts.
        """
        best_code = solution_code
        best_score = current_best_score
        
        previous_attempts = []
        current_plan = refinement_plan.plan
        
        for ref_iter in range(self.max_refinement_iterations):
            self.logger.info(f"Refinement iteration {ref_iter + 1}/{self.max_refinement_iterations}")
            
            # Generate improved code block
            code_result = self.coder.run(refinement_plan.code_block, current_plan)
            if not code_result.success:
                continue
            
            # Replace code block in solution
            improved_code = solution_code.replace(
                refinement_plan.code_block,
                code_result.output,
            )
            
            # Evaluate
            exec_result = self.executor.execute(improved_code, "train.py")
            score = exec_result.validation_score
            
            if score is not None:
                previous_attempts.append((current_plan, score))
                
                if best_score is None or score > best_score:
                    best_code = improved_code
                    best_score = score
                    self.logger.info(f"New best score: {best_score}")
            
            # Generate new plan for next iteration
            if ref_iter < self.max_refinement_iterations - 1:
                plan_result = self.planner.run(
                    refinement_plan.code_block,
                    previous_attempts,
                )
                if plan_result.success:
                    current_plan = plan_result.output
        
        return best_code, best_score

