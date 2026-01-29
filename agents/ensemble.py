"""
Phase 3: Ensemble Agents for MLE-STAR.
- EnsembleStrategyPlannerAgent: Plans ensemble strategies
- EnsemblerAgent: Implements ensemble solutions
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass

# Add parent to path for imports
parent_dir = Path(__file__).parent.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from agents.base_agent import BaseAgent, AgentResult
from prompts import mle_star_prompts

logger = logging.getLogger("mle-star.agent.ensemble")


@dataclass
class EnsemblePlan:
    """Plan for ensembling solutions."""
    strategy: str
    description: str


class EnsembleStrategyPlannerAgent(BaseAgent):
    """
    Ensemble Strategy Planner (A_esp): Plans ensemble strategies.
    Proposes effective ensemble plans based on previous attempts.
    """
    
    name = "EnsembleStrategyPlannerAgent"
    description = "Plans ensemble strategies"
    
    def run(
        self,
        solutions: List[str],
        previous_attempts: List[Tuple[str, float]] = None,
    ) -> AgentResult:
        """
        Generate an ensemble plan.
        
        Args:
            solutions: List of solution codes to ensemble
            previous_attempts: List of (plan, score) tuples from previous attempts
            
        Returns:
            AgentResult with ensemble plan string
        """
        self.log(f"Planning ensemble for {len(solutions)} solutions")
        
        previous_attempts = previous_attempts or []
        L = len(solutions)
        
        # Format solutions
        solutions_text = ""
        for i, sol in enumerate(solutions, 1):
            # Truncate long solutions for prompt
            sol_preview = sol[:3000] + "..." if len(sol) > 3000 else sol
            solutions_text += f"# {i}{'st' if i==1 else 'nd' if i==2 else 'rd' if i==3 else 'th'} Python Solution\n```python\n{sol_preview}\n```\n\n"
        
        # Format previous attempts
        prev_attempts_text = ""
        for i, (plan, score) in enumerate(previous_attempts):
            prev_attempts_text += f"## Plan: {plan}\n## Score: {score}\n\n"
        
        prompt = mle_star_prompts["Ensemble_Strategy_Planner"].format(
            L=L,
            solution_1=solutions[0][:3000] if solutions else "",
            solution_2=solutions[1][:3000] if len(solutions) > 1 else "",
            solution_L=solutions[-1][:3000] if solutions else "",
            plans_0=previous_attempts[0][0] if previous_attempts else "None",
            scores_0=previous_attempts[0][1] if previous_attempts else "N/A",
            plans_r_minus_1=previous_attempts[-1][0] if previous_attempts else "None",
            scores_r_minus_1=previous_attempts[-1][1] if previous_attempts else "N/A",
        )
        
        try:
            plan = self.llm.complete(prompt)
            
            return AgentResult(
                success=bool(plan),
                output=plan.strip(),
            )
            
        except Exception as e:
            self.log(f"Ensemble planning failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))


class EnsemblerAgent(BaseAgent):
    """
    Ensembler Agent (A_ens): Implements ensemble solutions.
    Combines multiple solutions according to ensemble plan.
    """
    
    name = "EnsemblerAgent"
    description = "Implements ensemble solutions"
    
    def run(
        self,
        solutions: List[str],
        plan: str,
    ) -> AgentResult:
        """
        Implement ensemble plan.
        
        Args:
            solutions: List of solution codes to ensemble
            plan: Ensemble strategy plan
            
        Returns:
            AgentResult with ensembled code
        """
        self.log(f"Implementing ensemble for {len(solutions)} solutions")
        
        L = len(solutions)
        
        # Format solutions for prompt
        solutions_text = ""
        for i, sol in enumerate(solutions, 1):
            solutions_text += f"# {i}{'st' if i==1 else 'nd' if i==2 else 'rd' if i==3 else 'th'} Python Solution\n```python\n{sol}\n```\n\n"
        
        prompt = mle_star_prompts["Ensembler_Agent"].format(
            L=L,
            solution_1=solutions[0] if solutions else "",
            solution_2=solutions[1] if len(solutions) > 1 else "",
            solution_L=solutions[-1] if solutions else "",
            plan=plan,
        )
        
        try:
            response = self.llm.complete(prompt)
            ensemble_code = self.llm.extract_code(response)
            
            if not ensemble_code:
                return AgentResult(
                    success=False,
                    error="Failed to generate ensemble code",
                )
            
            # Validate ensemble code
            if self.executor:
                result = self.executor.execute(ensemble_code, "ensemble.py")
                
                return AgentResult(
                    success=result.success,
                    output=ensemble_code,
                    error=result.error,
                    metadata={
                        "validation_score": result.validation_score,
                        "execution_output": result.output,
                    },
                )
            else:
                return AgentResult(success=True, output=ensemble_code)
                
        except Exception as e:
            self.log(f"Ensemble implementation failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))


class EnsembleOrchestrator:
    """
    Orchestrates the ensemble phase.
    Iteratively tries different ensemble strategies.
    """
    
    def __init__(
        self,
        planner_agent: EnsembleStrategyPlannerAgent,
        ensembler_agent: EnsemblerAgent,
        executor,
        max_iterations: int = 3,
    ):
        self.planner = planner_agent
        self.ensembler = ensembler_agent
        self.executor = executor
        self.max_iterations = max_iterations
        
        self.logger = logging.getLogger("mle-star.ensemble")
    
    def ensemble(
        self,
        solutions: List[str],
        initial_scores: List[float] = None,
    ) -> Tuple[str, float]:
        """
        Run the ensemble optimization loop.
        
        Args:
            solutions: List of solution codes to ensemble
            initial_scores: Optional initial scores for each solution
            
        Returns:
            Tuple of (best_ensemble_code, best_score)
        """
        if len(solutions) < 2:
            self.logger.warning("Need at least 2 solutions for ensemble")
            return solutions[0] if solutions else "", 0.0
        
        best_code = solutions[0]
        best_score = initial_scores[0] if initial_scores else None
        
        previous_attempts = []
        
        for iter_idx in range(self.max_iterations):
            self.logger.info(f"Ensemble iteration {iter_idx + 1}/{self.max_iterations}")
            
            # Generate ensemble plan
            plan_result = self.planner.run(solutions, previous_attempts)
            if not plan_result.success:
                self.logger.warning(f"Planning failed: {plan_result.error}")
                continue
            
            plan = plan_result.output
            
            # Implement ensemble
            ens_result = self.ensembler.run(solutions, plan)
            if not ens_result.success:
                self.logger.warning(f"Ensemble failed: {ens_result.error}")
                previous_attempts.append((plan, 0.0))
                continue
            
            score = ens_result.metadata.get("validation_score")
            if score is not None:
                previous_attempts.append((plan, score))
                
                if best_score is None or score > best_score:
                    best_code = ens_result.output
                    best_score = score
                    self.logger.info(f"New best ensemble score: {best_score}")
            else:
                previous_attempts.append((plan, 0.0))
        
        return best_code, best_score

