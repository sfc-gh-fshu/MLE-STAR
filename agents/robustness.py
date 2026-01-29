"""
Phase 4: Robustness & Checker Agents for MLE-STAR.
- DebuggingAgent: Fixes execution errors
- DataLeakageCheckerAgent: Detects and fixes data leakage
- DataUsageCheckerAgent: Ensures all data is used properly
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

logger = logging.getLogger("mle-star.agent.robust")


@dataclass
class LeakageCheckResult:
    """Result of data leakage check."""
    has_leakage: bool
    code_block: str
    fixed_code: Optional[str] = None


class DebuggingAgent(BaseAgent):
    """
    Debugging Agent (A_dbg): Fixes execution errors in code.
    Takes error message and attempts to correct the code.
    """
    
    name = "DebuggingAgent"
    description = "Fixes execution errors"
    
    def run(
        self,
        code: str,
        error: str,
    ) -> AgentResult:
        """
        Debug and fix code error.
        
        Args:
            code: Code that has an error
            error: Error message
            
        Returns:
            AgentResult with fixed code
        """
        self.log(f"Debugging error: {error[:100]}...")
        
        prompt = mle_star_prompts["Debugging_Agent"].format(
            code=code,
            bug=error,
        )
        
        try:
            response = self.llm.complete(prompt)
            fixed_code = self.llm.extract_code(response)
            
            if not fixed_code:
                return AgentResult(
                    success=False,
                    error="Failed to generate fixed code",
                )
            
            # Validate fixed code
            if self.executor:
                result = self.executor.execute(fixed_code, "train.py")
                
                return AgentResult(
                    success=result.success,
                    output=fixed_code,
                    error=result.error if not result.success else None,
                    metadata={
                        "validation_score": result.validation_score,
                        "execution_output": result.output,
                    },
                )
            else:
                return AgentResult(success=True, output=fixed_code)
                
        except Exception as e:
            self.log(f"Debugging failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))
    
    def debug_with_retries(
        self,
        code: str,
        max_attempts: int = 3,
    ) -> Tuple[str, bool]:
        """
        Debug code with multiple retry attempts.
        
        Args:
            code: Code to debug
            max_attempts: Maximum debugging attempts
            
        Returns:
            Tuple of (code, success)
        """
        current_code = code
        
        for attempt in range(max_attempts):
            # Execute code
            if self.executor:
                result = self.executor.execute(current_code, "train.py")
                
                if result.success:
                    return current_code, True
                
                if result.error:
                    self.log(f"Debug attempt {attempt + 1}/{max_attempts}")
                    debug_result = self.run(current_code, result.error)
                    
                    if debug_result.success:
                        current_code = debug_result.output
                    else:
                        break
            else:
                return current_code, True
        
        return current_code, False


class DataLeakageCheckerAgent(BaseAgent):
    """
    Data Leakage Checker (A_leak): Detects and fixes data leakage.
    Extracts preprocessing code and checks for leakage issues.
    """
    
    name = "DataLeakageCheckerAgent"
    description = "Detects and fixes data leakage"
    
    def check(
        self,
        code: str,
    ) -> AgentResult:
        """
        Check code for data leakage.
        
        Args:
            code: Code to check
            
        Returns:
            AgentResult with LeakageCheckResult
        """
        self.log("Checking for data leakage")
        
        prompt = mle_star_prompts["Data_Leakage_Extractor"].format(
            code=code,
        )
        
        try:
            response = self.llm.complete_json(prompt)
            
            # Parse response
            if isinstance(response, list) and len(response) > 0:
                result_data = response[0]
            elif isinstance(response, dict):
                result_data = response
            else:
                return AgentResult(
                    success=False,
                    error="Invalid response format",
                )
            
            leakage_status = result_data.get("leakage_status", "").lower()
            has_leakage = "yes" in leakage_status
            code_block = result_data.get("code_block", "")
            
            return AgentResult(
                success=True,
                output=LeakageCheckResult(
                    has_leakage=has_leakage,
                    code_block=code_block,
                ),
            )
            
        except Exception as e:
            self.log(f"Leakage check failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))
    
    def fix(
        self,
        code: str,
        leaky_code_block: str,
    ) -> AgentResult:
        """
        Fix data leakage in code.
        
        Args:
            code: Full code with leakage
            leaky_code_block: The specific code block with leakage
            
        Returns:
            AgentResult with fixed code block
        """
        self.log("Fixing data leakage")
        
        prompt = mle_star_prompts["Data_Leakage_Fixer"].format(
            code=leaky_code_block,
        )
        
        try:
            response = self.llm.complete(prompt)
            fixed_block = self.llm.extract_code(response)
            
            if not fixed_block:
                return AgentResult(
                    success=False,
                    error="Failed to generate fixed code",
                )
            
            # Replace leaky block with fixed block in full code
            fixed_code = code.replace(leaky_code_block, fixed_block)
            
            return AgentResult(
                success=True,
                output=fixed_code,
                metadata={"fixed_block": fixed_block},
            )
            
        except Exception as e:
            self.log(f"Leakage fix failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))
    
    def run(
        self,
        code: str,
    ) -> AgentResult:
        """
        Check and fix data leakage if present.
        
        Args:
            code: Code to check and fix
            
        Returns:
            AgentResult with (possibly fixed) code
        """
        # Check for leakage
        check_result = self.check(code)
        if not check_result.success:
            return check_result
        
        leakage_info = check_result.output
        
        if not leakage_info.has_leakage:
            self.log("No data leakage detected")
            return AgentResult(success=True, output=code)
        
        self.log("Data leakage detected, fixing...")
        
        # Fix leakage
        fix_result = self.fix(code, leakage_info.code_block)
        return fix_result


class DataUsageCheckerAgent(BaseAgent):
    """
    Data Usage Checker (A_use): Ensures all provided data is used.
    Checks if solution uses all relevant data from task description.
    """
    
    name = "DataUsageCheckerAgent"
    description = "Ensures all data is used properly"
    
    def run(
        self,
        code: str,
        task_description: str,
    ) -> AgentResult:
        """
        Check and improve data usage.
        
        Args:
            code: Solution code
            task_description: Task description with data info
            
        Returns:
            AgentResult with (possibly improved) code
        """
        self.log("Checking data usage")
        
        prompt = mle_star_prompts["Data_Usage_Checker"].format(
            initial_solution=code,
            task_description=task_description,
        )
        
        try:
            response = self.llm.complete(prompt)
            
            # Check if all data is used
            if "All the provided information is used" in response:
                self.log("All data is being used")
                return AgentResult(success=True, output=code)
            
            # Extract improved code
            improved_code = self.llm.extract_code(response)
            
            if not improved_code:
                self.log("No improvements suggested")
                return AgentResult(success=True, output=code)
            
            # Validate improved code
            if self.executor:
                result = self.executor.execute(improved_code, "train.py")
                
                return AgentResult(
                    success=result.success,
                    output=improved_code if result.success else code,
                    metadata={
                        "validation_score": result.validation_score,
                        "improved": result.success,
                    },
                )
            else:
                return AgentResult(success=True, output=improved_code)
                
        except Exception as e:
            self.log(f"Data usage check failed: {e}", level="error")
            return AgentResult(success=False, error=str(e), output=code)


class RobustnessOrchestrator:
    """
    Orchestrates robustness checks.
    Runs debugging, leakage check, and data usage check.
    """
    
    def __init__(
        self,
        debugger: DebuggingAgent,
        leakage_checker: DataLeakageCheckerAgent,
        usage_checker: DataUsageCheckerAgent,
        max_debug_attempts: int = 3,
    ):
        self.debugger = debugger
        self.leakage_checker = leakage_checker
        self.usage_checker = usage_checker
        self.max_debug_attempts = max_debug_attempts
        
        self.logger = logging.getLogger("mle-star.robustness")
    
    def ensure_robustness(
        self,
        code: str,
        task_description: str,
    ) -> Tuple[str, bool]:
        """
        Run all robustness checks and fixes.
        
        Args:
            code: Solution code
            task_description: Task description
            
        Returns:
            Tuple of (robust_code, success)
        """
        current_code = code
        
        # Step 1: Debug any errors
        self.logger.info("Step 1: Debugging")
        current_code, debug_success = self.debugger.debug_with_retries(
            current_code,
            self.max_debug_attempts,
        )
        
        if not debug_success:
            self.logger.warning("Failed to debug all errors")
        
        # Step 2: Check and fix data leakage
        self.logger.info("Step 2: Data leakage check")
        leakage_result = self.leakage_checker.run(current_code)
        if leakage_result.success:
            current_code = leakage_result.output
        
        # Step 3: Check data usage
        self.logger.info("Step 3: Data usage check")
        usage_result = self.usage_checker.run(current_code, task_description)
        if usage_result.success:
            current_code = usage_result.output
        
        return current_code, debug_success

