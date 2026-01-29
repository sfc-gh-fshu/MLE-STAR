"""
Phase 5: Submission Agents for MLE-STAR.
- TestSubmissionAgent: Generates test submission code
- SubsamplingRemoverAgent: Removes subsampling for final run
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

# Add parent to path for imports
parent_dir = Path(__file__).parent.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from agents.base_agent import BaseAgent, AgentResult
from prompts import mle_star_prompts

logger = logging.getLogger("mle-star.agent.submit")


class TestSubmissionAgent(BaseAgent):
    """
    Test Submission Agent (A_sub): Generates submission file.
    Modifies solution to load test data and create submission.csv.
    """
    
    name = "TestSubmissionAgent"
    description = "Generates test submission code"
    
    def run(
        self,
        task_description: str,
        final_solution: str,
    ) -> AgentResult:
        """
        Generate test submission code.
        
        Args:
            task_description: Task description with submission format
            final_solution: Final solution code
            
        Returns:
            AgentResult with submission code
        """
        self.log("Generating submission code")
        
        prompt = mle_star_prompts["Test_Submission_Agent"].format(
            task_description=task_description,
            final_solution=final_solution,
        )
        
        try:
            response = self.llm.complete(prompt)
            submission_code = self.llm.extract_code(response)
            
            if not submission_code:
                return AgentResult(
                    success=False,
                    error="Failed to generate submission code",
                )
            
            # Validate submission code
            if self.executor:
                result = self.executor.execute(submission_code, "submission.py")
                
                # Check if submission file was created
                output_file = self.executor.get_output_file()
                
                return AgentResult(
                    success=result.success or output_file is not None,
                    output=submission_code,
                    error=result.error if not result.success else None,
                    metadata={
                        "output_file": output_file,
                        "execution_output": result.output,
                    },
                )
            else:
                return AgentResult(success=True, output=submission_code)
                
        except Exception as e:
            self.log(f"Submission generation failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))


class SubsamplingRemoverAgent(BaseAgent):
    """
    Subsampling Remover Agent: Removes subsampling for final training.
    Extracts and modifies subsampling code to use full data.
    """
    
    name = "SubsamplingRemoverAgent"
    description = "Removes subsampling for final training"
    
    def extract_subsampling(
        self,
        code: str,
    ) -> AgentResult:
        """
        Extract subsampling code block.
        
        Args:
            code: Solution code
            
        Returns:
            AgentResult with subsampling code block
        """
        self.log("Extracting subsampling code")
        
        prompt = mle_star_prompts["Subsampling_Extractor"].format(
            final_solution=code,
        )
        
        try:
            response = self.llm.complete(prompt)
            subsampling_block = self.llm.extract_code(response)
            
            if not subsampling_block:
                # No subsampling found
                return AgentResult(
                    success=True,
                    output=None,
                    metadata={"has_subsampling": False},
                )
            
            return AgentResult(
                success=True,
                output=subsampling_block,
                metadata={"has_subsampling": True},
            )
            
        except Exception as e:
            self.log(f"Subsampling extraction failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))
    
    def remove_subsampling(
        self,
        code: str,
        subsampling_block: str,
    ) -> AgentResult:
        """
        Remove subsampling from code block.
        
        Args:
            code: Full solution code
            subsampling_block: The subsampling code block
            
        Returns:
            AgentResult with code using full data
        """
        self.log("Removing subsampling")
        
        prompt = mle_star_prompts["Subsampling_Remover"].format(
            code_block_with_subsampling=subsampling_block,
        )
        
        try:
            response = self.llm.complete(prompt)
            full_data_block = self.llm.extract_code(response)
            
            if not full_data_block:
                return AgentResult(
                    success=False,
                    error="Failed to generate full data code",
                )
            
            # Replace subsampling block with full data block
            final_code = code.replace(subsampling_block, full_data_block)
            
            return AgentResult(
                success=True,
                output=final_code,
                metadata={"full_data_block": full_data_block},
            )
            
        except Exception as e:
            self.log(f"Subsampling removal failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))
    
    def run(
        self,
        code: str,
    ) -> AgentResult:
        """
        Extract and remove subsampling from code.
        
        Args:
            code: Solution code
            
        Returns:
            AgentResult with full data code
        """
        # Extract subsampling
        extract_result = self.extract_subsampling(code)
        if not extract_result.success:
            return extract_result
        
        if not extract_result.metadata.get("has_subsampling"):
            self.log("No subsampling found")
            return AgentResult(success=True, output=code)
        
        # Remove subsampling
        return self.remove_subsampling(code, extract_result.output)


class SubmissionOrchestrator:
    """
    Orchestrates the submission phase.
    Removes subsampling and generates final submission.
    """
    
    def __init__(
        self,
        subsampling_remover: SubsamplingRemoverAgent,
        submission_agent: TestSubmissionAgent,
        executor,
    ):
        self.subsampling_remover = subsampling_remover
        self.submission_agent = submission_agent
        self.executor = executor
        
        self.logger = logging.getLogger("mle-star.submission")
    
    def generate_submission(
        self,
        code: str,
        task_description: str,
    ) -> Tuple[str, Optional[str]]:
        """
        Generate final submission.
        
        Args:
            code: Solution code (possibly with subsampling)
            task_description: Task description
            
        Returns:
            Tuple of (submission_code, submission_file_path)
        """
        # Step 1: Remove subsampling
        self.logger.info("Step 1: Removing subsampling")
        remove_result = self.subsampling_remover.run(code)
        
        if remove_result.success:
            full_data_code = remove_result.output
        else:
            self.logger.warning("Failed to remove subsampling, using original code")
            full_data_code = code
        
        # Step 2: Generate submission
        self.logger.info("Step 2: Generating submission")
        submit_result = self.submission_agent.run(task_description, full_data_code)
        
        if submit_result.success:
            submission_file = submit_result.metadata.get("output_file")
            return submit_result.output, submission_file
        else:
            self.logger.error(f"Submission generation failed: {submit_result.error}")
            return full_data_code, None

