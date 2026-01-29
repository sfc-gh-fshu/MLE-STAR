"""
Phase 1: Initialization Agents for MLE-STAR.
- RetrieverAgent: Retrieves SOTA models via web search
- CandidateEvaluatorAgent: Evaluates candidate models
- MergerAgent: Merges multiple models into initial solution
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

# Add parent to path for imports
parent_dir = Path(__file__).parent.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from agents.base_agent import BaseAgent, AgentResult
from prompts import mle_star_prompts

logger = logging.getLogger("mle-star.agent.init")


@dataclass
class RetrievedModel:
    """A model retrieved from web search."""
    model_name: str
    example_code: str
    score: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "example_code": self.example_code,
            "score": self.score,
        }


class RetrieverAgent(BaseAgent):
    """
    Retriever Agent (A_ret): Retrieves M state-of-the-art models for the given task.
    Uses web search to find winning solutions from Kaggle and recent papers.
    """
    
    name = "RetrieverAgent"
    description = "Retrieves SOTA models via web search"
    
    def run(
        self,
        task_description: str,
        num_models: int = 5,
    ) -> AgentResult:
        """
        Retrieve state-of-the-art models for the task.
        
        Args:
            task_description: Description of the ML task
            num_models: Number of models to retrieve (M in paper)
            
        Returns:
            AgentResult with list of RetrievedModel
        """
        self.log(f"Retrieving {num_models} models for task")
        
        # Step 1: Search for relevant solutions
        search_results = ""
        if self.search:
            # Search for Kaggle solutions
            kaggle_results = self.search.search(
                f"kaggle competition solution {task_description[:100]}"
            )
            search_results += kaggle_results.to_text() + "\n\n"
            
            # Search for SOTA models
            ml_results = self.search.search(
                f"state of the art model {task_description[:100]} 2024 2025"
            )
            search_results += ml_results.to_text()
        
        # Step 2: Generate models using LLM
        prompt = mle_star_prompts["Retriever_Agent"].format(
            task_description=task_description,
            M=num_models,
        )
        
        if search_results:
            prompt = f"""# Web Search Results
{search_results}

{prompt}"""
        
        try:
            # Try JSON mode first, fall back to regular if needed
            try:
                response = self.llm.complete_json(prompt)
            except Exception as json_err:
                self.log(f"JSON mode failed, trying regular: {json_err}", level="warning")
                raw_response = self.llm.complete(prompt)
                response = self.llm._parse_json(raw_response)
            
            # Parse response into RetrievedModel objects
            models = []
            
            # Handle different response formats
            if isinstance(response, list):
                items = response
            elif isinstance(response, dict):
                # Try to find a list in the dict
                for key in ["models", "Model", "results", "data"]:
                    if key in response and isinstance(response[key], list):
                        items = response[key]
                        break
                else:
                    # Single model case
                    items = [response]
            else:
                items = []
            
            for item in items[:num_models]:
                if isinstance(item, dict):
                    model_name = item.get("model_name") or item.get("name") or item.get("model") or "Unknown"
                    example_code = item.get("example_code") or item.get("code") or ""
                    if model_name and model_name != "Unknown":
                        models.append(RetrievedModel(
                            model_name=str(model_name),
                            example_code=str(example_code),
                        ))
            
            self.log(f"Retrieved {len(models)} models")
            
            # If no models found, create a fallback
            if not models:
                self.log("No models parsed, using fallback models", level="warning")
                # Fallback to common models for the task type
                fallback_models = [
                    RetrievedModel(
                        model_name="Logistic Regression with Regularization",
                        example_code="from sklearn.linear_model import LogisticRegression\nmodel = LogisticRegression(C=0.1, max_iter=1000)\nmodel.fit(X_train, y_train)",
                    ),
                    RetrievedModel(
                        model_name="XGBoost Classifier",
                        example_code="import xgboost as xgb\nmodel = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1)\nmodel.fit(X_train, y_train)",
                    ),
                ]
                models = fallback_models[:num_models]
            
            return AgentResult(
                success=len(models) > 0,
                output=models,
                metadata={"search_results": search_results},
            )
            
        except Exception as e:
            self.log(f"Failed to retrieve models: {e}", level="error")
            return AgentResult(success=False, error=str(e))


class CandidateEvaluatorAgent(BaseAgent):
    """
    Candidate Evaluation Agent (A_eval): Evaluates retrieved models.
    Generates and executes code for each model to get validation performance.
    """
    
    name = "CandidateEvaluatorAgent"
    description = "Evaluates candidate models by running them"
    
    def run(
        self,
        task_description: str,
        model: RetrievedModel,
    ) -> AgentResult:
        """
        Evaluate a single candidate model.
        
        Args:
            task_description: Description of the ML task
            model: The model to evaluate
            
        Returns:
            AgentResult with evaluation score
        """
        self.log(f"Evaluating model: {model.model_name}")
        
        # Generate evaluation code
        prompt = mle_star_prompts["Candidate_Evaluation_Agent"].format(
            task_description=task_description,
            model_description=model.model_name,
            example_code=model.example_code,
        )
        
        try:
            response = self.llm.complete(prompt)
            code = self.llm.extract_code(response)
            
            if not code:
                return AgentResult(
                    success=False,
                    error="Failed to generate evaluation code",
                )
            
            # Execute the code
            if self.executor:
                result = self.executor.execute(code, f"eval_{model.model_name}.py")
                
                if result.success and result.validation_score is not None:
                    model.score = result.validation_score
                    return AgentResult(
                        success=True,
                        output=model,
                        metadata={
                            "code": code,
                            "execution_output": result.output,
                            "score": result.validation_score,
                        },
                    )
                else:
                    return AgentResult(
                        success=False,
                        output=model,
                        error=result.error or "No validation score found",
                        metadata={"code": code, "output": result.output},
                    )
            else:
                # No executor, just return the code
                return AgentResult(
                    success=True,
                    output=model,
                    metadata={"code": code},
                )
                
        except Exception as e:
            self.log(f"Evaluation failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))
    
    def evaluate_all(
        self,
        task_description: str,
        models: List[RetrievedModel],
    ) -> List[RetrievedModel]:
        """
        Evaluate all candidate models and return sorted by score.
        
        Args:
            task_description: Description of the ML task
            models: List of models to evaluate
            
        Returns:
            List of models sorted by score (best first)
        """
        evaluated = []
        
        for model in models:
            result = self.run(task_description, model)
            if result.success:
                evaluated.append(result.output)
            else:
                self.log(f"Skipping model {model.model_name}: {result.error}")
        
        # Sort by score (handle None scores)
        evaluated.sort(
            key=lambda m: m.score if m.score is not None else float('-inf'),
            reverse=True,
        )
        
        return evaluated


class MergerAgent(BaseAgent):
    """
    Merger Agent (A_merge): Merges retrieved models into a consolidated solution.
    Sequentially integrates models into a base solution.
    """
    
    name = "MergerAgent"
    description = "Merges multiple models into initial solution"
    
    def run(
        self,
        base_code: str,
        reference_code: str,
    ) -> AgentResult:
        """
        Merge reference solution into base solution.
        
        Args:
            base_code: Current base solution code
            reference_code: Reference solution to integrate
            
        Returns:
            AgentResult with merged code
        """
        self.log("Merging solutions")
        
        prompt = mle_star_prompts["Merger_Agent"].format(
            base_code=base_code,
            reference_code=reference_code,
        )
        
        try:
            response = self.llm.complete(prompt)
            merged_code = self.llm.extract_code(response)
            
            if not merged_code:
                return AgentResult(
                    success=False,
                    error="Failed to generate merged code",
                )
            
            # Validate merged code by execution
            if self.executor:
                result = self.executor.execute(merged_code, "merged_solution.py")
                
                return AgentResult(
                    success=result.success,
                    output=merged_code,
                    error=result.error,
                    metadata={
                        "validation_score": result.validation_score,
                        "execution_output": result.output,
                    },
                )
            else:
                return AgentResult(success=True, output=merged_code)
                
        except Exception as e:
            self.log(f"Merge failed: {e}", level="error")
            return AgentResult(success=False, error=str(e))
    
    def merge_all(
        self,
        task_description: str,
        models: List[RetrievedModel],
        max_iterations: int = 3,
    ) -> AgentResult:
        """
        Merge all models sequentially into a single solution.
        
        Args:
            task_description: Description of the ML task
            models: List of models to merge (sorted by score)
            max_iterations: Maximum number of merge iterations
            
        Returns:
            AgentResult with final merged code
        """
        if not models:
            return AgentResult(success=False, error="No models to merge")
        
        # Start with best model as base
        current_code = models[0].example_code
        best_score = models[0].score
        
        # Merge remaining models
        for i, model in enumerate(models[1:max_iterations], 1):
            self.log(f"Merging model {i}/{min(len(models)-1, max_iterations)}: {model.model_name}")
            
            result = self.run(current_code, model.example_code)
            
            if result.success:
                new_score = result.metadata.get("validation_score")
                
                # Only keep merge if it improves score
                if new_score is not None and (best_score is None or new_score > best_score):
                    current_code = result.output
                    best_score = new_score
                    self.log(f"Merge improved score: {best_score}")
                else:
                    self.log(f"Merge did not improve score, keeping previous")
            else:
                self.log(f"Merge failed: {result.error}", level="warning")
        
        return AgentResult(
            success=True,
            output=current_code,
            metadata={"final_score": best_score},
        )

