"""
LLM interface for MLE-STAR.
Supports Azure OpenAI with retry logic and JSON parsing.
"""

import os
import re
import json
import time
import logging
from typing import Optional, Dict, Any, List, Union
from dataclasses import dataclass

logger = logging.getLogger("mle-star.llm")


@dataclass
class LLMConfig:
    """Configuration for LLM."""
    use_azure: bool = True
    model: str = "gpt-5"
    temperature: float = 1.0
    max_tokens: int = 32768
    api_key: str = ""
    azure_endpoint: str = "https://sfc-ml-sweden.openai.azure.com/"
    azure_api_version: str = "2025-04-01-preview"
    
    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> "LLMConfig":
        return cls(
            use_azure=config.get("use_azure", True),
            model=config.get("model", "gpt-5"),
            temperature=config.get("temperature", 1.0),
            max_tokens=config.get("max_tokens", 32768),
            api_key=config.get("api_key", ""),
            azure_endpoint=config.get("azure_endpoint", "https://sfc-ml-sweden.openai.azure.com/"),
            azure_api_version=config.get("azure_api_version", "2025-04-01-preview"),
        )


class LLMClient:
    """
    LLM client with retry logic and response parsing.
    """
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self._client = None
        self._init_client()
    
    def _init_client(self):
        """Initialize OpenAI client."""
        try:
            from openai import AzureOpenAI, OpenAI
            
            api_key = self.config.api_key or os.environ.get("AZURE_OPENAI_API_KEY", "")
            
            if self.config.use_azure:
                self._client = AzureOpenAI(
                    api_key=api_key,
                    api_version=self.config.azure_api_version,
                    azure_endpoint=self.config.azure_endpoint,
                )
            else:
                self._client = OpenAI(api_key=api_key)
                
            logger.info(f"LLM client initialized: model={self.config.model}, azure={self.config.use_azure}")
        except ImportError:
            raise RuntimeError("OpenAI library not installed. Run: pip install openai>=1.0.0")
    
    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop_sequences: Optional[List[str]] = None,
        json_mode: bool = False,
        max_retries: int = 5,
    ) -> str:
        """
        Complete a prompt using the LLM.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Override default temperature
            max_tokens: Override default max tokens
            stop_sequences: Stop sequences (not supported for gpt-5)
            json_mode: Request JSON output format
            max_retries: Maximum retry attempts
            
        Returns:
            LLM response text
        """
        if temperature is None:
            temperature = self.config.temperature
        if max_tokens is None:
            max_tokens = self.config.max_tokens
            
        # gpt-5 and reasoning models require temperature=1
        model = self.config.model
        if "gpt-5" in model or "o1" in model or "o3" in model:
            temperature = 1
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        last_error = None
        for attempt in range(max_retries):
            try:
                kwargs = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                }
                
                # gpt-5 uses max_completion_tokens
                if "gpt-5" in model or "o1" in model or "o3" in model:
                    kwargs["max_completion_tokens"] = max_tokens
                else:
                    kwargs["max_tokens"] = max_tokens
                    if stop_sequences:
                        kwargs["stop"] = stop_sequences
                
                # JSON mode (not supported by gpt-5/o1/o3)
                if json_mode and not ("gpt-5" in model or "o1" in model or "o3" in model):
                    kwargs["response_format"] = {"type": "json_object"}
                
                response = self._client.chat.completions.create(**kwargs)
                return response.choices[0].message.content
                
            except Exception as e:
                last_error = e
                logger.warning(f"LLM call failed (attempt {attempt + 1}/{max_retries}): {e}")
                time.sleep(2 ** attempt)  # Exponential backoff
        
        raise RuntimeError(f"LLM call failed after {max_retries} attempts: {last_error}")
    
    def complete_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> Union[Dict, List]:
        """
        Complete a prompt and parse JSON response.
        
        Returns:
            Parsed JSON object (dict or list)
        """
        response = self.complete(prompt, system_prompt, json_mode=True, **kwargs)
        return self._parse_json(response)
    
    @staticmethod
    def _parse_json(text: str) -> Union[Dict, List]:
        """
        Parse JSON from LLM response.
        Handles common issues like markdown code blocks.
        """
        # Try direct parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        
        # Try to extract JSON from markdown code block
        patterns = [
            r'```json\s*([\s\S]*?)\s*```',
            r'```\s*([\s\S]*?)\s*```',
            r'\{[\s\S]*\}',
            r'\[[\s\S]*\]',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                try:
                    json_str = match.group(1) if '```' in pattern else match.group(0)
                    return json.loads(json_str)
                except (json.JSONDecodeError, IndexError):
                    continue
        
        raise ValueError(f"Could not parse JSON from response: {text[:500]}...")
    
    @staticmethod
    def extract_code(text: str) -> str:
        """
        Extract Python code from LLM response.
        Handles markdown code blocks.
        """
        # Try to extract from markdown code block
        patterns = [
            r'```python\s*([\s\S]*?)\s*```',
            r'```\s*([\s\S]*?)\s*```',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1).strip()
        
        # If no code block found, return the whole text (might be raw code)
        return text.strip()


def create_llm_client(config: Dict[str, Any]) -> LLMClient:
    """Create LLM client from configuration dictionary."""
    llm_config = LLMConfig.from_dict(config.get("llm", {}))
    return LLMClient(llm_config)

