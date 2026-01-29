"""
Code executor for MLE-STAR.
Wraps sandbox execution with convenience methods for ML code.
"""

import os
import re
import time
import base64
import logging
import requests
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger("mle-star.executor")


@dataclass
class ExecutionResult:
    """Result of code execution."""
    success: bool
    output: str
    error: Optional[str] = None
    exec_time: float = 0.0
    validation_score: Optional[float] = None
    files_created: List[str] = field(default_factory=list)
    
    def __str__(self) -> str:
        status = "✓ Success" if self.success else "✗ Failed"
        lines = [f"[{status}] Execution time: {self.exec_time:.2f}s"]
        if self.validation_score is not None:
            lines.append(f"Validation Score: {self.validation_score}")
        if self.output:
            lines.append(f"Output:\n{self.output[:2000]}")
        if self.error:
            lines.append(f"Error:\n{self.error[:1000]}")
        return "\n".join(lines)


@dataclass
class SandboxConfig:
    """Configuration for sandbox execution."""
    enabled: bool = True
    url: str = "http://autoscale-yite:8080/run_code"
    num_retries: int = 3
    max_file_size_mb: int = 2000
    timeout: int = 1800
    max_calls: int = 100  # Maximum sandbox calls allowed
    
    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> "SandboxConfig":
        sandbox = config.get("sandbox", {})
        exec_cfg = config.get("exec", {})
        return cls(
            enabled=sandbox.get("enabled", True),
            url=sandbox.get("url", "http://autoscale-yite:8080/run_code"),
            num_retries=sandbox.get("num_retries", 3),
            max_file_size_mb=sandbox.get("max_file_size_mb", 2000),
            timeout=exec_cfg.get("timeout", 1800),
            max_calls=sandbox.get("max_calls", 100),
        )


class CodeExecutor:
    """
    Executes Python code via sandbox service.
    Handles file upload/download and result parsing.
    """
    
    # Pattern to extract validation score from output
    SCORE_PATTERN = re.compile(
        r"Final Validation Performance[:\s]+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)",
        re.IGNORECASE
    )
    
    def __init__(
        self,
        work_dir: str,
        config: SandboxConfig,
    ):
        self.work_dir = Path(work_dir).resolve()
        self.config = config
        self.max_file_size = config.max_file_size_mb * 1024 * 1024
        
        # Sandbox call tracking
        self._call_count = 0
        self._max_calls = config.max_calls
        
        # Ensure work directory exists
        self.work_dir.mkdir(parents=True, exist_ok=True)
        (self.work_dir / "input").mkdir(exist_ok=True)
        (self.work_dir / "final").mkdir(exist_ok=True)
        
        logger.info(f"CodeExecutor initialized: work_dir={self.work_dir}, sandbox={config.enabled}, max_calls={self._max_calls}")
    
    def _get_files_to_upload(self) -> Dict[str, str]:
        """Get all files from work_dir to upload to sandbox."""
        encoded_files = {}
        
        for root, dirs, files in os.walk(self.work_dir):
            # Skip backup directories
            if "backup" in root or "__pycache__" in root:
                continue
            
            for fname in files:
                full_path = Path(root) / fname
                try:
                    rel_path = full_path.relative_to(self.work_dir)
                except ValueError:
                    rel_path = Path(fname)
                
                try:
                    file_size = full_path.stat().st_size
                    if file_size > self.max_file_size:
                        logger.warning(f"Skipping large file: {rel_path} ({file_size / 1e6:.1f}MB)")
                        continue
                    
                    with open(full_path, 'rb') as f:
                        content = f.read()
                    encoded_files[str(rel_path)] = base64.b64encode(content).decode('utf-8')
                except Exception as e:
                    logger.warning(f"Failed to read file {rel_path}: {e}")
        
        return encoded_files
    
    def _save_files_from_response(self, files_data: Dict[str, str]) -> List[str]:
        """Save files returned from sandbox to work_dir."""
        saved_files = []
        
        for file_path, b64_content in files_data.items():
            try:
                full_path = self.work_dir / file_path
                full_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(full_path, 'wb') as f:
                    f.write(base64.b64decode(b64_content))
                
                saved_files.append(str(file_path))
                logger.info(f"Saved file: {file_path}")
            except Exception as e:
                logger.error(f"Failed to save file {file_path}: {e}")
        
        return saved_files
    
    def _extract_score(self, output: str) -> Optional[float]:
        """Extract validation score from execution output."""
        match = self.SCORE_PATTERN.search(output)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                pass
        return None
    
    @property
    def call_count(self) -> int:
        """Get current sandbox call count."""
        return self._call_count
    
    @property
    def calls_remaining(self) -> int:
        """Get remaining sandbox calls."""
        return max(0, self._max_calls - self._call_count)
    
    def execute_uncounted(
        self,
        code: str,
        script_name: str = "train.py",
        extra_files: Optional[Dict[str, str]] = None,
    ) -> ExecutionResult:
        """
        Execute Python code via sandbox WITHOUT counting against the limit.
        Used for final submission generation which must always run.
        """
        logger.info(f"Sandbox call (uncounted, for submission)")
        if not self.config.enabled:
            return self._execute_local(code, script_name)
        return self._execute_sandbox(code, script_name, extra_files)
    
    def execute(
        self,
        code: str,
        script_name: str = "train.py",
        extra_files: Optional[Dict[str, str]] = None,
    ) -> ExecutionResult:
        """
        Execute Python code via sandbox (counted against limit).
        
        Args:
            code: Python code to execute
            script_name: Name for the script (for logging)
            extra_files: Additional files to upload
            
        Returns:
            ExecutionResult with output and parsed score
        """
        # Check call limit
        if self._call_count >= self._max_calls:
            logger.warning(f"Sandbox call limit reached ({self._max_calls}), skipping execution")
            return ExecutionResult(
                success=False,
                output="",
                error=f"Sandbox call limit reached ({self._max_calls} calls)",
                exec_time=0.0,
            )
        
        self._call_count += 1
        logger.info(f"Sandbox call {self._call_count}/{self._max_calls}")
        
        if not self.config.enabled:
            return self._execute_local(code, script_name)
        
        return self._execute_sandbox(code, script_name, extra_files)
    
    def _execute_sandbox(
        self,
        code: str,
        script_name: str = "train.py",
        extra_files: Optional[Dict[str, str]] = None,
    ) -> ExecutionResult:
        """
        Core sandbox execution logic (used by both execute and execute_uncounted).
        """
        start_time = time.time()
        
        # Setup code to ensure directories exist
        setup_code = '''
import os
os.makedirs("./input", exist_ok=True)
os.makedirs("./working", exist_ok=True)
os.makedirs("./final", exist_ok=True)
os.chdir(".")
'''
        full_code = setup_code + code
        
        # Get files to upload
        files_to_upload = self._get_files_to_upload()
        if extra_files:
            files_to_upload.update(extra_files)
        
        logger.info(f"Uploading {len(files_to_upload)} files to sandbox")
        
        # Files to fetch back
        files_to_fetch = [
            "final/submission.csv",
            "final/prediction.csv",
            "submission.csv",
            "prediction.csv",
            "output.csv",
            "result.csv",
        ]
        
        payload = {
            'code': full_code,
            'language': 'python',
            'files': files_to_upload,
            'fetch_files': files_to_fetch,
            'compile_timeout': self.config.timeout,
            'run_timeout': self.config.timeout,
        }
        
        # Execute with retries
        response_data = None
        last_error = None
        
        for attempt in range(self.config.num_retries + 1):
            try:
                logger.info(f"Sending code to sandbox (attempt {attempt + 1})")
                resp = requests.post(
                    self.config.url,
                    json=payload,
                    timeout=self.config.timeout + 120,
                )
                resp.raise_for_status()
                response_data = resp.json()
                break
            except Exception as e:
                last_error = e
                logger.warning(f"Sandbox request failed: {e}")
                if attempt < self.config.num_retries:
                    time.sleep(2 ** attempt)
        
        exec_time = time.time() - start_time
        
        if response_data is None:
            return ExecutionResult(
                success=False,
                output="",
                error=f"Sandbox connection failed: {last_error}",
                exec_time=exec_time,
            )
        
        # Parse response
        run_result = response_data.get("run_result", {})
        stdout = run_result.get("stdout", "")
        stderr = run_result.get("stderr", "")
        
        # Save returned files
        returned_files = response_data.get("files", {})
        saved_files = self._save_files_from_response(returned_files)
        
        # Combine output
        output = stdout
        if stderr:
            output += f"\n[STDERR]\n{stderr}"
        
        # Check for errors
        has_error = bool(stderr and ("Error" in stderr or "Traceback" in stderr))
        has_timeout = run_result.get("timeout", False)
        
        # Extract validation score
        score = self._extract_score(output)
        
        success = not has_error and not has_timeout and score is not None
        
        return ExecutionResult(
            success=success,
            output=output,
            error=stderr if has_error else None,
            exec_time=exec_time,
            validation_score=score,
            files_created=saved_files,
        )
    
    def _execute_local(self, code: str, script_name: str) -> ExecutionResult:
        """Execute code locally (fallback when sandbox disabled)."""
        import subprocess
        
        start_time = time.time()
        
        # Write code to file
        script_path = self.work_dir / script_name
        with open(script_path, 'w') as f:
            f.write(code)
        
        try:
            result = subprocess.run(
                ["python", str(script_path)],
                cwd=str(self.work_dir),
                capture_output=True,
                text=True,
                timeout=self.config.timeout,
            )
            
            exec_time = time.time() - start_time
            output = result.stdout
            stderr = result.stderr
            
            has_error = result.returncode != 0
            score = self._extract_score(output + stderr)
            
            return ExecutionResult(
                success=not has_error and score is not None,
                output=output,
                error=stderr if has_error else None,
                exec_time=exec_time,
                validation_score=score,
            )
            
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                success=False,
                output="",
                error=f"Execution timeout after {self.config.timeout}s",
                exec_time=self.config.timeout,
            )
        except Exception as e:
            return ExecutionResult(
                success=False,
                output="",
                error=str(e),
                exec_time=time.time() - start_time,
            )
    
    def save_code(self, code: str, filename: str = "train.py") -> str:
        """Save code to work directory."""
        path = self.work_dir / filename
        with open(path, 'w') as f:
            f.write(code)
        logger.info(f"Saved code to: {path}")
        return str(path)
    
    def load_code(self, filename: str = "train.py") -> str:
        """Load code from work directory."""
        path = self.work_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Code file not found: {path}")
        with open(path, 'r') as f:
            return f.read()
    
    def get_output_file(self) -> Optional[str]:
        """Find and return path to output/submission file."""
        possible_names = [
            "final/submission.csv",
            "final/prediction.csv",
            "submission.csv",
            "prediction.csv",
            "output.csv",
            "result.csv",
        ]
        
        for name in possible_names:
            path = self.work_dir / name
            if path.exists():
                return str(path)
        return None


def create_executor(config: Dict[str, Any], work_dir: str) -> CodeExecutor:
    """Create CodeExecutor from configuration dictionary."""
    sandbox_config = SandboxConfig.from_dict(config)
    return CodeExecutor(work_dir, sandbox_config)





