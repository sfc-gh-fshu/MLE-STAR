#!/usr/bin/env python3
"""
MLE-STAR Entry Point.
Run MLE-STAR workflow on a given task.

Usage:
    python run.py --task <task_name> --data_dir <path_to_data>
    python run.py --config config.yaml --task spaceship-titanic

Example:
    python run.py --task spaceship-titanic --data_dir ./data/spaceship-titanic
"""

import os
import sys
import yaml
import logging
import argparse
from pathlib import Path
from datetime import datetime

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from orchestrator import create_orchestrator


def setup_logging(log_dir: Path, level: str = "INFO"):
    """Setup logging configuration."""
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"mle_star_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ]
    )
    
    return log_file


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_task_description(task_dir: str, task_name: str) -> str:
    """Load task description from task directory."""
    # Try common file names
    possible_files = [
        os.path.join(task_dir, task_name, "description.txt"),
        os.path.join(task_dir, task_name, "research_problem.txt"),
        os.path.join(task_dir, task_name, "task.txt"),
        os.path.join(task_dir, task_name, "README.md"),
        os.path.join(task_dir, f"{task_name}.txt"),
    ]
    
    for file_path in possible_files:
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                return f.read()
    
    # If no file found, return a default description
    return f"Machine learning task: {task_name}"


def main():
    parser = argparse.ArgumentParser(
        description="MLE-STAR: Machine Learning Engineering via Search and Targeted Refinement"
    )
    
    # Required arguments
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="Task name (e.g., spaceship-titanic)",
    )
    
    # Optional arguments
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.yaml (default: ./config.yaml)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Path to data directory (overrides config)",
    )
    parser.add_argument(
        "--work_dir",
        type=str,
        default=None,
        help="Working directory (overrides config)",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default=None,
        help="Log directory (overrides config)",
    )
    parser.add_argument(
        "--task_description",
        type=str,
        default=None,
        help="Task description string (if not loading from file)",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    
    args = parser.parse_args()
    
    # Determine config path
    if args.config:
        config_path = args.config
    else:
        config_path = Path(__file__).parent / "config.yaml"
    
    # Load config
    if os.path.exists(config_path):
        config = load_config(config_path)
    else:
        print(f"Warning: Config file not found at {config_path}, using defaults")
        config = {}
    
    # Override config with command line arguments
    if args.data_dir:
        config["data_dir"] = args.data_dir
    if args.work_dir:
        config["workspace_dir"] = args.work_dir
    if args.log_dir:
        config["log_dir"] = args.log_dir
    
    # Set task
    config["task"] = args.task
    
    # Determine directories
    base_dir = Path(__file__).parent
    work_dir = Path(config.get("workspace_dir", base_dir / "workspaces")) / args.task
    log_dir = Path(config.get("log_dir", base_dir / "logs")) / args.task / datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Setup logging
    log_file = setup_logging(log_dir, args.log_level)
    logger = logging.getLogger("mle-star")
    
    logger.info("=" * 60)
    logger.info("MLE-STAR: Machine Learning Engineering via Search and Targeted Refinement")
    logger.info("=" * 60)
    logger.info(f"Task: {args.task}")
    logger.info(f"Work dir: {work_dir}")
    logger.info(f"Log dir: {log_dir}")
    logger.info(f"Log file: {log_file}")
    
    # Load task description
    if args.task_description:
        task_description = args.task_description
    else:
        task_dir = config.get("dsbench", {}).get("task_dir", "")
        task_description = load_task_description(task_dir, args.task)
    
    logger.info(f"Task description: {task_description[:200]}...")
    
    # Setup data directory (copy data to work dir if specified)
    data_dir = config.get("data_dir") or config.get("dsbench", {}).get("data_dir")
    if data_dir:
        input_dir = work_dir / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        
        source_data = Path(data_dir) / args.task
        if source_data.exists():
            import shutil
            for item in source_data.iterdir():
                dest = input_dir / item.name
                if item.is_dir():
                    if dest.exists():
                        shutil.rmtree(dest)
                    shutil.copytree(item, dest)
                else:
                    shutil.copy2(item, dest)
            logger.info(f"Copied data from {source_data} to {input_dir}")
    
    # Create and run orchestrator
    try:
        orchestrator = create_orchestrator(config, str(work_dir), str(log_dir))
        results = orchestrator.run(task_description)
        
        # Print results
        logger.info("\n" + "=" * 60)
        logger.info("RESULTS")
        logger.info("=" * 60)
        logger.info(f"Success: {results['success']}")
        logger.info(f"Final Score: {results['final_score']}")
        logger.info(f"Submission File: {results['submission_file']}")
        logger.info(f"Elapsed Time: {results['elapsed_time']:.1f}s")
        
        # Save results
        import json
        results_file = log_dir / "results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Results saved to: {results_file}")
        
        return 0 if results['success'] else 1
        
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        return 130
    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())





