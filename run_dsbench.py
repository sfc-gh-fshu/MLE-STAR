#!/usr/bin/env python3
"""
Script to run MLE-STAR on DSBench tasks.

Usage:
    # Run single task by index:
    python run_dsbench.py --task_index 0
    
    # Run single task by name:
    python run_dsbench.py --task_name dont-overfit-ii
    
    # Run all tasks in parallel (default 8 workers):
    python run_dsbench.py --all --parallel 8
    
    # Run all tasks sequentially:
    python run_dsbench.py --all

Output directory: /data/fshu/dsagent/mle-star/<timestamp>/
"""

import argparse
import json
import os
import sys
import shutil
import time
import yaml
import logging
import traceback
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# Add the MLE-STAR directory to path
sys.path.insert(0, str(Path(__file__).parent))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("mle-star.dsbench")


# Default paths
DEFAULT_TASK_DIR = "/data/fshu/dsbench/data/task"
DEFAULT_DATA_DIR = "/data/fshu/dsbench/data/data_resplit"
DEFAULT_ANSWER_DIR = "/data/fshu/dsbench/data/answers"
DEFAULT_OUTPUT_DIR = "/data/fshu/dsagent/mle-star"


def load_tasks_from_directory(task_dir: str, data_dir: str, answer_dir: str) -> List[Dict[str, Any]]:
    """Load tasks by scanning the task directory for .txt files.
    
    Args:
        task_dir: Directory containing task description .txt files
        data_dir: Directory containing data for each task (data_resplit)
        answer_dir: Directory containing test answers for each task
    
    Returns:
        List of task dictionaries with task_name, description, data_path, answer_path
    """
    task_dir = Path(task_dir)
    data_dir = Path(data_dir)
    answer_dir = Path(answer_dir)
    
    tasks = []
    for task_file in sorted(task_dir.glob("*.txt")):
        task_name = task_file.stem  # Remove .txt extension
        
        # Read task description
        with open(task_file, 'r', encoding='utf-8') as f:
            description = f.read().strip()
        
        # Construct paths
        task_data_path = data_dir / task_name
        task_answer_path = answer_dir / task_name / "test_answer.csv"
        
        # Only include tasks that have corresponding data
        if task_data_path.exists():
            tasks.append({
                'task_name': task_name,
                'description': description,
                'data_path': str(task_data_path),
                'answer_path': str(task_answer_path) if task_answer_path.exists() else None,
            })
        else:
            logger.warning(f"Task '{task_name}' has no data at {task_data_path}, skipping.")
    
    return tasks


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent / "config_10calls.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def run_single_task(
    task: Dict[str, Any],
    output_dir: str,
    config_path: Optional[str] = None,
    sandbox_max_calls: int = 10,
) -> Dict[str, Any]:
    """Run MLE-STAR on a single DSBench task.
    
    Args:
        task: Task dictionary with task_name, description, data_path, answer_path
        output_dir: Output directory for this run (with timestamp)
        config_path: Optional path to config file
        sandbox_max_calls: Maximum sandbox calls allowed
    
    Returns:
        Dict with task result info
    """
    task_name = task['task_name']
    pid = os.getpid()
    
    print(f"\n{'='*60}")
    print(f"[PID {pid}] Running task: {task_name}")
    print(f"Data path: {task['data_path']}")
    print(f"Answer path: {task.get('answer_path', 'N/A')}")
    print(f"Sandbox max calls: {sandbox_max_calls}")
    print(f"{'='*60}\n")
    
    start_time = time.time()
    
    try:
        # Import MLE-STAR components
        from orchestrator import MLEStarOrchestrator, MLEStarConfig
        # Import orchestrator (it handles all component initialization internally)
        
        # Load config
        config = load_config(config_path)
        
        # Create task-specific directories
        task_output_dir = Path(output_dir) / "results" / task_name
        task_workspace_dir = Path(output_dir) / "workspaces" / task_name
        task_log_dir = Path(output_dir) / "logs" / task_name
        
        task_output_dir.mkdir(parents=True, exist_ok=True)
        task_workspace_dir.mkdir(parents=True, exist_ok=True)
        task_log_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy data to workspace
        input_dir = task_workspace_dir / "input"
        if input_dir.exists():
            shutil.rmtree(input_dir)
        shutil.copytree(task['data_path'], input_dir)
        
        # Setup logging for this task
        task_log_file = task_log_dir / f"mle_star_{task_name}.log"
        file_handler = logging.FileHandler(task_log_file)
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        logging.getLogger("mle-star").addHandler(file_handler)
        
        # Override config with sandbox limit
        config['sandbox']['max_calls'] = sandbox_max_calls
        
        # Create orchestrator (it initializes LLM, Executor, Search internally)
        orchestrator = MLEStarOrchestrator(
            config=config,
            work_dir=str(task_workspace_dir),
            log_dir=str(task_log_dir),
        )
        
        # Run MLE-STAR workflow
        results = orchestrator.run(task['description'])
        
        # Copy output files to results directory
        prediction_found = False
        possible_output_files = [
            task_workspace_dir / "final" / "submission.csv",
            task_workspace_dir / "submission.csv",
            task_workspace_dir / "final" / "prediction.csv",
            task_workspace_dir / "prediction.csv",
        ]
        
        for output_file in possible_output_files:
            if output_file.exists():
                shutil.copy(output_file, task_output_dir / "prediction.csv")
                print(f"[PID {pid}] Saved prediction: {task_output_dir / 'prediction.csv'}")
                prediction_found = True
                break
        
        if not prediction_found:
            # Search for any csv file
            csv_files = list(task_workspace_dir.glob("**/*.csv"))
            # Exclude data files and sample submissions
            exclude_names = ["train.csv", "test.csv", "sample_submission.csv", "gender_submission.csv"]
            csv_files = [f for f in csv_files if f.name not in exclude_names and "input" not in str(f)]
            if csv_files:
                shutil.copy(csv_files[0], task_output_dir / "prediction.csv")
                print(f"[PID {pid}] Saved prediction from {csv_files[0]}")
                prediction_found = True
        
        # Save results JSON
        results['task_name'] = task_name
        results['prediction_found'] = prediction_found
        results['elapsed_time'] = time.time() - start_time
        
        with open(task_output_dir / "results.json", 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Save final solution code
        if results.get('final_solution'):
            with open(task_output_dir / "final_solution.py", 'w') as f:
                f.write(results['final_solution'])
        
        return {
            'task': task_name,
            'status': 'success',
            'output_dir': str(task_output_dir),
            'answer_path': task.get('answer_path'),
            'final_score': results.get('final_score'),
            'sandbox_calls': results.get('sandbox_calls', {}),
            'elapsed_time': results.get('elapsed_time'),
        }
        
    except Exception as e:
        error_msg = traceback.format_exc()
        print(f"[PID {pid}] Error running task {task_name}: {e}")
        print(error_msg)
        
        # Save error info
        error_file = Path(output_dir) / "results" / task_name / "error.txt"
        error_file.parent.mkdir(parents=True, exist_ok=True)
        with open(error_file, 'w') as f:
            f.write(f"Error: {e}\n\n{error_msg}")
        
        return {
            'task': task_name,
            'status': 'failed',
            'error': str(e),
            'traceback': error_msg,
            'elapsed_time': time.time() - start_time,
        }


def run_task_wrapper(args: tuple) -> Dict[str, Any]:
    """Wrapper function for parallel execution.
    
    Args:
        args: Tuple of (task, output_dir, config_path, sandbox_max_calls)
    
    Returns:
        Result dict from run_single_task
    """
    task, output_dir, config_path, sandbox_max_calls = args
    return run_single_task(
        task=task,
        output_dir=output_dir,
        config_path=config_path,
        sandbox_max_calls=sandbox_max_calls,
    )


def run_tasks_sequential(
    tasks_to_run: List[Dict],
    output_dir: str,
    config_path: Optional[str],
    sandbox_max_calls: int,
) -> List[Dict[str, Any]]:
    """Run tasks sequentially."""
    results = []
    for i, task in enumerate(tasks_to_run):
        print(f"\n[{i+1}/{len(tasks_to_run)}] Processing: {task['task_name']}")
        result = run_single_task(
            task=task,
            output_dir=output_dir,
            config_path=config_path,
            sandbox_max_calls=sandbox_max_calls,
        )
        results.append(result)
    return results


def run_tasks_parallel(
    tasks_to_run: List[Dict],
    output_dir: str,
    config_path: Optional[str],
    sandbox_max_calls: int,
    max_workers: int = 8,
) -> List[Dict[str, Any]]:
    """Run tasks in parallel using ProcessPoolExecutor."""
    results = []
    
    # Prepare arguments for each task
    task_args = [
        (task, output_dir, config_path, sandbox_max_calls)
        for task in tasks_to_run
    ]
    
    print(f"\n🚀 Starting parallel execution with {max_workers} workers...")
    print(f"Total tasks: {len(tasks_to_run)}")
    
    # Use ProcessPoolExecutor for parallel execution
    ctx = multiprocessing.get_context('spawn')
    
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as executor:
        # Submit all tasks
        future_to_task = {
            executor.submit(run_task_wrapper, args): args[0]['task_name']
            for args in task_args
        }
        
        # Collect results as they complete
        completed = 0
        for future in as_completed(future_to_task):
            task_name = future_to_task[future]
            completed += 1
            try:
                result = future.result()
                results.append(result)
                status = result.get('status', 'unknown')
                score = result.get('final_score', 'N/A')
                print(f"\n[{completed}/{len(tasks_to_run)}] Completed: {task_name} - {status} (score: {score})")
            except Exception as e:
                print(f"\n[{completed}/{len(tasks_to_run)}] Failed: {task_name} - {e}")
                results.append({
                    'task': task_name,
                    'status': 'failed',
                    'error': str(e)
                })
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description='Run MLE-STAR on DSBench tasks',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run single task by index:
    python run_dsbench.py --task_index 0
    
    # Run single task by name:
    python run_dsbench.py --task_name dont-overfit-ii
    
    # Run all tasks in parallel (default 8 workers):
    python run_dsbench.py --all --parallel 8
    
    # Run all tasks sequentially:
    python run_dsbench.py --all --parallel 1
"""
    )
    parser.add_argument('--task_dir', type=str, default=DEFAULT_TASK_DIR,
                        help='Path to task description directory')
    parser.add_argument('--data_dir', type=str, default=DEFAULT_DATA_DIR,
                        help='Path to data directory (data_resplit)')
    parser.add_argument('--answer_dir', type=str, default=DEFAULT_ANSWER_DIR,
                        help='Path to answers directory')
    parser.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR,
                        help='Base output directory (timestamp will be appended)')
    parser.add_argument('--task_index', type=int, default=None,
                        help='Index of specific task to run (0-based)')
    parser.add_argument('--task_name', type=str, default=None,
                        help='Name of specific task to run')
    parser.add_argument('--all', action='store_true',
                        help='Run all tasks')
    parser.add_argument('--parallel', type=int, default=8,
                        help='Number of parallel workers (default: 8, use 1 for sequential)')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config file')
    parser.add_argument('--sandbox_calls', type=int, default=10,
                        help='Maximum sandbox calls per task (default: 10)')
    parser.add_argument('--list_tasks', action='store_true',
                        help='List all available tasks and exit')
    
    args = parser.parse_args()
    
    # Load tasks from directory
    tasks = load_tasks_from_directory(args.task_dir, args.data_dir, args.answer_dir)
    print(f"\n{'='*60}")
    print(f"MLE-STAR DSBench Runner")
    print(f"{'='*60}")
    print(f"Loaded {len(tasks)} tasks from {args.task_dir}")
    print(f"Data directory: {args.data_dir}")
    print(f"Answer directory: {args.answer_dir}")
    
    # List tasks if requested
    if args.list_tasks:
        print(f"\nAvailable tasks ({len(tasks)}):")
        for i, task in enumerate(tasks):
            has_answer = "✓" if task.get('answer_path') else "✗"
            print(f"  [{i:3d}] {task['task_name']} (answer: {has_answer})")
        return
    
    # Create timestamped output directory
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path(args.output_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")
    print(f"Sandbox calls limit: {args.sandbox_calls}")
    
    # Save run configuration
    run_config = {
        'timestamp': timestamp,
        'task_dir': args.task_dir,
        'data_dir': args.data_dir,
        'answer_dir': args.answer_dir,
        'output_dir': str(output_dir),
        'parallel_workers': args.parallel,
        'sandbox_calls': args.sandbox_calls,
        'config_path': args.config,
    }
    with open(output_dir / "run_config.json", 'w') as f:
        json.dump(run_config, f, indent=2)
    
    # Determine which tasks to run
    if args.task_index is not None:
        if args.task_index < 0 or args.task_index >= len(tasks):
            print(f"Error: task_index {args.task_index} out of range (0-{len(tasks)-1})")
            sys.exit(1)
        tasks_to_run = [tasks[args.task_index]]
    elif args.task_name is not None:
        tasks_to_run = [t for t in tasks if t['task_name'] == args.task_name]
        if not tasks_to_run:
            print(f"Error: task '{args.task_name}' not found")
            print("Use --list_tasks to see available tasks")
            sys.exit(1)
    elif args.all:
        tasks_to_run = tasks
    else:
        print("Error: Must specify --task_index, --task_name, or --all")
        print("Use --list_tasks to see available tasks")
        sys.exit(1)
    
    print(f"\nTasks to run: {len(tasks_to_run)}")
    
    # Run tasks
    start_time = time.time()
    
    if args.parallel and args.parallel > 1 and len(tasks_to_run) > 1:
        print(f"\n🚀 Running {len(tasks_to_run)} tasks in PARALLEL (max {args.parallel} workers)")
        results = run_tasks_parallel(
            tasks_to_run=tasks_to_run,
            output_dir=str(output_dir),
            config_path=args.config,
            sandbox_max_calls=args.sandbox_calls,
            max_workers=args.parallel,
        )
    else:
        print(f"\n📋 Running {len(tasks_to_run)} tasks SEQUENTIALLY")
        results = run_tasks_sequential(
            tasks_to_run=tasks_to_run,
            output_dir=str(output_dir),
            config_path=args.config,
            sandbox_max_calls=args.sandbox_calls,
        )
    
    total_time = time.time() - start_time
    
    # Save results summary
    results_file = output_dir / "run_results.json"
    summary = {
        'total_tasks': len(tasks_to_run),
        'success': sum(1 for r in results if r['status'] == 'success'),
        'failed': sum(1 for r in results if r['status'] == 'failed'),
        'total_time': total_time,
        'results': results,
    }
    with open(results_file, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nResults summary saved to: {results_file}")
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"MLE-STAR DSBench Run Completed")
    print(f"{'='*60}")
    print(f"Success: {summary['success']}/{summary['total_tasks']}")
    print(f"Failed:  {summary['failed']}/{summary['total_tasks']}")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Output: {output_dir}")
    print(f"{'='*60}")
    
    # Print individual results
    print("\nTask Results:")
    for r in results:
        status_icon = "✓" if r['status'] == 'success' else "✗"
        score = r.get('final_score', 'N/A')
        elapsed = r.get('elapsed_time', 0)
        print(f"  {status_icon} {r['task']}: score={score}, time={elapsed:.1f}s")


if __name__ == "__main__":
    main()

