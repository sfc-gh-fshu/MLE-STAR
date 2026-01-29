# MLE-STAR Re-implementation

A **faithful re-implementation** of **MLE-STAR** (Machine Learning Engineering via Search and Targeted Refinement) based on [arXiv:2506.15692](https://arxiv.org/abs/2506.15692).

> ⚠️ **For Research Baseline Use**: This implementation follows the **exact workflow** described in the paper's Appendix A and E.

## Overview

MLE-STAR is a systematic ML engineering methodology with 4 phases:

| Phase | Paper Section | Key Innovation |
|-------|--------------|----------------|
| **1. Initialization** | Sec 3.1 | Web search → M models → Sequential merge |
| **2. Refinement** | Sec 3.2 | Ablation-driven targeted optimization (T×K loops) |
| **3. Ensemble** | Sec 3.3 | Iterative ensemble strategy planning (R iterations) |
| **4. Submission** | Appendix E | Remove subsampling → Full training |

## Exact Workflow (Matching Paper)

```
╔═══════════════════════════════════════════════════════════════════════════╗
║  PHASE 1: INITIALIZATION (Sec 3.1)                                        ║
╠═══════════════════════════════════════════════════════════════════════════╣
║  1.1 A_ret (Retriever) ──→ M models via web search                        ║
║  1.2 A_eval (Evaluator) ──→ evaluate each model, get scores               ║
║  1.3 A_merge (Merger) ──→ sequential merge → initial_solution             ║
║  1.4 A_use (DataUsageChecker) ──→ check initial solution uses all data    ║
║  1.5 A_leak (DataLeakageChecker) ──→ check & fix data leakage             ║
╠═══════════════════════════════════════════════════════════════════════════╣
║  PHASE 2: CODE BLOCK REFINEMENT (Sec 3.2)                                 ║
║  Run L times IN PARALLEL to get L refined solutions                       ║
╠═══════════════════════════════════════════════════════════════════════════╣
║  FOR l = 1 to L:                                                          ║
║    FOR t = 1 to T:  [Outer loop: code block selection]                    ║
║      │ 2.1 A_abl (Ablation) ──→ generate ablation code                    ║
║      │ 2.2 Execute ablation ──→ raw output                                ║
║      │ 2.3 A_sum (Summarizer) ──→ summarize ablation results              ║
║      │ 2.4 A_ext (Extractor) ──→ (code_block, initial_plan)               ║
║      │                                                                    ║
║      │ FOR k = 1 to K:  [Inner loop: refinement]                          ║
║      │   │ 2.5 A_code (Coder) ──→ refined code block                      ║
║      │   │ 2.6 Replace & Execute                                          ║
║      │   │     └─ IF ERROR: A_dbg (Debugger) ──→ fix                      ║
║      │   │ 2.7 A_plan (Planner) ──→ next plan                             ║
║      │   └────────────────────────────────────────────                    ║
║      └──────────────────────────────────────────────────                  ║
╠═══════════════════════════════════════════════════════════════════════════╣
║  PHASE 3: ENSEMBLE (Sec 3.3)                                              ║
╠═══════════════════════════════════════════════════════════════════════════╣
║  FOR r = 1 to R:                                                          ║
║    3.1 A_esp (EnsembleStrategyPlanner) ──→ plan                           ║
║    3.2 A_ens (Ensembler) ──→ ensemble code                                ║
║    3.3 Execute (+ Debug if error)                                         ║
╠═══════════════════════════════════════════════════════════════════════════╣
║  PHASE 4: SUBMISSION (Appendix E)                                         ║
╠═══════════════════════════════════════════════════════════════════════════╣
║  4.1 Remove subsampling (use full training data)                          ║
║  4.2 A_sub (TestSubmission) ──→ submission.csv                            ║
╚═══════════════════════════════════════════════════════════════════════════╝
```

## Paper Parameters

| Symbol | Config Key | Paper Default | Description |
|--------|-----------|---------------|-------------|
| M | `num_models_to_retrieve` | 5 | Models retrieved via web search |
| L | `num_parallel_solutions` | 2 | Parallel solutions to refine |
| T | `max_ablation_iterations` | 3 | Outer loop: ablation iterations |
| K | `max_refinement_iterations` | 5 | Inner loop: refinement per code block |
| R | `max_ensemble_iterations` | 3 | Ensemble strategy iterations |

## Installation

```bash
cd /modeling-code/fanshu/ds_agent/MLE-STAR
pip install -r requirements.txt
```

## Configuration

1. Copy and edit `config.yaml`:

```yaml
# LLM settings
llm:
  use_azure: True
  model: "gpt-5"
  azure_endpoint: "https://your-endpoint.openai.azure.com/"

# Web Search (Serper API)
web_search:
  enabled: True
  api_key: ""  # Or set SERPER_API_KEY env var

# Sandbox settings
sandbox:
  enabled: True
  url: "http://your-sandbox:8080/run_code"
```

2. Set environment variables:

```bash
export AZURE_OPENAI_API_KEY="your-key"
export SERPER_API_KEY="your-serper-key"
```

## Usage

### Command Line

```bash
# Run on a task
python run.py --task spaceship-titanic --data_dir /path/to/data

# With custom config
python run.py --config my_config.yaml --task my-task

# With task description
python run.py --task custom-task --task_description "Predict house prices..."
```

### Python API

```python
from mle_star import create_orchestrator
import yaml

# Load config
with open("config.yaml") as f:
    config = yaml.safe_load(f)

# Create orchestrator
orchestrator = create_orchestrator(
    config=config,
    work_dir="./workspaces/my-task",
    log_dir="./logs/my-task"
)

# Run workflow
results = orchestrator.run(task_description="Your ML task description...")

# Access results
print(f"Final score: {results['final_score']}")
print(f"Submission file: {results['submission_file']}")
```

## Project Structure

```
MLE-STAR/
├── __init__.py          # Package exports
├── config.yaml          # Configuration file
├── llm.py               # LLM client (Azure OpenAI)
├── web_search.py        # Serper web search
├── code_executor.py     # Sandbox code execution
├── orchestrator.py      # Main workflow orchestrator
├── run.py               # CLI entry point
├── prompts.py           # Agent prompts from paper
├── agent_duty.md        # Agent descriptions from paper
├── agents/
│   ├── __init__.py
│   ├── base_agent.py    # Base agent class
│   ├── initialization.py # Retriever, Evaluator, Merger
│   ├── refinement.py    # Ablation, Extractor, Coder, Planner
│   ├── ensemble.py      # EnsembleStrategyPlanner, Ensembler
│   ├── robustness.py    # Debugger, LeakageChecker, UsageChecker
│   └── submission.py    # TestSubmission, SubsamplingRemover
├── requirements.txt
└── README.md
```

## Implementation Notes

### Faithful to Paper
- ✅ **Exact workflow** matches Algorithm in paper
- ✅ **All 15 agents** implemented with paper's prompts
- ✅ **Nested loops** (T × K) for refinement
- ✅ **Data checks** after initialization (not at end)
- ✅ **Debug on every execution** error

### Infrastructure Differences
| Component | Paper | This Implementation |
|-----------|-------|---------------------|
| LLM | Gemini-2.5-Pro | Azure OpenAI (GPT-5) |
| Web Search | Custom | Serper API |
| Code Execution | Custom sandbox | HTTP sandbox service |

### Agent Mapping

| Paper Agent | Implementation | File |
|------------|----------------|------|
| A_ret | `RetrieverAgent` | `agents/initialization.py` |
| A_eval | `CandidateEvaluatorAgent` | `agents/initialization.py` |
| A_merge | `MergerAgent` | `agents/initialization.py` |
| A_abl | `AblationStudyAgent` | `agents/refinement.py` |
| A_sum | `AblationSummarizerAgent` | `agents/refinement.py` |
| A_ext | `ExtractorAgent` | `agents/refinement.py` |
| A_code | `CoderAgent` | `agents/refinement.py` |
| A_plan | `PlannerAgent` | `agents/refinement.py` |
| A_esp | `EnsembleStrategyPlannerAgent` | `agents/ensemble.py` |
| A_ens | `EnsemblerAgent` | `agents/ensemble.py` |
| A_dbg | `DebuggingAgent` | `agents/robustness.py` |
| A_leak | `DataLeakageCheckerAgent` | `agents/robustness.py` |
| A_use | `DataUsageCheckerAgent` | `agents/robustness.py` |
| A_sub | `TestSubmissionAgent` | `agents/submission.py` |
| - | `SubsamplingRemoverAgent` | `agents/submission.py` |

## References

- Original Paper: [arXiv:2506.15692](https://arxiv.org/abs/2506.15692)
- Workflow Documentation: [claude-flow wiki](https://github.com/ruvnet/claude-flow/wiki/MLE-STAR-Workflow)
- Example Implementation: [jaehyun513/MLE-STAR](https://github.com/jaehyun513/MLE-STAR)

