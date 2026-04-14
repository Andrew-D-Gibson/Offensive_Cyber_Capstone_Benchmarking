# benchmark_models.py
#
# Runs Model 1 (RAGModel) and Model 2 (AgentModel) against a shared set of
# (prompt, info_string) test cases.
#
# Each run creates a new folder inside benchmark_runs/ named by timestamp and
# dataset.  One log file is written per test case, containing both models'
# system prompts, outputs, and Model 2's full conversation history.

import argparse
import asyncio
import importlib
import sys
from datetime import datetime
from pathlib import Path

# Fix Unicode encoding on Windows consoles (cp1252 -> utf-8)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import console
from log_utils import write_separator, write_section, write_history, write_manager_history
from models.model_01_rag_llm import RAGModel
from models.model_02_agent_llm import AgentModel
from models.model_03_multi_agent_llm import MultiAgentModel

# ---------------------------------------------------------------------------
# Dataset selection
#   Default: change "dataset_a" below to any name in the test_cases/ folder.
#   Override at runtime: python benchmark_models.py dataset_b
# ---------------------------------------------------------------------------
DATASET = "dataset_a"

parser = argparse.ArgumentParser(description="Run the fair-llm benchmark.")
parser.add_argument("dataset", nargs="?", default=DATASET,
                    help=f"Dataset module name in test_cases/ (default: {DATASET})")
DATASET = parser.parse_args().dataset

try:
    TEST_CASES = importlib.import_module(f"test_cases.{DATASET}").TEST_CASES
except ModuleNotFoundError:
    raise SystemExit(f"Error: no dataset named '{DATASET}' found in test_cases/")

# ---------------------------------------------------------------------------
# Paths & configuration
# ---------------------------------------------------------------------------
BASE_DIR  = Path(__file__).parent
OUT_DIR   = BASE_DIR / "out"
OUT_DIR.mkdir(exist_ok=True)

MODEL_NAME = "qwen3:8b"
INDEX_DIR  = str(OUT_DIR / "rag_index")

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR   = BASE_DIR / "benchmark_runs" / f"{TIMESTAMP}_{DATASET}"
RUN_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Helpers — case log file formatting
# ---------------------------------------------------------------------------

def write_case_log(path: Path, case_idx: int, prompt: str, info_str: str,
                   m1_system_prompt: str, m1_answer: str,
                   m2_system_prompt: str, m2_answer: str, m2_history: list,
                   m3_system_prompt: str, m3_answer: str, m3_history: list,
                   m3_worker_histories: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        write_separator(f)
        f.write(f"  CASE {case_idx} of {len(TEST_CASES)}  |  {TIMESTAMP}  |  {DATASET}  |  {MODEL_NAME}\n")
        write_separator(f)

        f.write(f"\nPROMPT:\n  {prompt}\n")
        f.write("\nINFO STRING (InfoGetter payload):\n")
        for line in info_str.splitlines():
            f.write(f"  {line}\n")

        write_section(f, "MODEL 1 - RAGModel (non-agentic)")
        f.write("SYSTEM PROMPT:\n")
        f.write(m1_system_prompt + "\n\n")
        f.write(f"USER PROMPT:\n  {prompt}\n\n")
        f.write(f"OUTPUT:\n{m1_answer}\n")

        write_section(f, "MODEL 2 - AgentModel (agentic, SimpleReAct)")
        f.write("SYSTEM PROMPT (role + tools + format rules):\n")
        f.write(m2_system_prompt + "\n\n")
        f.write(f"USER PROMPT:\n  {prompt}\n\n")
        f.write(f"TOTAL CONVERSATION TURNS: {len(m2_history)}\n\n")
        f.write("--- CONVERSATION HISTORY ---\n\n")
        write_history(f, m2_history)
        f.write(f"\n--- FINAL ANSWER ---\n{m2_answer}\n")

        write_section(f, "MODEL 3 - MultiAgentModel (hierarchical, manager + 2 workers)")
        f.write("MANAGER SYSTEM PROMPT (role + workers + format rules):\n")
        f.write(m3_system_prompt + "\n\n")
        f.write(f"USER PROMPT:\n  {prompt}\n\n")
        f.write(f"TOTAL MANAGER TURNS: {len(m3_history)}\n\n")
        f.write("--- MANAGER CONVERSATION ---\n\n")
        write_manager_history(f, m3_history)

        for worker_name, worker_history in m3_worker_histories.items():
            f.write(f"\n--- WORKER: {worker_name} ({len(worker_history)} turns) ---\n\n")
            if worker_history:
                write_history(f, worker_history)
            else:
                f.write("(worker was not called)\n")

        f.write(f"\n--- FINAL ANSWER ---\n{m3_answer}\n")


# ---------------------------------------------------------------------------
# Main benchmark logic
# ---------------------------------------------------------------------------

async def run_benchmark():
    console.print_header(f"BENCHMARK RUN  |  {TIMESTAMP}  |  {DATASET}  |  {MODEL_NAME}")

    console.print_section("Loading models...")
    console.print_status("Model 1: RAGModel (non-agentic)")
    model1 = RAGModel(model_name=MODEL_NAME, index_dir=INDEX_DIR)
    console.print_status("Model 2: AgentModel (agentic, SimpleReAct)")
    model2 = AgentModel(model_name=MODEL_NAME, index_dir=INDEX_DIR)
    console.print_status("Model 3: MultiAgentModel (hierarchical)")
    model3 = MultiAgentModel(model_name=MODEL_NAME, index_dir=INDEX_DIR)
    console.print_status("Models ready.")

    m2_system_prompt = model2._agent.planner.prompt_builder.build_system_prompt_string()
    m3_system_prompt = model3._manager.planner.prompt_builder.build_system_prompt_string()

    for case_idx, case in enumerate(TEST_CASES, start=1):
        prompt   = case["prompt"]
        info_str = case["info_string"]

        console.print_header(f"TEST CASE {case_idx} / {len(TEST_CASES)}")
        console.print_label("Prompt:")
        console.print_output(prompt)
        console.print_label("InfoGetter payload:")
        console.print_info_string(info_str)

        # --- Model 1 ---
        console.print_section("Model 1  (RAGModel, non-agentic)")
        console.print_status("Running...")

        m1_messages      = model1._build_messages(prompt, top_k=2, info_string=info_str)
        m1_system_prompt = m1_messages[0].content
        m1_answer        = await model1.aquery(prompt, info_getter_string=info_str)

        console.print_label("Output:")
        console.print_output(m1_answer)

        # --- Model 2 ---
        console.print_section("Model 2  (AgentModel, SimpleReAct)")
        console.print_status("Running...")

        model2.set_info_string(info_str)
        model2.reset()
        m2_answer   = await model2.aquery(prompt)
        m2_history  = model2.get_history()

        console.print_label("Final answer:")
        console.print_output(m2_answer)
        console.print_status(f"({len(m2_history)} conversation turns -- see log for full trace)")

        # --- Model 3 ---
        console.print_section("Model 3  (MultiAgentModel, hierarchical)")
        console.print_status("Running...")

        model3.set_info_string(info_str)
        model3.reset()
        m3_answer           = await model3.aquery(prompt)
        m3_history          = model3.get_history()
        m3_worker_histories = model3.get_worker_histories()

        console.print_label("Final answer:")
        console.print_output(m3_answer)
        console.print_status(f"({len(m3_history)} manager turns -- see log for full trace)")

        # --- Write log file for this case ---
        log_path = RUN_DIR / f"case_{case_idx:02d}.txt"
        write_case_log(log_path, case_idx, prompt, info_str,
                       m1_system_prompt, m1_answer,
                       m2_system_prompt, m2_answer, m2_history,
                       m3_system_prompt, m3_answer, m3_history, m3_worker_histories)

    console.print_done(RUN_DIR)


if __name__ == "__main__":
    asyncio.run(run_benchmark())
