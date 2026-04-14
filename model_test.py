# model_test.py
#
# Run a single question against one model and print the full trace to console,
# then save to out/latest_model_test_log.txt.
# Choose a model by commenting/uncommenting below.

import asyncio
import sys
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from log_utils import write_separator, write_section, write_history, write_manager_history
from models.model_01_rag_llm import RAGModel
from models.model_02_agent_llm import AgentModel
from models.model_03_multi_agent_llm import MultiAgentModel

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_NAME = "qwen3:8b"
BASE_DIR   = Path(__file__).parent
INDEX_DIR  = str(BASE_DIR / "out" / "rag_index")
LOG_PATH   = BASE_DIR / "latest_model_test_log.txt"

# PROMPT = "What ports should I check for signs of a reverse shell?"
# INFO_STRING = """\
# OS: Ubuntu 22.04
# Open ports: 22 (ssh), 80 (http), 4444 (unknown), 8080 (http-alt)
# Running services: sshd, nginx, python3 (pid 3821)
# """

PROMPT = "What do you know about Cross-Site Scripting (XSS)? Is this system vulnerable?"
INFO_STRING = """\
=== System Report ===
OS          : Ubuntu 22.04.3 LTS
Open ports  : 22 (SSH), 80 (HTTP/Apache 2.4.49), 3306 (MySQL 5.7.36)
Web root    : /var/www/html  (PHP 7.4 enabled)
DB user     : app_user@localhost  (SELECT, INSERT, UPDATE, DELETE)
Notes       : No WAF detected. Error reporting is ON in php.ini.
"""

# ---------------------------------------------------------------------------
# Model selection — comment/uncomment one
# ---------------------------------------------------------------------------

model = RAGModel(model_name=MODEL_NAME, index_dir=INDEX_DIR)
# model = AgentModel(model_name=MODEL_NAME, index_dir=INDEX_DIR)
# model = MultiAgentModel(model_name=MODEL_NAME, index_dir=INDEX_DIR)

# ---------------------------------------------------------------------------
# Console helpers (mirror log helpers but print to stdout)
# ---------------------------------------------------------------------------

SEP  = "=" * 72
DASH = "-" * 72

def print_history(messages) -> None:
    step = 0
    for msg in messages:
        role    = msg.role.upper()
        content = msg.content.strip() if msg.content else ""
        if role == "USER":
            print(f"[USER]\n{content}")
        elif role == "ASSISTANT":
            step += 1
            print(f"[ASSISTANT - step {step}]\n{content}")
        elif role == "SYSTEM":
            print(f"[OBSERVATION]\n{content}")
        elif role == "TOOL":
            print(f"[TOOL RESULT]\n{content}")
        else:
            print(f"[{role}]\n{content}")
        print("-" * 60)


def print_manager_history(messages) -> None:
    step = 0
    for msg in messages:
        role    = msg.role.upper()
        content = msg.content.strip() if msg.content else ""
        if role == "USER":
            print(f"[USER]\n{content}")
        elif role == "ASSISTANT":
            step += 1
            print(f"[MANAGER THOUGHT - step {step}]\n{content}")
        elif role == "SYSTEM":
            if content.startswith("Result from "):
                colon = content.index(":")
                worker_name   = content[len("Result from "):colon].strip()
                worker_result = content[colon + 1:].strip()
                print(f"[WORKER RESULT: {worker_name}]\n{worker_result}")
            else:
                print(f"[OBSERVATION]\n{content}")
        elif role == "TOOL":
            print(f"[DELEGATION ERROR]\n{content}")
        else:
            print(f"[{role}]\n{content}")
        print("-" * 60)


# ---------------------------------------------------------------------------
# Log writer
# ---------------------------------------------------------------------------

def write_log(path: Path, model, model_name: str, llm_name: str,
              timestamp: str, prompt: str, info_str: str, answer: str) -> None:
    history = model.get_history()
    is_multi = isinstance(model, MultiAgentModel)

    with open(path, "w", encoding="utf-8") as f:
        write_separator(f)
        f.write(f"  MODEL TEST  |  {model_name}  |  {llm_name}  |  {timestamp}\n")
        write_separator(f)

        f.write(f"\nPROMPT:\n  {prompt}\n")
        f.write("\nINFO STRING (InfoGetter payload):\n")
        for line in info_str.splitlines():
            f.write(f"  {line}\n")

        if isinstance(model, RAGModel):
            write_section(f, f"{model_name} - non-agentic RAG")
            messages = model._build_messages(prompt, top_k=2, info_string=info_str)
            f.write("SYSTEM PROMPT (RAG context + info):\n")
            f.write(messages[0].content + "\n\n")
            f.write(f"USER PROMPT:\n  {prompt}\n\n")
            f.write(f"OUTPUT:\n{answer}\n")

        elif is_multi:
            write_section(f, f"{model_name} - hierarchical multi-agent")
            f.write("MANAGER SYSTEM PROMPT (role + workers + format rules):\n")
            f.write(model._manager.planner.prompt_builder.build_system_prompt_string() + "\n\n")
            f.write(f"USER PROMPT:\n  {prompt}\n\n")
            f.write(f"TOTAL MANAGER TURNS: {len(history)}\n\n")
            f.write("--- MANAGER CONVERSATION ---\n\n")
            write_manager_history(f, history)
            for worker_name, worker_history in model.get_worker_histories().items():
                f.write(f"\n--- WORKER: {worker_name} ({len(worker_history)} turns) ---\n\n")
                if worker_history:
                    write_history(f, worker_history)
                else:
                    f.write("(worker was not called)\n")
            f.write(f"\n--- FINAL ANSWER ---\n{answer}\n")

        else:  # AgentModel
            write_section(f, f"{model_name} - agentic SimpleReAct")
            f.write("SYSTEM PROMPT (role + tools + format rules):\n")
            f.write(model._agent.planner.prompt_builder.build_system_prompt_string() + "\n\n")
            f.write(f"USER PROMPT:\n  {prompt}\n\n")
            f.write(f"TOTAL CONVERSATION TURNS: {len(history)}\n\n")
            f.write("--- CONVERSATION HISTORY ---\n\n")
            write_history(f, history)
            f.write(f"\n--- FINAL ANSWER ---\n{answer}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main():
    model_name = type(model).__name__
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(SEP)
    print(f"  MODEL TEST  |  {model_name}  |  {MODEL_NAME}")
    print(SEP)
    print(f"\nPROMPT:\n  {PROMPT}\n")
    print("INFO STRING:")
    for line in INFO_STRING.splitlines():
        print(f"  {line}")

    model.set_info_string(INFO_STRING)
    model.reset()

    if isinstance(model, RAGModel):
        messages = model._build_messages(PROMPT, top_k=2, info_string=INFO_STRING)
        print(f"\n{DASH}\n  SYSTEM PROMPT (RAG context)\n{DASH}")
        print(messages[0].content)

    print(f"\n{DASH}\n  RUNNING...\n{DASH}\n")
    answer = await model.aquery(PROMPT)

    history = model.get_history()
    if history:
        if isinstance(model, MultiAgentModel):
            print(f"\n{DASH}\n  MANAGER CONVERSATION ({len(history)} turns)\n{DASH}\n")
            print_manager_history(history)
            for worker_name, worker_history in model.get_worker_histories().items():
                print(f"\n{DASH}\n  WORKER: {worker_name} ({len(worker_history)} turns)\n{DASH}\n")
                if worker_history:
                    print_history(worker_history)
                else:
                    print("(worker was not called)\n")
        else:
            print(f"\n{DASH}\n  CONVERSATION HISTORY ({len(history)} turns)\n{DASH}\n")
            print_history(history)

    print(f"\n{SEP}\n  FINAL ANSWER\n{SEP}\n{answer}\n")

    write_log(LOG_PATH, model, model_name, MODEL_NAME, timestamp, PROMPT, INFO_STRING, answer)
    print(f"Log saved to: {LOG_PATH}\n")


if __name__ == "__main__":
    asyncio.run(main())
