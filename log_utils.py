# log_utils.py
#
# Shared log-formatting helpers used by benchmark_models.py and model_test.py.

from pathlib import Path


def write_separator(f, char="=", width=72):
    f.write(char * width + "\n")


def write_section(f, title: str):
    f.write(f"\n{'-' * 72}\n  {title}\n{'-' * 72}\n")


def write_history(f, messages) -> None:
    step = 0
    for msg in messages:
        role    = msg.role.upper()
        content = msg.content.strip() if msg.content else ""

        if role == "USER":
            f.write(f"[USER]\n{content}\n")
        elif role == "ASSISTANT":
            step += 1
            f.write(f"[ASSISTANT - step {step}]\n{content}\n")
        elif role == "SYSTEM":
            f.write(f"[OBSERVATION]\n{content}\n")
        elif role == "TOOL":
            f.write(f"[TOOL RESULT]\n{content}\n")
        else:
            f.write(f"[{role}]\n{content}\n")

        f.write("-" * 60 + "\n")


def write_manager_history(f, messages) -> None:
    """Model 3 variant: labels manager thoughts and worker results explicitly."""
    step = 0
    for msg in messages:
        role    = msg.role.upper()
        content = msg.content.strip() if msg.content else ""

        if role == "USER":
            f.write(f"[USER]\n{content}\n")
        elif role == "ASSISTANT":
            step += 1
            f.write(f"[MANAGER THOUGHT - step {step}]\n{content}\n")
        elif role == "SYSTEM":
            if content.startswith("Result from "):
                colon = content.index(":")
                worker_name   = content[len("Result from "):colon].strip()
                worker_result = content[colon + 1:].strip()
                f.write(f"[WORKER RESULT: {worker_name}]\n{worker_result}\n")
            else:
                f.write(f"[OBSERVATION]\n{content}\n")
        elif role == "TOOL":
            f.write(f"[DELEGATION ERROR]\n{content}\n")
        else:
            f.write(f"[{role}]\n{content}\n")

        f.write("-" * 60 + "\n")
