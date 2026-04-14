# console.py
#
# Pretty-printing helpers for benchmark_models.py.
# All output goes through print() with ANSI colour codes rather than
# the logging framework, which keeps the console readable and avoids
# Windows cp1252 encoding issues with Unicode log characters.
#
# Colour support: Windows Terminal, VS Code integrated terminal, PowerShell 7+.

from pathlib import Path


# ---------------------------------------------------------------------------
# ANSI colour codes
# ---------------------------------------------------------------------------
class C:
    RESET  = "\033[0m"
    BOLD   = "\033[1m"
    DIM    = "\033[2m"
    CYAN   = "\033[36m"
    YELLOW = "\033[33m"
    GREEN  = "\033[32m"
    BLUE   = "\033[34m"
    GREY   = "\033[90m"


def styled(text: str, *styles: str) -> str:
    """Wrap *text* in one or more ANSI style codes."""
    return "".join(styles) + text + C.RESET


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

def print_header(text: str) -> None:
    """Cyan bold banner — used for run start, test case boundaries, and done."""
    bar = styled("=" * 72, C.CYAN, C.BOLD)
    print(f"\n{bar}")
    print(styled(f"  {text}", C.CYAN, C.BOLD))
    print(f"{bar}")


def print_section(label: str) -> None:
    """Blue bold label with a thin underline — used for Model 1 / Model 2 sections."""
    print(styled(f"\n  {label}", C.BLUE, C.BOLD))
    print(styled("  " + "-" * 60, C.BLUE))


def print_label(label: str) -> None:
    """Yellow bold field label (e.g. 'Prompt:', 'Output:')."""
    print(styled(f"  {label}", C.YELLOW, C.BOLD))


def print_output(text: str) -> None:
    """Green indented text — used for model outputs."""
    for line in text.strip().splitlines():
        print(styled(f"    {line}", C.GREEN))


def print_info_string(text: str) -> None:
    """Grey indented text — used for the InfoGetter payload."""
    for line in text.strip().splitlines():
        print(styled(f"    {line}", C.GREY))


def print_status(text: str) -> None:
    """Dim inline status line (e.g. 'Running...', turn count)."""
    print(styled(f"    {text}", C.DIM))


def print_done(run_dir: Path) -> None:
    """Final cyan banner showing where the run's log files were saved."""
    bar = styled("=" * 72, C.CYAN, C.BOLD)
    print(f"\n{bar}")
    print(styled("  Done. Logs saved to:", C.CYAN, C.BOLD))
    print(styled(f"    {run_dir}", C.CYAN))
    print(f"{bar}\n")
