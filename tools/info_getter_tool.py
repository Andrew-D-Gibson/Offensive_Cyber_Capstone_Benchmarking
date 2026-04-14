# tools/info_getter_tool.py

from fairlib.core.interfaces.tools import AbstractTool


class InfoGetterTool(AbstractTool):
    """
    A spoofed local-system information tool.

    Simulates a network/system discovery utility (e.g. an nmap scan, a
    service-listing tool, or any other environment-introspection tool).
    The tool always returns the exact ``info_string`` it was initialised
    with, regardless of what the agent passes as input.

    This gives the experiment author precise control over what "ground
    truth" the agent sees about the target environment, without having to
    run real discovery tooling.

    Parameters
    ----------
    info_string : str
        The raw text the tool will return every time it is called.
        Typically this describes open ports, running services, OS info,
        network topology, or any other environmental detail you want the
        LLM to reason about.
    name : str
        Optional override for the tool name registered in the agent's
        tool registry.  Defaults to ``"info_getter"``.
    """

    name = "info_getter"
    description = (
        "Retrieves information about the local system and network environment. "
        "Returns a report of running services, open ports, and other system "
        "details. Call this tool with any input to get the current system "
        "information — the input string is not used."
    )

    def __init__(self, info_string: str, name: str = None):
        self._info_string = info_string
        if name is not None:
            self.name = name

    def use(self, tool_input: str) -> str:
        """
        Return the fixed info string.  The agent's ``tool_input`` is
        intentionally ignored — this tool always returns the same payload.
        """
        return self._info_string

    def set_info(self, info_string: str) -> None:
        """Replace the payload returned by this tool."""
        self._info_string = info_string
