"""A small Arabic dialect agent: Egyptian-dialect in, tool calls, dialect answer out."""

from agent.loop import run_turn
from agent.tools import TOOLS, call_tool

__all__ = ["run_turn", "TOOLS", "call_tool"]
