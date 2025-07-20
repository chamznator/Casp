"""
AutoGen core agents for the Casper project.

This package contains the core agent implementations for the Casper project,
including the Planner, Browser, and Critic agents that work together to
handle user queries using a multi-agent system with Playwright MCP integration.
"""

from .planner_agent import PlannerAgent
from .browser_agent import BrowserAgent
from .critic_agent import CriticAgent

__all__ = ['PlannerAgent', 'BrowserAgent', 'CriticAgent']
