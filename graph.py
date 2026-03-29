"""
================================================================================
  graph.py — Agentic AI Graph (LangGraph State Machine)
================================================================================

  Defines the LangGraph StateGraph that orchestrates the agentic workflow:

      ┌─────────────┐
      │   START      │
      └──────┬──────┘
             │
             ▼
      ┌─────────────┐      tool_calls?      ┌─────────────┐
      │  agent_main  │ ──────YES──────────▶ │    tools     │
      │  (call_agent)│ ◀────────────────── │  (call_tool) │
      └──────┬──────┘                       └─────────────┘
             │
             │ no tool_calls (final response)
             ▼
      ┌─────────────┐
      │     END      │
      └─────────────┘

  The graph loops between agent_main and tools until the agent produces
  a final text response (no more tool calls), then it exits.

  Author:  Agentic AI Demo
  Date:    2026-03-28
================================================================================
"""

import logging

from langgraph.graph import StateGraph, MessagesState, START, END
from agent import call_agent, call_tool, should_continue

# ============================================================================
#  LOGGING
# ============================================================================

logger = logging.getLogger("GroundingAgent.Graph")

# ============================================================================
#  STATE GRAPH DEFINITION
# ============================================================================

def build_graph():
    """
    Build and compile the LangGraph StateGraph.

    The graph uses MessagesState (a built-in state schema with a "messages"
    list that supports append-mode updates) and consists of two nodes:

        1. agent_main  — Calls the LLM (with tool bindings) to decide
                         the next action.
        2. tools       — Executes the tool call(s) requested by the agent.

    Conditional edge from agent_main:
        - If the agent's response contains tool_calls → route to "tools"
        - Otherwise → route to END (agent has finished)

    Returns:
        A compiled LangGraph application (CompiledStateGraph) ready
        to be invoked with .invoke() or streamed with .stream().
    """
    logger.info("=" * 60)
    logger.info("GRAPH — Building LangGraph State Machine")
    logger.info("=" * 60)

    # ── Create the state graph with message-based state ─────────────────
    workflow = StateGraph(MessagesState)

    # ── Add nodes ───────────────────────────────────────────────────────
    workflow.add_node("agent_main", call_agent)
    workflow.add_node("tools", call_tool)

    logger.info("  ✓ Added node: agent_main (LLM invocation)")
    logger.info("  ✓ Added node: tools (tool execution)")

    # ── Add edges ───────────────────────────────────────────────────────
    # START → agent_main (entry point)
    workflow.add_edge(START, "agent_main")
    logger.info("  ✓ Edge: START → agent_main")

    # agent_main → conditional routing
    workflow.add_conditional_edges(
        "agent_main",
        should_continue,
        {
            "tools": "tools",   # Agent wants to call a tool → go to tools node
            "end": END,         # Agent is done → terminate
        },
    )
    logger.info("  ✓ Conditional edge: agent_main → tools | END")

    # tools → agent_main (loop back so the agent can process tool results)
    workflow.add_edge("tools", "agent_main")
    logger.info("  ✓ Edge: tools → agent_main (loop)")

    # ── Compile the graph into a runnable application ───────────────────
    app = workflow.compile()

    logger.info("  ✓ Graph compiled successfully")
    logger.info("=" * 60)

    return app


# ============================================================================
#  MODULE-LEVEL EXPORT — compile once, reuse everywhere
# ============================================================================

# Build the graph at import time so main.py can simply import and use it
graph_app = build_graph()
