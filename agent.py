"""
================================================================================
  agent.py — Agentic AI Agent (LangGraph Orchestration Functions)
================================================================================

  Defines the Agent profile, system prompt, and the three core orchestration
  functions required by LangGraph:

    • call_agent(state)     — Invoke the LLM with the current conversation
                              state (messages + tool bindings).
    • call_tool(state)      — Execute the tool(s) the agent requested.
    • should_continue(state)— Conditional routing: continue to tools or end.

  The LLM is configured to use a custom API endpoint hosting
  openai/gpt-oss-120b via the ChatOpenAI wrapper with a custom base_url.
  No official OpenAI API key is required.

  Author:  Agentic AI Demo
  Date:    2026-03-28
================================================================================
"""

import logging
import os

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import ToolNode

from tool import READ_LOCAL_KB, SCRAPE_AND_EXTRACT, ENTITY_RESOLUTION_AND_COMPARISON

# ============================================================================
#  LOGGING
# ============================================================================

logger = logging.getLogger("GroundingAgent.Agent")

# ============================================================================
#  TOOLS LIST — All three tools available to the agent
# ============================================================================

tools = [READ_LOCAL_KB, SCRAPE_AND_EXTRACT, ENTITY_RESOLUTION_AND_COMPARISON]

# ============================================================================
#  LLM INITIALIZATION
# ============================================================================
#
#  Uses ChatOpenAI with a custom `base_url` pointing to the inference server
#  hosting openai/gpt-oss-120b. This avoids requiring an official OpenAI key.
#
#  Environment variables consumed:
#    LLM_BASE_URL  — Base URL of the OpenAI-compatible API
#    LLM_MODEL     — Model identifier (default: openai/gpt-oss-120b)
#    LLM_API_KEY   — Bearer token (can be empty / "not-needed")
# ============================================================================

def create_llm() -> ChatOpenAI:
    """
    Factory function that creates a ChatOpenAI instance configured for
    the custom LLM endpoint. Called at module load time and can be
    refreshed if environment variables change at runtime.
    """
    base_url = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    model    = os.environ.get("LLM_MODEL",    "openai/gpt-oss-120b")
    api_key  = os.environ.get("LLM_API_KEY",  "not-needed")

    logger.info(f"  Initializing LLM: model={model}, base_url={base_url}")

    llm = ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,          # Can be a dummy value if the endpoint is open
        temperature=0.1,
        timeout=120,
    )
    return llm


# Create the LLM instance with tools bound
llm = create_llm()
llm_with_tools = llm.bind_tools(tools)

# ============================================================================
#  TOOL NODE — Prebuilt LangGraph node that dispatches tool calls
# ============================================================================

tool_node = ToolNode(tools)

# ============================================================================
#  AGENT SYSTEM PROMPT
# ============================================================================

SYSTEM_PROMPT = """\
You are a Search Grounding Agent — a production-grade AI assistant that verifies
and compares company data between a local knowledge base and live web sources.

YOUR WORKFLOW (follow this EXACT sequence):

1. FIRST, call the READ_LOCAL_KB tool to load the local knowledge base.
   This gives you the reference dataset of 5 companies.

2. NEXT, call the SCRAPE_AND_EXTRACT tool with the provided URL and
   target company name to scrape the web page and extract structured
   company data (5 fields: company_name, industry, address, founded_year,
   website).

3. FINALLY, call the ENTITY_RESOLUTION_AND_COMPARISON tool. Pass it:
   - web_data_json: the JSON string from step 2
   - local_kb_json: the JSON string from step 1
   This will perform strict entity resolution (matching the web entity to
   the correct local KB entry) and then do a field-by-field semantic
   comparison, producing a detailed report.

IMPORTANT RULES:
- Call tools ONE AT A TIME, in the order above.
- After step 3, present the final comparison report to the user clearly.
- Do NOT skip any step. Do NOT call tools out of order.
- If any tool returns an error, report it and stop.

ENTITY RESOLUTION RULES:
- A parent corporation is STRICTLY a different entity from a subsidiary.
  "Company Corporation" ≠ "Company Software". They are different legal entities.
- Only match entities that refer to the SAME legal entity.
- Once matched, the local KB entry must be fully hydrated (all 5 fields).
"""

# ============================================================================
#  CORE LANGGRAPH FUNCTIONS
# ============================================================================

def call_agent(state: dict) -> dict:
    """
    Core agent node: invokes the LLM with the current message history
    and bound tools.

    The LLM will decide whether to call a tool or produce a final response.
    The system prompt is prepended to ensure the agent follows the correct
    workflow sequence.

    Args:
        state: LangGraph state dict containing "messages" (list).

    Returns:
        Updated state with the agent's response appended to "messages".
    """
    logger.info("─" * 50)
    logger.info("AGENT NODE — Invoking LLM with tool bindings")
    logger.info("─" * 50)

    messages = state["messages"]

    # Prepend system prompt if not already present
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    logger.info(f"  Message count: {len(messages)}")

    # Invoke the LLM (which may produce a tool call or a text response)
    response = llm_with_tools.invoke(messages)

    logger.info(f"  Response type: {type(response).__name__}")

    # Check if the LLM wants to call tools
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            logger.info(f"  → Tool call: {tc['name']}({list(tc['args'].keys())})")
    else:
        content_preview = str(response.content)[:200]
        logger.info(f"  → Final answer (preview): {content_preview}...")

    return {"messages": [response]}


def call_tool(state: dict) -> dict:
    """
    Tool execution node: dispatches the tool call(s) requested by the agent.

    Uses LangGraph's prebuilt ToolNode which automatically:
    - Parses the tool call from the last AI message
    - Executes the matching tool function
    - Returns a ToolMessage with the result

    Args:
        state: LangGraph state dict containing "messages".

    Returns:
        Updated state with ToolMessage(s) appended to "messages".
    """
    logger.info("─" * 50)
    logger.info("TOOL NODE — Executing tool call")
    logger.info("─" * 50)

    result = tool_node.invoke(state)
    return result


def should_continue(state: dict) -> str:
    """
    Conditional edge function: determines whether the agent loop should
    continue (call another tool) or end (produce final output).

    Decision logic:
    - If the last message from the agent contains tool_calls → route to "tools"
    - Otherwise → route to "end" (the agent has produced its final response)

    Args:
        state: LangGraph state dict containing "messages".

    Returns:
        "tools" to continue the loop, or "end" to finish.
    """
    last_message = state["messages"][-1]

    # Check if the agent wants to call more tools
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        tool_names = [tc["name"] for tc in last_message.tool_calls]
        logger.info(f"  Routing → TOOLS (calls: {tool_names})")
        return "tools"
    else:
        logger.info("  Routing → END (final response ready)")
        return "end"
