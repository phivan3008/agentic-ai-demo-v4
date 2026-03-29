"""
================================================================================
  main.py — Agentic AI Demo Entry Point
================================================================================

  The main entry point for the Search Grounding Agentic Workflow.

  This script:
    1. Loads environment variables from a .env file (if present).
    2. Bootstraps a local_kb.json file if it does not exist (optional
       convenience — the actual tool reads info.md directly).
    3. Prompts the user for a URL and target company name.
    4. Runs the LangGraph workflow (agent → tools → agent loop).
    5. Neatly prints the agent's thought process (logs) and the final
       JSON comparison report to the console.

  Usage:
      python main.py

  Environment variables (set in .env or shell):
      LLM_BASE_URL  — Base URL of the OpenAI-compatible API
      LLM_MODEL     — Model identifier (default: openai/gpt-oss-120b)
      LLM_API_KEY   — Bearer token (can be empty / "not-needed")

  Author:  Agentic AI Demo
  Date:    2026-03-28
================================================================================
"""

import json
import logging
import os
import sys
import datetime

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

# ============================================================================
#  LOGGING CONFIGURATION — Must be set up BEFORE importing other modules
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)-28s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)

logger = logging.getLogger("GroundingAgent.Main")

# ============================================================================
#  ENVIRONMENT SETUP
# ============================================================================

def load_env():
    """
    Load environment variables from .env file (if present).
    Falls back to system-level environment variables.
    """
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")

    if os.path.exists(env_path):
        load_dotenv(env_path, override=True)
        logger.info(f"  ✓ Loaded .env from {env_path}")
    else:
        logger.info("  ℹ No .env file found — using system environment variables")

    # Log current config (mask API key for security)
    base_url = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    model    = os.environ.get("LLM_MODEL",    "openai/gpt-oss-120b")
    api_key  = os.environ.get("LLM_API_KEY",  "")

    logger.info(f"  LLM_BASE_URL : {base_url}")
    logger.info(f"  LLM_MODEL    : {model}")
    logger.info(f"  LLM_API_KEY  : {'(set)' if api_key else '(none)'}")


# ============================================================================
#  BOOTSTRAP — Create local_kb.json from info.md (convenience only)
# ============================================================================

def bootstrap_local_kb():
    """
    Create a local_kb.json file from info.md if it doesn't already exist.
    This is purely a convenience bootstrap — the actual READ_LOCAL_KB tool
    reads and parses info.md directly using regex.

    The JSON file can optionally be used for faster lookups or debugging.
    """
    import re

    kb_json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_kb.json")
    info_md_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "info.md")

    if os.path.exists(kb_json_path):
        logger.info(f"  ℹ local_kb.json already exists at {kb_json_path}")
        return

    if not os.path.exists(info_md_path):
        logger.warning(f"  ✗ info.md not found at {info_md_path} — cannot bootstrap")
        return

    logger.info("  Bootstrapping local_kb.json from info.md ...")

    FIELDS = ["company_name", "industry", "address", "founded_year", "website"]

    with open(info_md_path, "r", encoding="utf-8") as f:
        content = f.read()

    sections = re.split(r"(?m)^## \d+\.\s+", content)
    sections = [s.strip() for s in sections if s.strip()]

    companies = []
    for section in sections:
        lines = section.split("\n")
        name = lines[0].strip()
        entry = {"company_name": name}

        for line in lines[1:]:
            line_clean = line.strip().lstrip("- ").strip()
            m = re.match(r"\*\*(.+?)\*\*[:\s]+(.+)", line_clean)
            if m:
                label = m.group(1).strip().lower()
                value = m.group(2).strip()
                if "industry" in label:
                    entry["industry"] = value
                elif "address" in label:
                    entry["address"] = value
                elif "founded" in label:
                    entry["founded_year"] = value
                elif "website" in label:
                    entry["website"] = value

        if all(f in entry for f in FIELDS):
            companies.append(entry)

    with open(kb_json_path, "w", encoding="utf-8") as f:
        json.dump(companies, f, indent=2, ensure_ascii=False)

    logger.info(f"  ✓ Created local_kb.json with {len(companies)} companies")


# ============================================================================
#  MAIN — Run the Agentic Workflow
# ============================================================================

def main():
    """
    Main entry point:
    1. Load environment variables.
    2. Bootstrap local_kb.json if needed.
    3. Accept target URL and company name from the user.
    4. Run the LangGraph agentic workflow.
    5. Print the final comparison report.
    """

    # ── Step 1: Environment setup ───────────────────────────────────────
    logger.info("╔══════════════════════════════════════════════════════════════╗")
    logger.info("║   SEARCH GROUNDING AGENTIC WORKFLOW — STARTING             ║")
    logger.info("╚══════════════════════════════════════════════════════════════╝")
    logger.info("")

    load_env()

    # ── Step 2: Bootstrap local KB ──────────────────────────────────────
    bootstrap_local_kb()

    # ── Step 3: Accept user input ───────────────────────────────────────
    # Support both CLI args and interactive prompt
    if len(sys.argv) >= 3:
        target_company = sys.argv[1].strip()
        target_url     = sys.argv[2].strip()
    else:
        print("\n" + "=" * 60)
        print("  SEARCH GROUNDING AGENT — Interactive Mode")
        print("=" * 60)
        target_company = input("  Enter target company name : ").strip()
        target_url     = input("  Enter URL to scrape       : ").strip()
        print("=" * 60 + "\n")

    if not target_company or not target_url:
        logger.error("Both company name and URL are required.")
        sys.exit(1)

    logger.info(f"  Target company : {target_company}")
    logger.info(f"  Target URL     : {target_url}")
    logger.info("")

    # ── Step 4: Import and run the LangGraph workflow ───────────────────
    # Import here (after env is loaded) so the LLM picks up correct config
    from graph import graph_app

    # Construct the initial human message that kicks off the workflow
    user_message = (
        f"Please perform a search grounding analysis for the company "
        f'"{target_company}" using this URL: {target_url}\n\n'
        f"Follow the exact workflow:\n"
        f"1. Read the local knowledge base (READ_LOCAL_KB)\n"
        f"2. Scrape and extract data from the URL (SCRAPE_AND_EXTRACT)\n"
        f"3. Perform entity resolution and comparison "
        f"(ENTITY_RESOLUTION_AND_COMPARISON)\n\n"
        f"Then present the final comparison report."
    )

    logger.info("=" * 60)
    logger.info("RUNNING LANGGRAPH WORKFLOW")
    logger.info("=" * 60)

    # Stream events for real-time visibility into the agent's thought process
    final_state = None

    try:
        for event in graph_app.stream(
            {"messages": [HumanMessage(content=user_message)]},
            stream_mode="values",
        ):
            final_state = event

            # Log each message as it arrives
            if "messages" in event:
                last_msg = event["messages"][-1]
                msg_type = type(last_msg).__name__
                logger.info(f"  [{msg_type}] length={len(str(last_msg.content))} chars")

    except Exception as exc:
        logger.error(f"  ✗ Workflow execution failed: {exc}")
        raise

    # ── Step 5: Extract and print the final report ──────────────────────
    logger.info("")
    logger.info("=" * 60)
    logger.info("WORKFLOW COMPLETE — Extracting Final Report")
    logger.info("=" * 60)

    if final_state and "messages" in final_state:
        final_message = final_state["messages"][-1]
        final_content = str(final_message.content)

        # ── Pretty-print the agent's final response ─────────────────────
        print("\n" + "═" * 70)
        print("  📊 SEARCH GROUNDING — FINAL AGENT REPORT")
        print("═" * 70)
        print()
        print(final_content)
        print()
        print("═" * 70)
        print(f"  ⏱  Completed at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("═" * 70 + "\n")

        # ── Try to extract and pretty-print any JSON in the response ────
        try:
            # Look for JSON blocks in the final response
            import re
            json_matches = re.findall(r'\{[\s\S]*?\}(?=\s*\n|$)', final_content)
            for jm in json_matches:
                try:
                    parsed = json.loads(jm)
                    if isinstance(parsed, dict) and len(parsed) > 2:
                        print("\n📋 Extracted JSON Report:")
                        print(json.dumps(parsed, indent=2, ensure_ascii=False))
                        break
                except json.JSONDecodeError:
                    continue
        except Exception:
            pass  # JSON extraction is best-effort

    else:
        logger.warning("  ✗ No final state received from the workflow")

    logger.info("╔══════════════════════════════════════════════════════════════╗")
    logger.info("║   SEARCH GROUNDING AGENTIC WORKFLOW — COMPLETE             ║")
    logger.info("╚══════════════════════════════════════════════════════════════╝")


# ============================================================================
if __name__ == "__main__":
    main()
