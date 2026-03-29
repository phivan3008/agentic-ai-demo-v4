"""
================================================================================
  Google Search Grounding Simulator — Agentic AI Tool
================================================================================

  This script simulates the "Google Search Grounding" mechanism used by
  advanced LLMs. It performs the following agentic workflow:

  1. Reads a local knowledge base (info.md) containing 5 companies.
  2. Scrapes text content from a user-provided URL.
  3. Uses an LLM (openai/gpt-oss-120b) to extract structured company data
     from the scraped content.
  4. Performs fuzzy entity resolution to match the user's target company
     against the local database.
  5. Hydrates all 5 fields from the matched local entry.
  6. Generates a semantic comparison report (JSON) with field-by-field
     similarity scores, agent remarks, and action recommendations.

  Model:   openai/gpt-oss-120b (free, no API key)
  Author:  Agentic AI Demo
  Date:    2026-03-28
================================================================================
"""

import json
import logging
import re
import sys
import os
import datetime
from typing import Optional
import requests
from bs4 import BeautifulSoup


# ============================================================================
#  CONFIGURATION
# ============================================================================

# LLM endpoint — openai/gpt-oss-120b served via an OpenAI-compatible API.
# Change LLM_BASE_URL to point to your actual inference server.
LLM_BASE_URL = os.environ.get(
    "LLM_BASE_URL",
    "https://openrouter.ai/api/v1"          # Default — adjust as needed
)
LLM_MODEL    = os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")
LLM_API_KEY  = os.environ.get("LLM_API_KEY", "")  # Empty = no key required

# Path to the local knowledge base
LOCAL_KB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "info.md")

# The 5 fields we care about — strict scope
FIELDS = ["company_name", "industry", "address", "founded_year", "website"]

# Logging configuration — Chain of Thought visible on stdout
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("GroundingAgent")



# ============================================================================
#  STEP 1 — LLM INTERACTION (Custom HTTP-based, NO openai package)
# ============================================================================

def call_llm(system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
    """
    Send a chat-completion request to the LLM endpoint using raw HTTP POST.
    Returns the assistant's text response.

    Uses the OpenAI-compatible /chat/completions format so it works with
    any provider hosting openai/gpt-oss-120b (OpenRouter, vLLM, etc.).
    """
    url = f"{LLM_BASE_URL.rstrip('/')}/chat/completions"

    headers = {
        "Content-Type": "application/json",
    }
    # Only attach Authorization header when an API key is present
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"

    payload = {
        "model": LLM_MODEL,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
    }

    logger.info(f"Calling LLM  →  POST {url}")
    logger.info(f"  Model      :  {LLM_MODEL}")
    logger.info(f"  Temperature:  {temperature}")
    logger.info(f"  System len :  {len(system_prompt):,} chars")
    logger.info(f"  User len   :  {len(user_prompt):,} chars")

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
    except requests.exceptions.RequestException as exc:
        logger.error(f"LLM request failed: {exc}")
        raise RuntimeError(f"LLM API call failed: {exc}") from exc

    data = resp.json()

    # Standard OpenAI-compatible response parsing
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        logger.error(f"Unexpected LLM response format: {json.dumps(data, indent=2)}")
        raise RuntimeError("Could not parse LLM response") from exc

    logger.info(f"  Response   :  {len(content):,} chars received")
    return content


# ============================================================================
#  STEP 2 — READ & PARSE LOCAL KNOWLEDGE BASE
# ============================================================================

def read_local_kb() -> list[dict]:
    """
    Parse info.md and return a list of company dicts, each with the 5 fields.
    Uses regex to extract markdown-structured entries.
    """
    logger.info("="*60)
    logger.info("STEP 2 — Reading local knowledge base (info.md)")
    logger.info("="*60)

    with open(LOCAL_KB_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    logger.info(f"  File size  :  {len(content):,} chars")

    # Split by H2 headers (## N. Company Name)
    sections = re.split(r"(?m)^## \d+\.\s+", content)
    sections = [s.strip() for s in sections if s.strip()]

    companies: list[dict] = []

    for section in sections:
        lines = section.split("\n")
        # First line is the company name
        name = lines[0].strip()

        # Extract fields from bullet points
        entry: dict = {"company_name": name}
        for line in lines[1:]:
            line_clean = line.strip().lstrip("- ").strip()
            # Match **Label:** Value pattern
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

        # Only include entries that have all 5 fields
        if all(f in entry for f in FIELDS):
            companies.append(entry)
            logger.info(f"  ✓ Parsed   :  {name}")
        else:
            logger.warning(f"  ✗ Skipped (incomplete fields): {name}")

    logger.info(f"  Total valid companies in KB: {len(companies)}")
    return companies


# ============================================================================
#  STEP 3 — SCRAPE URL CONTENT
# ============================================================================

def scrape_url(url: str) -> str:
    """
    Fetch the target URL and extract clean text content using BeautifulSoup.
    Returns the extracted text, strictly UTF-8 encoded.
    """
    logger.info("="*60)
    logger.info("STEP 3 — Scraping URL for dynamic grounding knowledge")
    logger.info("="*60)
    logger.info(f"  Target URL :  {url}")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
        # Force UTF-8 interpretation
        resp.encoding = "utf-8"
    except requests.exceptions.RequestException as exc:
        logger.error(f"  Failed to fetch URL: {exc}")
        raise RuntimeError(f"URL scraping failed: {exc}") from exc

    logger.info(f"  HTTP {resp.status_code} — {len(resp.text):,} chars received")

    # Parse HTML and extract text
    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove script, style, nav, footer tags for cleaner text
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)

    # Collapse excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)

    logger.info(f"  Extracted  :  {len(text):,} chars of clean text")

    # Truncate to avoid exceeding LLM context window (~12k chars is plenty)
    max_chars = 12_000
    if len(text) > max_chars:
        text = text[:max_chars]
        logger.info(f"  Truncated to {max_chars:,} chars to fit LLM context window")

    return text


# ============================================================================
#  STEP 4 — LLM EXTRACTION: Extract company data from scraped text
# ============================================================================

def extract_company_from_web(scraped_text: str, target_company: str) -> dict:
    """
    Use the LLM to extract the 5 structured fields about the target company
    from the raw scraped web text.
    """
    logger.info("="*60)
    logger.info("STEP 4 — Extracting structured data from web content via LLM")
    logger.info("="*60)
    logger.info(f"  Target     :  {target_company}")

    system_prompt = """\
You are a precise data-extraction agent. Your task is to extract EXACTLY 5 fields
about a specific company from the provided text. You must return ONLY a valid JSON
object with these exact keys:

{
  "company_name": "<official company name as found in the text>",
  "industry": "<industry or sector>",
  "address": "<headquarters or main address>",
  "founded_year": "<year founded, as a string>",
  "website": "<official website URL>"
}

RULES:
- Extract data ONLY from the provided text. Do NOT hallucinate.
- If a field is not found in the text, set its value to "NOT_FOUND".
- Return ONLY the JSON object, no markdown fences, no commentary."""

    user_prompt = f"""\
TARGET COMPANY: {target_company}

TEXT FROM WEB PAGE:
---
{scraped_text}
---

Extract the 5 fields for "{target_company}" from the text above. Return ONLY JSON."""

    raw_response = call_llm(system_prompt, user_prompt)

    # Parse the JSON from the LLM response
    # Strip potential markdown code fences
    cleaned = raw_response.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        web_data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.error(f"  LLM returned invalid JSON: {cleaned[:500]}")
        raise RuntimeError(f"Failed to parse LLM extraction response: {exc}") from exc

    # Ensure all 5 fields are present (fill missing with NOT_FOUND)
    for field in FIELDS:
        web_data.setdefault(field, "NOT_FOUND")

    logger.info("  ✓ Web data extracted successfully:")
    for field in FIELDS:
        logger.info(f"    {field:15s} → {web_data[field]}")

    return web_data


# ============================================================================
#  STEP 5 — FUZZY ENTITY RESOLUTION (LLM-powered)
# ============================================================================

def fuzzy_match_local(
    target_company: str,
    local_companies: list[dict],
) -> Optional[dict]:
    """
    Use the LLM to perform fuzzy entity resolution: find the best match for
    `target_company` among the companies in the local knowledge base.

    The LLM reasons about parent/subsidiary relationships, abbreviations,
    and name variations to find the closest match.

    Returns the full matched entry (all 5 fields), or None if no match.
    """
    logger.info("="*60)
    logger.info("STEP 5 — Fuzzy entity resolution against local knowledge base")
    logger.info("="*60)
    logger.info(f"  Query      :  '{target_company}'")
    logger.info(f"  Candidates :  {len(local_companies)} companies in local KB")

    # Build a numbered list of candidate names for the LLM
    candidate_list = "\n".join(
        f"  {i+1}. {c['company_name']}" for i, c in enumerate(local_companies)
    )

    system_prompt = """\
You are an entity-resolution agent. Given a target company name and a numbered
list of candidate company names from a local database, determine which candidate
(if any) is the best match.

Consider:
- Exact matches
- Parent/subsidiary relationships (e.g., "Alphabet" → "Google LLC")
- Abbreviations and name variations (e.g., "MS" → "Microsoft Corporation")
- Common trade names vs legal names

Return ONLY a JSON object:
{
  "matched_index": <1-based index of the best match, or 0 if no match>,
  "confidence": <float 0.0 to 1.0>,
  "reasoning": "<brief explanation of why this is the best match>"
}

Return ONLY the JSON, no markdown fences, no extra text."""

    user_prompt = f"""\
TARGET COMPANY: {target_company}

LOCAL DATABASE CANDIDATES:
{candidate_list}

Which candidate (if any) best matches the target? Return ONLY JSON."""

    raw_response = call_llm(system_prompt, user_prompt)

    # Parse
    cleaned = raw_response.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        match_result = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.error(f"  LLM returned invalid JSON for fuzzy match: {cleaned[:500]}")
        return None

    idx = match_result.get("matched_index", 0)
    confidence = match_result.get("confidence", 0.0)
    reasoning = match_result.get("reasoning", "")

    logger.info(f"  LLM reasoning: {reasoning}")
    logger.info(f"  Matched index: {idx}  |  Confidence: {confidence}")

    if idx < 1 or idx > len(local_companies):
        logger.warning("  ✗ No suitable match found in local KB")
        return None

    matched = local_companies[idx - 1]
    logger.info(f"  ✓ Fuzzy match confirmed → '{matched['company_name']}'")

    # CRITICAL: Hydrate ALL 5 fields from the local entry
    logger.info("  Hydrating all 5 fields from matched local entry:")
    for field in FIELDS:
        logger.info(f"    {field:15s} → {matched[field]}")

    return matched


# ============================================================================
#  STEP 6 — SEMANTIC COMPARISON (LLM-powered)
# ============================================================================

def semantic_comparison(
    local_data: dict,
    web_data: dict,
) -> list[dict]:
    """
    Use the LLM to perform a field-by-field semantic comparison between the
    local data and the web-extracted data. Returns a list of comparison dicts.
    """
    logger.info("="*60)
    logger.info("STEP 6 — Semantic field-by-field comparison via LLM")
    logger.info("="*60)

    # Build comparison pairs for the prompt
    pairs = []
    for field in FIELDS:
        pairs.append({
            "field": field,
            "local_value": str(local_data.get(field, "N/A")),
            "web_value":   str(web_data.get(field, "NOT_FOUND")),
        })

    pairs_json = json.dumps(pairs, indent=2, ensure_ascii=False)

    system_prompt = """\
You are a data-quality analyst agent. You will receive pairs of field values
from two data sources (LOCAL and WEB) for the same company.

For EACH field, you must evaluate semantic similarity and provide:
1. similarity_score: float 0.0 to 1.0
   - 1.0 = semantically identical
   - 0.7-0.9 = mostly the same with minor differences
   - 0.3-0.6 = partially overlapping
   - 0.0-0.2 = very different or one is missing
2. agent_remark: brief explanation of why you gave this score
3. action_recommendation: one of:
   - "KEEP_LOCAL" — local data is correct and complete
   - "UPDATE_FROM_WEB" — web data is more accurate or up-to-date
   - "MANUAL_REVIEW" — data conflicts, human review needed

Return ONLY a JSON array of objects, one per field:
[
  {
    "field": "<field_name>",
    "similarity_score": <float>,
    "agent_remark": "<explanation>",
    "action_recommendation": "<KEEP_LOCAL|UPDATE_FROM_WEB|MANUAL_REVIEW>"
  },
  ...
]

No markdown fences. No extra text. ONLY the JSON array."""

    user_prompt = f"""\
Compare the following field pairs (LOCAL vs WEB) for the same company:

{pairs_json}

Evaluate each pair and return the JSON array."""

    raw_response = call_llm(system_prompt, user_prompt, temperature=0.0)

    # Parse
    cleaned = raw_response.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        evaluations = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.error(f"  LLM returned invalid JSON for comparison: {cleaned[:500]}")
        # Fallback: produce a default comparison
        evaluations = []
        for field in FIELDS:
            evaluations.append({
                "field": field,
                "similarity_score": 0.5,
                "agent_remark": "LLM comparison failed — defaulting to MANUAL_REVIEW",
                "action_recommendation": "MANUAL_REVIEW",
            })

    # Log the evaluations
    for ev in evaluations:
        field = ev.get("field", "?")
        score = ev.get("similarity_score", 0.0)
        rec   = ev.get("action_recommendation", "?")
        logger.info(f"  {field:15s}  score={score:.2f}  →  {rec}")

    return evaluations


# ============================================================================
#  STEP 7 — BUILD FINAL JSON REPORT
# ============================================================================

def build_report(
    target_company: str,
    url: str,
    local_data: dict,
    web_data: dict,
    evaluations: list[dict],
) -> dict:
    """
    Assemble the final structured JSON report with two sections:
    1. search_grounding_metadata
    2. semantic_comparison_report
    """
    logger.info("="*60)
    logger.info("STEP 7 — Assembling final JSON report")
    logger.info("="*60)

    comparison_report = []
    for ev in evaluations:
        field = ev.get("field", "unknown")
        comparison_report.append({
            "field":                 field,
            "local_value":           local_data.get(field, "N/A"),
            "web_value":             web_data.get(field, "NOT_FOUND"),
            "similarity_score":      round(ev.get("similarity_score", 0.0), 4),
            "agent_remark":          ev.get("agent_remark", ""),
            "action_recommendation": ev.get("action_recommendation", "MANUAL_REVIEW"),
        })

    report = {
        "search_grounding_metadata": {
            "target_company":       target_company,
            "grounding_url":        url,
            "extraction_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "llm_model":            LLM_MODEL,
            "local_kb_path":        LOCAL_KB_PATH,
            "local_matched_entity": local_data.get("company_name", "N/A"),
            "fields_evaluated":     FIELDS,
        },
        "semantic_comparison_report": comparison_report,
    }

    logger.info("  ✓ Report assembled successfully")
    return report


# ============================================================================
#  MAIN — Orchestrator (Agentic Loop)
# ============================================================================

def main():
    """
    Main entry point — runs the full agentic grounding workflow.

    Usage:
        python grounding_agent.py "<company_name>" "<url>"

    Environment variables (optional):
        LLM_BASE_URL  — Base URL of the LLM API (default: OpenRouter)
        LLM_MODEL     — Model identifier (default: openai/gpt-oss-120b)
        LLM_API_KEY   — API key if required (default: empty)

    Example:
        python grounding_agent.py "Google" "https://en.wikipedia.org/wiki/Google"
    """

    # ── Parse CLI arguments ─────────────────────────────────────────────
    target_company = sys.argv[1].strip()
    target_url     = sys.argv[2].strip()

    logger.info("╔══════════════════════════════════════════════════════════╗")
    logger.info("║   GOOGLE SEARCH GROUNDING SIMULATOR — STARTING          ║")
    logger.info("╚══════════════════════════════════════════════════════════╝")
    logger.info(f"  Target Company : {target_company}")
    logger.info(f"  Grounding URL  : {target_url}")
    logger.info(f"  LLM Endpoint   : {LLM_BASE_URL}")
    logger.info(f"  LLM Model      : {LLM_MODEL}")
    logger.info(f"  API Key        : {'(set)' if LLM_API_KEY else '(none)'}")
    logger.info("")


    # ── Step 2: Read & parse local knowledge base ───────────────────────
    local_companies = read_local_kb()
    if not local_companies:
        logger.error("No companies found in local KB. Aborting.")
        sys.exit(1)

    # ── Step 3: Scrape web URL ──────────────────────────────────────────
    scraped_text = scrape_url(target_url)

    # ── Step 4: Extract company data from web content ───────────────────
    web_data = extract_company_from_web(scraped_text, target_company)

    # ── Step 5: Fuzzy entity resolution ─────────────────────────────────
    local_data = fuzzy_match_local(target_company, local_companies)
    if local_data is None:
        logger.warning(
            f"Could not match '{target_company}' to any local entry. "
            "Using empty local data for comparison."
        )
        local_data = {field: "N/A" for field in FIELDS}

    # ── Step 6: Semantic comparison ─────────────────────────────────────
    evaluations = semantic_comparison(local_data, web_data)

    # ── Step 7: Build & output final report ─────────────────────────────
    report = build_report(
        target_company=target_company,
        url=target_url,
        local_data=local_data,
        web_data=web_data,
        evaluations=evaluations,
    )

    # Print the final JSON report to stdout
    logger.info("="*60)
    logger.info("FINAL OUTPUT — JSON Report")
    logger.info("="*60)

    print("\n" + json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    logger.info("╔══════════════════════════════════════════════════════════╗")
    logger.info("║   GROUNDING WORKFLOW COMPLETE                           ║")
    logger.info("╚══════════════════════════════════════════════════════════╝")


# ============================================================================
if __name__ == "__main__":
    main()
