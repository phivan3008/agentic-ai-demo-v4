"""
================================================================================
  tool.py — Agentic AI Tools for Search Grounding Workflow
================================================================================

  Defines exactly 3 tools used by the LangGraph agent:

    1. READ_LOCAL_KB          — Parse info.md into structured company records.
    2. SCRAPE_AND_EXTRACT     — Scrape a URL and extract company data via LLM.
    3. ENTITY_RESOLUTION_AND_COMPARISON
                              — Match web entity to local KB & compare fields.

  All tools are decorated with @tool for LangChain / LangGraph compatibility.
  Each tool returns a JSON-encoded string so it can be passed through the
  LangGraph message state cleanly.

  Model:   openai/gpt-oss-120b (custom HTTP endpoint, no official API key)
  Author:  Agentic AI Demo
  Date:    2026-03-28
================================================================================
"""

import json
import logging
import os
import re
from typing import Optional

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool

# ============================================================================
#  LOGGING
# ============================================================================

logger = logging.getLogger("GroundingAgent.Tools")

# ============================================================================
#  CONSTANTS
# ============================================================================

# The 5 canonical fields for every company record
FIELDS = ["company_name", "industry", "address", "founded_year", "website"]

# Path to the local knowledge base markdown file
LOCAL_KB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "info.md")


# ============================================================================
#  INTERNAL HELPER — Raw HTTP LLM call (no openai package needed)
# ============================================================================

def _call_llm(system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
    """
    Send a chat-completion request to the custom LLM endpoint using raw HTTP.
    Uses the OpenAI-compatible /chat/completions format so it works with
    any provider hosting openai/gpt-oss-120b (OpenRouter, vLLM, etc.).

    Returns:
        The assistant's text response (string).

    Raises:
        RuntimeError: If the HTTP call fails or the response can't be parsed.
    """
    # Read endpoint config from environment (set in .env / main.py)
    base_url = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    model    = os.environ.get("LLM_MODEL",    "openai/gpt-oss-120b")
    api_key  = os.environ.get("LLM_API_KEY",  "")

    url = f"{base_url.rstrip('/')}/chat/completions"

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
    }

    logger.info(f"  LLM call → POST {url}")
    logger.info(f"    Model       : {model}")
    logger.info(f"    Temperature : {temperature}")

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
    except requests.exceptions.RequestException as exc:
        logger.error(f"  LLM request failed: {exc}")
        raise RuntimeError(f"LLM API call failed: {exc}") from exc

    data = resp.json()

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        logger.error(f"  Unexpected LLM response: {json.dumps(data, indent=2)}")
        raise RuntimeError("Could not parse LLM response") from exc

    logger.info(f"    Response    : {len(content):,} chars received")
    return content


def _strip_json_fences(text: str) -> str:
    """Remove optional ```json ... ``` markdown fences from LLM output."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned


# ============================================================================
#  TOOL 1 — READ LOCAL KNOWLEDGE BASE
# ============================================================================

@tool
def READ_LOCAL_KB(placeholder: str = "") -> str:
    """
    Read and parse the local knowledge base file (info.md).

    Returns a JSON-encoded list of company objects, each with exactly 5 fields:
    company_name, industry, address, founded_year, website.

    CRITICAL: Uses explicit UTF-8 encoding to prevent garbled characters
    in localized addresses (e.g., Japanese, Korean addresses).
    """
    logger.info("=" * 60)
    logger.info("TOOL 1 — READ_LOCAL_KB: Reading local knowledge base")
    logger.info("=" * 60)
    logger.info(f"  KB path    : {LOCAL_KB_PATH}")

    # ── Read the markdown file with explicit UTF-8 encoding ─────────────
    try:
        with open(LOCAL_KB_PATH, "r", encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        logger.error(f"  ✗ File not found: {LOCAL_KB_PATH}")
        return json.dumps({"error": f"Local KB file not found: {LOCAL_KB_PATH}"})

    logger.info(f"  File size  : {len(content):,} chars")

    # ── Parse markdown sections ─────────────────────────────────────────
    # Split by H2 headers of the form: ## N. Company Name
    sections = re.split(r"(?m)^## \d+\.\s+", content)
    sections = [s.strip() for s in sections if s.strip()]

    companies: list[dict] = []

    for section in sections:
        lines = section.split("\n")
        # First line after the header split is the company name
        name = lines[0].strip()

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

        # Only include entries that have all 5 canonical fields
        if all(f in entry for f in FIELDS):
            companies.append(entry)
            logger.info(f"  ✓ Parsed   : {name}")
        else:
            missing = [f for f in FIELDS if f not in entry]
            logger.warning(f"  ✗ Skipped (missing {missing}): {name}")

    logger.info(f"  Total valid companies: {len(companies)}")

    return json.dumps(companies, indent=2, ensure_ascii=False)


# ============================================================================
#  TOOL 2 — SCRAPE URL & EXTRACT COMPANY DATA VIA LLM
# ============================================================================

@tool
def SCRAPE_AND_EXTRACT(url: str, target_company: str) -> str:
    """
    Scrape text content from the given URL and use the LLM to extract
    exactly 5 structured fields about the target company.

    Args:
        url:              The web page URL to scrape.
        target_company:   The name of the company to extract data for.

    Returns:
        JSON-encoded dict with keys: company_name, industry, address,
        founded_year, website.  Any field not found is set to "NOT_FOUND".
    """
    logger.info("=" * 60)
    logger.info("TOOL 2 — SCRAPE_AND_EXTRACT: Scraping URL + LLM extraction")
    logger.info("=" * 60)
    logger.info(f"  Target URL : {url}")
    logger.info(f"  Company    : {target_company}")

    # ── 2a. Scrape the web page ─────────────────────────────────────────
    request_headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        resp = requests.get(url, headers=request_headers, timeout=30)
        resp.raise_for_status()
        resp.encoding = "utf-8"  # Force UTF-8 interpretation
    except requests.exceptions.RequestException as exc:
        logger.error(f"  ✗ Failed to fetch URL: {exc}")
        return json.dumps({"error": f"URL scraping failed: {exc}"})

    logger.info(f"  HTTP {resp.status_code} — {len(resp.text):,} chars received")

    # ── 2b. Parse HTML → clean text ─────────────────────────────────────
    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove noise tags
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)  # Collapse excess whitespace

    logger.info(f"  Extracted  : {len(text):,} chars of clean text")

    # Truncate to avoid blowing the LLM context window
    max_chars = 12_000
    if len(text) > max_chars:
        text = text[:max_chars]
        logger.info(f"  Truncated to {max_chars:,} chars")

    # ── 2c. LLM Extraction ──────────────────────────────────────────────
    system_prompt = """\
You are a precise data-extraction agent. Your task is to extract EXACTLY 5 fields
about a specific company from the provided text. Return ONLY a valid JSON object
with these exact keys:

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
{text}
---

Extract the 5 fields for "{target_company}" from the text above. Return ONLY JSON."""

    raw_response = _call_llm(system_prompt, user_prompt)

    # Parse JSON from the LLM response
    cleaned = _strip_json_fences(raw_response)

    try:
        web_data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.error(f"  ✗ LLM returned invalid JSON: {cleaned[:500]}")
        return json.dumps({"error": f"Failed to parse LLM extraction: {exc}"})

    # Ensure all 5 fields exist
    for field in FIELDS:
        web_data.setdefault(field, "NOT_FOUND")

    logger.info("  ✓ Web data extracted successfully:")
    for field in FIELDS:
        logger.info(f"    {field:15s} → {web_data[field]}")

    return json.dumps(web_data, indent=2, ensure_ascii=False)


# ============================================================================
#  TOOL 3 — ENTITY RESOLUTION + SEMANTIC COMPARISON
# ============================================================================

@tool
def ENTITY_RESOLUTION_AND_COMPARISON(
    web_data_json: str,
    local_kb_json: str,
) -> str:
    """
    Perform strict entity resolution and field-by-field semantic comparison.

    This tool:
      1. Takes the extracted web data and the full local KB (both as JSON strings).
      2. Uses the LLM to find the EXACT matching entity in the local KB.
         - STRICT RULE: Must NOT fuzzy-match a parent corporation with a
           subsidiary (e.g., "Google LLC" ≠ "Alphabet Inc."; "Microsoft
           Corporation" ≠ "Microsoft Azure").
      3. Once a match is confirmed, hydrates ALL 5 fields from the local KB.
      4. Performs a semantic comparison field-by-field.

    Args:
        web_data_json:  JSON string of the web-extracted company data.
        local_kb_json:  JSON string of the full local KB (list of companies).

    Returns:
        JSON string containing the full comparison report with:
        - entity_resolution: match details (matched_company, confidence, reasoning)
        - comparison: list of per-field comparison dicts (local_value, web_value,
          similarity_score, agent_remark, action_recommendation)
    """
    logger.info("=" * 60)
    logger.info("TOOL 3 — ENTITY_RESOLUTION_AND_COMPARISON")
    logger.info("=" * 60)

    # ── 3a. Parse inputs ────────────────────────────────────────────────
    try:
        web_data = json.loads(web_data_json)
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid web_data_json"})

    try:
        local_companies = json.loads(local_kb_json)
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid local_kb_json"})

    target_name = web_data.get("company_name", "UNKNOWN")
    logger.info(f"  Web entity : {target_name}")
    logger.info(f"  KB size    : {len(local_companies)} companies")

    # ── 3b. LLM-powered Entity Resolution ───────────────────────────────
    candidate_list = "\n".join(
        f"  {i+1}. {c['company_name']}" for i, c in enumerate(local_companies)
    )

    er_system = """\
You are a STRICT entity-resolution agent. Given a target company name and a
numbered list of candidate company names from a local database, determine which
candidate (if any) is the EXACT same legal entity.

STRICT RULES:
- A parent corporation is NOT the same entity as its subsidiary.
  Example: "Alphabet Inc." ≠ "Google LLC" — they are different legal entities.
  Example: "Microsoft Corporation" ≠ "Microsoft Azure" or "LinkedIn".
- Only match if the target refers to the SAME legal entity, considering:
  • Exact name matches
  • Common abbreviations (e.g., "MS" → "Microsoft Corporation")
  • Trade names vs. legal names (e.g., "Google" → "Google LLC")
  • Localized vs. English names
- If truly uncertain, set matched_index to 0.

Return ONLY a JSON object:
{
  "matched_index": <1-based index of the best match, or 0 if no match>,
  "confidence": <float 0.0 to 1.0>,
  "reasoning": "<brief explanation>"
}

No markdown fences. No extra text. ONLY the JSON."""

    er_user = f"""\
TARGET COMPANY: {target_name}

LOCAL DATABASE CANDIDATES:
{candidate_list}

Which candidate (if any) is the EXACT same legal entity? Return ONLY JSON."""

    er_raw = _call_llm(er_system, er_user)
    er_cleaned = _strip_json_fences(er_raw)

    try:
        er_result = json.loads(er_cleaned)
    except json.JSONDecodeError:
        logger.error(f"  ✗ Entity resolution returned invalid JSON: {er_cleaned[:500]}")
        er_result = {"matched_index": 0, "confidence": 0.0, "reasoning": "Parse error"}

    matched_idx  = er_result.get("matched_index", 0)
    confidence   = er_result.get("confidence", 0.0)
    reasoning    = er_result.get("reasoning", "")

    logger.info(f"  LLM reasoning : {reasoning}")
    logger.info(f"  Matched index : {matched_idx}  |  Confidence: {confidence}")

    # ── 3c. Hydrate the matched local entity (ALL 5 fields) ─────────────
    if 1 <= matched_idx <= len(local_companies):
        local_data = local_companies[matched_idx - 1]
        matched_name = local_data["company_name"]
        logger.info(f"  ✓ Match confirmed → '{matched_name}'")
        logger.info("  Hydrating all 5 fields from matched local entry:")
        for field in FIELDS:
            logger.info(f"    {field:15s} → {local_data.get(field, 'N/A')}")
    else:
        logger.warning("  ✗ No match found in local KB — using empty local data")
        local_data = {field: "N/A" for field in FIELDS}
        matched_name = "NO_MATCH"

    # ── 3d. LLM-powered Semantic Comparison ─────────────────────────────
    pairs = []
    for field in FIELDS:
        pairs.append({
            "field":       field,
            "local_value": str(local_data.get(field, "N/A")),
            "web_value":   str(web_data.get(field, "NOT_FOUND")),
        })

    pairs_json = json.dumps(pairs, indent=2, ensure_ascii=False)

    cmp_system = """\
You are a data-quality analyst agent. You will receive pairs of field values
from two data sources (LOCAL and WEB) for the same company.

For EACH field, evaluate semantic similarity and provide:
1. similarity_score: float 0.0 to 1.0
   - 1.0 = semantically identical
   - 0.7–0.9 = mostly the same with minor differences
   - 0.3–0.6 = partially overlapping
   - 0.0–0.2 = very different or one is missing
2. agent_remark: brief explanation of the score
3. action_recommendation: one of:
   - "KEEP_LOCAL"      — local data is correct and complete
   - "UPDATE_FROM_WEB" — web data is more accurate or up-to-date
   - "MANUAL_REVIEW"   — data conflicts, human review needed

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

    cmp_user = f"""\
Compare the following field pairs (LOCAL vs WEB) for the same company:

{pairs_json}

Evaluate each pair and return the JSON array."""

    cmp_raw = _call_llm(cmp_system, cmp_user, temperature=0.0)
    cmp_cleaned = _strip_json_fences(cmp_raw)

    try:
        evaluations = json.loads(cmp_cleaned)
    except json.JSONDecodeError:
        logger.error(f"  ✗ Comparison returned invalid JSON: {cmp_cleaned[:500]}")
        evaluations = []
        for field in FIELDS:
            evaluations.append({
                "field": field,
                "similarity_score": 0.5,
                "agent_remark": "LLM comparison failed — defaulting to MANUAL_REVIEW",
                "action_recommendation": "MANUAL_REVIEW",
            })

    # Log comparison results
    for ev in evaluations:
        f_name = ev.get("field", "?")
        score  = ev.get("similarity_score", 0.0)
        rec    = ev.get("action_recommendation", "?")
        logger.info(f"  {f_name:15s}  score={score:.2f}  →  {rec}")

    # ── 3e. Build the full comparison report ─────────────────────────────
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

    result = {
        "entity_resolution": {
            "target_from_web": target_name,
            "matched_local_entity": matched_name,
            "confidence": confidence,
            "reasoning": reasoning,
        },
        "local_data": local_data,
        "web_data": web_data,
        "comparison": comparison_report,
    }

    logger.info("  ✓ Entity resolution + comparison complete")
    return json.dumps(result, indent=2, ensure_ascii=False)
