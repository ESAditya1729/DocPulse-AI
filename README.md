# DocoPulse

<p align="center">
  <img src="DocoPulse-Logo.png" alt="DocoPulse Logo" width="180" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python 3.12+"/>
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License"/>
  <img src="https://img.shields.io/badge/version-0.1.0-informational" alt="Version 0.1.0"/>
</p>

<p align="center">
  <a href="https://esaditya1729.github.io/DocPulse-AI/"><strong>Website &amp; release notes</strong></a>
</p>

`docopulse` is a fast, modern CLI tool for structured document intelligence, learning, and research. Rather than treating documents as unformatted text blobs or simply asking for free-form summaries, DocoPulse decomposes documents into structured collections of **sections**, **concepts**, **prerequisites**, **equations**, **references**, and **grounded evidence** powered by LLMs through the **IBM ICA Gateway**.

```mermaid
graph TD
    Input["📄 Document (PDF / Markdown / TXT)"] --> Parser["Parser & Normalizer"]
    Parser --> NormDoc["Normalized Document Structure"]
    NormDoc --> Chunking["Chunking Engine (Map-Reduce)"]
    Chunking --> Analyzers["Specialized Intelligence Analyzers"]

    Analyzers --> Concepts["🧠 Concepts Index"]
    Analyzers --> Prerequisites["📚 Prerequisite Graph"]
    Analyzers --> Equations["📐 Equation Intelligence"]
    Analyzers --> DocMap["🗺️ Unified Document Map"]
    Analyzers --> Compare["⚖️ Document Comparison"]
    Analyzers --> Study["🎓 Study Mode & Flashcards"]
    Analyzers --> Ask["💬 Q&A with Evidence Citations"]

    NormDoc --> Retrieval["🔍 BM25 Passage Retrieval"]
    Retrieval --> Ask
    Ask --> Verify["✅ Citation Verification"]

    Analyzers --> Renderers["Formatters & Output Engine"]
    Renderers --> Terminal["Rich Terminal UI (Unicode Math)"]
    Renderers --> JSON["Machine-Readable JSON"]
    Renderers --> Mermaid["Mermaid Architecture Diagrams"]
    Renderers --> AnkiDeck["🎴 Anki Deck (TSV / CSV)"]
```

---

## Features

### Understand
- **`docopulse analyze <doc>`** — Comprehensive document breakdown with executive summaries, core themes, prerequisite overview, and key implications.
- **`docopulse concepts <doc>`** — Extract a full structured concept index across the whole document with importance levels, section locations, and related concepts. Supports filtering via `--name <term>`.
- **`docopulse prerequisites <doc>`** — Dedicated prerequisite analysis identifying foundational knowledge, difficulty levels, target dependencies, and relevant document sections.
- **`docopulse glossary <doc>`** — Alphabetical glossary of technical terms, acronyms, and mathematical symbols with contextual definitions and section references.
- **`docopulse equations <doc>`** — Identify and explain mathematical equations and formulas, parsing variables, operational definitions, and technical usage.

### Navigate
- **`docopulse section <doc> --id <sec>`** — Deep-dive focused analysis on a specific indexed section.
- **`docopulse sources <doc>`** — Identify external references, cited academic papers, GitHub repositories, datasets, and URLs.
- **`docopulse map <doc>`** — Synthesize a unified hierarchical document map connecting sections, concepts, prerequisites, equations, and references. Supports `--format mermaid` for visual diagrams.

### Learn
- **`docopulse study <doc>`** — Interactive study guide generator with key concepts, prerequisite review topics, active-recall flashcards, and self-assessment questions (conceptual, multiple-choice, short-answer).
- **`docopulse drill <doc>`** — Interactive flashcard drill with self-grading (hit / miss / skip) and a color-coded final score panel — the study loop closes, right in the terminal.
- **`docopulse anki <doc>`** — Export flashcards and quiz questions as an **Anki-importable deck** (TSV or CSV). In a terminal it shows a readable card table with import steps; use `--output <file>` to save the deck, or redirect/pipe it (`> deck.tsv`) to get the raw, import-ready file contents.
- **`docopulse export <doc>`** — Export a complete study guide as a Markdown README or JSON file.

### Research
- **`docopulse ask <doc> ["question"] --citations`** — Multi-turn or one-shot question answering with grounded document citations (section, title, page, excerpt). Each citation is **verified locally**: a built-in BM25 retriever ranks relevant passages into the prompt, then checks every returned excerpt against the section it cites, flagging it `✓ verified` or `⚠ not verified`.
- **`docopulse compare <doc1> <doc2>`** — Structurally and conceptually compare two documents, identifying shared concepts, unique topics, methodology differences, and technical conclusions.

### Integrate & Maintain
- **Standardized JSON output** — All major commands support `--format json` for automation and pipeline integration.
- **Response caching** — Local content-addressed caching prevents redundant LLM calls. Pass `--no-cache` to force a fresh run.
- **`docopulse doctor`** — One-shot diagnostics: checks config, API key, cache, PDF parser, and gateway connectivity, with matching exit codes for scripts.
- **`docopulse cache`** — Inspect or wipe the local response cache.

---

## Installation

**Requirements:** Python 3.12+

```bash
# Install from source
pip install -e .

# Install with development dependencies (testing, linting)
pip install -e ".[dev]"
```

> **PDF support** is included by default via `pypdf`. No extra install is needed.

---

## Configuration

DocoPulse connects to an **IBM ICA Gateway** endpoint. Run `docopulse init` once to configure it interactively, or set environment variables directly:

| Variable | Purpose |
|----------|---------|
| `DOCOPULSE_ENDPOINT_URL` | IBM ICA Gateway base URL |
| `DOCOPULSE_API_KEY` | Developer API key (optional for keyless gateways) |
| `DOCOPULSE_NAMESPACE` | Gateway namespace (`chat-models`, `assistants`, `agents`, `digital-workforce`) |
| `DOCOPULSE_MODEL_ID` | Model or assistant ID to use |
| `DOCOPULSE_CACHE_DIR` | Override the default cache directory (`~/.docopulse/cache`) |
| `DOCOPULSE_CONFIG_PATH` | Override the config file location (default `~/.docopulse/config.json`) |

Configuration is saved to `~/.docopulse/config.json`. Environment variables take precedence over the config file. Run `docopulse doctor` at any time to verify your setup.

The legacy aliases `ICA_ENDPOINT_URL`, `ICA_API_KEY`, `ICA_NAMESPACE`, and `ICA_MODEL_ID` are also accepted; each `DOCOPULSE_*` variable takes precedence over its `ICA_*` counterpart.

---

## Quickstart & CLI Reference

### 1. Initialize Gateway Connection
```bash
docopulse init
```
Interactive setup — enter your endpoint, optional API key, namespace, and model ID. Verifies gateway connectivity and confirms the selected model responds to a test call before saving, so a listed-but-unusable model is caught up front. If the gateway's model list can't be fetched, the reason is reported instead of silently showing nothing.

---

### 2. Understand Documents
```bash
# Full document analysis with executive summary
docopulse analyze paper.pdf

# Raw model response, printed as-is instead of the formatted Markdown panel
docopulse analyze paper.pdf --raw

# Structured concept index (sorted by importance)
docopulse concepts paper.pdf
docopulse concepts paper.pdf --name "attention"
docopulse concepts paper.pdf --format json

# Prerequisite table — importance, difficulty, dependencies, relevant sections
docopulse prerequisites paper.pdf
docopulse prerequisites paper.pdf --format json

# Alphabetical glossary & notation index (supports --term and --category filters)
docopulse glossary paper.pdf
docopulse glossary paper.pdf --category acronym
docopulse glossary paper.pdf --term "SGD"
docopulse glossary paper.pdf --format json

# Mathematical equations with variable index and explanations
docopulse equations paper.pdf
docopulse equations paper.pdf --format json
```

---

### 3. Navigate & Map
```bash
# Focused in-depth analysis of a specific section
docopulse section paper.pdf --id 2

# Extract external references, papers, repos, and URLs
docopulse sources guide.md

# Unified document map (tree view, JSON, or Mermaid diagram)
docopulse map paper.pdf
docopulse map paper.pdf --format json
docopulse map paper.pdf --format mermaid
```

---

### 4. Learn & Study
```bash
# Study guide with key concepts, flashcards, and quiz questions
docopulse study paper.pdf --questions 5
docopulse study paper.pdf --format json

# Interactive flashcard drill with self-grading and score summary
docopulse drill paper.pdf
docopulse drill paper.pdf --questions 10

# Export a complete study guide as Markdown
docopulse export paper.pdf --format md --output study_notes.md

# Export an Anki-importable flashcard deck (TSV or CSV)
docopulse anki paper.pdf                         # preview the cards in a table (nothing is saved)
docopulse anki paper.pdf --output deck.tsv       # save the deck to a file
docopulse anki paper.pdf --format csv --output deck.csv
docopulse anki paper.pdf --no-questions > deck.tsv   # flashcards only; piped output is the raw deck
```

---

### 5. Research & Evidence
```bash
# One-shot question with grounded, locally-verified citations
docopulse ask paper.pdf "Why is the attention score scaled?" --citations

# Restrict Q&A to a single section
docopulse ask paper.pdf "What does this section claim?" --id 3

# Interactive multi-turn Q&A session (omit the question argument)
docopulse ask paper.pdf

# Compare two documents structurally and conceptually
docopulse compare attention_paper.pdf rnn_paper.pdf
docopulse compare attention_paper.pdf rnn_paper.pdf --format json
```

---

### 6. Maintain
```bash
# Diagnose config, cache, PDF parser, and gateway connectivity
docopulse doctor
docopulse doctor --no-network        # skip the network probe
docopulse doctor --format json       # machine-readable health report

# Inspect or clear the local response cache
docopulse cache
docopulse cache --clear
docopulse cache --format json
```

---

## Global Flags

```bash
# Print the installed version and exit (also `-v`)
docopulse --version

# Print full tracebacks for unexpected errors
docopulse --debug analyze paper.pdf

# Read an unsupported file type (e.g. .rst, .html) as plain text
docopulse --force-text analyze notes.rst
```

These flags go **before** the subcommand name.

> `--force-text` is an escape hatch, not a converter. It reads raw bytes as UTF-8 text, so it is not a substitute for OCR on scanned PDFs or HTML rendering.

---

## Exit Codes

DocoPulse distinguishes failure kinds so scripts can react programmatically instead of parsing prose.

| Code | Meaning | Examples |
|------|---------|----------|
| `0` | Success (warnings are non-fatal) | |
| `1` | Unexpected internal error | unhandled exception; use `--debug` for traceback |
| `2` | Configuration or usage problem | missing `endpoint_url`, invalid flag, unsupported `--format` |
| `3` | Gateway or network problem | timeouts, HTTP errors after retries, connection refused |
| `4` | Document problem | file missing, unsupported type, no extractable text, unknown section ID |
| `5` | Model returned nothing usable | valid response but no result could be extracted |

```bash
docopulse analyze missing.pdf --format json   # → {"error": ..., "hint": ...}
echo $?                                      # → 4
```

**Notes:**
- An **API key is optional.** Keyless gateways work fine; a missing key only prints a note, never changes the exit code.
- Warnings never change the exit code. A truncated or unparseable response still exits `0` but reports so in `warnings`; with `--format json` warnings are part of the payload.
- `docopulse doctor` mirrors these codes so scripts can react to a failed health check (exit `2` for configuration, exit `3` for gateway).
- JSON output is written raw to stdout — never wrapped or truncated for terminal width — so it stays pipe-safe for `jq` and other tools. Output is always UTF-8.

---

## Transport Tuning

| Variable | Default | Purpose |
|----------|---------|---------|
| `DOCOPULSE_TIMEOUT` | `120` | Per-request timeout in seconds |
| `DOCOPULSE_MAX_RETRIES` | `3` | Total attempts for retryable failures |
| `DOCOPULSE_RETRY_BACKOFF` | `0.8` | Base seconds for exponential backoff with jitter |

Retryable failures: connection errors, timeouts, HTTP `429`, and HTTP `5xx`. A server-provided `Retry-After` header overrides the computed backoff. Invalid values fall back to defaults silently.

---

## Large Documents

DocoPulse is designed to analyze **whole documents**, not just the first ~16 000 characters.

- Documents under ~16 000 characters are analyzed directly.
- Larger documents are split into overlapping semantic chunks, condensed via LLM map-reduce summarization, and merged into a unified context covering the entire document.
- Safety cap: up to 20 chunks (~240 000 characters) are processed, with an explicit warning if content is truncated rather than a silent cutoff.

---

## Grounded Citations with Local Verification

`docopulse ask --citations` answers from the document itself, not from model memory. The retrieval pipeline is **100% local** and dependency-free — a hand-rolled BM25 index over the document's sections (k1 = 1.5, b = 0.75):

1. Passages are built from the document sections (≈1 200-char chunks, 200-char overlap) and indexed with BM25.
2. Your question retrieves the top matches; those passages are injected into the prompt as grounding context.
3. The model answers with citations; each citation is checked by `verify_evidence()`, which confirms the excerpt appears in the cited section and scores how strongly that section matches the question.

Every citation is labelled `✓ verified` or `⚠ not verified` in the output. With `--format json` each citation carries `verified: bool` and `score: float`:

```json
{
  "answer": "Attention is scaled to keep dot-product magnitudes stable.",
  "evidence": [
    {
      "section": 2,
      "section_title": "Background",
      "page": 3,
      "excerpt": "we scale the dot products by 1/√dk...",
      "verified": true,
      "score": 0.87
    }
  ]
}
```

---

## Response Caching

Every LLM request is hashed and cached locally under `~/.docopulse/cache` (override with `DOCOPULSE_CACHE_DIR`). Re-running commands on unchanged documents is instant.

```bash
docopulse analyze paper.pdf --no-cache   # force a fresh LLM call
docopulse cache                          # show cache path, entry count, and total size
docopulse cache --clear                  # wipe all cached responses
docopulse cache --format json            # machine-readable cache report
```

---

## Architecture

DocoPulse follows clean architectural separation:

| Module | Responsibility |
|--------|---------------|
| `docopulse.models` | Typed Pydantic schemas for documents, concepts, prerequisites, equations, comparisons, and study guides |
| `docopulse.parsers` | Modular parsers for PDF, Markdown, and TXT files; normalizes all formats into a unified document structure |
| `docopulse.analyzers` | Parses, validates, and structures raw LLM output into typed domain objects |
| `docopulse.renderers` | Rich terminal UI (colored panels, Unicode math), JSON serialization, and Mermaid diagram generation |
| `docopulse.retrieval` | Dependency-free BM25 passage retrieval and citation verification for `ask --citations` |
| `docopulse.mathbox` | Extracts and prettifies inline/display math into Unicode for readable terminal output |
| `docopulse.longdoc` | Chunked map-reduce preparation for large documents, with explicit truncation feedback |
| `docopulse.llm` & `docopulse.cache` | IBM ICA Gateway client with retry logic, response caching, and health verification |
| `docopulse.errors` | Typed exception hierarchy mapping each failure kind to a documented exit code with recovery hints |
| `docopulse.config` | Validated configuration with redacted key display and transport defaults |

---

## Contributing & Development

```bash
# Clone and install with dev dependencies
git clone <repo-url>
cd DocPulse-AI
pip install -e ".[dev]"

# Run the test suite
pytest

# Run the linter
ruff check src/ tests/

# Auto-fix lint issues
ruff check --fix src/ tests/
```

Tests live in `tests/` and cover CLI commands, renderers, parsers, caching, retrieval, and LLM response parsing. All tests use mocked LLM clients — no real gateway connection is required.

---

## License

MIT — see [LICENSE](LICENSE) for details.
