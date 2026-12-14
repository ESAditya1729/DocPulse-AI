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
  <a href="https://esaditya1729.github.io/DocoPulse-AI/"><strong>Website &amp; release notes</strong></a>
</p>

`docopulse` is a CLI for structured document intelligence, learning, and research. Rather than just producing a free-form summary, DocoPulse breaks documents into **sections**, **concepts**, **prerequisites**, **equations**, **references**, and **grounded evidence**. It uses the **IBM ICA Gateway** or a hosted or local backend that implements **OpenAI-compatible Chat Completions**.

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
- **`docopulse doctor`** — Checks config, API key presence, cache, PDF parser, and model discovery without sending a generation request. Reports diagnostic exit codes for scripts.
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

Run `docopulse init` to choose and configure a backend, or select one with `docopulse init --provider ica` or `docopulse init --provider openai-compatible`.

| Provider | What to enter as `endpoint_url` |
|----------|---------------------------------|
| `ica` | The IBM ICA Gateway root. DocoPulse appends `/<namespace>/chat/completions` for generation. Existing configs without a `provider` field still use ICA. |
| `openai-compatible` | The **complete API base**, including `/v1` or another path if required (e.g. `https://api.example.com/v1`). DocoPulse appends `/chat/completions` for generation and `/models` for discovery. Do not include either route or add a namespace; `namespace` is ignored. |

Configuration is saved to `~/.docopulse/config.json` unless `DOCOPULSE_CONFIG_PATH` is set. `DOCOPULSE_*` environment variables override settings in that file. For ICA only, `ICA_ENDPOINT_URL`, `ICA_API_KEY`, `ICA_NAMESPACE`, and `ICA_MODEL_ID` are accepted as legacy aliases; the corresponding `DOCOPULSE_*` variable takes precedence.

When you switch providers with `init`, it resets the endpoint, key, and model prompt defaults so it doesn't automatically reuse credentials from the previous backend. Changing the endpoint within the same provider also clears the API-key prompt default; re-enter a key for the new destination. Changing `DOCOPULSE_PROVIDER` to a different provider than the saved one also discards the saved connection and model settings before applying environment overrides; supply the new endpoint and model explicitly. `ICA_*` variables never supply credentials to the compatible adapter. Environment overrides still apply after setup, so check that they belong to the intended backend. DocoPulse doesn't fall back to another provider if a request fails.

| Variable | Purpose |
|----------|---------|
| `DOCOPULSE_PROVIDER` | `ica` (default) or `openai-compatible` |
| `DOCOPULSE_ENDPOINT_URL` | ICA Gateway root or complete OpenAI-compatible API base, as described above |
| `DOCOPULSE_API_KEY` | Bearer API key, optional if the backend allows unauthenticated requests |
| `DOCOPULSE_NAMESPACE` | ICA only: `chat-models`, `assistants`, `agents`, or `digital-workforce` |
| `DOCOPULSE_MODEL_ID` | Model or assistant ID available on the selected backend |
| `DOCOPULSE_TOKEN_PARAMETER` | Request field for the generation token limit: `max_tokens` (default) or `max_completion_tokens`. Also configurable as `token_parameter` in JSON. |
| `DOCOPULSE_CACHE_DIR` | Override the default cache directory (`~/.docopulse/cache`) |
| `DOCOPULSE_CONFIG_PATH` | Override the config file location (default `~/.docopulse/config.json`) |

In the JSON config, set `"temperature": null` to omit the request field for strict or reasoning models. This is the default for new OpenAI-compatible configurations; any non-null value is sent. ICA defaults to `0.2` and retains its legacy behavior of omitting the field when it is `0.2`.

### OpenAI-compatible examples

Replace the example API base and `<model-id>` with values from your server's documentation. These examples configure the current shell without running `init` or saving the key. Use HTTPS for hosted connections; a trusted local server can use keyless HTTP.

**Hosted backend (Bash)**

```bash
export DOCOPULSE_PROVIDER=openai-compatible
export DOCOPULSE_ENDPOINT_URL='https://api.example.com/v1'
export DOCOPULSE_MODEL_ID='<model-id>'
read -rsp 'API key: ' DOCOPULSE_API_KEY; printf '\n'
export DOCOPULSE_API_KEY
docopulse doctor
```

**Hosted backend (PowerShell)**

```powershell
$env:DOCOPULSE_PROVIDER = 'openai-compatible'
$env:DOCOPULSE_ENDPOINT_URL = 'https://api.example.com/v1'
$env:DOCOPULSE_MODEL_ID = '<model-id>'
$env:DOCOPULSE_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'API key' -AsSecureString)).Password
docopulse doctor
```

**Keyless local backend (Bash)**

```bash
export DOCOPULSE_PROVIDER=openai-compatible
export DOCOPULSE_ENDPOINT_URL='http://127.0.0.1:8000/v1'
export DOCOPULSE_MODEL_ID='<model-id>'
export DOCOPULSE_CONFIG_PATH="$HOME/.docopulse/local-config.json"
unset DOCOPULSE_API_KEY
docopulse doctor
```

**Keyless local backend (PowerShell)**

```powershell
$env:DOCOPULSE_PROVIDER = 'openai-compatible'
$env:DOCOPULSE_ENDPOINT_URL = 'http://127.0.0.1:8000/v1'
$env:DOCOPULSE_MODEL_ID = '<model-id>'
$env:DOCOPULSE_CONFIG_PATH = Join-Path $HOME '.docopulse/local-config.json'
Remove-Item Env:DOCOPULSE_API_KEY -ErrorAction SilentlyContinue
docopulse doctor
```

Use an unused or keyless config file for the local examples so a key saved in your usual config isn't sent to the local server. Alternatively, set `DOCOPULSE_API_KEY` to an empty value to override a saved key (Bash: `export DOCOPULSE_API_KEY=''`). Use a fresh shell or clear the example's overrides when you switch setups.

### Backend FAQ

**Does every OpenAI-compatible service work?** No. The API must implement Chat Completions with the request fields and response format DocoPulse uses. Check the server and model's accepted parameters and your account's access. Document text and prompts are sent to the configured backend; local citation verification does not make hosted generation local.

**What if model discovery isn't supported?** Discovery only uses GET requests. `docopulse doctor` reports when it cannot discover models; that doesn't by itself establish whether generation works. Enter a known model ID in `docopulse init` and opt into the test prompt to check generation.

**Can I use OpenCode?** For OpenCode's hosted gateway, use `openai-compatible` with the OpenAI Chat Completions API base documented in [OpenCode Zen](https://opencode.ai/docs/zen/) (currently `https://opencode.ai/inference/openai/v1`) and a Bearer API key. Verify the current base, model ID, and access rules in the official docs. External clients can use eligible paid or Go models; the free tier is restricted to OpenCode. The `opencode serve` agent server is not supported: it doesn't expose this Chat Completions interface.

---

## Quickstart & CLI Reference

### 1. Configure a backend
```bash
docopulse init
# Or select a provider up front:
docopulse init --provider openai-compatible
```

Choose a provider and enter its endpoint, optional API key, model ID, and (for ICA only) namespace. If model discovery fails, setup reports why and lets you enter a model ID manually. Setup saves your configuration, including any key you enter, before offering a test prompt. API keys are stored as plaintext in the JSON file; file permissions are restricted where supported, but this is not encrypted credential storage. Use environment variables instead if you do not want to persist the key. The test prompt can incur charges and is sent only if you confirm. Use `docopulse init --skip-check` to skip the generation probe.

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
# Diagnose config, cache, PDF parser, and backend discovery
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
- An **API key is optional** when the backend permits unauthenticated requests. A missing key isn't a local configuration error, but the backend can still reject the request.
- Warnings never change the exit code. A truncated or unparseable response still exits `0` but reports so in `warnings`; with `--format json` warnings are part of the payload.
- `docopulse doctor` uses the same exit codes for configuration and network errors. A successful discovery check does not verify generation.
- JSON output is written raw to stdout — never wrapped or truncated for terminal width — so it stays pipe-safe for `jq` and other tools. Output is always UTF-8.

---

## Transport Tuning

| Variable | Default | Purpose |
|----------|---------|---------|
| `DOCOPULSE_TIMEOUT` | `120` | Per-request timeout in seconds |
| `DOCOPULSE_MAX_RETRIES` | `3` | Retries after the first attempt (`max_retries + 1` total attempts) |
| `DOCOPULSE_RETRY_BACKOFF` | `0.8` | Base seconds for exponential backoff with jitter |

Retryable failures: connection errors, timeouts, and HTTP `429`, `500`, `502`, `503`, and `504`. A server-provided `Retry-After` header overrides the computed backoff. Invalid transport environment values are ignored.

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
| `docopulse.llm` & `docopulse.cache` | HTTP client for ICA or OpenAI-compatible Chat Completions with model discovery, retry logic, and local response caching |
| `docopulse.errors` | Typed exception hierarchy mapping each failure kind to a documented exit code with recovery hints |
| `docopulse.config` | Provider selection and validated settings with redacted key display and transport defaults |

Both backends use the existing HTTP client; no new dependencies are required.

---

## Contributing & Development

```bash
# Clone and install with dev dependencies
git clone https://github.com/ESAditya1729/DocoPulse-AI.git
cd DocoPulse-AI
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
