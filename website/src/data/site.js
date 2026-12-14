// Add new entries at the TOP. The "What's new" section on the site renders this list in order.
export const updates = [
  {
    date: '2026-12-14',
    title: 'Choose ICA or an OpenAI-compatible backend',
    body: 'Connect to IBM ICA or a hosted or local Chat Completions API. Existing ICA configs still work without changes. `docopulse init` lets you choose a backend and opt into a generation test; `docopulse doctor` checks model discovery without generating text.',
  },
  {
    date: '2026-12-02',
    title: 'Renamed to DocoPulse',
    body: 'The project is now DocoPulse. The CLI command is `docopulse`, the Python package is `docopulse`, environment variables use the `DOCOPULSE_*` prefix and local config and cache live in `~/.docopulse/`. Re-run `docopulse init` to recreate your config.',
  },
  {
    date: '2026-12-01',
    title: 'Concurrent map-reduce, token streaming & glossary command',
    body: 'Large document map-reduce is now processed concurrently via thread-pool chunking for up to 4x faster execution. Real-time token streaming and the new `docopulse glossary` command for alphabetical term, acronym, and notation extraction have also been added.',
  },
  {
    date: '2026-11-01',
    title: 'Tabular prerequisites view',
    body: '`docopulse prerequisites` now renders one compact table (importance, difficulty, needed-for, sections, dependencies) instead of a box per item. The data returned is unchanged, and `--format json` is unaffected.',
  },
  {
    date: '2026-10-11',
    title: 'Doctor and connectivity fixes',
    body: '`docopulse doctor` diagnostics and gateway connectivity handling were fixed.',
  },
  {
    date: '2026-10-08',
    title: 'New commands',
    body: 'Added more commands for navigating, learning and researching documents, including `ask --citations` with locally verified evidence.',
  },
];

export const featureGroups = [
  {
    name: 'Understand',
    items: [
      ['docopulse analyze <doc>', 'Executive summary, core themes, prerequisite overview and key implications.'],
      ['docopulse concepts <doc>', 'Structured concept index with importance, sections and related concepts.'],
      ['docopulse prerequisites <doc>', 'Foundational knowledge with difficulty, dependencies and relevant sections.'],
      ['docopulse glossary <doc>', 'Alphabetical glossary and notation index with category badges and section references.'],
      ['docopulse equations <doc>', 'Equations explained with variable definitions and usage.'],
    ],
  },
  {
    name: 'Navigate',
    items: [
      ['docopulse section <doc> --id <sec>', 'Focused deep-dive on one section.'],
      ['docopulse sources <doc>', 'Cited papers, repositories, datasets and URLs.'],
      ['docopulse map <doc>', 'Unified map of sections, concepts, prerequisites and equations. Tree, JSON or Mermaid.'],
    ],
  },
  {
    name: 'Learn',
    items: [
      ['docopulse study <doc>', 'Study guide with flashcards and self-assessment questions.'],
      ['docopulse drill <doc>', 'Interactive flashcard drill with a score summary.'],
      ['docopulse anki <doc>', 'Export an Anki-importable deck (TSV or CSV).'],
      ['docopulse export <doc>', 'Full study guide as Markdown or JSON.'],
    ],
  },
  {
    name: 'Research',
    items: [
      ['docopulse ask <doc> "question" --citations', 'Grounded Q&A with locally verified citations.'],
      ['docopulse compare <doc1> <doc2>', 'Shared concepts, unique topics and methodology differences.'],
    ],
  },
  {
    name: 'Maintain',
    items: [
      ['docopulse init', 'Choose ICA or an OpenAI-compatible backend, with an optional generation test.'],
      ['docopulse doctor', 'Check config, API key presence, cache, PDF parser and model discovery without generating text.'],
      ['docopulse cache', 'Inspect or clear the local response cache.'],
    ],
  },
];
