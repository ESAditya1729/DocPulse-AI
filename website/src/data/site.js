// Add new entries at the TOP. The "What's new" section on the site renders this list in order.
export const updates = [
  {
    date: '2026-11-01',
    title: 'Tabular prerequisites view',
    body: '`docpulse prerequisites` now renders one compact table (importance, difficulty, needed-for, sections, dependencies) instead of a box per item. The data returned is unchanged, and `--format json` is unaffected.',
  },
  {
    date: '2026-10-11',
    title: 'Doctor and connectivity fixes',
    body: '`docpulse doctor` diagnostics and gateway connectivity handling were fixed.',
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
      ['docpulse analyze <doc>', 'Executive summary, core themes, prerequisite overview and key implications.'],
      ['docpulse concepts <doc>', 'Structured concept index with importance, sections and related concepts.'],
      ['docpulse prerequisites <doc>', 'Foundational knowledge with difficulty, dependencies and relevant sections.'],
      ['docpulse equations <doc>', 'Equations explained with variable definitions and usage.'],
    ],
  },
  {
    name: 'Navigate',
    items: [
      ['docpulse section <doc> --id <sec>', 'Focused deep-dive on one section.'],
      ['docpulse sources <doc>', 'Cited papers, repositories, datasets and URLs.'],
      ['docpulse map <doc>', 'Unified map of sections, concepts, prerequisites and equations. Tree, JSON or Mermaid.'],
    ],
  },
  {
    name: 'Learn',
    items: [
      ['docpulse study <doc>', 'Study guide with flashcards and self-assessment questions.'],
      ['docpulse drill <doc>', 'Interactive flashcard drill with a score summary.'],
      ['docpulse anki <doc>', 'Export an Anki-importable deck (TSV or CSV).'],
      ['docpulse export <doc>', 'Full study guide as Markdown or JSON.'],
    ],
  },
  {
    name: 'Research',
    items: [
      ['docpulse ask <doc> "question" --citations', 'Grounded Q&A with locally verified citations.'],
      ['docpulse compare <doc1> <doc2>', 'Shared concepts, unique topics and methodology differences.'],
    ],
  },
  {
    name: 'Maintain',
    items: [
      ['docpulse init', 'Interactive gateway setup with a live model check.'],
      ['docpulse doctor', 'Diagnose config, API key, cache, PDF parser and connectivity.'],
      ['docpulse cache', 'Inspect or clear the local response cache.'],
    ],
  },
];
