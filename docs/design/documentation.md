# Documentation: principles, README, and CHANGELOG

Settled in the documentation redesign. Applies to every file in `docs/`, to
`README.md`, `CHANGELOG.md`, `ROADMAP.md`, and to release records in
`plans/releases/`. The rules come from what went wrong between 0.1.0 and 0.7.0:
dangling anchors, documentation for removed features, stale class names, pages
that covered two readers at once, and a changelog that read as one paragraph
per release.

## Who reads what

- **Users** install, run a command, and look up a flag or key. They read the
  README and the reference pages in `docs/`.
- **Operators** deploy to Modal and read the runtime and MLflow pages.
- **Contributors** check why a decision was made. They read `docs/design/`
  and the release records.

A page serves one of these readers. When a page starts to serve two, split it.

## One home per fact

Each fact has one owner. Other pages link to it and do not restate it.

| Fact | Owner |
|---|---|
| CLI flags, defaults, and app behaviour | `docs/apps.md` |
| The experiment module contract | `docs/experiments.md` |
| Data sources, datasets, embedders, and preprocess ops | `docs/data-pipeline.md` |
| Training, numerics, NaN diagnostics, and resume | `docs/training.md` |
| Early stopping | `docs/early-stopping.md` |
| Modal execution | `docs/modal-runtime.md` |
| What a release changed and why | `plans/releases/<version>.md` |
| Release summaries | `CHANGELOG.md` |
| Naming, layout, and other settled decisions | `docs/design/` |

The README is an entry point. It gives the shortest path to a first run and
links to the owner of each detail.

## Writing rules

1. **Describe what ships.** When a change removes a feature, delete its docs in
   the same commit. A page that documents a dropped class or flag is a bug.
2. **Name the concrete thing.** Use a command, a flag, a config key, a number, or
   a file path. If a sentence cannot become one of these, cut it. "The database
   stays close at hand" is not a fact. "`tracking_uri` takes a SQLite path or an
   HTTP URL" is.
3. **Show the command.** Every behaviour a user runs gets a paste-ready command.
   Check each flag against `neurogen <app> --help` before it goes in.
4. **Tabulate enumerations.** Modes, defaults, keys, and error messages go in
   tables. Reasoning stays in prose.
5. **Keep one topic per section.** A section that needs two headings is two
   sections. A page that needs two audiences is two pages.
6. **Use the name a user types.** User docs use flags, config keys, and the
   classes a user imports. Internal labels such as private helpers or
   refactoring names stay in code comments and release records.
7. **Put source paths on code lines.** Name the module under the heading in a
   `Code:` line. Do not weave paths into prose.
8. **Link once, then link.** Use relative links inside `docs/`. Use absolute
   links in `README.md`, because PyPI renders it on its own. When a heading
   moves, search for the anchors that pointed at it. Commit 76bc0de repaired
   README anchors that a restructure had left stale.
9. **Use sentence case.** Headings and bullet titles do not use title case.
10. **Write plainly.** Use active voice and short sentences. Prefer "use" to
    "utilise" and "if" to "in the event that". Cut filler and hedging.
11. **Avoid dashes as punctuation.** No em dashes, en dashes, or parentheses
    as asides. Use a period or a comma. A colon is fine before a list or an
    example, not mid-sentence.
12. **Troubleshooting is a table.** Each row gives the message, the cause, and
    the fix.
13. **Run an unslop pass before merging.** Check the diff against the patterns
    in the `unslop` skill, then read the page once aloud.

## Design docs

`docs/design/` holds settled decisions. Each file:

- opens with what it settles and which code it governs,
- states the rules, not the history,
- is listed in `docs/index.md`.

Name a design doc for its topic. This file is `documentation.md`. A broader
name such as `docs.md` would not say which decisions it holds.

## README

The README is the first page a user reads. It covers what the tool does, how
to install it, a first run, and where to look next. Its sections, in order:

1. **Title and summary.** One paragraph. Say what the tool does, what goes in,
   and what comes out. Name one concrete example.
2. **Install.** The install commands, with the PyTorch extra.
3. **Quick start.** Three commands and one sentence per command.
4. **Projects.** The top-level layout tree, the marker files, and project
   discovery. Each subdirectory is described under the section that uses it.
5. **Experiments.** The `-e` forms as a table, and the minimum contract with a
   link to `docs/experiments.md`.
6. **Writing components.** Where models, datasets, strategies, and tokenisers
   live. The builtin components, as a table.
7. **Machine settings.** A table of keys, with meanings and defaults.
8. **CLI apps.** A table of apps and one line each. Link to `docs/apps.md`.
9. **Sweeps.** The location of `tune.py`, a `SWEEPS` example, and the dry-run
   command.
10. **Deploy to Modal.** The install and deploy commands, what a train job
    prints, how to wait for it, and the current limits.
11. **Documentation.** Links to the reference pages, the roadmap, the changelog,
    and the current release record.

Rules for the README:

- One layout tree, at the top level only. Subdirectories are not drawn in the
  README tree.
- Each section ends at a link to its reference page. No section restates a
  reference table in full.
- Each section can be read without the others.
- No `<details>` blocks. PyPI may not render them.

## CHANGELOG

The CHANGELOG is the release summary. The release record in
`plans/releases/` holds the full rationale.

### Layout

```markdown
# Changelog

Releases, newest first. Pre-0.1 history is in
[`plans/legacy/legacy-changelog.md`](plans/legacy/legacy-changelog.md).

## 0.7.0

One line on what the release is about.

- **Bits-per-byte metric**: text runs log `{prefix}_bits_per_byte` for train and
  val.
  <details>
  <summary>Details</summary>

  The rationale, the flags or config keys with examples, and the internal names
  a contributor needs.

  ```python
  TextSequenceDatasetConfig(byte_align="both")
  ```

  </details>

Record: [plans/releases/archive/0.7.0.md](plans/releases/archive/0.7.0.md)
```

### Rules

- **Newest first.** Unreleased work goes in an `## Unreleased` section at the top
  and is renamed when the release is cut.
- **One lead line.** One sentence after the version heading. It names the
  release's theme.
- **Bullets with bold titles.** The title is short, in sentence case, and ends
  with a colon. The summary is one sentence and ends with a period.
- **Collapsed details.** Each bullet's detail sits in a `<details>` block. The
  summary text is `Details`. The block holds the rationale, the flags and keys
  with examples, and internal names.
- **Examples are real.** Flags come from `neurogen <app> --help` and
  `docs/apps.md`. A config key appears as the TOML or Python the user writes. Do
  not show a config field as a flag.
- **Docs bullet.** Documentation changes go in a **Documentation** bullet, with
  the new pages listed and every correction named. A reader on an older release
  has no other way to learn that a page now says something different.
- **Breaking changes and known limits.** Each release that has them gets a
  `### Breaking changes` and a `### Known limits` subsection after its bullets,
  as plain bullets with no details block. Take them from the release record. A
  release with none of either omits both headings.
- **Record link.** Each release ends with a link to its record in
  `plans/releases/` or `plans/releases/archive/`.
- **Markdown spacing.** Leave a blank line after `<details>` and after
  `</summary>`, so the block renders inside the list item.

### Release records

- Every release has a record in `plans/releases/`. When a release ships without
  a versioned plan, write a "what shipped" record. It states the window, from the
  previous tag to the release commit.
- When the next release is cut, move the previous pending record to
  `plans/releases/archive/` and update the README link.
- The CHANGELOG summarises the record. The record keeps the rationale. Do not
  copy the record into the CHANGELOG.

## Commits

- One commit per doc file. The scope names the file: `docs(readme)`,
  `docs(changelog)`, `docs(design)`.
- The body says what changed and why. Name the rule from this file that drove
  the change when one applies.
- Doc commits do not change code, and code commits do not rewrite docs beyond
  the lines the change makes wrong.
