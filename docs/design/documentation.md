# Documentation: principles, README, and CHANGELOG

Settled in the documentation redesign. Applies to every file in `docs/`, to
`README.md`, `CHANGELOG.md`, and to release records in `plans/releases/`. The
rules come from what went wrong between 0.1.0 and 0.7.0:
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
| What a release changed, why, internals, tests, and migration detail | `plans/releases/<version>.md` |
| User-visible release summary and breaking-change and limit headlines | `CHANGELOG.md` |
| Naming, layout, and other settled decisions | `docs/design/` |

The release record is authoritative for every fact it contains. If the record
and the CHANGELOG disagree, fix the record first, then bring the CHANGELOG in
line. A CHANGELOG that is more current than the record is a bug in the record.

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
   refactoring names stay in code comments and release records, not in the
   CHANGELOG.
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
11. **Documentation.** A link to `docs/index.md` and `CHANGELOG.md`. The index
    owns the links to the reference pages, design notes, and release history.

Rules for the README:

- One layout tree, at the top level only. Subdirectories are not drawn in the
  README tree.
- Each section ends at a link to its reference page. No section restates a
  reference table in full.
- The Documentation section links the index, the changelog, and the current
  open release record. The index owns the list of individual pages and the
  archived release history.
- **No planned features.** Agents writing the README or `docs/` must not
  mention planned or future features. Forward-looking work belongs in
  `plans/features/` and `plans/releases/`.
- Each section can be read without the others.
- No `<details>` blocks. PyPI may not render them.

## CHANGELOG

The CHANGELOG is the user-facing release summary. The record in
`plans/releases/` holds the rationale, internals, tests, and full migration
detail. The CHANGELOG names the user-visible surface and links to the record.

### Layout

```markdown
# Changelog

Releases, newest first. Each entry summarises the user-visible changes. The
linked record is authoritative for the rationale, internals, tests, and full
migration detail. Pre-0.1 history is in
[`plans/legacy/legacy-changelog.md`](plans/legacy/legacy-changelog.md).

## 0.7.0

One line on what the release is about.

- **Bits-per-byte metric**: text runs log `{prefix}_bits_per_byte` for train and
  val.
- **UTF-8-aligned truncation**: `TextSequenceDatasetConfig.byte_align` accepts
  `off`, `left`, `right`, and `both`.

### Breaking changes

- A `TextSequenceDatasetConfig` with `byte_align` other than `off` and more than
  one `x` column raises.

### Known limits

- `byte_align` applies only to byte-encoded (`pl.Binary`) columns.

Record: [plans/releases/archive/0.7.0.md](plans/releases/archive/0.7.0.md)
```

### Rules

- **Newest first, released versions only.** The CHANGELOG has no `## Unreleased`
  section and does not track ongoing work. Add an entry only when a version is
  being cut, and include only the details that belong to that release.
- **One lead line.** One sentence after the version heading. It names the
  release's theme.
- **Bullets with bold titles.** The title is short, in sentence case, and ends
  with a colon. The summary is one or two sentences and ends with a period. It
  names the command, flag, config key, or class a user sees. Rationale, internal
  names, source paths, algorithm detail, and test inventory stay in the record.
- **Length budget.** One lead line and 3 to 7 bullets, at most 200 words before
  the breaking-change and known-limit subsections. A release that needs more is
  describing the record, not the summary.
- **One example per release.** A single paste-ready command or config snippet is
  optional, and only for the release's primary new surface. No `<details>`
  blocks. Everything else links to its reference page.
- **Examples are real.** Flags come from `neurogen <app> --help` and
  `docs/apps.md`. A config key appears as the TOML or Python the user writes. Do
  not show a config field as a flag.
- **Docs bullet.** Documentation changes go in a **Documentation** bullet, with
  the new pages listed and every correction named in one or two sentences. A
  reader on an older release has no other way to learn that a page now says
  something different. Fuller detail stays in the record.
- **Breaking changes and known limits.** Each release that has them gets a
  `### Breaking changes` and a `### Known limits` subsection after its bullets.
  Each item is one line naming the user-visible consequence; migration detail
  stays in the record. Every breaking change and known limit in the record must
  have a corresponding line here. A release with none of either omits both
  headings.
- **Record link.** Each released entry ends with a link to
  `plans/releases/archive/<version>.md`.
- **The record wins.** If the CHANGELOG and the record disagree, fix the record
  first, then update the summary.

### Release records

- Every release has a record. A pending versioned record lives at
  `plans/releases/<version>.md`. A released record lives at
  `plans/releases/archive/<version>.md`. The archive path is the only
  release-state marker: do not add a status line or rename a heading at the cut.
- An unversioned file in `plans/releases/` is a feature plan, not a release
  record. Feature plans do not move to `archive/` when a release ships.
- A record uses neutral headings from the start: `Release record for vX.Y.Z`,
  `## Changes`, `## Tests`, `## Breaking changes`, `## Known limits`, and
  `## Release mechanics`. Do not use `Planned` or `Shipped` in a heading, and do
  not carry a `Status:` line. Archived records written before this rule keep
  their headings; apply the neutral form to new and pending records.
- A record states the window, from the previous tag to the release commit. Each
  change gives what changed, why, the user impact, and the internals. Full
  command and config examples, rationale, private helper names, test inventory,
  and migration detail belong here.
- Before archiving, reconcile the record with the shipped code. The archive move
  is not a substitute for correcting facts that changed during implementation.
- At the cut, move the record to `archive/`, update the CHANGELOG link, point
  the README current-release link at the next open record in `plans/releases/`,
  update the index's open-record link to `plans/releases/<next-version>.md`,
  update its latest-archive link to `plans/releases/archive/<version>.md`, and
  check that every breaking change and known limit in the record has a
  CHANGELOG line.
- The CHANGELOG summarises the record. The record keeps the rationale. Do not
  copy the record into the CHANGELOG.

## Commits

- One commit per doc file. The scope names the file: `docs(readme)`,
  `docs(changelog)`, `docs(design)`.
- The body says what changed and why. Name the rule from this file that drove
  the change when one applies.
- Doc commits do not change code, and code commits do not rewrite docs beyond
  the lines the change makes wrong.
