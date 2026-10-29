# Atladyne Documentation Standard

Document: ATL-DOC-001  
Revision: 0.1  
Date: 2026-10-16  
Status: Draft  
Owner role: Product owner  
Applies to: All Atladyne documentation and citations

## 1. Purpose

This standard applies to new and revised Atladyne documentation.
It also applies to user instructions, interface messages, and citations.
Earlier documents remain historical drafts until a language review occurs.

The short name is ADS.
The product owner controls this standard.
Contributors must follow its requirements or record an approved exception.
Compliance with ADS does not establish compliance with ASD-STE100.

The requested reference is ASD-STE100, Simplified Technical English.
These documents use an approximate form of that standard.
They do not claim full compliance.
The complete approved vocabulary has not been checked.

## 2. Writing rules

1. Use short sentences with complete grammar.
2. Keep descriptive sentences within 25 words.
3. Keep instruction sentences within 20 words.
4. Put one instruction in each sentence.
5. Use a direct command for an instruction.
6. Keep each paragraph on one topic.
7. Use no more than six sentences in a paragraph.
8. Prefer active voice.
9. Use the same term for the same thing.
10. Explain a technical term before its first necessary use.
11. Use American English spelling.
12. Keep interface labels identical to the displayed text.
13. Cite each fact from an outside source with a citation key (Section 6).

Tables, code blocks, citation keys, and BibTeX entries do not need to follow the sentence rules.
They must keep their exact form.

These local rules summarize selected guidance from [ASD-STE100 Issue 9](https://www.asd-ste100.org/assets/files/ASD-STE100_ISSUE9.pdf).
The official standard includes further grammar and vocabulary requirements.

## 3. Requirement language

Use these words consistently in specifications:

| Word | Project meaning |
| --- | --- |
| must | A required result for the approved scope |
| must not | A prohibited result for the approved scope |
| should | A recommendation that permits a recorded alternative |
| can | A capability or possibility, not a requirement |
| proposed | A decision that needs owner approval |
| tested | A result with a recorded test and defined scope |

A draft requirement does not prove that a feature exists.
A test result must identify the software version and test conditions.
Marketing text must not turn a proposed target into a verified claim.

## 4. Document control

Each maintained specification needs an identifier, revision, date, and status.
Each maintained document must identify its owner role and applicable product version.
The author must distinguish approved decisions from proposals.
The revision record must identify material requirement changes.
The product owner approves changes to product scope.

Document states are Draft, Approved, Active, and Superseded.
Draft content needs review before it becomes a commitment.
Approved specifications define agreed requirements.
Active standards and procedures govern current work.
Superseded documents remain available for historical reference.

The author must increment the revision after a material change.
The revision history must identify the change and its approval state.
Links must identify document titles.
Renamed documents must retain a forwarding reference when earlier links depend on the old path.

Test records show which requirements the software meets.
User guides describe only available behavior for their named release.

## 5. Safety and data protection language

Place the consequence of a destructive action before the instruction.
Identify the affected disk, file, account, or deployment.
Do not describe an action as reversible without a tested reversal procedure.
Keep backup instructions separate from rollback instructions.

Example:

> Installation removes all data from the selected disk.
> Check the disk name and capacity before you select Install.

Use warnings for personal safety hazards.
Use cautions for possible data loss or equipment damage.
Use notes for additional information, not hidden instructions.

## 6. Citations

### 6.1 Rules

One key names one source.
Use the same key in code, Markdown, and LaTeX.
The master list is `refs.bib`.
Projects must not copy entries from the master list.

A citation must use a key that exists in `refs.bib`.
The author must add the entry before the first use of the key.
The author must not make up a key.

### 6.2 Make a key

Use lowercase letters and no spaces.
Allowed characters: `a-z 0-9 - .`

| Source | Rule | Example |
| --- | --- | --- |
| Paper, book | first author + year | `vaswani2017` |
| Dataset | name + release year | `squad2016` |
| Code library | name + version | `numpy-1.26` |
| Code with no release | name + commit hash | `jlp7-a3f9c1e` |
| Web page, news | site + date | `reuters-2026-10-03` |
| Organization report | organization + year | `onr2025` |

Add a letter to keys that collide: `smith2020a`, `smith2020b`.

### 6.3 Add the source to refs.bib

```bibtex
@book{rieder2020,
  author    = {Rieder, Bernhard},
  title     = {Engines of Order},
  subtitle  = {A Mechanology of Algorithmic Techniques},
  publisher = {Amsterdam University Press},
  date      = {2020},
}

@online{vaswani2017,
  author     = {Vaswani, Ashish and others},
  title      = {Attention Is All You Need},
  date       = {2017-06-12},
  eprint     = {1706.03762},
  eprinttype = {arxiv},
}

@software{numpy-1.26,
  author  = {{NumPy Developers}},
  title   = {NumPy},
  version = {1.26.4},
  url     = {https://github.com/numpy/numpy},
  urldate = {2026-10-16},
}

@online{reuters-2026-10-03,
  author  = {{Reuters}},
  title   = {Headline here},
  date    = {2026-10-03},
  url     = {https://example.com},
  urldate = {2026-10-16},
}
```

Rules for entries:

- Web, news, and code entries must have `url` and `urldate`. The `urldate` is the date you checked the source.
- Code entries must have `version` or a commit hash. A bare repository URL changes over time.
- Use double braces for an organization as author: `{{Name}}`.
- Other entry types are `@article`, `@dataset`, and `@report`.

### 6.4 Cite in the text

| Place | Form | Example |
| --- | --- | --- |
| Code comment | `[key]` | `# Split follows [squad2016].` |
| Code comment, with locator | `[key:locator]` | `# See [vaswani2017:s3.2].` |
| Markdown (Pandoc) | `[@key]` or `[@key, locator]` | `[@vaswani2017, s3.2]` |
| LaTeX | `\cite{key}` or `\cite[locator]{key}` | `\cite[s3.2]{vaswani2017}` |

To cite several sources, use these forms:

- Code comment: `[a] [b]`
- Markdown: `[@a; @b]`
- LaTeX: `\cite{a,b}`

LaTeX prints `[vaswani2017, s3.2]` with a comma. The code form uses a colon. The key is the same.

A locator starts with a letter prefix: `p` page, `s` section, `t` table, `f` figure.
Examples: `p5`, `s3.2`, `t2`.

At the first use of a key in a file, the author can add the title once:

```python
# [vaswani2017] Attention Is All You Need
```

### 6.5 Build the LaTeX reference list

```latex
\documentclass{article}
\input{bibsetup}
\addbibresource{refs.bib}
...
\printbibliography[heading=none]
```

Build with `latexmk -pdf file.tex`. This command runs `biber` for you.
The reference list prints the key as the label:

> [vaswani2017] A. Vaswani et al. Attention Is All You Need. 2017-06-12. arXiv: 1706.03762.

For a formal paper, remove `\input{bibsetup}` and load `biblatex` with `style=ieee`.

### 6.6 Rules for LMs

Put this text in the prompt:

> Cite only with keys that exist in the `refs.bib` text below.
> Use the form `[key]` in comments and `[@key]` in Markdown.
> If a source has no key, write `[MISSING: description]`. Do not make up a key.

Paste only the entries that the task needs.

### 6.7 Find bad keys

Key pattern (`grep -oE`): `\[@?([a-z0-9.-]+)((:|, )[a-z][^]]*)?\]`

The pattern also matches text like `[i]` in code.
Compare only the keys that look like citations.

List the keys in `refs.bib`:

```sh
grep -oP '^@\w+\{\K[^,]+' refs.bib | sort -u
```

A key that appears in text but not in this list is a bad key.

## 7. Project glossary

These terms have the following meanings in Atladyne documents.
This glossary is not the ASD-STE100 approved dictionary.

| Term | Meaning |
| --- | --- |
| application | A program that the user uses for a task |
| backup | A separate copy of data that supports later restoration |
| citation key | A short name that identifies one source in `refs.bib` |
| interface | The controls and information through which a user operates software |
| locator | A page, section, table, or figure inside a source |
| master list | The `refs.bib` file that holds all source entries |
| recovery | An action that restores access to a usable system or data |
| release | A defined software version that the project makes available |
| source | A paper, book, dataset, code library, web page, or other work that a document cites |
| stable release | A release approved for the published support scope |
| support period | The published time during which the project maintains its defined support scope |
| update | A maintained software change within the supported release path |

Product names and exact software identifiers retain their official spelling.
Terms that belong to one product go in the glossary of that product.
Writers should add necessary technical terms to the applicable glossary before using alternative names.

## 8. Review procedure

1. Check the document status and target release.
2. Check each technical statement against its source or test record.
3. Check that each fact from an outside source has a citation key.
4. Check each citation key against `refs.bib`.
5. Separate requirements from implementation claims.
6. Check sentence length and paragraph structure.
7. Check terms against the project glossary.
8. Check instructions against the actual interface.
9. Check data-loss cautions before destructive steps.
10. Record any language exceptions.

Automated checks can find some writing defects.
They cannot prove technical accuracy or complete ASD-STE100 compliance.
Full compliance needs a separate review against the complete standard and dictionary.

## 9. Document set

- `refs.bib`: the master list of sources.
- `bibsetup.tex`: the LaTeX setup that prints citation keys as labels.

Add product documents to this list when they exist.

## 10. Review and exceptions

The author must check technical accuracy and language before requesting approval.
A reviewer must check instructions against the named software version before release.
The product owner can perform both roles during early development.
Release-critical procedures require a second person to execute them before stable release.

The review record must identify the document revision, reviewer, date, results, and unresolved exceptions.
The record must not contain passwords, signing keys, or private user data.

An exception must identify the affected text, reason, approver, and review date.
Exact interface labels, software names, commands, and diagnostic messages can require language exceptions.
An exception must not hide a data-loss consequence or weaken a product requirement.

Automated checks should cover local links, required metadata, sentence length, requirement identifiers, and citation keys.
The reviewer must examine tables and technical terms manually.
A successful automated check is not complete approval.

## 11. Adoption and maintenance

New documents must follow this standard immediately.
Changed sections of existing documents must follow this standard when revised.
The team must review all user-facing release documents before stable release.
Historical audits do not need a rewrite unless the project reuses them as current instructions.

The team must review this standard before each major release.
The review must consider recurring exceptions and user comprehension failures.
Changes to this standard must not silently change product requirements.

## Revision history

| Revision | Date | Change |
| --- | --- | --- |
| 0.1 | 2026-10-16 | Combined the Deuterium Linux Documentation Standard (DL-DOC-001 revision 1.1) and the Atladyne Citation Standard. Draft, not yet approved |
