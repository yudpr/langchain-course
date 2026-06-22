# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

A hands-on LangChain course — each script demonstrates one LangChain concept in isolation (LLM invocation, document loaders, etc.). Built for learning and easy to follow for beginners.

## Essential commands

```bash
uv run main.py                # Run LLM version-check and invocation demo
uv run document_loaders.py    # Run document loader demo (currently PDF)
uv add <package>              # Add a new dependency
uv sync                       # Sync dependencies after manual edits
```

## Environment setup

Copy `.env.example` if it exists (or create `.env`) with:

```
OPENAI_API_KEY=your_key
DEEPSEEK_API_KEY=your_key
```

## Architecture

- **`docs/`** — Sample files (PDF, etc.) used as input for document loaders.

## Commit conventions

- Follow **Conventional Commits** (`feat:`, `chore:`, `refactor:`, `fix:`, etc.)
- Commit messages must describe in detail:
  - **What was installed** — any new dependencies and their purpose
  - **What was added/changed** — new functions, files, or modifications
  - **What functions do** — what each new function demonstrates
  - **What functions use and why** — dependencies each function relies on, and the reasoning behind key parameters (e.g., `search_type="similarity"` for cosine semantic matching, `chunk_overlap=50` to prevent sentence cutoff at chunk boundaries)
  - **What they show** — what output the user should expect
- Keep commits small and digestible — one logical change per commit.
- Check recent commits (`git log --oneline -5`) before choosing the commit type. The right prefix depends on what's already in the history — a change that looks like a `fix:` in isolation might actually be part of an unlanded feature and should stay `feat:`, or a tweak that seems like a `feat:` might just be a `chore:`. Let the history guide the classification, not just the diff.

Example commit message:

```
feat: add LangSmith tracing setup demo

What was installed:
- langsmith>=0.8.18 — LangChain's tracing/observability platform for
  debugging, testing, and monitoring LLM chains

What was added:
- langsmith_setup.py — demonstrates basic LangSmith tracing integration

What functions do:
- demo_basic_tracing() — builds a prompt | llm | output_parser chain
  with @traceable(name="basic_chaining") so the full run appears as a
  named trace in the LangSmith dashboard

What functions use and why:
- ChatOpenAI(model="gpt-4o-mini", temperature=0) — small, fast,
  deterministic model suited for a minimal tracing demo
- ChatPromptTemplate.from_template() — simple single-variable template
  ("Explain {topic} in one sentence.") keeps the demo focused on
  tracing, not prompt engineering

What they show:
- The chain result printed to stdout, plus a pointer to check the
  LangSmith dashboard for the full trace (latency, token usage, prompt
  template, LLM response, and parser output per step)
```

## Pitfalls

- **Verify the problem shape before porting a pattern.** When you see a
  pattern work in one place, the instinct is to apply it to the next similar
  problem. Check two things first: (1) _what constraint_ does the pattern
  impose — does it reject, transform, defer, or accumulate? (2) _what
  constraint_ does the new context actually need? A rejection gate that
  makes sense for a single request (no side effects if denied) may silently
  degrade results in a batch pipeline (where the right lever is splitting,
  not skipping). The name looks the same — the failure mode isn't.

## Code style

- Verify imports actually exist before writing them (e.g., `ChatDeepSeek` not `ChatDeepseek`)
- Remove unused imports before committing
- Always use `with tempfile.TemporaryDirectory() as tmpdir:` for Chroma vector
  stores — pass `persist_directory=tmpdir` to `Chroma.from_documents()` so each
  run starts fresh (no duplicate documents) and the temp dir is auto-cleaned on exit.
  Never let Chroma write to its default persist directory.
