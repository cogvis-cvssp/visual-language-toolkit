# SLTK — Tech-Lead Handoff Review

*Perspective: can a competent new staff member be handed this codebase and become productive — read, extend, and maintain it — without constant hand-holding?*

Scope: structure, organization, extensibility, and best-practice craft. Correctness bugs are out of scope (covered by the separate audit in `AUDIT_*.md`). Evidence is drawn from a multi-dimension read of the real code (file:line cited throughout the backing notes).

---

## 1. Verdict

**Overall: B− / "Strong bones, rough edges." Safe to hand over, with a short pre-handoff fix list.**

This is an unusually well-organized research codebase. It has a clean layered architecture around a dependency-free kernel (`data.core`), real and idiomatic extension points (ABCs + decorator registries), a coherent exception hierarchy, a 979-test suite at ~72% real coverage, dense docstrings (96% of modules), and a 9-notebook tutorial set that runs end-to-end. A new hire can *read* this codebase and find their way around quickly.

The weaknesses are consistency and finish, not foundations: the good patterns aren't applied uniformly (great registries for converters/formats, none for extractors/metrics/NMS), the published wheel is silently broken, configuration is scattered across three registries, logging is never actually wired up, and there's no "how to extend X" documentation despite the seams existing. None are deep; most of the highest-impact ones are **small** fixes.

### Scorecard

| Dimension | Grade | One-line |
|---|:--:|---|
| Architecture & organization | **B** | Clean layering + kernel; let down by repo cruft, a CLI god-module, vendoring provenance gaps |
| Extensibility | **C** | Excellent for converters/formats; ad-hoc if/elif for extractors/metrics/NMS; **no extension docs** |
| Typing & public API | **B** | Exemplary dataclass domain types; **no `py.typed`**, shallow mypy enforcement |
| Errors / logging / config | **C** | Good hierarchy & singletons, but bypassed often; **config not single-source**, **logging never configured** |
| Testing & CI/CD | **B** | 979 tests, ~72% real coverage; **publish has no test gate**, GPU tests run nowhere, 0 parametrization |
| Docs & onboarding | **B** | Great README/notebooks/docstrings; stale `.env.example`/docs, no architecture doc |
| Largest-module maintainability | **B** | Most big files justified; `visualization/frames.py` & `cli/main.py` need splitting |
| Dependencies & packaging | **C** | Lean extras design, but **wheel ships zero data files**; no caps/lockfile; vendor provenance missing |

By the numbers: 34k first-party LOC + ~23k vendored model code; **81,871** bundled annotation JSON files; 0 TODO/FIXME markers; 96% of modules carry docstrings; ~72% test coverage (CI floor only 40%); 75 `print()` in library code; 73 broad `except`; 34 `SLTK_` env vars (10 documented in `config.py`).

---

## 2. What's strong (preserve these)

1. **Layered architecture around a pure kernel.** `sltk/data/core.py` (PoseSequence / Segment / SegmentList / Sample) imports only stdlib + numpy and is depended on by everything above it. Dependency direction is sane: `cli` on top → subsystems → `data.core` at the bottom. No import-time cycles.
2. **Domain modeling is textbook.** Frozen-ish dataclasses with `__post_init__` validation, typed `@property` accessors, `@overload` on `SegmentList.__getitem__`, `Literal` aliases for closed-set params, per-backend `*Config` dataclasses (no boolean-trap kwargs soup). This is the best part of the codebase.
3. **Two genuinely clean extension seams.** `@register_converter` (`io/converters.py`) and `@register_format` (`data/formats.py`) are model registries — add one decorated function, touch nothing else. The `PoseExtractor` and `BaseDataset` ABCs spell out their subclass contracts in docstrings.
4. **Exception hierarchy** rooted at `SLTKError` with structured attributes (`SampleNotFoundError.sample_id`, `ModelNotFoundError.path`), fully re-exported from the top level.
5. **Test & tooling discipline.** Coherent GPU-marker strategy (same suite on laptop and GPU box), a rich 21-fixture `conftest.py`, ~72% coverage, and black/ruff/mypy/pytest all configured with vendored code uniformly fenced off from every tool.
6. **Weights handled correctly** — 3.7 GB of checkpoints are gitignored with a documented 5-step resolution order and HF-Hub auto-download fallback.

---

## 3. Priority issues

### P0 — Fix before handoff (mostly small, high leverage)

| # | Issue | Effort | Why it matters for a new hire |
|---|---|:--:|---|
| 1 | **Published wheel ships zero data files.** No `package-data`/`include-package-data`/`MANIFEST.in`, but runtime code loads bundled JSON (`io/annotations.py:304`, `config.py:225`). `pip install signlangtk` can't do schema validation or load asldict. | S | New hire's `pip install` won't match the repo's behavior — confusing, hard-to-diagnose runtime failures. Add `[tool.setuptools.package-data]` globs. **Separately decide whether 81,871 annotation JSONs belong inside the package at all** — that's massive wheel/repo bloat; they likely belong in a data release or LFS, not `sltk/`. |
| 2 | **No `py.typed` marker.** All the careful type hints are invisible to downstream `mypy`/IDEs (PEP 561). | S | One empty file + package-data line. Unlocks types the team already wrote. |
| 3 | **Logging is never configured.** Zero `basicConfig`/handlers anywhere; 160+ `logger.info/warning` calls are silently dropped, while 75 library `print()`s leak to stdout. | S | A newcomer debugging gets no logs and noisy prints. Wire `basicConfig` to a `--log-level` flag at the CLI entry; add a `NullHandler` in `sltk/__init__.py`. |
| 4 | **`publish.yml` has no test/lint gate.** A `v*` tag builds and publishes with no `needs:` on tests. | S | Releases can ship red. Gate publish on the test workflow. |
| 5 | **Repo cruft committed.** `tmp_test_output/`, `output/*.eaf` tracked; stale `signlangtk.egg-info/` beside `sltk.egg-info/`; 1,300 lines of `AUDIT_*.md` at root. | S | "Looks unmaintained on first clone." `git rm -r --cached` + `.gitignore`; move internal reports under `docs/internal/`. |
| 6 | **`.env.example` uses the obsolete `VLTK_` prefix** the code no longer reads (28 dead vars, 0 `SLTK_`). | S | First config a new hire copies is 100% wrong. Rewrite to `SLTK_`. |
| 7 | **Developer-specific path hardcoded.** `data/datasets/bslcp.py:53-66` re-implements config lookup then hardcodes `/mnt/fast/.../ef0036/videos/bslcp/...`. | S | Breaks for everyone but the original author; resolve via `sltk.config`. |
| 8 | **Coverage floor 40% vs actual 72%; mypy advisory-only** (`continue-on-error: true`). | S | The safety net reads stronger than it is. Ratchet floor to ~65%, make mypy blocking (baseline if needed). |

### P1 — The real extensibility & onboarding levers (medium)

9. **Write the missing "Extending SLTK" docs.** There is *no* "how to add a new extractor / dataset / metric / format / NMS detector / converter" guide anywhere, despite the seams existing. This is the single biggest barrier to a new hire being self-service. Add an `Extending` page + `ARCHITECTURE.md` (subpackage map, dependency direction, the `PoseSequence`/H5 data contracts).
10. **Make the abstractions consistent.** Converters/formats use clean registries; extractors, metrics, and NMS detectors use ad-hoc `if/elif` dispatch. Adding an extractor means editing hard-coded chains in 3+ CLI sites + the lazy `__init__` + `__all__`. Introduce `@register_extractor` (mirroring `register_converter`), a Detector protocol+registry to collapse the 180-line `detect_all_nms`, and a single metric registry. This is the highest-value structural refactor.
11. **Consolidate configuration into one source of truth.** 24 of 34 `SLTK_` vars live outside `config.py` in two parallel, mutually-inconsistent registries (weights env overrides + runtime flags). Centralize and document all of them in `config.py`.
12. **Use the exception hierarchy.** 94 bare `ValueError/RuntimeError/FileNotFoundError` vs 39 custom raises; only 19/96 files import the hierarchy. Sweep `io/`, `data/core.py`, and the extractors to raise the matching `SLTK*` subclass.
13. **Add vendoring provenance.** ~23k LOC of vendored model code has no LICENSE/NOTICE/upstream-commit record. Add `VENDORING.md` (upstream URL, pinned commit, license, local-patch delta per backend) — a legal/compliance necessity and the thing that lets a new hire safely update vendored code.

### P2 — Maintainability & craft (medium, lower urgency)

14. **Split the two real god-files.** `visualization/frames.py` (1606 LOC) mixes three rendering subsystems and has a duplicated Umeyama implementation (`:1244` vs `:1363`) → split into `frames/{skeleton,mesh,avatar}.py`. `cli/main.py` (1615 LOC) → a `cli/commands/` package with thin command adapters delegating to runners; extract the copy-pasted extractor-instantiation boilerplate into one `_run_extractor` helper. (Note: `io/converters.py`, `metrics/segmentation.py`, `io/safe_write.py` are large but *cohesive* — leave them.)
15. **Restore single-responsibility leaks.** `SpottingResult.save_eaf` hand-rolls 115 lines of EAF XML inside `embedding/pipeline.py` — move to `io/elan`. `io/safe_write.py` bolts ELAN-specific wrappers onto a generic utility — relocate to `io/elan`.
16. **Generate the API reference.** `mkdocstrings` is configured but unused; the 12 `docs/api/*.md` pages are hand-written prose that *will* drift. Add `::: sltk.<module>` autodoc blocks — the docstrings are dense enough to render well.
17. **Testing craft.** Zero `@pytest.mark.parametrize` in 16.5k test LOC; add a scheduled GPU-runner job (the extraction/embedding code — the project's whole point — is tested *nowhere* in automation); delete the orphaned `tests/api/` `.pyc` tree; register the stray `visualization` marker.
18. **Packaging polish.** No upper caps / lockfile (fragile for a fast-moving ML stack — add a tested `constraints.txt`); `torch>=2.0.0` duplicated 6× across extras (factor a private `_torch` base extra); the `all` extra silently omits `rtmpose`/`smplfx` (rename/document).

---

## 4. Onboarding assessment

**Realistic time-to-first-productive-PR for a competent new hire: 2–3 days.** The README, runnable notebooks, and dense docstrings get them oriented fast, and the kernel types are easy to read. The friction points that would slow them: no architecture/extension docs (they'll reverse-engineer the extractor pattern), a wrong `.env.example`, no visible logs when debugging, and a `pip install` that behaves differently from the repo.

**Where they'll get stuck extending:** adding anything that isn't a converter or pose-format, because those are the only two subsystems with a real registry + (implicit) template. Closing P1#9 and P1#10 would turn most extensions into self-service work.

---

## 5. Suggested sequencing

- **Week 1 (a day, before handoff):** P0 items 1–8 — almost all small, and they remove the most confusing first-week failures.
- **Weeks 2–3:** P1#9 (extension docs + ARCHITECTURE.md) and P1#11–13. Do #9 *first* — documentation compounds.
- **Backlog / as-touched:** P1#10 registries, then P2 refactors opportunistically (don't churn cohesive large files for their own sake).

The good news for a tech lead: nothing here is a rewrite. The architecture is sound; this is a finishing pass.
