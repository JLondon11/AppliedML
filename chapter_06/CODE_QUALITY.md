# Mandatory scientific code quality

Apply to all Chapter 6 experiment code, reusable modules, textbook listings and instructor solutions. Preserve exact original executed evidence separately.

- CQ01: PEP 8; use Ruff format and lint with documented exceptions.
- CQ02–CQ04: module and public API docstrings, parameter units, shapes, return values, assumptions, exceptions; explain scientific rationale, equations, leakage prevention and numerical stability. Avoid redundant comments.
- CQ05–CQ08: descriptive names, appropriate type annotations, proportional modularity, explicit configuration and seeds.
- CQ09–CQ11: validate inputs, fail clearly, document execution and dependencies, run unit/integration and numerical regression tests.
- CQ12–CQ14: numbered textbook listings with accurate prose references, no dead code or unexplained constants, cite datasets and methods.
- CQ15: colocate code, figures, numerical outputs, provenance and checksums.

Formatting alone is not certification. Reexecute changed code against original evidence; record tolerances and actual test results. Do not overwrite historical evidence or claim equivalence without tests. Apply the same standard to future chapters.
