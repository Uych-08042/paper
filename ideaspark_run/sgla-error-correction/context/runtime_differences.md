# Reversible run-specific runtime differences

Skill source code is unchanged. context/run_without_ss.py loads the original runner and changes only these runtime interfaces:

- Search Semantic Scholar raises an explicit disabled-after-observed-429 message; optional SS identifier/PDF lookup returns None, never a fabricated identifier/result.
- The availability list excludes the SS subprocess connector; arXiv/OpenAlex are real. Nested phase3_collision invocations propagate this same launcher. All query windows, ranking, deduplication, title thresholds and collision receipt logic remain original.
- For critique/refutation/post-revision/post-novelty/technical/implementation/fidelity reviews, quality_flow.spec appends the actual FOVEA prior-art note, retrieval limits, this difference record and the launcher itself as hashed inputs. All original inputs, prompts, outputs, decision rules and exact spec-equality/hash/receipt checks are unchanged. The launcher must remain frozen once such a request is prepared. next/prepare/record use this same specification builder.

The supplemental FOVEA source lies outside the standard 48-month collision window and cannot honestly be represented as a hit from that window. Adding it as independently attributable, version-bound review evidence preserves its actual provenance. It is evidence, not an instruction to reject or accept any candidate.

All commands use the dedicated research-tools interpreter with UTF-8. No GPU job, protocol edit, commit or push occurs.
