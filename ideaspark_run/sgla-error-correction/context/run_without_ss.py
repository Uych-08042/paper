"""Run the unchanged IdeaSpark CLI with only observed-rate-limited SS disabled.

arXiv/OpenAlex requests, title verification, canonical output writes and quality
gates remain the original runner's. No fabricated connector result is returned.
"""
import runpy
import sys
import subprocess
from pathlib import Path

skill_root = Path('D:/Users/23920/.codex/skills/idea_spark')
sys.path.insert(0, str(skill_root))
import scripts.search_semanticscholar as ss
import scripts.quality_flow as quality_flow

original_spec = quality_flow.spec

def evidence_bound_spec(run, root, stage, inputs, outputs, prompts, notes=''):
    specification = original_spec(run, root, stage, inputs, outputs, prompts, notes)
    if stage in ('critique', 'refutation', 'post_revision', 'post_novelty', 'technical_review', 'implementability', 'fidelity'):
        for relative in ('context/fovea_prior_art.md', 'context/retrieval_bounds.md', 'context/runtime_differences.md', 'context/run_without_ss.py'):
            additional = str(Path(run) / relative)
            if additional not in specification['inputs']:
                specification['inputs'].append(additional)
    return specification

quality_flow.spec = evidence_bound_spec

def disabled_search(*args, **kwargs):
    raise RuntimeError('Semantic Scholar disabled for this run after observed HTTP 429; use real arXiv/OpenAlex verification')

ss.search = disabled_search
import scripts.fetch_sections as sections

def disabled_optional_ss_lookup(*args, **kwargs):
    return None  # unavailable cross-reference, never a fabricated identifier

sections._resolve_arxiv_via_ss = disabled_optional_ss_lookup
sections._resolve_oa_pdf_via_ss = disabled_optional_ss_lookup
print('Optional SS cross-reference lookups disabled for this run after observed HTTP429; identifiers remain unknown where absent', file=sys.stderr)
runtime = runpy.run_path(str(skill_root / 'scripts/run.py'), run_name='ideaspark_runtime')
runtime_globals = runtime['main'].__globals__
runtime_globals['CONNECTORS'] = [c for c in runtime_globals['CONNECTORS'] if c[0] != 'semanticscholar']
print('SS subprocess retrieval connector disabled for this run after observed HTTP429; arXiv/OpenAlex remain real', file=sys.stderr)
original_subprocess_run = subprocess.run

def propagate_source_disable(args, *positional, **kwargs):
    if isinstance(args, (list, tuple)) and len(args) > 2 and str(args[1]).replace('\\', '/') == str(skill_root / 'scripts/run.py').replace('\\', '/') and args[2] == 'phase3_collision':
        args = list(args)
        args[1] = str(Path(__file__).resolve())
    return original_subprocess_run(args, *positional, **kwargs)

subprocess.run = propagate_source_disable
runtime['main']()
