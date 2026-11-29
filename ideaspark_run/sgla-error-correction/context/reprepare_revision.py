"""Official re-prepare after a concrete revision target-reference failure."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

run = Path(__file__).resolve().parent.parent
stage = run / '.quality/revision'
request = json.loads((stage / 'request.json').read_text(encoding='utf-8'))
snapshot = run / 'context/revision_target_failure' / request['request_id']
snapshot.mkdir(parents=True, exist_ok=True)
for name in ('request.json', 'result.json', 'receipt.json'):
    source = stage / name
    if source.exists():
        shutil.copy2(source, snapshot / name)
shutil.copy2(run / 'needs_work.json', snapshot / 'needs_work.json')
spec = {key: request[key] for key in ('stage', 'inputs', 'outputs', 'prompts', 'notes')}
env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
raise SystemExit(subprocess.run([sys.executable, str(run / 'context/run_without_ss.py'), 'quality_prepare', '--dir', str(run), '--spec-json', json.dumps(spec, ensure_ascii=False)], env=env).returncode)
