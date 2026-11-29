"""Execute a single navigator-emitted Python command with the dedicated runtime.
Reject compound shell commands; never synthesize pipeline steps or success markers.
"""
import os
import shlex
import subprocess
import sys

runner = 'D:/Users/23920/.codex/skills/idea_spark/scripts/run.py'
run_dir = 'E:/Program Files/paper/paper/ideaspark_run/sgla-error-correction'
env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
nav = subprocess.run([sys.executable, run_dir + '/context/run_without_ss.py', 'next', '--dir', run_dir], capture_output=True, text=True, encoding='utf-8', env=env)
print(nav.stdout, end='')
if nav.returncode:
    sys.exit(nav.returncode)
line = next((line.split(':', 1)[1].strip() for line in nav.stdout.splitlines() if line.startswith('RUN    :')), None)
if not line:
    raise SystemExit('No executable RUN line')
args = shlex.split(line)
if args[0] not in ('python3', 'python') or any(x in args for x in ('&&', ';', '|')):
    raise SystemExit('Only a single emitted Python command is supported')
args[0] = sys.executable
if len(args) > 1 and args[1].replace('\\', '/') == runner:
    args[1] = run_dir + '/context/run_without_ss.py'
sys.exit(subprocess.run(args, env=env).returncode)
