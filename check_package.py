from pathlib import Path
import hashlib, json
root = Path(__file__).resolve().parent
files = json.loads((root / 'FILES.json').read_text(encoding='utf8'))
errors = []
for name, expected in files.items():
    path = root / name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        errors.append(name)
if errors:
    raise SystemExit('Missing or changed files\n' + '\n'.join(errors))
print('Verified %d code, data and supplement files.' % len(files))
