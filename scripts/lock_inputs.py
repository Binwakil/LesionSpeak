"""Record input/code hashes after manifest verification and tokenization checks."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pipeline', choices=['hints', 'auxiliary'], required=True)
    args = parser.parse_args()
    workspace = ROOT / 'experiments' / args.pipeline
    for name in ['input_verification.json', 'tokenization.json']:
        if json.loads((workspace / 'audits' / name).read_text())['status'] != 'PASS':
            raise SystemExit('Required check did not pass: ' + name)
    files = [*sorted((workspace / 'src').glob('*.py')),
             *sorted((workspace / 'manifests').glob('*.json'))]
    files += [workspace / p for p in [
        'configs/pilot_protocol.json', 'configs/validation_generation.json',
        'configs/input_policy.json', 'private/source_registry.json',
        'private/render_registry.json', 'private/trainval_guidance.json',
        'audits/input_build.json', 'audits/input_verification.json', 'audits/tokenization.json']]
    payload = {'pipeline': args.pipeline, 'files': {
        str(p.relative_to(workspace)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    with (workspace / 'configs/input_lock.json').open('x') as stream:
        json.dump(payload, stream, indent=2)
        stream.write('\n')
    print('Locked', len(files), 'input, configuration, and source files.')


if __name__ == '__main__':
    main()
