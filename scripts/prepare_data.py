"""Validate a user-supplied registry and initialize an ignored experiment workspace."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {'id', 'patient_root', 'split', 'cohort', 'sequence', 'source_mri', 'reference'}


def validate_registry(rows, base):
    if not isinstance(rows, list) or not rows:
        raise ValueError('Registry must be a nonempty JSON array.')
    seen, patients, result = set(), {}, []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not REQUIRED <= row.keys():
            raise ValueError(f'Record {index}: missing required fields.')
        if any(not isinstance(row[k], str) or not row[k].strip() for k in REQUIRED):
            raise ValueError(f'Record {index}: required fields must be nonempty strings.')
        if row['id'] in seen:
            raise ValueError(f'Record {index}: duplicate record identifier.')
        seen.add(row['id'])
        if row['split'] not in {'train', 'val', 'test'}:
            raise ValueError(f'Record {index}: split must be train, val, or test.')
        if row['cohort'] not in {'GLI', 'MEN', 'MET', 'WMH'}:
            raise ValueError(f'Record {index}: unsupported cohort label dictionary.')
        if row['sequence'] not in {'t1n', 't1c', 't2w', 't2f'}:
            raise ValueError(f'Record {index}: unsupported sequence identifier.')
        patient = row['patient_root']
        if patient in patients and patients[patient] != row['split']:
            raise ValueError(f'Record {index}: patient occurs in multiple partitions.')
        patients[patient] = row['split']
        clean = {k: row[k] for k in REQUIRED}
        fields = ['source_mri']
        if row['split'] != 'test':
            if not isinstance(row.get('evaluation_segmentation'), str) or not row['evaluation_segmentation'].strip():
                raise ValueError(f'Record {index}: training/validation segmentation path required.')
            fields.append('evaluation_segmentation')
        for field in fields:
            path = Path(row[field]).expanduser()
            if not path.is_absolute():
                path = base / path
            if not path.is_file():
                raise ValueError(f'Record {index}: {field} file does not exist.')
            clean[field] = str(path.resolve())
        # Test masks are neither inspected nor passed to the input builder.
        if row['split'] == 'test':
            clean['evaluation_segmentation'] = None
        result.append(clean)
    if {r['split'] for r in result} != {'train', 'val', 'test'}:
        raise ValueError('Provide nonempty train, val, and test partitions.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pipeline', choices=['hints', 'auxiliary'], required=True)
    parser.add_argument('--registry', type=Path, required=True)
    args = parser.parse_args()
    source = args.registry.expanduser().resolve()
    rows = validate_registry(json.loads(source.read_text()), source.parent)
    workspace = ROOT / 'experiments' / args.pipeline
    for name in ['private', 'manifests', 'audits', 'rendered_images', 'runs']:
        (workspace / name).mkdir(parents=True, exist_ok=True)
    target = workspace / 'private/source_registry.json'
    with target.open('x') as stream:
        json.dump(rows, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'records': len(rows), 'patients': len({r['patient_root'] for r in rows}),
                      'pipeline': args.pipeline, 'test_masks_used': False}))


if __name__ == '__main__':
    main()
