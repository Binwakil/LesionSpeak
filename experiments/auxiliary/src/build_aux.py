"""Build auxiliary side/compartment training conversations; inference generates its own answers."""
import copy
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from lesion_guidance import SEQUENCES  # noqa: E402

REV = Path(__file__).resolve().parents[1]
INTRO = ('<image>\nYou are given a 2x2 montage of four axial {sequence} brain MRI slices '
         'ordered from superior to inferior.')
Q1 = ' Which hemisphere contains most of the lesion? Answer left, right, bilateral, or not visible.'
Q2 = 'Which lesion compartments are present on these slices?'
Q3 = 'Generate a concise radiology-style finding describing visible abnormalities.'
SIDE = {'left predominant': 'left', 'right predominant': 'right',
        'bilateral without hemispheric predominance': 'bilateral',
        'no annotated target on sampled planes': 'not visible'}


def side_answer(attrs):
    return SIDE[attrs['laterality']]


def class_answer(attrs):
    classes = attrs['classes']
    return 'none visible on these slices' if classes == ['no annotated target on sampled planes'] else ', '.join(classes)


def conversation(sequence, attrs, report):
    return [{'from': 'human', 'value': INTRO.format(sequence=SEQUENCES[sequence]) + Q1},
            {'from': 'gpt', 'value': side_answer(attrs)},
            {'from': 'human', 'value': Q2},
            {'from': 'gpt', 'value': class_answer(attrs)},
            {'from': 'human', 'value': Q3},
            {'from': 'gpt', 'value': report}]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    out = REV / 'manifests/aux'
    out.mkdir(exist_ok=False)
    registry = {r['id']: r for r in json.loads((REV / 'private/source_registry.json').read_text())}
    guidance = {r['id']: r for r in json.loads((REV / 'private/trainval_guidance.json').read_text())}
    plain = json.loads((REV / 'manifests/train_FT.json').read_text())
    contour = {r['id']: r['image'] for r in json.loads((REV / 'manifests/train_Contour-NoHint.json').read_text())}
    manifests = {'train_Aux-LA.json': [], 'train_Contour-Aux-LA.json': []}
    for row in plain:
        cid = row['id']; reg = registry[cid]
        conv = conversation(reg['sequence'], guidance[cid]['attributes'], reg['reference'])
        manifests['train_Aux-LA.json'].append({'id': cid, 'image': row['image'], 'conversations': conv})
        manifests['train_Contour-Aux-LA.json'].append({'id': cid, 'image': contour[cid], 'conversations': copy.deepcopy(conv)})
    val = json.loads((REV / 'manifests/val_FT.json').read_text())
    manifests['val_aux_truth.json'] = [{'id': r['id'], 'side': side_answer(guidance[r['id']]['attributes']),
                                        'classes': class_answer(guidance[r['id']]['attributes'])} for r in val]
    for name, records in manifests.items():
        (out / name).write_text(json.dumps(records, indent=2) + '\n')
    lock = {'version': '3b-aux', 'date': '2026-09-26', 'base_lock_sha256': digest(REV / 'configs/input_lock.json'),
            'files': {str(p.relative_to(REV)): digest(p) for p in [*sorted(out.glob('*.json')), Path(__file__).resolve()]}}
    (REV / 'configs/input_lock_aux.json').write_text(json.dumps(lock, indent=2) + '\n')
    counts = {n: len(r) for n, r in manifests.items()}
    sides = {}
    for r in manifests['train_Aux-LA.json']:
        sides[r['conversations'][1]['value']] = sides.get(r['conversations'][1]['value'], 0) + 1
    print(json.dumps({'counts': counts, 'train_side_answers': sides}, indent=2))


if __name__ == '__main__':
    main()
