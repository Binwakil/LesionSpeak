"""Score ID-aligned predictions against a LLaVA-format reference manifest."""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/hints/src'))
from audit_validation_reports import align, metrics


def side(text):
    found = set(re.findall(r'\b(left|right)\b', text.lower()))
    return next(iter(found)) if len(found) == 1 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bertscore', action='store_true')
    args = parser.parse_args()
    rows = json.loads(args.references.read_text())
    predictions = [json.loads(line) for line in args.predictions.read_text().splitlines() if line.strip()]
    predictions = align(rows, predictions)
    references = [row['conversations'][-1]['value'] for row in rows]
    texts = [row['prediction'] for row in predictions]
    if any(not isinstance(t, str) for t in references + texts):
        raise ValueError('Reference and prediction values must be strings; retain empty outputs.')
    result = metrics(references, texts)
    eligible = [i for i, text in enumerate(references) if side(text) is not None]
    result['laterality_eligible'] = len(eligible)
    result['reference_laterality_agreement_percent'] = (
        100 * sum(side(texts[i]) == side(references[i]) for i in eligible) / len(eligible)
        if eligible else None)
    if args.bertscore:
        from bert_score import score
        _, _, f1 = score(texts, references, model_type='distilbert-base-uncased',
                         lang='en', idf=False, rescale_with_baseline=True)
        result['BERTScore_F1'] = 100 * f1.mean().item()
    result['interpretation'] = 'Automated text agreement; not clinical accuracy.'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
