"""Strict-denominator pilot text metrics; no clinical-validity claims."""
import hashlib,json,statistics,math
from collections import Counter
from pathlib import Path
from nltk.translate.bleu_score import corpus_bleu,SmoothingFunction
from rouge_score.rouge_scorer import RougeScorer
REV=Path(__file__).resolve().parents[1]
CONDITIONS=['FT','Lat','Mod','LA','Contour-NoHint','Contour-Mod']

def normalized(text):return ' '.join(text.lower().split())

def align(rows,predictions):
    expected=[r['id'] for r in rows];actual=[p['id'] for p in predictions]
    if len(set(expected))!=len(expected) or len(set(actual))!=len(actual):raise ValueError('Duplicate IDs')
    if set(expected)!=set(actual):raise ValueError('Missing or unexpected predictions')
    lookup={p['id']:p for p in predictions}
    return [lookup[cid] for cid in expected]

def metrics(references,predictions):
    if not references or len(references)!=len(predictions):raise ValueError('Invalid denominators')
    refs=[r.lower().split() for r in references];preds=[p.lower().split() for p in predictions]
    smooth=SmoothingFunction().method1;scorer=RougeScorer(['rougeL'],use_stemmer=True)
    frequency=Counter(normalized(p) for p in predictions)
    nonempty={p:n for p,n in frequency.items() if p}
    unigrams=[t for row in preds for t in row]
    bigrams=[pair for row in preds for pair in zip(row,row[1:])]
    reference_length=sum(map(len,refs));prediction_length=len(unigrams)
    return {'n':len(refs),'empty':sum(not p for p in preds),
      'corpus_BLEU1':100*corpus_bleu([[r] for r in refs],preds,weights=(1,0,0,0),smoothing_function=smooth),
      'corpus_BLEU4':100*corpus_bleu([[r] for r in refs],preds,weights=(.25,.25,.25,.25),smoothing_function=smooth),
      'mean_ROUGE_L':100*statistics.mean(scorer.score(r,p)['rougeL'].fmeasure for r,p in zip(references,predictions)),
      'distinct_1':len(set(unigrams))/len(unigrams) if unigrams else 0.,
      'distinct_2':len(set(bigrams))/len(bigrams) if bigrams else 0.,
      'corpus_BLEU_brevity_penalty':(min(1.,math.exp(1-reference_length/prediction_length)) if prediction_length else 0.),
      'unique_output_rate_including_empty':len(frequency)/len(predictions),
      'unique_nonempty_predictions':len(nonempty),'largest_nonempty_duplicate_group':max(nonempty.values(),default=0),
      'mean_prediction_words':statistics.mean(map(len,preds)),'mean_reference_words':statistics.mean(map(len,refs)),
      'exact_normalized_reference_matches':sum(normalized(r)==normalized(p) for r,p in zip(references,predictions))}

def main():
    rows=json.loads((REV/'manifests/val_FT.json').read_text())
    registry={r['id']:{k:r[k] for k in ['cohort','sequence','patient_root']} for r in json.loads((REV/'private/source_registry.json').read_text())}
    refs=[r['conversations'][1]['value'] for r in rows]
    train={normalized(r['conversations'][1]['value']) for r in json.loads((REV/'manifests/train_FT.json').read_text())}
    summary={'scope':'seed-42 validation pilot; descriptive text metrics, not clinical factuality','definitions':{'BLEU':'legacy lower().split(), corpus aggregation, NLTK method1 smoothing, x100','ROUGE_L':'rouge_score with stemming, arithmetic mean over every expected record, x100','empty':'included; missing/duplicate/extra IDs fail audit','normalization':'lowercase and collapsed whitespace'},'conditions':{}}
    for condition in CONDITIONS:
        run=REV/'runs/pilot'/f'{condition}_seed42';out=run/'validation_generation'
        complete=json.loads((out/'complete.json').read_text())
        path=out/'predictions.jsonl'
        if complete['status']!='PASS' or hashlib.sha256(path.read_bytes()).hexdigest()!=complete['predictions_sha256']:raise ValueError('Incomplete or modified generation')
        pred=align(rows,[json.loads(line) for line in path.read_text().splitlines()]);texts=[p['prediction'] for p in pred]
        result=metrics(refs,texts);result['token_cap_hits']=sum(p['hit_token_cap'] for p in pred)
        result['predictions_matching_any_training_reference']=sum(normalized(p) in train for p in texts)
        result['selected_checkpoint']=json.loads((run/'selection.json').read_text())
        result['strata']={}
        for field in ['cohort','sequence']:
            for value in sorted({registry[r['id']][field] for r in rows}):
                indices=[i for i,r in enumerate(rows) if registry[r['id']][field]==value]
                result['strata'][field+'/'+value]=metrics([refs[i] for i in indices],[texts[i] for i in indices])
        summary['conditions'][condition]=result
    (REV/'audits/validation_report_metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:{m:v[m] for m in ['n','empty','corpus_BLEU1','corpus_BLEU4','mean_ROUGE_L','unique_nonempty_predictions','token_cap_hits']} for k,v in summary['conditions'].items()},indent=2))

if __name__=='__main__':main()
