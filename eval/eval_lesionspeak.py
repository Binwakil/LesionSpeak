import json, argparse, numpy as np
from pathlib import Path
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from bert_score import BERTScorer

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--test_json", required=True)
    p.add_argument("--pred_json", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--autorg_format", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()

    with open(args.pred_json) as f:
        preds_raw = json.load(f)

    # Build pred lookup
    preds = {}
    for item in preds_raw:
        key = item.get("id", item.get("case_id", ""))
        preds[key] = item.get("pred_report", item.get("generated", ""))

    with open(args.test_json) as f:
        refs_raw = json.load(f)

    pred_list, ref_list = [], []
    for item in refs_raw:
        key = item.get("id", item.get("case_id", ""))
        ref = item.get("conversations", [{}])[-1].get("value", "") if "conversations" in item else item.get("report_text", "")
        pred = preds.get(key, "")
        if ref and pred:
            pred_list.append(pred.strip())
            ref_list.append(ref.strip())

    n = len(pred_list)
    print(f"Evaluating {n} matched pairs...")

    sf = SmoothingFunction().method1
    refs_tok = [[r.lower().split()] for r in ref_list]
    preds_tok = [p.lower().split() for p in pred_list]

    bleu1 = corpus_bleu(refs_tok, preds_tok, weights=(1,0,0,0), smoothing_function=sf)
    bleu4 = corpus_bleu(refs_tok, preds_tok, weights=(.25,.25,.25,.25), smoothing_function=sf)

    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_l = np.mean([rs.score(r, p)["rougeL"].fmeasure for p, r in zip(pred_list, ref_list)])

    print("Computing BERTScore...")
    scorer = BERTScorer(model_type="distilbert-base-uncased", lang="en", rescale_with_baseline=True)
    _, _, F1 = scorer.score(pred_list, ref_list)
    bertscore = float(F1.mean())

    results = {
        "n_samples": n,
        "BLEU-1": round(bleu1 * 100, 2),
        "BLEU-4": round(bleu4 * 100, 2),
        "ROUGE-L": round(rouge_l * 100, 2),
        "BERTScore-F1": round(bertscore * 100, 2),
    }

    print("\n" + "="*45)
    print("  EVALUATION RESULTS")
    print("="*45)
    for k, v in results.items():
        print(f"  {k:<20} {v}")
    print("="*45)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {args.output}")

if __name__ == "__main__":
    main()
