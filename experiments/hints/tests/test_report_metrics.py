import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/'src'))
from audit_validation_reports import align,metrics
class MetricTests(unittest.TestCase):
    def test_missing_extra_duplicate_ids_fail(self):
        rows=[{'id':'a'},{'id':'b'}]
        for pred in [[{'id':'a'}],[{'id':'a'},{'id':'c'}],[{'id':'a'},{'id':'a'}]]:
            with self.assertRaises(ValueError):align(rows,pred)
    def test_empty_predictions_remain_in_denominator(self):
        result=metrics(['a lesion here','another lesion'],['a lesion here',''])
        self.assertEqual(result['n'],2);self.assertEqual(result['empty'],1)
        self.assertEqual(result['mean_ROUGE_L'],50.)
    def test_diversity_counts_no_cross_report_bigrams(self):
        r=metrics(['a b','a b'],['a b','a b'])
        self.assertEqual(r['distinct_1'],.5);self.assertEqual(r['distinct_2'],.5)
        self.assertEqual(r['corpus_BLEU_brevity_penalty'],1.)

    def test_reordering_uses_ids(self):
        result=align([{'id':'a'},{'id':'b'}],[{'id':'b'},{'id':'a'}])
        self.assertEqual([r['id'] for r in result],['a','b'])
if __name__=='__main__':unittest.main()
