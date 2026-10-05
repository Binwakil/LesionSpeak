import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/'src'))
from clustered_uncertainty import paired_cluster_bootstrap,factorial_interaction
class BootstrapTests(unittest.TestCase):
    def test_same_reports_zero_difference(self):
        r=paired_cluster_bootstrap([.2,.7,.3],[.2,.7,.3],['p1','p1','p2'],draws=100)
        self.assertEqual(r['ci95_percentile'],[0.,0.]);self.assertEqual(r['patients'],2)
    def test_patient_records_kept_together(self):
        # Equal/opposite within each patient gives exactly zero in every draw.
        r=paired_cluster_bootstrap([1,-1,2,-2],[0,0,0,0],['a','a','b','b'],draws=100)
        self.assertEqual(r['ci95_percentile'],[0.,0.])
    def test_additive_effect_has_zero_interaction(self):
        r=factorial_interaction([0,0],[1,1],[2,2],[3,3],['a','b'],draws=100)
        self.assertEqual(r['difference_A_minus_B'],0.)
    def test_invalid_denominators_fail(self):
        for a,b,p in [([1],[0],['a']),([1,2],[0],['a','b']),([float('nan'),1],[0,0],['a','b'])]:
            with self.assertRaises(ValueError):paired_cluster_bootstrap(a,b,p,draws=10)
if __name__=='__main__':unittest.main()
