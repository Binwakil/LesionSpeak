import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/'src'))
from build_validation_controls import cross_patient_permutation
class ControlTests(unittest.TestCase):
    def test_longitudinal_patient_cannot_be_own_donor(self):
        patients=['a','a','b','b','c','d'];donors=cross_patient_permutation(patients,7)
        self.assertEqual(sorted(donors),list(range(len(patients))))
        self.assertTrue(all(patients[i]!=patients[j] for i,j in enumerate(donors)))
        self.assertEqual(donors,cross_patient_permutation(patients,7))
    def test_impossible_stratum_fails(self):
        with self.assertRaises(ValueError):cross_patient_permutation(['a','a','b'],7)
if __name__=='__main__':unittest.main()
