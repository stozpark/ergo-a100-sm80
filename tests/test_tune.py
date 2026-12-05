import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from tune_sm80 import candidate_score, combine_scores, select_profile, profile_env

class TuneTest(unittest.TestCase):
    def test_acceptance(self):
        self.assertGreater(candidate_score([1.1,1.2,1.0]),1.05)
        self.assertEqual(candidate_score([1.2,1.2,.90]),0.)
        self.assertEqual(candidate_score([1.,1.01,1.02]),0.)
        self.assertEqual(candidate_score([float("nan"),1.2]),0.)

    def test_common_score(self):
        scores=combine_scores([{"reference":1.,"fast":1.15,"fused":1.3},
                               {"reference":1.,"fast":1.1,"fusion":1.4}])
        self.assertEqual(select_profile(scores),"fast")
        self.assertEqual(select_profile(combine_scores([{"reference":1.},{"reference":1.,"adaptive":1.4}])),"reference")
        self.assertEqual(profile_env("fused")["ERGO_FUSE_RELU2_QDQ"],"1")
        with self.assertRaises(ValueError):
            combine_scores([{"fast":1.2}])
