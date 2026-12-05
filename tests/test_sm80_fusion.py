import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import patch_sm80_fusion as fusion
from patch_sm80_qdq import blob_sha

class FusionTests(unittest.TestCase):
    def test_source_lock_and_idempotence(self):
        raw=("class Expert:\n    def activation(self,activation,output,input,**kwargs):\n"+fusion.OLD).encode()
        with patch.object(fusion,"UPSTREAM_BLOB",blob_sha(raw)):
            changed,already=fusion.checked_patch(raw)
            self.assertFalse(already)
            self.assertEqual(fusion.checked_patch(changed),(changed,True))
            self.assertIn(b"ergo_sm80_relu2=True",changed)
            with self.assertRaises(ValueError):
                fusion.checked_patch(changed+b"\n")
