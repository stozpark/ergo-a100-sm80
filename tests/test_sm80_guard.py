import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import patch_sm80_guard as guard
from patch_sm80_qdq import blob_sha


class GuardTests(TestCase):
    def test_reviewed_and_idempotent(self):
        fixture = ("def f(self):\n    if True:\n"+guard.OLD).encode()
        with patch.object(guard,"UPSTREAM_BLOB",blob_sha(fixture)):
            updated, already = guard.checked_patch(fixture)
            self.assertFalse(already)
            self.assertIn(b"ERGO_SM80_MARLIN_QDQ_GUARD_PASS",updated)
            self.assertEqual(guard.checked_patch(updated),(updated,True))
            with self.assertRaises(ValueError):
                guard.checked_patch(updated+b"\n")

    def test_unknown_source(self):
        with self.assertRaises(ValueError):
            guard.checked_patch(b"unknown")
