import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from snapshot import inspect_snapshot, read_header


class SnapshotTests(unittest.TestCase):
    def make_fixture(self,d):
        root=Path(d)
        for name in ("config.json","tokenizer.json","tokenizer_config.json","tokenizer.model"):
            (root/name).write_bytes(b"fixture")
        p=root/"a.safetensors"
        raw=json.dumps({"weight":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}).encode()
        p.write_bytes(struct.pack("<Q",len(raw))+raw+b"\1\2\3\4")
        index=root/"model.safetensors.index.json"
        index.write_text(json.dumps({"metadata":{"total_size":4},"weight_map":{"weight":p.name}}))
        return root,p,index

    def test_valid_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            root,p,_=self.make_fixture(d)
            h=inspect_snapshot(root)
            f=inspect_snapshot(root,full_hash=True)
            self.assertEqual(h["payload_bytes"],4)
            self.assertEqual(h["fingerprint"],inspect_snapshot(root)["fingerprint"])
            p.write_bytes(p.read_bytes()[:-1]+b"\5")
            self.assertEqual(h["fingerprint"],inspect_snapshot(root)["fingerprint"])
            self.assertNotEqual(f["fingerprint"],inspect_snapshot(root,full_hash=True)["fingerprint"])

    def test_alternative_tokenizer_files(self):
        with tempfile.TemporaryDirectory() as d:
            root,p,_=self.make_fixture(d)
            (root/"tokenizer.model").unlink()
            self.assertEqual(inspect_snapshot(root)["shards"],1)
            (root/"tokenizer.json").unlink()
            with self.assertRaises(ValueError):
                inspect_snapshot(root)
            (root/"tokenizer.model").write_bytes(b"sentencepiece fixture")
            self.assertEqual(inspect_snapshot(root)["shards"],1)

    def test_truncated(self):
        with tempfile.TemporaryDirectory() as d:
            root,p,_=self.make_fixture(d)
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                inspect_snapshot(root)

    def test_index_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            root,p,index=self.make_fixture(d)
            index.write_text(json.dumps({"weight_map":{"wrong":p.name}}))
            with self.assertRaises(ValueError):
                inspect_snapshot(root)
