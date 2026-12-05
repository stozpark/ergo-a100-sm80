import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from memory_plan import estimate
from qualify import local_devices, Session
from qualify_api import require_exact, consume_stream


class QualificationTests(unittest.TestCase):
    def test_memory(self):
        self.assertAlmostEqual(estimate(4,8192)["weights_per_gpu_gib"],46.18701171875)
        self.assertAlmostEqual(estimate(8,8192)["weights_per_gpu_gib"],39.84326171875)
        self.assertGreater(estimate(4,1048576)["ideal_kv_per_gpu_gib"],16)

    def test_device_mapping(self):
        self.assertEqual(local_devices({"CUDA_VISIBLE_DEVICES":"3,7"},2,False),["3"])
        self.assertEqual(local_devices({"CUDA_VISIBLE_DEVICES":"GPU-A,GPU-B"},2,True),["GPU-A","GPU-B"])
        with self.assertRaises(ValueError):
            local_devices({"CUDA_VISIBLE_DEVICES":"0"},2,True)

    def test_reasoning_not_answer(self):
        with self.assertRaises(AssertionError):
            require_exact({"choices":[{"message":{"reasoning":"42"},"finish_reason":"stop"}]},"42")
        self.assertEqual(require_exact({"choices":[{"message":{"content":"42"},"finish_reason":"stop"}]},"42")["answer"],"42")

    def test_stream_valid(self):
        lines=[b'data: {"choices":[{"delta":{"reasoning":"think"}}]}',
               b'data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]}',
               b'data: {"choices":[],"usage":{"completion_tokens":3,"prompt_tokens":2}}',
               b'data: [DONE]']
        r=consume_stream(lines,0,clock=iter([1.,2.,3.]).__next__)
        self.assertEqual(r["ttft_s"],1.)
        self.assertEqual(r["first_answer_s"],2.)
        self.assertEqual(r["decode_s_per_token_estimate"],.5)
        with self.assertRaises(RuntimeError):
            consume_stream(lines[:-1],0,clock=iter([1.,2.]).__next__)

    def test_session_records_failed_stage(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            s=Session(p,{"SESSION_TIMEOUT":"60"})
            with self.assertRaises(Exception):
                s.run("failure",[sys.executable,"-c","raise SystemExit(3)"])
            state=json.loads((p/"status.json").read_text())
            self.assertEqual(state["current"],"failure")
            self.assertEqual(state["stages"],[])
            self.assertIsNone(s.active)
