import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plan import command
from preflight import validate_config, check_snapshot
from reference import dequant_mxfp4, rmsnorm, expert, mixture
from audit_source import audit


class PlanTest(unittest.TestCase):
    def test_default(self):
        a = command(0, "10.0.0.1", "/weights/ergo")
        self.assertEqual(a[a.index("--tensor-parallel-size") + 1], "4")
        self.assertEqual(a[a.index("--data-parallel-size") + 1], "4")
        self.assertEqual(a[a.index("--data-parallel-size-local") + 1], "2")
        self.assertNotIn("--headless", a)
        self.assertNotIn("--speculative-config", a)
        self.assertNotIn("--quantization", a)

    def test_secondary(self):
        a = command(1, "10.0.0.1", "/weights/ergo")
        self.assertEqual(a[a.index("--data-parallel-start-rank") + 1], "2")
        self.assertIn("--headless", a)
        self.assertNotIn("--host", a)

    def test_tp8(self):
        a = command(1, "head", "model", tp=8)
        self.assertEqual(a[a.index("--data-parallel-size") + 1], "2")
        self.assertEqual(a[a.index("--data-parallel-start-rank") + 1], "1")

    def test_single_node(self):
        a = command(0, "head", "model", nodes=1, tools=True)
        self.assertEqual(a[a.index("--data-parallel-size-local") + 1], "4")
        self.assertIn("--tool-call-parser", a)

    def test_reject(self):
        for kwargs in ({"node": 2}, {"tp": 16}, {"nodes": 3}, {"length": 1048577}, {"util": 1}):
            values = {"node": 0, "head": "head", "model": "model"}
            values.update(kwargs)
            with self.assertRaises(ValueError):
                command(**values)

    def test_localhost(self):
        with patch.dict(os.environ, {}, clear=True):
            a = command(0, "head", "model")
            self.assertEqual(a[a.index("--host") + 1], "127.0.0.1")


    def test_external_bind_requires_api_key(self):
        with patch.dict(os.environ, {"API_HOST": "0.0.0.0"}, clear=True):
            with self.assertRaises(ValueError):
                command(0, "head", "model")
        with patch.dict(os.environ, {"API_HOST": "0.0.0.0", "VLLM_API_KEY": "test-placeholder"}, clear=True):
            a = command(0, "head", "model")
            self.assertEqual(a[a.index("--host") + 1], "0.0.0.0")
            self.assertNotIn("test-placeholder", a)


class ReferenceTest(unittest.TestCase):
    def test_nibbles(self):
        p = np.array([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 2, dtype=np.uint8)
        expected = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6] * 2)
        np.testing.assert_array_equal(dequant_mxfp4(p, np.array([127], dtype=np.uint8)), expected)
        np.testing.assert_array_equal(dequant_mxfp4(p, np.array([128], dtype=np.uint8)), 2 * expected)

    def test_group_scale(self):
        p = np.full((2, 32), 0x22, dtype=np.uint8)
        s = np.array([[127, 126], [128, 127]], dtype=np.uint8)
        y = dequant_mxfp4(p, s)
        np.testing.assert_array_equal(y[:, :32], np.array([[1] * 32, [2] * 32]))
        np.testing.assert_array_equal(y[:, 32:], np.array([[.5] * 32, [1] * 32]))

    def test_invalid_scale(self):
        with self.assertRaises(ValueError):
            dequant_mxfp4(np.zeros(16, dtype=np.uint8), np.array([255], dtype=np.uint8))
        with self.assertRaises(ValueError):
            dequant_mxfp4(np.zeros(15, dtype=np.uint8), np.array([127], dtype=np.uint8))

    def test_relu_squared(self):
        x = np.array([[-2., 3.]])
        y = expert(x, np.eye(2), np.eye(2), np.ones(2))
        np.testing.assert_allclose(y, [[0, np.sqrt(2)]], atol=1e-10)

    def test_routing_after_norm(self):
        x = np.array([[1., 2.]])
        up = np.eye(2)
        e = (up, np.eye(2), np.ones(2))
        y = mixture(x, [e], np.array([[0]]), np.array([[.25]]))
        np.testing.assert_allclose(y, .25 * expert(x, *e))
        wrong = rmsnorm(.25 * np.array([[1., 4.]]), np.ones(2))
        self.assertFalse(np.allclose(y, wrong))

    def test_expertwise_not_postmix(self):
        x = np.array([[1., 1.]])
        e0 = (np.eye(2), np.diag([1., 0.]), np.ones(2))
        e1 = (np.eye(2), np.diag([0., 10.]), np.ones(2))
        y = mixture(x, [e0, e1], np.array([[0, 1]]), np.array([[.5, .5]]))
        np.testing.assert_allclose(y, [[2**-.5, 2**-.5]], atol=1e-10)
        self.assertFalse(np.allclose(y, rmsnorm([[.5, 5.]], np.ones(2))))


class ConfigTest(unittest.TestCase):
    def test_config_and_missing_shards(self):
        cfg = {"model_type": "ergo", "num_hidden_layers": 64,
               "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128,
               "num_experts": 256, "num_experts_per_tok": 8,
               "global_attention_every_n_layers": 4, "local_attention_window": 512,
               "moe_expert_output_rms_norm": True, "quantization_config": {"quant_method": "mxfp4"},
               "hidden_size": 8192, "moe_intermediate_size": 4096,
               "shared_intermediate_size": 8192, "first_dense_intermediate_size": 32768,
               "num_dense_blocks": 1, "vocab_size": 262144,
               "max_position_embeddings": 1048576, "rms_norm_eps": 1e-12,
               "rope_theta": 1000000.0, "tie_word_embeddings": False,
               "moe_routing_method": "sigmoid_topk", "torch_dtype": "bfloat16",
               "moe_routed_scaling_factor": 2.8284271247461903,
               "architectures": ["ErgoForCausalLM"]}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text(json.dumps(cfg))
            self.assertEqual(validate_config(path), cfg)
            with self.assertRaises(ValueError):
                check_snapshot(d)
            (Path(d) / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "a.safetensors"}}))
            with self.assertRaises(ValueError):
                check_snapshot(d)
            cfg["quantization_config"]["quant_method"] = "mxfp8"
            path.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                validate_config(path)

    def test_source_audit(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ergo.py"
            p.write_text("class ErgoForCausalLM:\n    # marlin on sm80\n    pass\n")
            report = audit(Path(d))
            self.assertEqual(report[0]["file"], "ergo.py")
            self.assertEqual(report[0]["total_hits"], 2)
            self.assertEqual(len(report[0]["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
