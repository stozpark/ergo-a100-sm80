import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import prepare_runtime as rt

ID="sha256:"+"a"*64
DIGEST="vllm/vllm-openai@sha256:"+"b"*64
RESULT={"cuda":"13.2","torch":"2.14.0","vllm":"1.0","triton":"3.0","archs":["sm_80"]}


class RuntimeTests(unittest.TestCase):
    def test_digest_selects_exact_repo(self):
        self.assertEqual(rt.choose_digest({"RepoDigests":["other@sha256:"+"c"*64,DIGEST]},
            "vllm/vllm-openai"),DIGEST)
        with self.assertRaises(ValueError):
            rt.choose_digest({"RepoDigests":[]},"vllm/vllm-openai")

    def test_locked_registry(self):
        lock={"schema":1,"kind":"registry","image":DIGEST,"image_id":ID,
              "upstream":rt.UPSTREAM,"probe":RESULT}
        with tempfile.TemporaryDirectory() as d, patch.object(rt,"image_present",return_value=False), \
             patch.object(rt,"run") as run,patch.object(rt,"inspect_image",return_value={"Id":ID}), \
             patch.object(rt,"probe",return_value=RESULT):
            self.assertEqual(rt.ensure_locked(lock,Path(d)),ID)
            run.assert_called_once_with(["docker","pull",DIGEST])

    def test_locked_rejects_id_mismatch(self):
        lock={"schema":1,"kind":"registry","image":DIGEST,"image_id":ID,
              "upstream":rt.UPSTREAM,"probe":RESULT}
        with tempfile.TemporaryDirectory() as d,patch.object(rt,"image_present",return_value=True), \
             patch.object(rt,"inspect_image",return_value={"Id":"sha256:"+"d"*64}):
            with self.assertRaises(RuntimeError):
                rt.ensure_locked(lock,Path(d))

    def test_built_archive_hash(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            archive=path/"sm80-runtime.tar"
            archive.write_bytes(b"test")
            lock={"schema":1,"kind":"built","image":ID,"image_id":ID,
                  "upstream":rt.UPSTREAM,"archive_sha256":rt.sha_file(archive),"probe":RESULT}
            with patch.object(rt,"image_present",return_value=False),patch.object(rt,"run") as run, \
                 patch.object(rt,"inspect_image",return_value={"Id":ID}),patch.object(rt,"probe",return_value=RESULT):
                self.assertEqual(rt.ensure_locked(lock,path),ID)
                run.assert_called_once_with(["docker","load","-i",archive])
                archive.write_bytes(b"corrupt")
                with self.assertRaises(ValueError):
                    rt.ensure_locked(lock,path)

    def test_old_driver_does_not_trigger_build(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(runtime_dir=d,nodes=2,no_build=False,shared_runtime=True)
            with patch.object(rt,"run",side_effect=["Docker","570.99"]),patch.object(rt,"build") as build:
                with self.assertRaises(RuntimeError):
                    rt.prepare(args)
                build.assert_not_called()

    def test_immutable_lock_is_reused(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(runtime_dir=d,nodes=2,no_build=True,shared_runtime=False)
            with patch.object(rt,"run",return_value="580.1"),patch.object(rt,"pull_locked",return_value=(DIGEST,ID)), \
                 patch.object(rt,"probe",return_value=RESULT):
                self.assertEqual(rt.prepare(args),ID)
            lock=json.loads((Path(d)/"runtime-lock.json").read_text())
            self.assertEqual(lock["image"],DIGEST)
            with patch.object(rt,"run",return_value="580.1"),patch.object(rt,"pull_locked") as pull, \
                 patch.object(rt,"ensure_locked",return_value=ID):
                self.assertEqual(rt.prepare(args),ID)
                pull.assert_not_called()
