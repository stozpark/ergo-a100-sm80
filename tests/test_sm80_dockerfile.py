import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import sm80_dockerfile as df
from patch_sm80_qdq import blob_sha


class DockerfileTests(unittest.TestCase):
    def test_source_locked_dependency_removal(self):
        # Test the actual reviewed replacement blocks with synthetic unrelated
        # stages. The online pinned-source check tests the complete Dockerfile.
        raw=("FROM base AS extensions-build\nRUN echo deep_ep\nFROM base AS build\n"+
             "\n".join(old for old,_ in df.PATCHES)+
             "\nFROM vllm-base AS vllm-openai\n").encode()
        with patch.object(df,"UPSTREAM_BLOB",blob_sha(raw)):
            result=df.derive(raw).decode()
            self.assertIn("FROM vllm-base AS vllm-openai",result)
            self.assertNotIn("COPY --from=extensions-build",result)
            self.assertNotIn("ep_kernels/dist/*.whl",result)
            with self.assertRaises(ValueError):
                df.derive(raw+b"\n")

    def test_reject_unknown_source(self):
        with self.assertRaises(ValueError):
            df.derive(b"FROM unknown\n")
