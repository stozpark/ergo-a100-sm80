#!/usr/bin/env python3
"""Derive an SM80-only build from the exact reviewed upstream Dockerfile.

Remove the hard-wired DeepEP extension wheel build/install dependencies.
They target SM90a/SM100a and are unnecessary for the NCCL allgather /
reduce-scatter path. Keep the normal vLLM CUDA and FA2 build intact.
"""
from patch_sm80_qdq import blob_sha

UPSTREAM_BLOB = "f610be980ff30af42f99a56e9613446257746213"
PATCHES = (
    ("# Copy extension wheels from extensions-build stage for later use\nCOPY --from=extensions-build /tmp/ep_kernels_workspace/dist /tmp/ep_kernels_workspace/dist\n\n# Record the EP kernels wheel checksum for the same cache-busting purpose.\nRUN sha256sum /tmp/ep_kernels_workspace/dist/*.whl \\\n    > /tmp/ep_kernels_workspace/dist/wheels.sha256\n",
     "# Ergo SM80: omit Hopper/Blackwell-only DeepEP wheel build dependency; use NCCL allgather/reducescatter.\n"),
    ("COPY --from=build /tmp/ep_kernels_workspace/dist/wheels.sha256 /tmp/ep-kernels-wheels.sha256\nRUN --mount=type=bind,from=build,src=/tmp/ep_kernels_workspace/dist,target=/vllm-workspace/ep_kernels/dist \\\n    --mount=type=cache,target=/opt/uv/cache \\\n    uv pip install --system ep_kernels/dist/*.whl --verbose \\\n        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.')\n",
     "# Ergo SM80: omit Hopper/Blackwell-only DeepEP wheel installation; use NCCL allgather/reducescatter.\n"),
    ("COPY --from=build /tmp/ep_kernels_workspace/dist/wheels.sha256 /tmp/ep-kernels-wheels.sha256\nRUN --mount=type=bind,from=build,src=/tmp/ep_kernels_workspace/dist,target=/vllm-workspace/ep_kernels/dist \\\n    --mount=type=cache,target=/opt/uv/cache \\\n    uv pip install --system ep_kernels/dist/*.whl --verbose \\\n        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \\\n        --extra-index-url https://pypi.org/simple \\\n        --index-strategy unsafe-first-match\n",
     "# Ergo SM80: omit Hopper/Blackwell-only DeepEP wheel installation; use NCCL allgather/reducescatter.\n"),
)


def derive(raw):
    if blob_sha(raw)!=UPSTREAM_BLOB:
        raise ValueError("unreviewed upstream Dockerfile")
    source=raw.decode()
    for old,new in PATCHES:
        if source.count(old)!=1:
            raise ValueError("Dockerfile patch anchor mismatch")
        source=source.replace(old,new,1)
    for forbidden in ("COPY --from=extensions-build", "ep_kernels/dist/*.whl",
                      "COPY --from=build /tmp/ep_kernels_workspace"):
        if forbidden in source:
            raise ValueError(f"remaining unsupported build dependency: {forbidden}")
    return source.encode()
