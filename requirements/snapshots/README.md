# Exact observed environment inventories

These four package inventories were collected from the tested Linux x86_64 Python 3.11.15 environments in Phase 17B. The JSON records package metadata, including the verified Detectron2 Git origin/commit. They list 124, 17, 57 and 24 distributions respectively for the main, legacy OCR, vision models and experimental OCR environments.

These are **observed versions**, not a resolver-generated lockfile or a tested fresh installation recipe. In particular the CUDA-enabled PyTorch wheels require the matching package index (cu121 for main, cu128 for vision); Detectron2 is a native extension built against the main environment's PyTorch/CUDA setup. Install these in separate environments; the experimental OCR environment is optional. A full rebuild also requires local cached models, the original detector checkpoint and compatible system drivers. See [local release documentation](../../docs/local-release.md).

The inventories contain no wheel hashes, package index credentials, local machine paths or model weights. A newly provisioned installation has not been independently tested.
