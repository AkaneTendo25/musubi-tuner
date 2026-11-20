# SPDX-License-Identifier: Apache-2.0
"""Self-contained Quartet-II NVFP4 runtime for H3 training.

Vendored Apache-2.0 sources from IST-DASLab/Quartet-II (see LICENSE/NOTICE).
Importing this package is always safe: no CUDA, compiler or external-package
dependency is touched at import time. The native library is compiled lazily
with the system nvcc on first NVFP4 use; ordinary BF16 paths never reach it.
"""

from ._build import ensure_built

__all__ = ["ensure_built"]
