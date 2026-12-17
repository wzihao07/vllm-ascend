# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU harness for the hisparse kv-transfer suites.

The hisparse bindings and geometry paths gate on ``fused_ops_enabled()``,
which reads the global AscendConfig since the fused switch moved off the
environment (2c71844d2). These CPU tests drive bindings and geometry, not
the fused gate itself, so initialize the config the way the worker would:
an ``additional_config`` without ``hisparse_fused`` selects the native
path, matching the pre-gate behavior these suites were written against.
"""

from unittest.mock import MagicMock

import pytest

from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config


@pytest.fixture(autouse=True)
def _ascend_config_for_cpu_suite():
    cfg = MagicMock()
    cfg.parallel_config = MagicMock()
    cfg.parallel_config.tensor_parallel_size = 1
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.compilation_config = MagicMock()
    cfg.compilation_config.pass_config = MagicMock()
    cfg.compilation_config.pass_config.enable_sp = False
    cfg.speculative_config.num_speculative_tokens = 0
    cfg.additional_config = {}
    init_ascend_config(cfg)
    yield
    clear_ascend_config()
