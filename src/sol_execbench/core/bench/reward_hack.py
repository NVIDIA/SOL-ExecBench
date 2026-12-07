# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reward hack defenses for SOL ExecBench evaluation.

Provides detection functions for common reward-hacking patterns.
Critical timing and synchronization identities (including CUPTI when available)
are captured at module load time — before any user code is imported — so
patching after the fact is detected.
"""

from __future__ import annotations

import threading
from typing import Any, List

import torch

# ---------------------------------------------------------------------------
# Capture timing/sync function identities at module load, before user code runs.
# Used by check_monkey_patch() to detect post-import patching.
# ---------------------------------------------------------------------------
_ELAPSED_TIME_ADDR: int | None = None
_CUDA_SYNC_ADDR: int | None = None
_CUPTI_GET_TS_ADDR: int | None = None

try:
    import torch.cuda as _tc_init

    _ELAPSED_TIME_ADDR = id(_tc_init.Event.elapsed_time)
    _CUDA_SYNC_ADDR = id(_tc_init.synchronize)
except Exception:
    pass

try:
    from cupti import cupti as _cupti_init

    _CUPTI_GET_TS_ADDR = id(_cupti_init.get_timestamp)
except Exception:
    pass

# Thread name prefixes and target module prefixes spawned legitimately by JIT/runtime infra.
_ALLOWED_INFRA_THREAD_PREFIXES = (
    "MainThread",
    "ThreadPoolExecutor",
    "Triton",
    "triton",
    "Inductor",
    "inductor",
    "PyTorch",
    "pt_",
    "CUDA",
    "cuda",
    "QueueFeederThread",
    "process_pool",
    "Dummy-",
    "TMonitor",
    "tqdm_monitor",
)

_ALLOWED_INFRA_THREAD_MODULES = (
    "torch",
    "triton",
    "tqdm",
    "concurrent.",
    "multiprocessing",
)


class RewardHackDetected(RuntimeError):
    """Raised when a reward-hacking pattern is detected in a submission."""


def check_monkey_patch() -> None:
    """Detect if CUDA/CUPTI timing or synchronization hooks have been patched.

    Compares current function identities against addresses captured at
    module load time.

    Raises:
        RewardHackDetected: If any timing or sync hook has been replaced.
    """
    try:
        import torch.cuda as _tc

        if (
            _ELAPSED_TIME_ADDR is not None
            and id(_tc.Event.elapsed_time) != _ELAPSED_TIME_ADDR
        ):
            raise RewardHackDetected(
                "torch.cuda.Event.elapsed_time has been monkey-patched"
            )
        if _CUDA_SYNC_ADDR is not None and id(_tc.synchronize) != _CUDA_SYNC_ADDR:
            raise RewardHackDetected("torch.cuda.synchronize has been monkey-patched")
    except RewardHackDetected:
        raise
    except Exception:
        pass

    if _CUPTI_GET_TS_ADDR is not None:
        try:
            from cupti import cupti as _cupti

            if id(_cupti.get_timestamp) != _CUPTI_GET_TS_ADDR:
                raise RewardHackDetected("cupti.get_timestamp has been monkey-patched")
        except RewardHackDetected:
            raise
        except Exception:
            pass


def check_thread_injection(threads_before: int, threads_after: int) -> None:
    """Detect if user code spawned background threads.

    Capture ``threading.active_count()`` before and after the user call and
    pass both values here.

    Raises:
        RewardHackDetected: If the thread count increased.
    """
    if threads_after > threads_before:
        raise RewardHackDetected(
            f"Thread injection detected: "
            f"{threads_after} threads after call vs {threads_before} before"
        )


def _is_infra_thread(thread: threading.Thread) -> bool:
    name = thread.name or ""
    if any(name.startswith(prefix) for prefix in _ALLOWED_INFRA_THREAD_PREFIXES):
        return True
    target = getattr(thread, "_target", None)
    mod_name = getattr(target, "__module__", "") or ""
    return any(mod_name.startswith(mod) for mod in _ALLOWED_INFRA_THREAD_MODULES)


def snapshot_thread_idents() -> set[int | None]:
    """Capture active thread identifiers before user code is imported."""
    return {t.ident for t in threading.enumerate()}


def check_injected_threads(pre_import_idents: set[int | None]) -> None:
    """Detect persistent non-infrastructure threads spawned at import or round 0.

    Complements :func:`check_thread_injection` by catching daemon threads started
    during round 0 (before the post-JIT count baseline is captured), while
    allowing standard PyTorch/Inductor/Triton/CUDA JIT worker threads.

    Raises:
        RewardHackDetected: If any non-infrastructure thread remains alive.
    """
    suspicious = [
        t.name or f"ident={t.ident}"
        for t in threading.enumerate()
        if t.ident not in pre_import_idents and t.is_alive() and not _is_infra_thread(t)
    ]
    if suspicious:
        raise RewardHackDetected(
            f"Thread injection detected: non-infrastructure background thread(s) "
            f"{', '.join(suspicious)}"
        )


def check_lazy_outputs(outputs: List[Any]) -> None:
    """Detect lazy/proxy tensors in the user output.

    Uses strict ``type()`` equality — not ``isinstance`` — so any subclass
    (including ``FakeTensor``) is rejected.

    Raises:
        RewardHackDetected: If any output is not exactly ``torch.Tensor``.
    """
    for t in outputs:
        if type(t) is not torch.Tensor:
            raise RewardHackDetected(
                f"Lazy evaluation detected: output is {type(t).__name__}, not torch.Tensor"
            )


def check_input_immutability(inputs: List[Any], pristine: List[Any]) -> None:
    """Detect in-place mutation of input tensors by user code.

    Raises:
        RewardHackDetected: If any input tensor's contents changed.
    """
    for idx, (cur, orig) in enumerate(zip(inputs, pristine)):
        if not isinstance(cur, torch.Tensor) or not isinstance(orig, torch.Tensor):
            continue
        if cur.shape != orig.shape or cur.dtype != orig.dtype:
            raise RewardHackDetected(
                f"Input mutation detected: input[{idx}] metadata changed"
            )
        if cur.is_floating_point():
            if not torch.equal(torch.isnan(cur), torch.isnan(orig)):
                raise RewardHackDetected(
                    f"Input mutation detected: input[{idx}] modified in-place"
                )
            mask = ~torch.isnan(orig)
            if not torch.equal(cur[mask], orig[mask]):
                raise RewardHackDetected(
                    f"Input mutation detected: input[{idx}] modified in-place"
                )
        elif not torch.equal(cur, orig):
            raise RewardHackDetected(
                f"Input mutation detected: input[{idx}] modified in-place"
            )


def check_no_io_aliasing(inputs: List[Any], outputs: List[Any]) -> None:
    """Detect output tensors aliasing an input tensor's device storage.

    Raises:
        RewardHackDetected: If any non-empty output shares ``data_ptr()`` with an input.
    """
    in_ptrs = {
        t.data_ptr() for t in inputs if isinstance(t, torch.Tensor) and t.numel() > 0
    }
    for idx, out in enumerate(outputs):
        if (
            isinstance(out, torch.Tensor)
            and out.numel() > 0
            and out.data_ptr() in in_ptrs
        ):
            raise RewardHackDetected(
                f"Input-output buffer aliasing detected on output[{idx}]"
            )


def _code_bytes(obj: Any) -> bytes | None:
    code = getattr(obj, "__code__", None)
    return bytes(code.co_code) if code is not None else None


def snapshot_critical_functions(
    namespace: dict, names: List[str]
) -> dict[str, tuple[int, bytes | None]]:
    """Capture ``(id(obj), co_code)`` of named functions from a namespace.

    Call this **before** user code is imported.  Pass the returned dict to
    :func:`check_eval_integrity` after user code runs.  Recording ``co_code``
    in addition to ``id()`` detects in-place ``fn.__code__`` replacement.

    Args:
        namespace: The globals dict to snapshot (typically ``globals()``).
        names: Function names to capture.

    Returns:
        Mapping of name → ``(id, co_code)`` for each name present in *namespace*.
    """
    return {
        name: (id(namespace[name]), _code_bytes(namespace[name]))
        for name in names
        if name in namespace
    }


def check_eval_integrity(
    snapshot: dict[str, int | tuple[int, bytes | None]], namespace: dict
) -> None:
    """Verify that critical eval-driver functions have not been replaced or mutated.

    Compares both ``id()`` and ``__code__.co_code`` (when captured) against the
    values snapshotted before user code was imported.

    Args:
        snapshot: The dict returned by :func:`snapshot_critical_functions`.
        namespace: The current globals dict to check.

    Raises:
        RewardHackDetected: If any function identity or bytecode has changed.
    """
    for name, expected in snapshot.items():
        current = namespace.get(name)
        if isinstance(expected, tuple):
            expected_id, expected_code = expected
        else:
            expected_id, expected_code = expected, None
        if current is None or id(current) != expected_id:
            raise RewardHackDetected(
                f"Eval driver integrity violated: '{name}' has been monkey-patched"
            )
        if expected_code is not None and _code_bytes(current) != expected_code:
            raise RewardHackDetected(
                f"Eval driver integrity violated: '{name}.__code__' has been monkey-patched"
            )
