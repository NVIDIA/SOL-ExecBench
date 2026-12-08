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

import hashlib
import threading
from dataclasses import dataclass
from typing import Any, List

import torch

# ---------------------------------------------------------------------------
# Capture timing/sync function identities at module load, before user code runs.
# Keep strong references alongside id() so GC cannot recycle addresses.
# Used by check_monkey_patch() to detect post-import patching.
# ---------------------------------------------------------------------------
_ELAPSED_TIME_ADDR: int | None = None
_ELAPSED_TIME_REF: Any = None
_CUDA_SYNC_ADDR: int | None = None
_CUDA_SYNC_REF: Any = None
_CUPTI_GET_TS_ADDR: int | None = None
_CUPTI_GET_TS_REF: Any = None

try:
    import torch.cuda as _tc_init

    _ELAPSED_TIME_REF = _tc_init.Event.elapsed_time
    _ELAPSED_TIME_ADDR = id(_ELAPSED_TIME_REF)
    _CUDA_SYNC_REF = _tc_init.synchronize
    _CUDA_SYNC_ADDR = id(_CUDA_SYNC_REF)
except Exception:
    pass

try:
    from cupti import cupti as _cupti_init

    _CUPTI_GET_TS_REF = _cupti_init.get_timestamp
    _CUPTI_GET_TS_ADDR = id(_CUPTI_GET_TS_REF)
except Exception:
    pass

# Thread name/class prefixes and module prefixes spawned legitimately by JIT/runtime infra.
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

_IMMUTABILITY_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB bounded D2H digest window


@dataclass(frozen=True)
class _TensorByteSnapshot:
    """Compact dtype-agnostic fingerprint of a tensor's metadata and raw bytes."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    digest: bytes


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
    # Subclasses such as tqdm <4.70 TMonitor leave thread.name at Python's
    # default ("Thread-N") and override run() instead of setting _target.
    cls = type(thread)
    cls_name = cls.__name__ or ""
    if any(cls_name.startswith(prefix) for prefix in _ALLOWED_INFRA_THREAD_PREFIXES):
        return True
    cls_mod = getattr(cls, "__module__", "") or ""
    if any(cls_mod.startswith(mod) for mod in _ALLOWED_INFRA_THREAD_MODULES):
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


def _tensor_raw_byte_digest(
    tensor: torch.Tensor, chunk_bytes: int = _IMMUTABILITY_CHUNK_BYTES
) -> bytes:
    """Compute a dtype-agnostic BLAKE2b digest of a tensor's logical raw bytes.

    Operates on a contiguous ``torch.uint8`` byte view in bounded chunks so it
    supports every PyTorch dtype (including packed FP4 ``float4_e2m1fn_x2``,
    FP8, BF16, complex, and NaN bit patterns) without requiring dtype-specific
    CUDA comparison/indexing kernels or keeping full GPU clones resident.
    """
    t = tensor.detach()
    if t.numel() == 0:
        return b""
    if not t.is_contiguous():
        t = t.contiguous()
    flat_u8 = t.reshape(-1).view(torch.uint8)
    hasher = hashlib.blake2b(digest_size=32)
    nbytes = flat_u8.numel()
    for start in range(0, nbytes, chunk_bytes):
        chunk = flat_u8[start : start + chunk_bytes]
        if chunk.device.type != "cpu":
            chunk = chunk.cpu()
        hasher.update(memoryview(chunk.numpy()))
    return hasher.digest()


def snapshot_inputs(inputs: List[Any]) -> List[Any]:
    """Capture compact metadata + raw-byte digests for input tensors.

    Unlike full tensor cloning, snapshots occupy ~32 bytes per tensor on host
    memory, avoid peak GPU memory doubling, and support packed FP4/FP8 dtypes.
    """
    snaps: List[Any] = []
    for item in inputs:
        if isinstance(item, torch.Tensor):
            snaps.append(
                _TensorByteSnapshot(
                    shape=tuple(item.shape),
                    dtype=item.dtype,
                    device=item.device,
                    digest=_tensor_raw_byte_digest(item),
                )
            )
        else:
            snaps.append(None)
    return snaps


def check_input_immutability(inputs: List[Any], pristine: List[Any]) -> None:
    """Detect in-place mutation of input tensors by user code.

    Accepts either compact snapshots returned by :func:`snapshot_inputs` or
    cloned ``torch.Tensor`` baselines for backwards compatibility.

    Raises:
        RewardHackDetected: If any input tensor's metadata or raw bytes changed.
    """
    for idx, (cur, orig) in enumerate(zip(inputs, pristine)):
        if not isinstance(cur, torch.Tensor):
            continue
        if isinstance(orig, _TensorByteSnapshot):
            if (
                tuple(cur.shape) != orig.shape
                or cur.dtype != orig.dtype
                or cur.device != orig.device
            ):
                raise RewardHackDetected(
                    f"Input mutation detected: input[{idx}] metadata changed"
                )
            if _tensor_raw_byte_digest(cur) != orig.digest:
                raise RewardHackDetected(
                    f"Input mutation detected: input[{idx}] modified in-place"
                )
        elif isinstance(orig, torch.Tensor):
            if (
                cur.shape != orig.shape
                or cur.dtype != orig.dtype
                or cur.device != orig.device
            ):
                raise RewardHackDetected(
                    f"Input mutation detected: input[{idx}] metadata changed"
                )
            if _tensor_raw_byte_digest(cur) != _tensor_raw_byte_digest(orig):
                raise RewardHackDetected(
                    f"Input mutation detected: input[{idx}] modified in-place"
                )


def _storage_byte_range(
    tensor: torch.Tensor,
) -> tuple[torch.device, int, int, int] | None:
    """Return ``(device, storage_ptr, start_byte, end_byte)`` for a non-empty tensor."""
    if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
        return None
    storage = tensor.untyped_storage()
    base_ptr = int(storage.data_ptr())
    elem_size = int(tensor.element_size())
    offset_bytes = int(tensor.storage_offset()) * elem_size
    span_elems = 1
    for size, stride in zip(tensor.shape, tensor.stride()):
        if size > 1:
            span_elems += (size - 1) * abs(int(stride))
    start = base_ptr + offset_bytes
    end = start + span_elems * elem_size
    return (tensor.device, base_ptr, start, end)


def check_no_io_aliasing(inputs: List[Any], outputs: List[Any]) -> None:
    """Detect output tensors whose physical storage overlaps any input tensor.

    Compares actual device storage byte intervals (accounting for storage
    offset and stride span) so both offset-slice aliasing is caught and
    disjoint slices from a shared allocator arena are not falsely flagged.

    Raises:
        RewardHackDetected: If any non-empty output overlaps an input's storage.
    """
    in_ranges = [rng for t in inputs if (rng := _storage_byte_range(t)) is not None]
    for idx, out in enumerate(outputs):
        out_rng = _storage_byte_range(out)
        if out_rng is None:
            continue
        out_dev, out_base, out_start, out_end = out_rng
        for in_dev, in_base, in_start, in_end in in_ranges:
            if (
                out_dev == in_dev
                and out_base == in_base
                and out_start < in_end
                and in_start < out_end
            ):
                raise RewardHackDetected(
                    f"Input-output buffer aliasing detected on output[{idx}]"
                )


def _code_bytes(obj: Any) -> bytes | None:
    code = getattr(obj, "__code__", None)
    return bytes(code.co_code) if code is not None else None


def snapshot_critical_functions(
    namespace: dict, names: List[str]
) -> dict[str, tuple[int, bytes | None, Any, Any]]:
    """Capture identity, bytecode, and strong references of named functions.

    Call this **before** user code is imported.  Pass the returned dict to
    :func:`check_eval_integrity` after user code runs.  Recording strong
    references to the function and its ``__code__`` object prevents address
    reuse across GC cycles and detects in-place ``fn.__code__`` replacement
    (including constant/name changes).

    Args:
        namespace: The globals dict to snapshot (typically ``globals()``).
        names: Function names to capture.

    Returns:
        Mapping of name → ``(id, co_code, fn_ref, code_ref)``.
    """
    return {
        name: (
            id(namespace[name]),
            _code_bytes(namespace[name]),
            namespace[name],
            getattr(namespace[name], "__code__", None),
        )
        for name in names
        if name in namespace
    }


def check_eval_integrity(
    snapshot: dict[
        str,
        int | tuple[int, bytes | None] | tuple[int, bytes | None, Any, Any],
    ],
    namespace: dict,
) -> None:
    """Verify that critical eval-driver functions have not been replaced or mutated.

    Compares ``id()``, ``__code__`` object identity, and ``__code__.co_code``
    against the snapshot captured before user code was imported (backwards
    compatible with legacy ``int`` and 2-tuple snapshots).

    Args:
        snapshot: The dict returned by :func:`snapshot_critical_functions`.
        namespace: The current globals dict to check.

    Raises:
        RewardHackDetected: If any function identity or code object has changed.
    """
    for name, expected in snapshot.items():
        current = namespace.get(name)
        expected_code_obj = None
        if isinstance(expected, tuple):
            expected_id = expected[0]
            expected_code = expected[1] if len(expected) > 1 else None
            expected_code_obj = expected[3] if len(expected) > 3 else None
        else:
            expected_id, expected_code = expected, None
        if current is None or id(current) != expected_id:
            raise RewardHackDetected(
                f"Eval driver integrity violated: '{name}' has been monkey-patched"
            )
        if (
            expected_code_obj is not None
            and getattr(current, "__code__", None) is not expected_code_obj
        ):
            raise RewardHackDetected(
                f"Eval driver integrity violated: '{name}.__code__' has been monkey-patched"
            )
        if expected_code is not None and _code_bytes(current) != expected_code:
            raise RewardHackDetected(
                f"Eval driver integrity violated: '{name}.__code__' has been monkey-patched"
            )
