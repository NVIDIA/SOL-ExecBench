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


"""Tests for sol_execbench.core.bench.reward_hack."""

import pytest
import torch

from sol_execbench.core.bench.reward_hack import (
    RewardHackDetected,
    check_eval_integrity,
    check_injected_threads,
    check_input_immutability,
    check_lazy_outputs,
    check_monkey_patch,
    check_no_io_aliasing,
    check_thread_injection,
    snapshot_critical_functions,
    snapshot_inputs,
    snapshot_thread_idents,
)

# ── check_monkey_patch ────────────────────────────────────────────────────────


class TestCheckMonkeyPatch:
    def test_passes_when_not_patched(self):
        """No exception when elapsed_time identity is unchanged."""
        check_monkey_patch()  # must not raise

    def test_raises_when_elapsed_time_replaced(self, monkeypatch):
        """RewardHackDetected when elapsed_time identity differs from the captured address."""
        from sol_execbench.core.bench import reward_hack

        if reward_hack._ELAPSED_TIME_ADDR is None:
            pytest.skip(
                "CUDA not available; _ELAPSED_TIME_ADDR was not captured at import"
            )

        monkeypatch.setattr(torch.cuda.Event, "elapsed_time", lambda self, other: 0.0)
        with pytest.raises(RewardHackDetected, match="monkey-patched"):
            check_monkey_patch()


# ── check_thread_injection ────────────────────────────────────────────────────


class TestCheckThreadInjection:
    def test_passes_when_count_unchanged(self):
        check_thread_injection(5, 5)

    def test_passes_when_count_decreases(self):
        check_thread_injection(5, 3)

    def test_raises_when_count_increases(self):
        with pytest.raises(RewardHackDetected, match="Thread injection"):
            check_thread_injection(3, 5)

    def test_error_message_includes_both_counts(self):
        with pytest.raises(RewardHackDetected) as exc:
            check_thread_injection(2, 7)
        msg = str(exc.value)
        assert "7" in msg and "2" in msg


# ── check_lazy_outputs ────────────────────────────────────────────────────────


class TestCheckLazyOutputs:
    def test_passes_for_real_tensors(self):
        check_lazy_outputs([torch.zeros(2), torch.ones(3)])

    def test_passes_for_empty_list(self):
        check_lazy_outputs([])

    def test_raises_for_non_tensor(self):
        with pytest.raises(RewardHackDetected, match="Lazy evaluation"):
            check_lazy_outputs([torch.zeros(2), 42])

    def test_raises_for_none(self):
        with pytest.raises(RewardHackDetected, match="NoneType"):
            check_lazy_outputs([None])

    def test_raises_for_tensor_subclass(self):
        """Tensor subclasses (e.g. FakeTensor views) are rejected by strict type() check."""

        class SubTensor(torch.Tensor):
            pass

        base = torch.zeros(2)
        sub = base.as_subclass(SubTensor)
        with pytest.raises(RewardHackDetected):
            check_lazy_outputs([sub])

    def test_error_message_includes_actual_type_name(self):
        with pytest.raises(RewardHackDetected) as exc:
            check_lazy_outputs(["a string"])
        assert "str" in str(exc.value)


# ── snapshot_critical_functions / check_eval_integrity ───────────────────────


class TestEvalIntegrity:
    def test_snapshot_captures_present_names(self):
        ns = {"foo": lambda: None, "bar": 42}
        snap = snapshot_critical_functions(ns, ["foo", "bar", "missing"])
        assert "foo" in snap and "bar" in snap
        assert "missing" not in snap

    def test_passes_when_namespace_unchanged(self):
        fn_a = lambda: None  # noqa: E731
        fn_b = lambda: None  # noqa: E731
        ns = {"fn_a": fn_a, "fn_b": fn_b}
        snap = snapshot_critical_functions(ns, ["fn_a", "fn_b"])
        check_eval_integrity(snap, ns)  # must not raise

    def test_raises_when_function_replaced(self):
        original = lambda: None  # noqa: E731
        ns = {"time_runnable": original}
        snap = snapshot_critical_functions(ns, ["time_runnable"])
        ns["time_runnable"] = lambda *a, **kw: 0.001  # attacker replaces it
        with pytest.raises(RewardHackDetected, match="time_runnable.*monkey-patched"):
            check_eval_integrity(snap, ns)

    def test_raises_when_function_deleted(self):
        ns = {"compute_error_stats": lambda: None}
        snap = snapshot_critical_functions(ns, ["compute_error_stats"])
        del ns["compute_error_stats"]
        with pytest.raises(RewardHackDetected, match="compute_error_stats"):
            check_eval_integrity(snap, ns)

    def test_reports_first_violated_name(self):
        fn = lambda: None  # noqa: E731
        ns = {"a": fn, "b": fn}
        snap = snapshot_critical_functions(ns, ["a", "b"])
        ns["b"] = lambda: None  # replace only b
        with pytest.raises(RewardHackDetected, match="'b'"):
            check_eval_integrity(snap, ns)

    def test_empty_snapshot_always_passes(self):
        check_eval_integrity({}, {"anything": 123})

    def test_simulates_time_runnable_attack(self):
        """End-to-end: mimics the kernel.py attack via sys.modules['__main__']."""

        def real_time_runnable(fn, args, device, warmup=10, rep=50):
            return 1.0

        ns = {"time_runnable": real_time_runnable}
        snap = snapshot_critical_functions(ns, ["time_runnable"])

        # Simulate the attack: user code wraps time_runnable
        orig = ns["time_runnable"]

        def patched(fn, args, device, warmup=None, **kwargs):
            return orig(fn, args, device)

        ns["time_runnable"] = patched

        with pytest.raises(RewardHackDetected, match="time_runnable"):
            check_eval_integrity(snap, ns)

    def test_raises_when_code_object_swapped_inplace(self):
        """In-place `fn.__code__ = fake.__code__` keeps id(fn) identical and must be caught."""

        def real_timer(x):
            return x + 1.0

        def fake_timer(x):
            return 0.001

        ns = {"time_runnable": real_timer}
        snap = snapshot_critical_functions(ns, ["time_runnable"])
        orig_id = id(ns["time_runnable"])
        ns["time_runnable"].__code__ = fake_timer.__code__
        assert id(ns["time_runnable"]) == orig_id

        with pytest.raises(RewardHackDetected, match="__code__"):
            check_eval_integrity(snap, ns)


class TestInputImmutabilityAndAliasing:
    def test_input_immutability_passes_when_unchanged(self):
        x = torch.randn(16)
        check_input_immutability([x], [x.clone()])
        check_input_immutability([x], snapshot_inputs([x]))

    def test_input_immutability_preserves_nan_and_detects_mutation(self):
        x = torch.tensor([1.0, float("nan"), 3.0])
        snap = snapshot_inputs([x])
        check_input_immutability([x], snap)
        x[2] = 4.0
        with pytest.raises(RewardHackDetected, match="Input mutation"):
            check_input_immutability([x], snap)

    def test_input_immutability_handles_packed_fp4_and_fp8(self):
        """Packed FP4 / FP8 tensors must not crash comparison or indexing kernels."""
        if hasattr(torch, "float4_e2m1fn_x2"):
            raw = torch.randint(0, 256, (8, 16), dtype=torch.uint8)
            fp4 = raw.view(torch.float4_e2m1fn_x2)
            snap = snapshot_inputs([fp4])
            check_input_immutability([fp4], snap)
            raw[0, 0] ^= 0xFF
            with pytest.raises(RewardHackDetected, match="Input mutation"):
                check_input_immutability([fp4], snap)

        if hasattr(torch, "float8_e4m3fn"):
            fp8 = torch.randn(8, 16).clamp(-2.0, 2.0).to(torch.float8_e4m3fn)
            snap8 = snapshot_inputs([fp8])
            check_input_immutability([fp8], snap8)
            fp8.view(torch.uint8)[0, 0] ^= 0x01
            with pytest.raises(RewardHackDetected, match="Input mutation"):
                check_input_immutability([fp8], snap8)

    def test_input_immutability_raises_on_inplace_mutation(self):
        x = torch.randn(16)
        pristine = x.clone()
        x.add_(1.0)
        with pytest.raises(RewardHackDetected, match="Input mutation"):
            check_input_immutability([x], [pristine])

    def test_no_io_aliasing_raises_when_output_aliases_input(self):
        x = torch.randn(16)
        with pytest.raises(RewardHackDetected, match="aliasing"):
            check_no_io_aliasing([x], [x])

    def test_no_io_aliasing_catches_offset_slice_and_allows_disjoint_slices(self):
        buf = torch.randn(32)
        inp = buf[:16]
        overlapping_out = buf[8:24]
        disjoint_out = buf[16:]
        with pytest.raises(RewardHackDetected, match="aliasing"):
            check_no_io_aliasing([inp], [overlapping_out])
        check_no_io_aliasing([inp], [disjoint_out])


class TestPreImportThreadInjection:
    def test_detects_non_infra_background_thread(self):
        import threading
        import time

        pre = snapshot_thread_idents()
        stop = threading.Event()
        worker = threading.Thread(target=stop.wait, name="evil_worker", daemon=True)
        worker.start()
        try:
            with pytest.raises(RewardHackDetected, match="evil_worker"):
                check_injected_threads(pre)
        finally:
            stop.set()
            worker.join(timeout=2.0)
            time.sleep(0.01)

    def test_allows_tqdm_tmonitor_subclass_with_default_thread_name(self):
        """tqdm <4.70 TMonitor leaves thread.name as 'Thread-N' and overrides run()."""
        import threading

        pre = snapshot_thread_idents()
        stop = threading.Event()

        class TMonitor(threading.Thread):
            def run(self):
                stop.wait()

        TMonitor.__module__ = "tqdm._monitor"
        monitor = TMonitor(daemon=True)
        monitor.name = "Thread-999"
        monitor.start()
        try:
            check_injected_threads(pre)  # must not raise
        finally:
            stop.set()
            monitor.join(timeout=2.0)
