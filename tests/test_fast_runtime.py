"""Unit tests for precision protection, FLA autotuner cache management, fused prefill, CUDA Graphs, and executor startup."""

from __future__ import annotations

from contextlib import ExitStack
import importlib.util
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

from sensenova_decision.fast_runtime import (
    DEFAULT_GRAPH_BUCKETS,
    FLA_8_KERNEL_SPECS,
    build_bucket_mask_and_readout,
    configure_fla_kernels,
    has_expandable_segments,
    is_high_smem_capability,
    probe_linear_attention_fast_path,
    resolve_cuda_graph_mode,
    select_bucket,
    unconfigure_fla_kernels,
)

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


def _build_small_decision_model():
    import torch
    from sensenova_decision.model import DecisionModel

    backbone = {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "pad_token_id": 0,
        },
        "vision_config": {
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "in_channels": 3,
            "out_hidden_size": 32,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 16,
        },
        "image_token_id": 10,
        "video_token_id": 11,
        "vision_start_token_id": 12,
        "vision_end_token_id": 13,
    }
    head = {
        "num_classes": 16,
        "bbox": {"intermediate_size": 16, "confidence_size": 16},
        "temporal": {"intermediate_size": 16, "confidence_size": 16},
    }
    torch.manual_seed(7)
    model = DecisionModel(backbone, head)
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5RMSNormGated,
            torch_chunk_gated_delta_rule,
        )
    except ImportError:
        Qwen3_5RMSNormGated = None
        torch_chunk_gated_delta_rule = None
    if torch_chunk_gated_delta_rule is not None:
        for layer in getattr(model.model.language_model, "layers", ()) or ():
            la = getattr(layer, "linear_attn", None)
            if la is not None and not la.conv1d.weight.is_cuda:
                la.causal_conv1d_fn = None
                la.causal_conv1d_update = None
                la.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
                if Qwen3_5RMSNormGated is not None and type(la.norm).__module__.startswith("fla."):
                    py_norm = Qwen3_5RMSNormGated(la.head_v_dim, eps=la.norm.eps)
                    py_norm.weight.data.copy_(la.norm.weight.data)
                    la.norm = py_norm
    model.eval()
    return model


class LightweightImportAndBucketMathTests(unittest.TestCase):
    def test_lazy_imports_keep_torch_and_triton_unloaded_in_stdlib_paths(self):
        code = (
            "import sys\n"
            "import decision_openapi\n"
            "import sensenova_decision\n"
            "import sensenova_decision.calibration\n"
            "import sensenova_decision.fast_runtime\n"
            "import serve_sensenova_decision\n"
            "assert 'torch' not in sys.modules, list(sys.modules)\n"
            "assert 'triton' not in sys.modules, list(sys.modules)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_bucket_selection_and_padding_mask_readout_bounds(self):
        self.assertEqual(select_bucket(1), 192)
        self.assertEqual(select_bucket(192), 192)
        self.assertEqual(select_bucket(193), 256)
        self.assertEqual(select_bucket(4096), 4096)
        self.assertIsNone(select_bucket(4097))
        self.assertEqual(len(DEFAULT_GRAPH_BUCKETS), 10)

        spec = build_bucket_mask_and_readout(seq_len=5, bucket_len=8, readout_positions=None)
        self.assertEqual(spec["valid_mask"], [True, True, True, True, True, False, False, False])
        self.assertEqual(spec["readout_slots"], [4, 4, 4, 4])
        self.assertEqual(spec["out_count"], 1)

        bbox_spec = build_bucket_mask_and_readout(seq_len=10, bucket_len=16, readout_positions=[1, 3, 6, 8])
        self.assertEqual(bbox_spec["readout_slots"], [1, 3, 6, 8])
        self.assertEqual(bbox_spec["out_count"], 4)

        with self.assertRaises(ValueError):
            build_bucket_mask_and_readout(seq_len=6, bucket_len=8, readout_positions=[6])

        for bad_positions in ([True, 2], [2.8], [1 + 0j]):
            with self.subTest(bad_positions=bad_positions):
                with self.assertRaises(ValueError):
                    build_bucket_mask_and_readout(seq_len=6, bucket_len=8, readout_positions=bad_positions)
        for bad_len in (True, False, 3.5):
            with self.subTest(bad_len=bad_len):
                with self.assertRaises(ValueError):
                    select_bucket(bad_len)

        self.assertTrue(has_expandable_segments({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}))
        self.assertFalse(has_expandable_segments({"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"}))
        self.assertEqual(resolve_cuda_graph_mode("lazy", env={"SENSENOVA_CUDA_GRAPH": "off"}), "off")

    def test_executor_startup_timeout_rejects_non_finite_and_non_positive_values(self):
        from sensenova_decision.fast_runtime.executor import SingleThreadInferenceExecutor

        for invalid_timeout in (
            0,
            -1.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
            "30",
        ):
            with self.subTest(startup_timeout=invalid_timeout):
                with self.assertRaises(ValueError):
                    SingleThreadInferenceExecutor(device="cpu", startup_timeout=invalid_timeout)

        exec_inst = SingleThreadInferenceExecutor(device="cpu", use_cuda_stream=False, startup_timeout=2.0)
        try:
            nested_val = exec_inst.submit(
                lambda: exec_inst.submit(lambda: exec_inst.submit(lambda: 9))
            )
            self.assertEqual(nested_val, 9)
        finally:
            exec_inst.close()


class FLAAutotunerCacheTests(unittest.TestCase):
    def tearDown(self):
        unconfigure_fla_kernels()

    @staticmethod
    def _make_independent_fla_modules(*, rename_delta_key: bool = False, none_low_stage: bool = False):
        class FakeConfig:
            def __init__(self, kwargs, num_warps=4, num_stages=3, num_ctas=1):
                self.kwargs = dict(kwargs)
                self.num_warps = num_warps
                self.num_stages = num_stages
                self.num_ctas = num_ctas

        class FakeAutotuner:
            def __init__(self, name, keys, configs):
                self.__name__ = name
                self.keys = list(keys)
                self.configs = list(configs)
                self.cache = {}

        delta_keys = (
            ["H", "HV", "K", "V", "BT", "STATE_V_FIRST"]
            if rename_delta_key
            else ["H", "K", "V", "BT", "USE_EXP2", "TRANSPOSE_STATE"]
        )
        low_solve_stage = None if none_low_stage else 2

        tuners = {
            ("fla.ops.utils.solve_tril", "merge_16x16_to_64x64_inverse_kernel"): FakeAutotuner(
                "merge_16x16_to_64x64_inverse_kernel",
                ["H", "BT", "IS_VARLEN"],
                [
                    FakeConfig({"DOT_PRECISION": "ieee"}, num_warps=8, num_stages=4),
                    FakeConfig({"DOT_PRECISION": "ieee"}, num_warps=4, num_stages=low_solve_stage),
                ],
            ),
            ("fla.ops.common.chunk_o", "chunk_fwd_kernel_o"): FakeAutotuner(
                "chunk_fwd_kernel_o",
                ["H", "K", "V", "BT", "TRANSPOSE_STATE"],
                [FakeConfig({"BK": 32, "BV": 32}, num_warps=2, num_stages=3)],
            ),
            ("fla.ops.common.chunk_delta_h", "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"): FakeAutotuner(
                "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
                delta_keys,
                [FakeConfig({"BV": 32}, num_warps=4, num_stages=4)],
            ),
            ("fla.ops.utils.cumsum", "chunk_local_cumsum_scalar_kernel"): FakeAutotuner(
                "chunk_local_cumsum_scalar_kernel",
                ["B", "H", "BT", "IS_VARLEN", "REVERSE"],
                [FakeConfig({}, num_warps=1, num_stages=2)],
            ),
            ("fla.ops.common.chunk_scaled_dot_kkt", "chunk_scaled_dot_kkt_fwd_kernel"): FakeAutotuner(
                "chunk_scaled_dot_kkt_fwd_kernel",
                ["H", "K", "BT", "IS_VARLEN"],
                [FakeConfig({"BK": 128}, num_warps=8, num_stages=4)],
            ),
            ("fla.modules.l2norm", "l2norm_fwd_kernel"): FakeAutotuner(
                "l2norm_fwd_kernel",
                ["D", "NB"],
                [
                    FakeConfig({"BT": 8}, num_warps=2, num_stages=2),
                    FakeConfig({"BT": 8}, num_warps=1, num_stages=2),
                ],
            ),
            ("fla.modules.fused_norm_gate", "layer_norm_gated_fwd_kernel"): FakeAutotuner(
                "layer_norm_gated_fwd_kernel",
                ["D", "NB", "IS_RMS_NORM", "STORE_RESIDUAL_OUT", "HAS_RESIDUAL", "HAS_WEIGHT"],
                [
                    FakeConfig({"BT": 32}, num_warps=16, num_stages=2),
                    FakeConfig({"BT": 32}, num_warps=4, num_stages=2),
                ],
            ),
            ("fla.ops.gated_delta_rule.wy_fast", "recompute_w_u_fwd_kernel"): FakeAutotuner(
                "recompute_w_u_fwd_kernel",
                ["H", "K", "V", "BT", "BK", "BV", "IS_VARLEN"],
                [FakeConfig({}, num_warps=4, num_stages=4)],
            ),
        }

        modules = {}
        for (mod_path, attr), tuner in tuners.items():
            mod = modules.setdefault(mod_path, types.SimpleNamespace())
            setattr(mod, attr, tuner)
        return modules, tuners

    def test_non_cuda_device_skips_fla_cache_seeding(self):
        res = configure_fla_kernels(device="cpu")
        self.assertFalse(res["configured"])
        self.assertEqual(res["reason"], "device_cpu")

    def test_ordered_signature_verification_and_external_key_preservation(self):
        self.assertEqual(len({s.kernel_attr for s in FLA_8_KERNEL_SPECS}), 8)
        modules, tuners = self._make_independent_fla_modules(rename_delta_key=True)
        solve_tuner = tuners[("fla.ops.utils.solve_tril", "merge_16x16_to_64x64_inverse_kernel")]
        pre_existing_cfg = object()
        solve_tuner.cache[("pre_existing_user_key",)] = pre_existing_cfg

        res = configure_fla_kernels(
            device="cuda:0",
            device_capability=(9, 0),
            max_shared_mem_bytes=227 * 1024,
            module_loader=modules.__getitem__,
        )
        self.assertTrue(res["configured"])
        self.assertEqual(
            res["skipped"]["chunk_gated_delta_rule_fwd_kernel_h_blockdim64"],
            "autotune_key_signature_mismatch",
        )
        self.assertEqual(len(res["pinned_kernels"]), 7)

        runtime_tuned_cfg = object()
        solve_tuner.cache[("runtime_autotuned_seq8192",)] = runtime_tuned_cfg

        unconfigure_fla_kernels()
        self.assertIs(solve_tuner.cache.get(("pre_existing_user_key",)), pre_existing_cfg)
        self.assertIs(solve_tuner.cache.get(("runtime_autotuned_seq8192",)), runtime_tuned_cfg)
        self.assertEqual(len(solve_tuner.cache), 2)

    def test_low_smem_none_stages_and_heterogeneous_conflict_eviction(self):
        self.assertTrue(is_high_smem_capability((9, 0), 227 * 1024))
        self.assertFalse(is_high_smem_capability((8, 9), 99 * 1024))
        self.assertFalse(is_high_smem_capability((12, 0), 99 * 1024))

        modules_none, tuners_none = self._make_independent_fla_modules(none_low_stage=True)
        res_none = configure_fla_kernels(
            device="cuda:0",
            device_capability=(8, 9),
            max_shared_mem_bytes=99 * 1024,
            module_loader=modules_none.__getitem__,
        )
        self.assertFalse(res_none["configured"])
        self.assertEqual(
            res_none["skipped"]["merge_16x16_to_64x64_inverse_kernel"],
            "deferred_to_autotune_low_smem",
        )
        unconfigure_fla_kernels()

        modules_shared, tuners_shared = self._make_independent_fla_modules()
        res_sm90 = configure_fla_kernels(
            device="cuda:0",
            device_capability=(9, 0),
            max_shared_mem_bytes=227 * 1024,
            module_loader=modules_shared.__getitem__,
        )
        self.assertEqual(len(res_sm90["pinned_kernels"]), 8)

        res_sm89 = configure_fla_kernels(
            device="cuda:1",
            device_capability=(8, 9),
            max_shared_mem_bytes=99 * 1024,
            module_loader=modules_shared.__getitem__,
        )
        self.assertFalse(res_sm89["configured"])
        self.assertEqual(res_sm89["reason"], "heterogeneous_capability_conflict")
        for tuner in tuners_shared.values():
            self.assertEqual(tuner.cache, {})

    def test_fast_path_probe_does_not_leak_exception_paths(self):
        orig_import = importlib.import_module

        def fake_import(name, *args, **kwargs):
            if name == "transformers.models.qwen3_5.modeling_qwen3_5":
                raise ImportError("cannot load /private/internal/host/modeling_qwen3_5.so")
            return orig_import(name, *args, **kwargs)

        import sensenova_decision.fast_runtime.fla_cache as fla_mod

        fla_mod.importlib.import_module = fake_import
        try:
            info = probe_linear_attention_fast_path(log=False)
        finally:
            fla_mod.importlib.import_module = orig_import

        self.assertFalse(info["fast_path_ready"])
        self.assertEqual(info["reason"], "qwen35_import_failed")
        self.assertEqual(info["error_type"], "ImportError")
        self.assertNotIn("probe_error", info)
        self.assertNotIn("/private/internal", str(info))

    def test_version_guard_positive_int_identity_ownership_and_dual_leases(self):
        from sensenova_decision.fast_runtime.fla_cache import (
            _safe_positive_int,
            release_fla_lease,
        )

        for invalid_int in (None, True, False, 0, -1, 2.5, "4"):
            self.assertIsNone(_safe_positive_int(invalid_int))
        self.assertEqual(_safe_positive_int(4), 4)

        modules, tuners = self._make_independent_fla_modules()

        res_unverified = configure_fla_kernels(
            device="cuda:0",
            device_capability=(9, 0),
            max_shared_mem_bytes=227 * 1024,
            module_loader=modules.__getitem__,
            fla_version="0.6.2",
            triton_version="3.9.0",
        )
        self.assertFalse(res_unverified["configured"])
        self.assertEqual(res_unverified["reason"], "unverified_fla_or_triton_version")

        res_low = configure_fla_kernels(
            device="cuda:0",
            device_capability=(8, 9),
            max_shared_mem_bytes=99 * 1024,
            module_loader=modules.__getitem__,
        )
        self.assertFalse(res_low["configured"])
        self.assertEqual(res_low["reason"], "deferred_to_autotune_low_smem")
        self.assertEqual(res_low["seeded_cache_keys"], 0)

        res1 = configure_fla_kernels(
            device="cuda:0",
            device_capability=(9, 0),
            max_shared_mem_bytes=227 * 1024,
            module_loader=modules.__getitem__,
            lease_id="predictor-1",
        )
        self.assertTrue(res1["configured"])
        self.assertEqual(res1["selected_specs"], 12)
        self.assertEqual(res1["seeded_cache_keys"], 13)
        self.assertEqual(res1["active_leases"], 1)

        solve_tuner = tuners[("fla.ops.utils.solve_tril", "merge_16x16_to_64x64_inverse_kernel")]
        target_key = next(iter(solve_tuner.cache))
        external_override = object()
        solve_tuner.cache[target_key] = external_override

        res2 = configure_fla_kernels(
            device="cuda:0",
            device_capability=(9, 0),
            max_shared_mem_bytes=227 * 1024,
            module_loader=modules.__getitem__,
            lease_id="predictor-2",
        )
        self.assertTrue(res2["configured"])
        self.assertEqual(res2["active_leases"], 2)
        self.assertIs(solve_tuner.cache[target_key], external_override)

        rel2 = release_fla_lease("predictor-2")
        self.assertEqual(rel2["active_leases"], 1)
        self.assertEqual(rel2["restored_keys"], 0)

        rel1 = release_fla_lease("predictor-1")
        self.assertEqual(rel1["active_leases"], 0)
        self.assertEqual(rel1["restored_keys"], 12)
        self.assertEqual(solve_tuner.cache, {target_key: external_override})

    def test_strict_stage_matching_and_unknown_gpu_visibility_skip_seeding(self):
        from contextlib import nullcontext
        import sensenova_decision.fast_runtime.fla_cache as fla_mod

        for bad_stage in (None, 2, 2.0, 3.0, 0, -1, False, True, 4):
            unconfigure_fla_kernels()
            modules, tuners = self._make_independent_fla_modules()
            chunk_o_tuner = tuners[("fla.ops.common.chunk_o", "chunk_fwd_kernel_o")]
            chunk_o_tuner.configs[0].num_stages = bad_stage
            res = configure_fla_kernels(
                device="cuda:0",
                device_capability=(9, 0),
                max_shared_mem_bytes=227 * 1024,
                module_loader=modules.__getitem__,
            )
            self.assertEqual(
                res["skipped"].get("chunk_fwd_kernel_o"),
                "config_not_in_autotuner",
                f"Unexpectedly accepted bad_stage={bad_stage!r}",
            )
            self.assertEqual(chunk_o_tuner.cache, {})
            self.assertEqual(res["selected_specs"], 11)

        self.assertFalse(is_high_smem_capability((9, 0), 0))
        self.assertFalse(is_high_smem_capability((9, 0), None))
        self.assertFalse(is_high_smem_capability((9, 0), -1))
        unconfigure_fla_kernels()
        modules_zero, tuners_zero = self._make_independent_fla_modules()
        res_zero = configure_fla_kernels(
            device="cuda:0",
            device_capability=(9, 0),
            max_shared_mem_bytes=0,
            module_loader=modules_zero.__getitem__,
        )
        self.assertFalse(res_zero["configured"])
        self.assertEqual(res_zero["reason"], "unknown_cuda_device_properties")
        for tuner in tuners_zero.values():
            self.assertEqual(tuner.cache, {})

        def _make_fake_torch(*, card0_raises: bool = False, smem0: int = 227 * 1024, cap0=(9, 0)):
            class _FakeCuda:
                @staticmethod
                def is_available():
                    return True

                @staticmethod
                def device_count():
                    return 2

                @staticmethod
                def current_device():
                    return 1

                @staticmethod
                def device(_idx):
                    return nullcontext()

                @staticmethod
                def get_device_capability(idx):
                    if idx == 0 and card0_raises:
                        raise RuntimeError("peer GPU 0 query failed")
                    return cap0 if idx == 0 else (9, 0)

                @staticmethod
                def get_device_properties(idx):
                    if idx == 0 and card0_raises:
                        raise RuntimeError("peer GPU 0 properties failed")
                    smem = smem0 if idx == 0 else 227 * 1024
                    return types.SimpleNamespace(shared_memory_per_block_optin=smem)

            return types.SimpleNamespace(cuda=_FakeCuda)

        unconfigure_fla_kernels()
        modules_err, tuners_err = self._make_independent_fla_modules()
        with patch.object(fla_mod, "torch", _make_fake_torch(card0_raises=True)):
            res_err = configure_fla_kernels(
                device="cuda:1",
                module_loader=modules_err.__getitem__,
            )
        self.assertFalse(res_err["configured"])
        self.assertEqual(res_err["reason"], "unknown_cuda_device_properties")
        for tuner in tuners_err.values():
            self.assertEqual(tuner.cache, {})

        unconfigure_fla_kernels()
        modules_sm0, tuners_sm0 = self._make_independent_fla_modules()
        with patch.object(fla_mod, "torch", _make_fake_torch(card0_raises=False, smem0=0)):
            res_sm0 = configure_fla_kernels(
                device="cuda:1",
                module_loader=modules_sm0.__getitem__,
            )
        self.assertFalse(res_sm0["configured"])
        self.assertEqual(res_sm0["reason"], "unknown_cuda_device_properties")
        for tuner in tuners_sm0.values():
            self.assertEqual(tuner.cache, {})

        unconfigure_fla_kernels()
        modules_hom, tuners_hom = self._make_independent_fla_modules()
        with patch.object(fla_mod, "torch", _make_fake_torch(card0_raises=False, smem0=227 * 1024)):
            res_hom = configure_fla_kernels(
                device="cuda:1",
                module_loader=modules_hom.__getitem__,
            )
        self.assertTrue(res_hom["configured"])
        self.assertEqual(res_hom["selected_specs"], 12)
        self.assertEqual(res_hom["seeded_cache_keys"], 13)
        self.assertEqual(sum(len(t.cache) for t in tuners_hom.values()), 13)


    def test_triton_driver_smem_fallback_for_device_properties_without_smem_attr(self):
        from contextlib import nullcontext
        import importlib.metadata as importlib_metadata
        import sensenova_decision.fast_runtime.fla_cache as fla_mod

        def _make_fake_cuda_no_smem(*, caps=((9, 0),), count: int | None = None):
            n_dev = len(caps) if count is None else count

            class _FakeCuda:
                @staticmethod
                def is_available():
                    return True

                @staticmethod
                def device_count():
                    return n_dev

                @staticmethod
                def current_device():
                    return 0

                @staticmethod
                def device(_idx):
                    return nullcontext()

                @staticmethod
                def get_device_capability(idx):
                    return caps[idx]

                @staticmethod
                def get_device_properties(idx):
                    major, minor = caps[idx]
                    return types.SimpleNamespace(
                        name="NVIDIA H100 80GB HBM3" if major >= 9 else "NVIDIA A100-SXM4-80GB",
                        major=major,
                        minor=minor,
                        total_memory=85520809984,
                        multi_processor_count=132,
                    )

            return types.SimpleNamespace(cuda=_FakeCuda)

        def _make_fake_triton(smem_by_idx, *, raises: bool = False):
            def _get_props(idx: int):
                if raises:
                    raise RuntimeError("triton driver query failed")
                return {"max_shared_mem": smem_by_idx[idx]}

            return types.SimpleNamespace(
                runtime=types.SimpleNamespace(
                    driver=types.SimpleNamespace(
                        active=types.SimpleNamespace(
                            utils=types.SimpleNamespace(get_device_properties=_get_props)
                        )
                    )
                )
            )

        unconfigure_fla_kernels()
        modules_h100, tuners_h100 = self._make_independent_fla_modules()
        with (
            patch.object(fla_mod, "torch", _make_fake_cuda_no_smem(caps=((9, 0),))),
            patch.object(fla_mod, "triton", _make_fake_triton({0: 232448})),
        ):
            res_h100 = configure_fla_kernels(
                device="cuda:0",
                module_loader=modules_h100.__getitem__,
                lease_id="h100-triton-fallback",
            )
        self.assertTrue(res_h100["configured"])
        self.assertEqual(res_h100["selected_specs"], 12)
        self.assertEqual(res_h100["seeded_cache_keys"], 13)
        self.assertEqual(res_h100["max_shared_mem_bytes"], 232448)
        self.assertEqual(sum(len(t.cache) for t in tuners_h100.values()), 13)

        unconfigure_fla_kernels()
        modules_a100, tuners_a100 = self._make_independent_fla_modules()
        with (
            patch.object(fla_mod, "torch", _make_fake_cuda_no_smem(caps=((8, 0),))),
            patch.object(fla_mod, "triton", _make_fake_triton({0: 166912})),
        ):
            res_a100 = configure_fla_kernels(
                device="cuda:0",
                module_loader=modules_a100.__getitem__,
            )
        self.assertFalse(res_a100["configured"])
        self.assertEqual(res_a100["reason"], "deferred_to_autotune_low_smem")
        self.assertEqual(res_a100["max_shared_mem_bytes"], 166912)
        for tuner in tuners_a100.values():
            self.assertEqual(tuner.cache, {})

        unconfigure_fla_kernels()
        modules_het, tuners_het = self._make_independent_fla_modules()
        with (
            patch.object(fla_mod, "torch", _make_fake_cuda_no_smem(caps=((9, 0), (8, 0)))),
            patch.object(fla_mod, "triton", _make_fake_triton({0: 232448, 1: 166912})),
        ):
            res_het = configure_fla_kernels(
                device="cuda:0",
                module_loader=modules_het.__getitem__,
            )
        self.assertFalse(res_het["configured"])
        self.assertEqual(res_het["reason"], "heterogeneous_cuda_devices")
        for tuner in tuners_het.values():
            self.assertEqual(tuner.cache, {})

        for triton_mock in (
            _make_fake_triton({0: 0}),
            _make_fake_triton({0: 232448}, raises=True),
            None,
        ):
            unconfigure_fla_kernels()
            modules_bad, tuners_bad = self._make_independent_fla_modules()
            with (
                patch.object(fla_mod, "torch", _make_fake_cuda_no_smem(caps=((9, 0),))),
                patch.object(fla_mod, "triton", triton_mock),
            ):
                res_bad = configure_fla_kernels(
                    device="cuda:0",
                    module_loader=modules_bad.__getitem__,
                )
            self.assertFalse(res_bad["configured"])
            self.assertEqual(res_bad["reason"], "unknown_cuda_device_properties")
            for tuner in tuners_bad.values():
                self.assertEqual(tuner.cache, {})

        unconfigure_fla_kernels()
        explicit_zero_props = types.SimpleNamespace(shared_memory_per_block_optin=0)
        with patch.object(fla_mod, "triton", _make_fake_triton({0: 232448})):
            self.assertIsNone(fla_mod._extract_positive_smem(explicit_zero_props, 0))

        def _fake_meta_version(name: str) -> str:
            if name == "fla-core":
                return "0.4.2"
            raise importlib_metadata.PackageNotFoundError(name)

        with patch.object(importlib_metadata, "version", side_effect=_fake_meta_version):
            self.assertEqual(
                fla_mod._pkg_version("fla-core", "flash-linear-attention", mod_name="fla"),
                "0.4.2",
            )

    def test_fla_uuid_failure_rolls_back_cache_keys_and_preserves_existing_lease(self):
        import sensenova_decision.fast_runtime.fla_cache as fla_mod

        unconfigure_fla_kernels()
        modules_empty, tuners_empty = self._make_independent_fla_modules()
        with patch.object(fla_mod.uuid, "uuid4", side_effect=OSError("entropy exhausted")):
            with self.assertRaisesRegex(OSError, "entropy exhausted"):
                configure_fla_kernels(
                    device="cuda:0",
                    device_capability=(9, 0),
                    max_shared_mem_bytes=232448,
                    fla_version="0.4.2",
                    triton_version="3.2.0",
                    module_loader=modules_empty.__getitem__,
                    lease_id=None,
                )
        self.assertEqual(sum(len(t.cache) for t in tuners_empty.values()), 0)
        self.assertEqual(len(fla_mod._OWNED_FLA_KEYS), 0)
        self.assertEqual(len(fla_mod._ACTIVE_FLA_LEASES), 0)

        modules_live, tuners_live = self._make_independent_fla_modules()
        ok = configure_fla_kernels(
            device="cuda:0",
            device_capability=(9, 0),
            max_shared_mem_bytes=232448,
            fla_version="0.4.2",
            triton_version="3.2.0",
            module_loader=modules_live.__getitem__,
            lease_id="existing-lease",
        )
        self.assertTrue(ok["configured"])
        self.assertEqual(ok["seeded_cache_keys"], 13)
        live_owned_before = len(fla_mod._OWNED_FLA_KEYS)
        with patch.object(fla_mod.uuid, "uuid4", side_effect=OSError("entropy exhausted")):
            with self.assertRaisesRegex(OSError, "entropy exhausted"):
                configure_fla_kernels(
                    device="cuda:0",
                    device_capability=(9, 0),
                    max_shared_mem_bytes=232448,
                    fla_version="0.4.2",
                    triton_version="3.2.0",
                    module_loader=modules_empty.__getitem__,
                    lease_id=None,
                )
        self.assertEqual(sum(len(t.cache) for t in tuners_empty.values()), 0)
        self.assertEqual(sum(len(t.cache) for t in tuners_live.values()), 13)
        self.assertEqual(len(fla_mod._OWNED_FLA_KEYS), live_owned_before)
        self.assertEqual(set(fla_mod._ACTIVE_FLA_LEASES), {"existing-lease"})
        fla_mod.release_fla_lease("existing-lease")
        self.assertEqual(sum(len(t.cache) for t in tuners_live.values()), 0)
        self.assertEqual(len(fla_mod._ACTIVE_FLA_LEASES), 0)

    def test_fla_mid_seeding_rollback_and_strict_num_ctas(self):
        import sensenova_decision.fast_runtime.fla_cache as fla_mod

        unconfigure_fla_kernels()
        modules_no_ctas, tuners_no_ctas = self._make_independent_fla_modules()
        for tuner in tuners_no_ctas.values():
            for cfg in tuner.configs:
                if hasattr(cfg, "num_ctas"):
                    delattr(cfg, "num_ctas")
        res_no_ctas = configure_fla_kernels(
            device="cuda:0",
            device_capability=(9, 0),
            max_shared_mem_bytes=232448,
            fla_version="0.4.2",
            triton_version="3.2.0",
            module_loader=modules_no_ctas.__getitem__,
            lease_id="no-ctas",
        )
        self.assertFalse(res_no_ctas["configured"])
        self.assertEqual(res_no_ctas["seeded_cache_keys"], 0)
        self.assertEqual(sum(len(t.cache) for t in tuners_no_ctas.values()), 0)

        for fail_idx in (0, 3, len(FLA_8_KERNEL_SPECS) - 1):
            with self.subTest(fail_idx=fail_idx):
                unconfigure_fla_kernels()
                modules, tuners = self._make_independent_fla_modules()
                ext_sentinel = object()
                first_spec = FLA_8_KERNEL_SPECS[0]
                ext_tuner = tuners[(first_spec.module_path, first_spec.kernel_attr)]
                ext_key = ("external", "entry")
                ext_tuner.cache[ext_key] = ext_sentinel

                target_spec = FLA_8_KERNEL_SPECS[fail_idx]
                target_tuner = tuners[(target_spec.module_path, target_spec.kernel_attr)]

                class _ExplodingConfig:
                    num_warps = 4
                    num_stages = 2
                    num_ctas = 1

                    @property
                    def kwargs(self):
                        raise RuntimeError("injected mid-seeding kwargs failure")

                target_tuner.configs = [_ExplodingConfig()]
                with self.assertRaisesRegex(RuntimeError, "injected mid-seeding kwargs failure"):
                    configure_fla_kernels(
                        device="cuda:0",
                        device_capability=(9, 0),
                        max_shared_mem_bytes=232448,
                        fla_version="0.4.2",
                        triton_version="3.2.0",
                        module_loader=modules.__getitem__,
                        lease_id=f"fail-{fail_idx}",
                    )
                self.assertEqual(len(fla_mod._OWNED_FLA_KEYS), 0)
                self.assertEqual(len(fla_mod._ACTIVE_FLA_LEASES), 0)
                self.assertIs(ext_tuner.cache.get(ext_key), ext_sentinel)
                for (mp, ka), t in tuners.items():
                    expected_keys = (
                        {ext_key}
                        if (mp, ka) == (first_spec.module_path, first_spec.kernel_attr)
                        else set()
                    )
                    self.assertEqual(set(t.cache.keys()), expected_keys)
        unconfigure_fla_kernels()


@unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "Requires PyTorch and Transformers")
class PyTorchRuntimeAndGraphTests(unittest.TestCase):
    def test_fp32_readout_prevents_bf16_logit_ties(self):
        import torch
        from torch import nn
        from sensenova_decision.fast_runtime import fp32_lm_head_logits
        from sensenova_decision.model import _classification

        head = nn.Linear(2, 2, bias=False).to(dtype=torch.float32)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[12.0, 0.0], [12.02, 0.0]], dtype=torch.float32))
        state_bf16 = torch.tensor([1.0, 0.0], dtype=torch.bfloat16)

        bf16_logits = torch.nn.functional.linear(state_bf16, head.weight.bfloat16())
        self.assertEqual(float(bf16_logits[0]), float(bf16_logits[1]))

        fp32_logits = fp32_lm_head_logits(state_bf16, head)
        self.assertGreater(float(fp32_logits[1]), float(fp32_logits[0]))
        ans = _classification("choice", ["opt_a", "opt_b"], fp32_logits, {"opt_a": "A", "opt_b": "B"})
        self.assertEqual(ans["choice"], "opt_b")
        self.assertGreater(ans["probabilities"]["opt_b"], ans["probabilities"]["opt_a"])

    def test_cast_methods_preserve_exact_fp32_mantissa_on_final_norm_and_all_heads(self):
        import torch
        from sensenova_decision.fast_runtime import describe_readout_precision

        for op_name, op_fn in [
            ("to_bf16", lambda m: m.to(torch.bfloat16)),
            ("to_device_dtype", lambda m: m.to(device="cpu", dtype=torch.bfloat16)),
            ("bfloat16", lambda m: m.bfloat16()),
            ("half", lambda m: m.half()),
            ("type_bf16", lambda m: m.type(torch.bfloat16)),
        ]:
            with self.subTest(op=op_name):
                model = _build_small_decision_model()
                final_norm = model.model.language_model.norm
                tracked = {
                    "final_norm": final_norm.weight,
                    "lm_head": model.lm_head.weight,
                    "bbox_head": model.bbox_head.in_proj.weight,
                    "bbox_confidence_head": model.bbox_confidence_head.in_proj.weight,
                    "temporal_head": model.temporal_head.in_proj.weight,
                    "temporal_confidence_head": model.temporal_confidence_head.in_proj.weight,
                }
                expected = {}
                with torch.no_grad():
                    for name, param in tracked.items():
                        param.fill_(1.0 + 1e-5)
                        expected[name] = param.detach().clone()

                op_fn(model)

                self.assertEqual(
                    model.model.language_model.layers[0].mlp.gate_proj.weight.dtype,
                    torch.float16 if op_name == "half" else torch.bfloat16,
                )
                after = {
                    "final_norm": model.model.language_model.norm.weight,
                    "lm_head": model.lm_head.weight,
                    "bbox_head": model.bbox_head.in_proj.weight,
                    "bbox_confidence_head": model.bbox_confidence_head.in_proj.weight,
                    "temporal_head": model.temporal_head.in_proj.weight,
                    "temporal_confidence_head": model.temporal_confidence_head.in_proj.weight,
                }
                for name, param in after.items():
                    self.assertEqual(param.dtype, torch.float32, f"{op_name}: {name} dtype")
                    self.assertTrue(
                        torch.equal(param, expected[name]),
                        f"{op_name}: {name} lost FP32 mantissa ({param.flatten()[0].item()} vs {expected[name].flatten()[0].item()})",
                    )

                report = describe_readout_precision(model)
                for key in after:
                    self.assertEqual(report[key]["param_dtype"], "torch.float32")
                    self.assertEqual(report[key]["compute_dtype"], "torch.float32")
                    self.assertEqual(report[key]["output_dtype"], "torch.float32")

                sample_x = torch.randn(1, 4, 32, dtype=torch.bfloat16)
                norm_out = model.model.language_model.norm(sample_x)
                self.assertEqual(norm_out.dtype, torch.float32)

    def test_packed_swiglu_resyncs_after_dtype_cast_param_mutation_and_state_dict_reload(self):
        import torch
        from sensenova_decision.fast_runtime import (
            install_fast_prefill,
            is_qwen35_one_plus_w_rmsnorm,
            uninstall_fast_prefill,
        )

        ref_model = _build_small_decision_model()
        opt_model = _build_small_decision_model()
        opt_model.load_state_dict(ref_model.state_dict())

        self.assertFalse(is_qwen35_one_plus_w_rmsnorm(opt_model.bbox_head.norm))
        info = install_fast_prefill(opt_model, allow_cpu_for_testing=True)
        self.assertTrue(info["installed"])
        self.assertEqual(info["ffn_layers"], 2)
        self.assertEqual(info["norm_modules"], 4)
        self.assertFalse(hasattr(opt_model.model.language_model.norm, "_sensenova_orig_rmsnorm_forward"))

        mlp0 = opt_model.model.language_model.layers[0].mlp
        self.assertEqual(
            mlp0.gate_proj.weight.untyped_storage().data_ptr(),
            mlp0.packed_gate_up.untyped_storage().data_ptr(),
        )

        x = torch.randn(1, 6, 32)
        with torch.no_grad():
            y_ref = ref_model.model.language_model.layers[0].mlp(x)
            y_opt = mlp0(x)
        self.assertTrue(torch.allclose(y_ref, y_opt, atol=1e-6))

        text_opt = opt_model.model.language_model
        text_ref = ref_model.model.language_model
        text_opt.to(dtype=torch.bfloat16)
        text_ref.to(dtype=torch.bfloat16)
        text_opt.to(dtype=torch.float32)
        text_ref.to(dtype=torch.float32)

        with torch.no_grad():
            text_opt.layers[0].mlp.gate_proj.weight.zero_()
            text_ref.layers[0].mlp.gate_proj.weight.zero_()
            y_after_zero = text_opt.layers[0].mlp(x)
            y_ref_zero = text_ref.layers[0].mlp(x)
        self.assertEqual(float((y_after_zero - y_ref_zero).abs().max()), 0.0)

        uninstall_fast_prefill(opt_model)
        self.assertEqual(float(text_opt.layers[0].mlp.gate_proj.weight.abs().max()), 0.0)
        self.assertFalse(hasattr(text_opt.layers[0].mlp, "packed_gate_up"))

    def test_cuda_graph_slot_validates_positions_before_mutation_and_disables_failing_bucket(self):
        import torch
        from sensenova_decision.fast_runtime import BucketedCUDAGraphRunner, _GraphBucketSlot

        model = _build_small_decision_model()
        lm = model.model.language_model

        slot = _GraphBucketSlot(
            language_model=lm,
            bucket_len=8,
            hidden_size=32,
            dtype=torch.float32,
            device=torch.device("cpu"),
            graph_pool=None,
            use_cuda_graph=False,
        )
        embeds = torch.randn(1, 6, 32)
        slot.prepare(inputs_embeds=embeds, seq_len=6)
        self.assertEqual(slot.static_pos_4d[0, 0, :6].tolist(), [0, 1, 2, 3, 4, 5])

        for bad_pos in (
            torch.ones((2, 1, 6), dtype=torch.long),
            torch.zeros((3, 1, 6), dtype=torch.complex64),
            torch.zeros((3, 1, 6), dtype=torch.complex128),
        ):
            with self.assertRaises(ValueError):
                slot.prepare(inputs_embeds=embeds, seq_len=6, pos_3d=bad_pos)
            self.assertFalse(slot.corrupted)
            self.assertEqual(slot.static_pos_4d[0, 0, :6].tolist(), [0, 1, 2, 3, 4, 5])

        slot.prepare(inputs_embeds=embeds, seq_len=6)
        self.assertEqual(slot.static_pos_4d[0, 0, :6].tolist(), [0, 1, 2, 3, 4, 5])

        class SimGraph:
            def __init__(self):
                self._fn = None

            def capture(self, fn):
                self._fn = fn
                fn()

            def replay(self):
                self._fn()

        runner = BucketedCUDAGraphRunner(
            model.model,
            mode="lazy",
            buckets=(8, 16, 32),
            allow_cpu_simulation=True,
            graph_factory=SimGraph,
        )
        eager_model = _build_small_decision_model()
        eager_runner = BucketedCUDAGraphRunner(eager_model.model, mode="off", buckets=(8, 16, 32))

        for seq_len, positions in [(5, None), (12, [1, 4, 7, 10]), (7, None), (40, None)]:
            ids = torch.randint(1, 50, (1, seq_len))
            with torch.enable_grad():
                g_out = runner.forward_readout({"input_ids": ids}, positions)
            with torch.no_grad():
                e_out = eager_runner.forward_readout({"input_ids": ids}, positions)
            self.assertTrue(torch.allclose(g_out, e_out, atol=1e-5))

        self.assertEqual(runner.stats.graph_hits, 3)
        self.assertEqual(runner.stats.fallback_reasons.get("seq_len_gt_max_bucket"), 1)

        model._graph_runner = runner
        model.load_state_dict(model.state_dict())
        self.assertEqual(runner.stats.captured_buckets, [])
        runner.close()

        attempts = {"count": 0}

        def failing_factory():
            attempts["count"] += 1
            raise RuntimeError("simulated CUDA graph capture OOM")

        oom_runner = BucketedCUDAGraphRunner(
            model.model,
            mode="lazy",
            buckets=(8, 16),
            max_bucket_failures=2,
            allow_cpu_simulation=True,
            graph_factory=failing_factory,
        )
        ids6 = torch.randint(1, 50, (1, 6))
        for _ in range(4):
            out = oom_runner.forward_readout({"input_ids": ids6}, None)
            self.assertEqual(tuple(out.shape), (1, 32))
        self.assertEqual(attempts["count"], 2)
        self.assertEqual(oom_runner.stats.disabled_buckets, [8])
        self.assertGreaterEqual(oom_runner.stats.fallback_reasons.get("bucket_disabled", 0), 2)
        oom_runner.close()

        exp_runner = BucketedCUDAGraphRunner(
            model.model,
            mode="lazy",
            buckets=(8, 16),
            env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            allow_cpu_simulation=True,
            graph_factory=SimGraph,
        )
        self.assertFalse(exp_runner.stats.enabled)
        self.assertEqual(exp_runner.stats.disabled_reason, "expandable_segments")
        exp_runner.reset()
        self.assertFalse(exp_runner.stats.enabled)
        self.assertEqual(exp_runner.stats.disabled_reason, "expandable_segments")
        self.assertIsNone(exp_runner.graph_pool)
        self.assertFalse(exp_runner.warmup((8, 16))["enabled"])
        exp_runner.close()

        bf16_model = _build_small_decision_model().bfloat16()
        cast_runner = BucketedCUDAGraphRunner(
            bf16_model.model,
            mode="lazy",
            buckets=(8, 16),
            allow_cpu_simulation=True,
            graph_factory=SimGraph,
        )
        bf16_model._graph_runner = cast_runner
        _ = cast_runner.forward_readout({"input_ids": ids6}, None)
        self.assertEqual(cast_runner.stats.captured_buckets, [8])
        self.assertEqual(cast_runner.dtype, torch.bfloat16)

        bf16_model.float()
        self.assertEqual(cast_runner.stats.captured_buckets, [])
        self.assertEqual(cast_runner.dtype, torch.float32)
        fp32_out = cast_runner.forward_readout({"input_ids": ids6}, None)
        self.assertEqual(fp32_out.dtype, torch.float32)
        self.assertEqual(cast_runner.stats.captured_buckets, [8])
        self.assertEqual(cast_runner.stats.eager_fallbacks, 0)

    def test_executor_skips_cuda_on_cpu_and_fails_fast_on_stream_init_error(self):
        from contextlib import nullcontext
        import time
        import torch
        import sensenova_decision.fast_runtime.executor as exec_mod
        from sensenova_decision.fast_runtime import SingleThreadInferenceExecutor
        from sensenova_decision.inference import Predictor

        small_cpu_model = _build_small_decision_model()
        dummy_proc = type("DummyProc", (), {"encode": lambda self, p: ()})()

        def boom_stream(*_args, **_kwargs):
            raise RuntimeError("simulated CUDA stream creation failure")

        with (
            patch.object(exec_mod, "_cuda_is_available", return_value=True),
            patch.object(exec_mod, "_create_cuda_stream", side_effect=boom_stream),
            patch.object(exec_mod, "_cuda_device_context", side_effect=lambda *_a, **_kw: nullcontext()),
        ):
            cpu_exec = SingleThreadInferenceExecutor(device="cpu", use_cuda_stream=True, startup_timeout=2.0)
            try:
                self.assertEqual(cpu_exec.submit(lambda x: x + 1, 41), 42)
            finally:
                cpu_exec.close()

            t0 = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "simulated CUDA stream creation failure"):
                SingleThreadInferenceExecutor(device="cuda:0", use_cuda_stream=True, startup_timeout=2.0)
            self.assertLess(time.monotonic() - t0, 1.5)

        with patch.object(
            torch.cuda,
            "is_available",
            side_effect=RuntimeError("broken global CUDA driver"),
        ):
            for fk in (True, False):
                pred = Predictor(small_cpu_model, dummy_proc, fast_kernels=fk, cuda_graph="lazy")
                pred.close()

    def test_predictor_mid_init_failure_releases_fla_lease_and_owned_keys(self):
        import torch
        import sensenova_decision.inference as inf_mod
        from sensenova_decision.fast_runtime.fla_cache import unconfigure_fla_kernels

        unconfigure_fla_kernels()
        self.addCleanup(unconfigure_fla_kernels)

        modules, tuners = FLAAutotunerCacheTests._make_independent_fla_modules()
        solve_tuner = tuners[("fla.ops.utils.solve_tril", "merge_16x16_to_64x64_inverse_kernel")]
        ext_key = ("external_preserved_key",)
        ext_cfg = object()
        solve_tuner.cache[ext_key] = ext_cfg

        def seeded_configure(*, device=None, **_kwargs):
            return configure_fla_kernels(
                device="cuda:0",
                device_capability=(9, 0),
                max_shared_mem_bytes=227 * 1024,
                module_loader=modules.__getitem__,
            )

        dummy_proc = type("DummyProc", (), {"encode": lambda self, p: ()})()

        for stage in ("prefill", "graph_runner", "warmup"):
            small_model_ok = _build_small_decision_model()
            small_model_fail = _build_small_decision_model()
            with ExitStack() as stack:
                stack.enter_context(
                    patch.object(inf_mod, "_infer_model_device", return_value=torch.device("cuda", 0))
                )
                stack.enter_context(
                    patch.object(
                        inf_mod,
                        "probe_linear_attention_fast_path",
                        return_value={"fast_path_ready": True, "reason": "ok"},
                    )
                )
                stack.enter_context(patch.object(inf_mod, "configure_fla_kernels", side_effect=seeded_configure))
                stack.enter_context(
                    patch.object(
                        inf_mod,
                        "install_fast_prefill",
                        return_value={"installed": False, "reason": "stub", "ffn_layers": 0, "norm_modules": 0},
                    )
                )
                peer = inf_mod.Predictor(small_model_ok, dummy_proc, fast_kernels=True, cuda_graph="off")
                self.assertEqual(sum(len(t.cache) for t in tuners.values()), 14)

                with ExitStack() as fail_stack:
                    if stage == "prefill":
                        fail_stack.enter_context(
                            patch.object(
                                inf_mod,
                                "install_fast_prefill",
                                side_effect=RuntimeError("injected prefill init error"),
                            )
                        )
                    elif stage == "graph_runner":
                        fail_stack.enter_context(
                            patch.object(
                                inf_mod,
                                "BucketedCUDAGraphRunner",
                                side_effect=RuntimeError("injected runner init error"),
                            )
                        )
                    else:
                        fail_stack.enter_context(
                            patch.object(
                                inf_mod.Predictor,
                                "warmup_cuda_graphs",
                                side_effect=RuntimeError("injected warmup error"),
                            )
                        )

                    with self.assertRaisesRegex(RuntimeError, "injected"):
                        inf_mod.Predictor(
                            small_model_fail,
                            dummy_proc,
                            fast_kernels=True,
                            cuda_graph="auto" if stage == "warmup" else "lazy",
                        )

                peer.close()
                for (mod_name, attr_name), tuner in tuners.items():
                    if attr_name == "merge_16x16_to_64x64_inverse_kernel":
                        self.assertEqual(tuner.cache, {ext_key: ext_cfg}, f"Leaked cache after {stage} failure")
                    else:
                        self.assertEqual(tuner.cache, {}, f"Leaked {attr_name} cache after {stage} failure")

    def test_cuda_graph_propagates_unrecoverable_device_errors_at_all_four_sites(self):
        import torch
        from sensenova_decision import UnrecoverableDeviceError
        from sensenova_decision.fast_runtime import BucketedCUDAGraphRunner
        import sensenova_decision.fast_runtime.cuda_graph as cg_mod

        class SimGraph:
            def __init__(self):
                self._fn = None

            def capture(self, fn):
                self._fn = fn
                fn()

            def replay(self):
                self._fn()

            def reset(self):
                self._fn = None

        ids6 = torch.tensor([[1, 2, 3, 4, 5, 7]], dtype=torch.long)

        for via_warmup in (True, False):
            model = _build_small_decision_model()
            runner = BucketedCUDAGraphRunner(
                model.model,
                mode="auto" if via_warmup else "lazy",
                buckets=(8, 16),
                allow_cpu_simulation=True,
                graph_factory=SimGraph,
            )
            with (
                patch.object(
                    cg_mod,
                    "_GraphBucketSlot",
                    side_effect=UnrecoverableDeviceError("CUDA error: device-side assert triggered"),
                ),
                patch.object(
                    runner,
                    "_eager_readout",
                    side_effect=AssertionError("eager fallback must not run after unrecoverable fault"),
                ),
            ):
                with self.assertRaises(UnrecoverableDeviceError):
                    if via_warmup:
                        runner.warmup((8,))
                    else:
                        runner.forward_readout({"input_ids": ids6}, None)

        for site in ("prepare_embeds", "slot_prepare", "slot_replay"):
            model = _build_small_decision_model()
            runner = BucketedCUDAGraphRunner(
                model.model,
                mode="lazy",
                buckets=(8, 16),
                allow_cpu_simulation=True,
                graph_factory=SimGraph,
            )
            _ = runner.forward_readout({"input_ids": ids6}, None)
            slot8 = runner._slots[8]
            fatal_exc = (
                RuntimeError("CUDA error: illegal memory access was encountered")
                if site == "slot_replay"
                else UnrecoverableDeviceError("CUDA error: device-side assert triggered")
            )
            target_obj = runner if site == "prepare_embeds" else slot8
            target_attr = (
                "_prepare_embeds_and_pos"
                if site == "prepare_embeds"
                else ("prepare" if site == "slot_prepare" else "replay")
            )
            with (
                patch.object(target_obj, target_attr, side_effect=fatal_exc),
                patch.object(
                    runner,
                    "_eager_readout",
                    side_effect=AssertionError("eager fallback must not run after unrecoverable fault"),
                ),
            ):
                with self.assertRaises(UnrecoverableDeviceError):
                    runner.forward_readout({"input_ids": ids6}, None)

    def test_cpu_predictor_and_prefill_make_zero_cuda_calls_when_triton_is_installed(self):
        import torch
        import sensenova_decision.fast_runtime.fla_cache as fla_mod
        import sensenova_decision.fast_runtime.fused_ops as fused_mod
        from sensenova_decision.fast_runtime import (
            install_fast_prefill,
            uninstall_fast_prefill,
        )
        from sensenova_decision.inference import Predictor

        small_cpu_model = _build_small_decision_model()
        dummy_proc = type("DummyProc", (), {"encode": lambda self, p: ()})()

        def forbid_cuda_probe(*_args, **_kwargs):
            raise AssertionError("unexpected CUDA probe on CPU")

        cuda_api_names = (
            "is_available",
            "current_device",
            "get_device_capability",
            "get_device_properties",
            "device_count",
            "empty_cache",
            "is_current_stream_capturing",
            "Stream",
        )
        with ExitStack() as stack:
            stack.enter_context(patch.object(fused_mod, "triton", object()))
            stack.enter_context(patch.object(fla_mod, "triton", object()))
            for attr in cuda_api_names:
                if hasattr(torch.cuda, attr):
                    stack.enter_context(patch.object(torch.cuda, attr, side_effect=forbid_cuda_probe))

            direct_res = install_fast_prefill(small_cpu_model)
            self.assertFalse(direct_res["installed"])
            self.assertEqual(direct_res["reason"], "device_cpu")

            pred = Predictor(small_cpu_model, dummy_proc, fast_kernels=True, cuda_graph="auto")
            try:
                status = pred.runtime_status()
                self.assertFalse(status["prefill_fusion"]["installed"])
                self.assertEqual(status["prefill_fusion"]["reason"], "device_cpu")
                self.assertEqual(status["fla_fast_path"]["reason"], "device_cpu")
                self.assertEqual(status["fla_fast_path"]["cache_seeding_reason"], "device_cpu")
                self.assertEqual(status["cuda_graph"]["disabled_reason"], "device_cpu")
            finally:
                pred.close()

            test_pack = install_fast_prefill(small_cpu_model, allow_cpu_for_testing=True)
            self.assertTrue(test_pack["installed"])
            layer0_mlp = small_cpu_model.model.language_model.layers[0].mlp
            layer0_mlp.gate_proj.weight = torch.nn.Parameter(
                layer0_mlp.gate_proj.weight.detach().clone()
            )
            _ = layer0_mlp(torch.randn(1, 4, 32))
            uninstall_fast_prefill(small_cpu_model)


if __name__ == "__main__":
    unittest.main()
