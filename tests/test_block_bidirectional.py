"""Unit and integration tests for shared-state block-bidirectional multi-question inference."""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import inference as cli_inference
from sensenova_decision import InputValidationError, UnrecoverableDeviceError
from sensenova_decision.calibration import ProfileCalibrator
from sensenova_decision.fast_runtime.constants import (
    BLOCK_BIDIRECTIONAL_MODES,
    DEFAULT_BLOCK_BIDIR_PREFIX_BUCKETS,
    DEFAULT_BLOCK_BIDIR_QUESTION_BUCKETS,
    DEFAULT_BLOCK_BIDIR_SUFFIX_BUCKETS,
    resolve_block_bidirectional_mode,
    select_block_bidir_bucket,
)
import serve_sensenova_decision as server_mod

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None
HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_FULL_DEPS = HAS_TORCH and HAS_TRANSFORMERS and HAS_SAFETENSORS

REPO_ROOT = Path(__file__).resolve().parent.parent


def _small_backbone_and_head(
    *,
    is_causal: bool = False,
    block_bidirectional_prefix: bool | None = None,
    attention_mode: str | None = None,
    max_position_embeddings: int = 1024,
    vocab_size: int = 128,
) -> tuple[dict, dict]:
    text_cfg: dict = {
        "model_type": "qwen3_5_text",
        "vocab_size": vocab_size,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "layer_types": [
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "pad_token_id": 0,
        "max_position_embeddings": max_position_embeddings,
        "is_causal": is_causal,
    }
    if block_bidirectional_prefix is not None:
        text_cfg["block_bidirectional_prefix"] = block_bidirectional_prefix
    if attention_mode is not None:
        text_cfg["attention_mode"] = attention_mode
    backbone = {
        "model_type": "qwen3_5",
        "text_config": text_cfg,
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
    return backbone, head


def _ensure_cpu_safe_gdn(model):
    """Switch CUDA-only FLA/causal_conv1d hooks to PyTorch fallbacks for CPU unit-test models."""
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5RMSNormGated,
            torch_chunk_gated_delta_rule,
        )
    except ImportError:
        return model

    def _patch_la(la):
        if la is not None and hasattr(la, "conv1d") and not la.conv1d.weight.is_cuda:
            la.causal_conv1d_fn = None
            la.causal_conv1d_update = None
            la.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
            if type(la.norm).__module__.startswith("fla."):
                py_norm = Qwen3_5RMSNormGated(la.head_v_dim, eps=la.norm.eps)
                py_norm.weight.data.copy_(la.norm.weight.data)
                la.norm = py_norm

    if hasattr(model, "conv1d") and hasattr(model, "chunk_gated_delta_rule"):
        _patch_la(model)
        return model
    lm = getattr(getattr(model, "model", None), "language_model", None)
    for layer in getattr(lm, "layers", ()) or ():
        _patch_la(getattr(layer, "linear_attn", None))
    return model


def _build_hybrid_model(
    *,
    is_causal: bool = False,
    block_bidirectional_prefix: bool | None = None,
    attention_mode: str | None = None,
    max_position_embeddings: int = 1024,
    vocab_size: int = 128,
    seed: int = 17,
):
    import torch
    from sensenova_decision.model import DecisionModel

    backbone, head = _small_backbone_and_head(
        is_causal=is_causal,
        block_bidirectional_prefix=block_bidirectional_prefix,
        attention_mode=attention_mode,
        max_position_embeddings=max_position_embeddings,
        vocab_size=vocab_size,
    )
    torch.manual_seed(seed)
    model = _ensure_cpu_safe_gdn(DecisionModel(backbone, head))
    model.eval()
    return model, backbone, head


class _SyntheticMultiQuestionProcessor:
    """Deterministic lightweight processor producing EncodedQuestion tuples for CPU tests."""

    def __init__(self, *, state_tokens: list[int] | None = None) -> None:
        self.state_tokens = list(state_tokens or [15, 16, 17, 18, 19, 20, 21, 22, 23, 24])

    def _encode_text_ids(self, text: str) -> list[int]:
        out = [30 + (ord(ch) % 80) for ch in text]
        return out or [31]

    def encode(self, payload: dict):
        import torch
        from sensenova_decision.processing import EncodedQuestion

        state_str = str(payload.get("state", ""))
        state_tail = self._encode_text_ids(state_str)[:12]
        shared_state = self.state_tokens + state_tail
        questions = payload["questions"]
        has_image = bool(payload.get("images"))
        img_grid = None
        img_pixels = None
        if has_image:
            img_grid = torch.tensor([[1, 2, 2]], dtype=torch.long)
            img_pixels = torch.full((4, 24), 0.25, dtype=torch.float32)

        for qid, q in questions.items():
            kind = q["type"]
            instr = str(q.get("instructions", ""))
            q_toks = self._encode_text_ids(f"{kind}:{instr}")
            if kind == "bbox":
                prefix = [5, 6, 7, 8] + ([10] if has_image else []) + shared_state
                markers = [120, 121, 122, 123]
                ids = prefix + q_toks + markers
                positions = [len(ids) - 4, len(ids) - 3, len(ids) - 2, len(ids) - 1]
                keys = []
            else:
                prefix = [1, 2, 3, 4] + ([10] if has_image else []) + shared_state
                if kind == "noul":
                    keys = ["false", "true"]
                elif isinstance(q.get("criteria"), dict):
                    keys = list(q["criteria"].keys())
                elif isinstance(q.get("criteria"), list):
                    keys = [str(x) for x in q["criteria"]]
                else:
                    keys = ["a", "b"]
                opt_toks = self._encode_text_ids("|".join(keys))
                ids = prefix + q_toks + opt_toks + [125]
                positions = []
            tok_tensor = torch.tensor([ids], dtype=torch.long)
            inputs = {"input_ids": tok_tensor, "attention_mask": torch.ones_like(tok_tensor)}
            if has_image:
                inputs["pixel_values"] = img_pixels
                inputs["image_grid_thw"] = img_grid
                inputs["mm_token_type_ids"] = tok_tensor.eq(10).int()
            yield qid, EncodedQuestion(
                kind,
                inputs,
                keys,
                positions,
                None,
                state_prefix_len=len(prefix),
            )


def _reference_single_question_block_bidir(model, question, prefix_len: int, criteria=None):
    """Independent 1x1 block-bidirectional reference executed through stock Qwen3_5Model."""
    import torch
    from sensenova_decision.fast_runtime.block_bidirectional import build_block_bidirectional_mask

    device = model.lm_head.weight.device
    inputs = {k: v.to(device) for k, v in question.inputs.items()}
    input_ids = inputs["input_ids"]
    seq_len = int(input_ids.shape[1])
    suffix_len = seq_len - prefix_len

    qwen = model.model
    lm = qwen.language_model
    qwen.rope_deltas = None
    embed_fn = qwen.get_input_embeddings()
    inputs_embeds = embed_fn(input_ids)

    pixel_values = inputs.get("pixel_values")
    image_grid_thw = inputs.get("image_grid_thw")
    if pixel_values is not None and image_grid_thw is not None:
        pv = pixel_values.to(device=device, dtype=inputs_embeds.dtype)
        img_out = qwen.get_image_features(pv, image_grid_thw, return_dict=True)
        img_embeds = torch.cat(list(img_out.pooler_output), dim=0).to(
            device=device, dtype=inputs_embeds.dtype
        )
        img_mask, _ = qwen.get_placeholder_mask(
            input_ids, inputs_embeds=inputs_embeds, image_features=img_embeds
        )
        inputs_embeds = inputs_embeds.masked_scatter(img_mask, img_embeds)
        mm_types = inputs.get("mm_token_type_ids")
        if mm_types is None:
            mm_types = input_ids.eq(qwen.config.image_token_id).int()
        pos_ids, _ = qwen.get_rope_index(
            input_ids,
            mm_token_type_ids=mm_types,
            image_grid_thw=image_grid_thw,
            attention_mask=torch.ones_like(input_ids),
        )
    else:
        pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)

    is_causal = bool(getattr(lm.config, "is_causal", False))
    mask_4d, _, _ = build_block_bidirectional_mask(
        prefix_len,
        [suffix_len],
        state_causal=is_causal,
        question_causal=is_causal,
        dtype=inputs_embeds.dtype,
        device=device,
    )
    hidden = lm(
        inputs_embeds=inputs_embeds,
        position_ids=pos_ids,
        attention_mask={"full_attention": mask_4d, "linear_attention": None},
        use_cache=False,
        return_dict=True,
    ).last_hidden_state[0]
    qwen.rope_deltas = None
    if not question.positions:
        from sensenova_decision.fast_runtime.precision import fp32_lm_head_logits

        logits = fp32_lm_head_logits(hidden[-1], model.lm_head)[: len(question.keys)]
        ans = model.decode_classification_logits(question, logits, criteria)
        return ans, logits.detach().cpu()
    states = hidden[question.positions]
    ans = model.decode_readout_states(question, states, criteria)
    return ans, states.detach().float().cpu()


def _extract_raw_logits_for_question(model, question):
    from sensenova_decision.fast_runtime.precision import fp32_lm_head_logits

    device = model.lm_head.weight.device
    inputs = {k: v.to(device) for k, v in question.inputs.items()}
    model.model.rope_deltas = None
    hidden = model.model(**inputs, use_cache=False, return_dict=True).last_hidden_state[0]
    if not question.positions:
        return fp32_lm_head_logits(hidden[-1], model.lm_head)[: len(question.keys)].detach().cpu()
    return hidden[question.positions].detach().float().cpu()


def _answer_max_prob_or_coord_delta(ans_a: dict, ans_b: dict) -> float:
    assert ans_a["type"] == ans_b["type"]
    kind = ans_a["type"]
    if kind == "noul":
        return abs(float(ans_a["noul"]) - float(ans_b["noul"]))
    if kind == "bbox":
        diffs = [
            abs(float(ans_a["bbox"][k]) - float(ans_b["bbox"][k]))
            for k in ("x1", "y1", "x2", "y2")
        ]
        diffs.append(abs(float(ans_a["confidence"]) - float(ans_b["confidence"])))
        return max(diffs)
    diffs = [
        abs(float(ans_a["probabilities"][k]) - float(ans_b["probabilities"][k]))
        for k in ans_a["probabilities"]
    ]
    return max(diffs)


def _prediction_flipped(ans_a: dict, ans_b: dict) -> bool:
    kind = ans_a["type"]
    if kind == "noul":
        return (ans_a["noul"] >= 0.5) != (ans_b["noul"] >= 0.5)
    if kind == "choice":
        return ans_a["choice"] != ans_b["choice"]
    if kind == "score":
        top_a = max(ans_a["probabilities"], key=ans_a["probabilities"].get)
        top_b = max(ans_b["probabilities"], key=ans_b["probabilities"].get)
        return top_a != top_b
    return False


def _logit_gap_from_answers(ans_a: dict, ans_b: dict) -> float:
    import math

    kind = ans_a["type"]
    if kind == "noul":
        pa = min(max(float(ans_a["noul"]), 1e-12), 1.0 - 1e-12)
        pb = min(max(float(ans_b["noul"]), 1e-12), 1.0 - 1e-12)
        return abs(math.log(pa / (1.0 - pa)) - math.log(pb / (1.0 - pb)))
    if kind in ("choice", "score"):
        keys = list(ans_a["probabilities"])
        la = [math.log(max(float(ans_a["probabilities"][k]), 1e-12)) for k in keys]
        lb = [math.log(max(float(ans_b["probabilities"][k]), 1e-12)) for k in keys]
        ma = sum(la) / len(la)
        mb = sum(lb) / len(lb)
        return max(abs((x - ma) - (y - mb)) for x, y in zip(la, lb))
    return _answer_max_prob_or_coord_delta(ans_a, ans_b)


class StdlibConfigAndCLITests(unittest.TestCase):
    def test_resolve_block_bidirectional_mode_env_and_validation(self):
        self.assertEqual(BLOCK_BIDIRECTIONAL_MODES, ("off", "auto", "on"))
        self.assertEqual(resolve_block_bidirectional_mode(None, env={}), "auto")
        self.assertEqual(resolve_block_bidirectional_mode("AUTO", env={}), "auto")
        self.assertEqual(resolve_block_bidirectional_mode(" on ", env={}), "on")
        self.assertEqual(resolve_block_bidirectional_mode("Off", env={}), "off")
        self.assertEqual(
            resolve_block_bidirectional_mode("off", env={"SENSENOVA_BLOCK_BIDIRECTIONAL": "ON"}),
            "on",
        )
        self.assertEqual(
            resolve_block_bidirectional_mode("on", env={"SENSENOVA_BLOCK_BIDIRECTIONAL": "   "}),
            "on",
        )
        for bad in ("yes", "true", "invalid", 1, True, False):
            with self.subTest(bad=bad):
                with self.assertRaises(InputValidationError):
                    resolve_block_bidirectional_mode(bad, env={})
        with self.assertRaises(InputValidationError):
            resolve_block_bidirectional_mode("auto", env={"SENSENOVA_BLOCK_BIDIRECTIONAL": "bogus"})

        from sensenova_decision.fast_runtime import resolve_block_bidirectional_cuda_graph_mode

        self.assertEqual(resolve_block_bidirectional_cuda_graph_mode(None, env={}), "off")
        self.assertEqual(
            resolve_block_bidirectional_cuda_graph_mode(
                "off", env={"SENSENOVA_BLOCK_BIDIR_CUDA_GRAPH": "lazy"}
            ),
            "lazy",
        )
        self.assertEqual(
            resolve_block_bidirectional_cuda_graph_mode(
                "lazy", env={"SENSENOVA_BLOCK_BIDIR_CUDA_GRAPH": "off"}
            ),
            "off",
        )
        for bad in ("invalid", True, False, 123):
            with self.assertRaises(InputValidationError):
                resolve_block_bidirectional_cuda_graph_mode(bad, env={})
        with self.assertRaises(InputValidationError):
            resolve_block_bidirectional_cuda_graph_mode(
                "off", env={"SENSENOVA_BLOCK_BIDIR_CUDA_GRAPH": "bogus"}
            )

    def test_lazy_imports_keep_torch_unloaded(self):
        code = (
            "import sys\n"
            "from sensenova_decision.fast_runtime import (\n"
            "    BLOCK_BIDIRECTIONAL_MODES,\n"
            "    resolve_block_bidirectional_mode,\n"
            ")\n"
            "assert resolve_block_bidirectional_mode('auto', env={}) == 'auto'\n"
            "assert 'torch' not in sys.modules\n"
            "assert 'triton' not in sys.modules\n"
        )
        proc = subprocess.run(
            [sys.executable, "-S", "-B", "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_all_fast_runtime_exports_work_without_torch(self):
        code = (
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['torch.nn'] = None\n"
            "sys.modules['torch.nn.functional'] = None\n"
            "import sensenova_decision.fast_runtime as fr\n"
            "resolved = {name: getattr(fr, name) for name in fr.__all__}\n"
            "assert len(resolved) == len(fr.__all__) and len(resolved) >= 86\n"
            "assert fr.longest_common_token_prefix([[1, 2, 3, 4], [1, 2, 3, 9]]) == 3\n"
            "savings = fr.estimate_shared_state_token_savings(100, [10, 10, 10])\n"
            "assert savings['unpacked_tokens'] == 330.0 and savings['packed_tokens'] == 130.0\n"
            "cap = fr.detect_block_bidirectional_capability(None)\n"
            "assert cap['compatible'] is False and cap['incompatibility_reason'] == 'missing_language_model'\n"
            "st = fr.BlockBidirectionalStats()\n"
            "assert st.cuda_graph_mode == 'off'\n"
            "empty_runner = fr.BlockBidirectionalRunner(None, mode='auto')\n"
            "assert empty_runner.stats.enabled is False\n"
            "empty_runner.close()\n"
            "for fn in (\n"
            "    lambda: fr.build_block_bidirectional_mask(4, [2, 2]),\n"
            "    lambda: fr.pack_shared_state_questions([1, 2], [[3], [4]]),\n"
            "    lambda: fr.BlockBidirectionalRunner(object(), mode='on'),\n"
            "    lambda: fr._BlockBidirGraphSlot(\n"
            "        language_model=None, bucket=(8, 2, 4), hidden_size=8, num_layers=1,\n"
            "        state_causal=False, question_causal=False, dtype=None, device='cpu',\n"
            "        graph_pool=None, use_cuda_graph=False,\n"
            "    ),\n"
            "):\n"
            "    try:\n"
            "        fn()\n"
            "    except RuntimeError:\n"
            "        pass\n"
            "    else:\n"
            "        raise AssertionError('Expected RuntimeError when torch is unavailable')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-S", "-B", "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_server_and_cli_block_bidirectional_flags_and_errors(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SENSENOVA_BLOCK_BIDIRECTIONAL", None)
            args = server_mod.parse_args(
                ["--safetensors", "/tmp/fake.safetensors", "--block-bidirectional", "on"]
            )
            self.assertEqual(args.block_bidirectional, "on")

            for bad_argv in (
                ["--safetensors", "/tmp/fake.safetensors", "--block-bidirectional", "bogus"],
                ["--model-dir", "/tmp/gguf", "--block-bidirectional", "auto"],
                ["--model-dir", "/tmp/gguf", "--block-bidirectional", "on"],
            ):
                err = io.StringIO()
                with patch("sys.stderr", err), self.assertRaises(SystemExit) as cm:
                    server_mod.parse_args(bad_argv)
                self.assertEqual(cm.exception.code, 2)

        with patch.dict(os.environ, {"SENSENOVA_BLOCK_BIDIRECTIONAL": "bad_env"}, clear=False):
            err = io.StringIO()
            with patch("sys.stderr", err), self.assertRaises(SystemExit) as cm:
                server_mod.parse_args(["--safetensors", "/tmp/fake.safetensors"])
            self.assertEqual(cm.exception.code, 2)

            err_cli = io.StringIO()
            with TemporaryDirectory() as tmp:
                req = Path(tmp) / "req.json"
                req.write_text(
                    json.dumps({"state": "s", "questions": {"q": {"type": "noul"}}}),
                    encoding="utf-8",
                )
                with patch("sys.stderr", err_cli), self.assertRaises(SystemExit) as cm_cli:
                    cli_inference.main(["--model_path", tmp, "--input", str(req)])
                self.assertEqual(cm_cli.exception.code, 2)

    def test_select_block_bidir_bucket_bounds_and_alignment(self):
        self.assertEqual(
            DEFAULT_BLOCK_BIDIR_SUFFIX_BUCKETS,
            (16, 32, 48, 64, 72, 80, 96, 128, 192, 256, 384, 512),
        )
        self.assertEqual(select_block_bidir_bucket(100, 2, 12), (128, 4, 16))
        self.assertEqual(select_block_bidir_bucket(100, 2, 40), (128, 4, 48))
        self.assertEqual(select_block_bidir_bucket(483, 16, 67), (512, 16, 72))
        self.assertEqual(select_block_bidir_bucket(512, 32, 512), (512, 32, 512))
        self.assertIsNone(select_block_bidir_bucket(5000, 16, 64))
        self.assertIsNone(select_block_bidir_bucket(512, 64, 64))
        self.assertIsNone(select_block_bidir_bucket(512, 16, 513))
        self.assertTrue(all(b % 64 == 0 for b in DEFAULT_BLOCK_BIDIR_PREFIX_BUCKETS))
        self.assertIn(16, DEFAULT_BLOCK_BIDIR_QUESTION_BUCKETS)
        self.assertIn(72, DEFAULT_BLOCK_BIDIR_SUFFIX_BUCKETS)


@unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "Requires PyTorch and Transformers")
class PyTorchBlockBidirectionalTests(unittest.TestCase):
    def test_mask_builder_packing_and_token_savings(self):
        import torch
        from sensenova_decision.fast_runtime import (
            build_block_bidirectional_mask,
            estimate_shared_state_token_savings,
            longest_common_token_prefix,
            pack_shared_state_questions,
        )

        packed = pack_shared_state_questions([10, 11, 12, 13], [[20, 21], [30, 31, 32]])
        self.assertEqual(packed.state_len, 4)
        self.assertEqual(packed.question_lens, [2, 3])
        self.assertEqual(packed.readout_positions, [5, 8])
        self.assertEqual(packed.position_ids[0].tolist(), [0, 1, 2, 3, 4, 5, 4, 5, 6])
        self.assertEqual(packed.block_ids.tolist(), [0, 0, 0, 0, 1, 1, 2, 2, 2])
        mask = packed.full_attn_mask[0, 0]
        self.assertTrue(torch.all(mask[:4, :4] == 0.0))
        self.assertTrue(torch.all(mask[:4, 4:] < -1e30))
        self.assertTrue(torch.all(mask[4:6, :6] == 0.0))
        self.assertTrue(torch.all(mask[4:6, 6:] < -1e30))
        self.assertTrue(torch.all(mask[6:, :4] == 0.0))
        self.assertTrue(torch.all(mask[6:, 4:6] < -1e30))
        self.assertTrue(torch.all(mask[6:, 6:] == 0.0))

        causal_mask, _, _ = build_block_bidirectional_mask(
            3, [2, 2], state_causal=True, question_causal=True
        )
        cm = causal_mask[0, 0]
        self.assertLess(float(cm[0, 1]), -1e30)
        self.assertEqual(float(cm[1, 0]), 0.0)
        self.assertLess(float(cm[3, 4]), -1e30)
        self.assertEqual(float(cm[4, 3]), 0.0)
        self.assertLess(float(cm[5, 3]), -1e30)

        with self.assertRaises(ValueError):
            build_block_bidirectional_mask(-1, [2])
        with self.assertRaises(ValueError):
            build_block_bidirectional_mask(2, [2, 0])

        self.assertEqual(longest_common_token_prefix([[1, 2, 3, 4], [1, 2, 3, 5]]), 3)
        self.assertEqual(longest_common_token_prefix([[1, 2, 3], [1, 2, 3]]), 2)
        savings = estimate_shared_state_token_savings(320, [45] * 16)
        self.assertGreater(savings["token_reduction_ratio"], 5.0)
        self.assertGreater(savings["tokens_saved_pct"], 80.0)

    def _make_mixed_payload(self, n_questions: int, *, include_bbox: bool = False) -> dict:
        questions: dict[str, dict] = {}
        for idx in range(n_questions):
            mod = idx % 4
            if include_bbox and mod == 3:
                questions[f"q{idx}"] = {"type": "bbox", "instructions": f"locate item {idx}"}
            elif mod == 0:
                questions[f"q{idx}"] = {
                    "type": "choice",
                    "instructions": f"pick option {idx}",
                    "criteria": {"a": f"alpha {idx}", "b": f"beta {idx}", "c": f"gamma {idx}"},
                }
            elif mod == 1:
                questions[f"q{idx}"] = {"type": "noul", "instructions": f"verify claim {idx}"}
            else:
                questions[f"q{idx}"] = {
                    "type": "score",
                    "instructions": f"rate quality {idx}",
                    "criteria": {"1": "low", "2": "mid", "3": "high", "4": "top"},
                }
        payload: dict = {"state": "shared state evidence for multi-question test", "questions": questions}
        if include_bbox:
            payload["images"] = ["synthetic"]
        return payload

    def test_causal_hybrid_auto_activation_exact_equivalence_permutation_and_zero_crosstalk(self):
        import torch
        from sensenova_decision.inference import Predictor

        model, _, _ = _build_hybrid_model(is_causal=True, seed=21)
        proc = _SyntheticMultiQuestionProcessor()
        payloads = {n_q: self._make_mixed_payload(n_q, include_bbox=(n_q >= 4)) for n_q in (1, 2, 4, 16)}
        with Predictor(model, proc, cuda_graph="off", block_bidirectional="off") as pred_off:
            outs_off = {n_q: pred_off.predict(pl) for n_q, pl in payloads.items()}

        pred_auto = Predictor(model, proc, cuda_graph="off", block_bidirectional="auto")
        st = pred_auto.runtime_status()["block_bidirectional"]
        self.assertTrue(st["enabled"])
        self.assertEqual(st["reason"], "enabled_causal")
        self.assertTrue(st["checkpoint_is_causal"])
        self.assertTrue(st["state_causal"])
        self.assertTrue(st["question_causal"])

        for n_q, payload in payloads.items():
            out_auto = pred_auto.predict(payload)
            out_off = outs_off[n_q]
            self.assertEqual(list(out_auto["answers"]), list(out_off["answers"]))
            self.assertEqual(out_auto["usage"], out_off["usage"])
            for qid in out_auto["answers"]:
                delta = _logit_gap_from_answers(out_auto["answers"][qid], out_off["answers"][qid])
                self.assertLess(delta, 1e-5, msg=f"n_q={n_q}, qid={qid}, delta={delta}")
                self.assertFalse(_prediction_flipped(out_auto["answers"][qid], out_off["answers"][qid]))

        self.assertGreaterEqual(pred_auto.runtime_status()["block_bidirectional"]["fast_path_calls"], 3)

        payload_perm = self._make_mixed_payload(4, include_bbox=False)
        out_fwd = pred_auto.predict(payload_perm)
        rev_questions = dict(reversed(list(payload_perm["questions"].items())))
        out_rev = pred_auto.predict({"state": payload_perm["state"], "questions": rev_questions})
        self.assertEqual(list(out_rev["answers"]), list(rev_questions))
        for qid in payload_perm["questions"]:
            self.assertLess(
                _logit_gap_from_answers(out_fwd["answers"][qid], out_rev["answers"][qid]), 1e-5
            )

        pert_same_len = dict(payload_perm["questions"])
        pert_same_len["q1"] = {
            "type": "noul",
            "instructions": "ZZZZZZ ZZZZZ 9",
        }
        out_pert_same = pred_auto.predict({"state": payload_perm["state"], "questions": pert_same_len})
        for qid in ("q0", "q2", "q3"):
            self.assertEqual(
                _answer_max_prob_or_coord_delta(out_fwd["answers"][qid], out_pert_same["answers"][qid]),
                0.0,
                msg=f"Cross-question leakage detected on {qid}",
            )

        pert_long = dict(payload_perm["questions"])
        pert_long["q1"] = {
            "type": "noul",
            "instructions": "completely different perturbed question text xyz 999999",
        }
        out_pert_long = pred_auto.predict({"state": payload_perm["state"], "questions": pert_long})
        for qid in ("q0", "q2", "q3"):
            self.assertLess(
                _answer_max_prob_or_coord_delta(out_fwd["answers"][qid], out_pert_long["answers"][qid]),
                1e-6,
            )

        encoded_4 = list(proc.encode(payload_perm))
        with torch.no_grad():
            seq_logits = {qid: _extract_raw_logits_for_question(model, q) for qid, q in encoded_4}
            captured_logits: dict[str, torch.Tensor] = {}
            orig_decode_cls = model.decode_classification_logits

            def _capture_decode(question, logits, criteria=None):
                captured_logits[question.kind + ":" + str(len(captured_logits))] = logits.detach().cpu()
                return orig_decode_cls(question, logits, criteria)

            with patch.object(model, "decode_classification_logits", side_effect=_capture_decode):
                pred_auto.predict(payload_perm)
            for (qid, _), (_, fast_l) in zip(encoded_4, captured_logits.items()):
                self.assertLess(float((seq_logits[qid] - fast_l).abs().max().item()), 1e-5)

    def test_metadata_auto_activation_matches_independent_1x1_reference_with_zero_crosstalk(self):
        import torch
        from sensenova_decision.fast_runtime.block_bidirectional import longest_common_token_prefix
        from sensenova_decision.inference import Predictor

        for meta_kwargs in (
            {"block_bidirectional_prefix": True},
            {"attention_mode": "block_bidirectional"},
        ):
            with self.subTest(meta_kwargs=meta_kwargs):
                model, _, _ = _build_hybrid_model(is_causal=False, seed=31, **meta_kwargs)
                proc = _SyntheticMultiQuestionProcessor()
                pred = Predictor(model, proc, cuda_graph="off", block_bidirectional="auto")
                st = pred.runtime_status()["block_bidirectional"]
                self.assertTrue(st["enabled"])
                self.assertEqual(st["reason"], "enabled_metadata")
                self.assertTrue(st["checkpoint_declares_block_bidirectional"])
                self.assertFalse(st["state_causal"])
                self.assertFalse(st["question_causal"])

                payload = self._make_mixed_payload(8, include_bbox=False)
                out = pred.predict(payload)
                encoded = list(proc.encode(payload))

                with torch.no_grad():
                    for qid, q in encoded:
                        ref_ans, _ = _reference_single_question_block_bidir(
                            model, q, int(q.state_prefix_len), payload["questions"][qid].get("criteria")
                        )
                        self.assertLess(
                            _logit_gap_from_answers(out["answers"][qid], ref_ans), 1e-5
                        )
                        self.assertFalse(_prediction_flipped(out["answers"][qid], ref_ans))

                pert_same = dict(payload["questions"])
                pert_same["q0"] = {
                    "type": "choice",
                    "instructions": payload["questions"]["q0"]["instructions"].replace("0", "9"),
                    "criteria": dict(payload["questions"]["q0"]["criteria"]),
                }
                pert_same_encoded = list(proc.encode({"state": payload["state"], "questions": pert_same}))
                self.assertEqual(
                    len(pert_same_encoded[0][1].inputs["input_ids"][0]),
                    len(encoded[0][1].inputs["input_ids"][0]),
                )
                out_pert_same = pred.predict({"state": payload["state"], "questions": pert_same})
                for qid in list(payload["questions"])[1:]:
                    self.assertEqual(
                        _answer_max_prob_or_coord_delta(out["answers"][qid], out_pert_same["answers"][qid]),
                        0.0,
                    )

                pert_q = dict(payload["questions"])
                pert_q["q0"] = {
                    "type": "choice",
                    "instructions": "perturbed zero crosstalk probe 8888",
                    "criteria": {"a": "zzz", "b": "yyy", "c": "xxx"},
                }
                out_pert = pred.predict({"state": payload["state"], "questions": pert_q})
                for qid in list(payload["questions"])[1:]:
                    self.assertLess(
                        _answer_max_prob_or_coord_delta(out["answers"][qid], out_pert["answers"][qid]),
                        1e-6,
                    )

    def test_stock_unmasked_bidirectional_auto_is_lossless_and_on_matches_1x1_block_bidir(self):
        import torch
        from sensenova_decision.fast_runtime.block_bidirectional import longest_common_token_prefix
        from sensenova_decision.inference import Predictor

        model, _, _ = _build_hybrid_model(is_causal=False, seed=41)
        proc = _SyntheticMultiQuestionProcessor()
        payload = self._make_mixed_payload(8, include_bbox=True)

        with Predictor(model, proc, cuda_graph="off", block_bidirectional="auto") as pred_auto:
            st_auto = pred_auto.runtime_status()["block_bidirectional"]
            self.assertFalse(st_auto["enabled"])
            self.assertEqual(st_auto["reason"], "auto_unmasked_bidirectional_checkpoint")
            self.assertFalse(st_auto["exact_for_unmasked_bidirectional"])
            out_auto = pred_auto.predict(payload)

        with Predictor(model, proc, cuda_graph="off", block_bidirectional="off") as pred_off:
            out_off = pred_off.predict(payload)

        for qid in payload["questions"]:
            self.assertEqual(
                _answer_max_prob_or_coord_delta(out_auto["answers"][qid], out_off["answers"][qid]),
                0.0,
            )

        pred_on = Predictor(model, proc, cuda_graph="off", block_bidirectional="on")
        st_on = pred_on.runtime_status()["block_bidirectional"]
        self.assertTrue(st_on["enabled"])
        self.assertEqual(st_on["reason"], "enabled_opt_in")
        self.assertFalse(st_on["exact_for_unmasked_bidirectional"])
        out_on = pred_on.predict(payload)
        self.assertGreaterEqual(
            pred_on.runtime_status()["block_bidirectional"]["fast_path_calls"], 2
        )

        encoded = list(proc.encode(payload))
        cls_items = [(qid, q) for qid, q in encoded if not q.positions]
        box_items = [(qid, q) for qid, q in encoded if q.positions]

        with torch.no_grad():
            for qid, q in cls_items:
                ref_ans, _ = _reference_single_question_block_bidir(
                    model, q, int(q.state_prefix_len), payload["questions"][qid].get("criteria")
                )
                self.assertLess(_logit_gap_from_answers(out_on["answers"][qid], ref_ans), 1e-5)
                self.assertFalse(_prediction_flipped(out_on["answers"][qid], ref_ans))
            for qid, q in box_items:
                ref_ans, _ = _reference_single_question_block_bidir(
                    model, q, int(q.state_prefix_len), None
                )
                self.assertLess(
                    _answer_max_prob_or_coord_delta(out_on["answers"][qid], ref_ans), 1e-5
                )

        pert_same = dict(payload["questions"])
        pert_same["q2"] = {
            "type": "score",
            "instructions": "ZZZZ ZZZZZZZ 9",
            "criteria": {"1": "bad", "2": "ok!", "3": "good", "4": "top"},
        }
        out_on_pert_same = pred_on.predict(
            {"state": payload["state"], "images": payload["images"], "questions": pert_same}
        )
        for qid in payload["questions"]:
            if qid == "q2":
                continue
            self.assertEqual(
                _answer_max_prob_or_coord_delta(out_on["answers"][qid], out_on_pert_same["answers"][qid]),
                0.0,
            )

        pert_long = dict(payload["questions"])
        pert_long["q2"] = {
            "type": "score",
            "instructions": "perturbed score question with much longer text 1234567890",
            "criteria": {"1": "bad", "2": "ok", "3": "good", "4": "great"},
        }
        out_on_pert_long = pred_on.predict(
            {"state": payload["state"], "images": payload["images"], "questions": pert_long}
        )
        for qid in payload["questions"]:
            if qid == "q2":
                continue
            self.assertLess(
                _answer_max_prob_or_coord_delta(out_on["answers"][qid], out_on_pert_long["answers"][qid]),
                1e-6,
            )

    def test_decisive_profile_parity_and_fallback_safety(self):
        from sensenova_decision.inference import Predictor

        model, _, _ = _build_hybrid_model(is_causal=True, seed=55)
        proc = _SyntheticMultiQuestionProcessor()
        payload = self._make_mixed_payload(6, include_bbox=True)

        pred_dec_auto = Predictor(
            model, proc, profile="decisive", cuda_graph="off", block_bidirectional="auto"
        )
        out_auto = pred_dec_auto.predict(payload, include_profile_meta=True)
        pred_dec_auto.close()
        with Predictor(
            model, proc, profile="decisive", cuda_graph="off", block_bidirectional="off"
        ) as pred_dec_off:
            out_off = pred_dec_off.predict(payload, include_profile_meta=True)
        self.assertEqual(out_auto["profile_meta"]["profile"], "decisive")
        for qid in payload["questions"]:
            self.assertLess(
                _answer_max_prob_or_coord_delta(out_auto["answers"][qid], out_off["answers"][qid]),
                1e-5,
            )

        with Predictor(
            model, proc, fast_kernels=False, cuda_graph="off", block_bidirectional="on"
        ) as pred_no_fast:
            st_nf = pred_no_fast.runtime_status()["block_bidirectional"]
            self.assertFalse(st_nf["enabled"])
            self.assertEqual(st_nf["reason"], "fast_kernels_disabled")
            out_nf = pred_no_fast.predict(payload)
            self.assertEqual(list(out_nf["answers"]), list(payload["questions"]))

        pred_dec_auto = Predictor(
            model, proc, profile="decisive", cuda_graph="off", block_bidirectional="auto"
        )

        import torch.nn as nn

        class _CallableStub(nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head = nn.Linear(32, 16, bias=False)

            def forward(self, q, c=None):
                if q.kind == "noul":
                    return {"type": "noul", "noul": 0.6}
                probs = {k: 1.0 / len(q.keys) for k in q.keys}
                return {"type": q.kind, "choice": q.keys[0], "probabilities": probs, "confidence": 0.0}

        pred_stub = Predictor(
            _CallableStub(), proc, cuda_graph="off", block_bidirectional="on"
        )
        st_stub = pred_stub.runtime_status()["block_bidirectional"]
        self.assertFalse(st_stub["enabled"])
        self.assertTrue(st_stub["reason"].startswith("unsupported_architecture:"))
        out_stub = pred_stub.predict(self._make_mixed_payload(2))
        self.assertEqual(len(out_stub["answers"]), 2)

        short_ctx_model, _, _ = _build_hybrid_model(
            is_causal=True, max_position_embeddings=8, seed=57
        )
        pred_short = Predictor(
            short_ctx_model, proc, cuda_graph="off", block_bidirectional="auto"
        )
        out_short = pred_short.predict(self._make_mixed_payload(2))
        self.assertEqual(len(out_short["answers"]), 2)
        self.assertEqual(
            pred_short.runtime_status()["block_bidirectional"]["fallback_reasons"].get(
                "exceeds_context_limit", 0
            ),
            1,
        )

        with patch.object(
            pred_dec_auto.block_bidirectional_runner,
            "_run_group",
            side_effect=RuntimeError("transient error"),
        ):
            out_fb = pred_dec_auto.predict(self._make_mixed_payload(2))
            self.assertEqual(len(out_fb["answers"]), 2)
        self.assertGreaterEqual(
            pred_dec_auto.runtime_status()["block_bidirectional"]["fallback_reasons"].get(
                "runtime_error", 0
            ),
            1,
        )

        with patch.object(
            pred_dec_auto.block_bidirectional_runner,
            "_run_group",
            side_effect=RuntimeError("CUDA error: illegal memory access was encountered"),
        ):
            with self.assertRaises(UnrecoverableDeviceError):
                pred_dec_auto.predict(self._make_mixed_payload(2))

        with patch.object(
            model.model.language_model.layers[0].linear_attn,
            "forward",
            side_effect=RuntimeError("mid-layer failure"),
        ):
            model.model.rope_deltas = "stale_marker"
            with self.assertRaises(RuntimeError):
                pred_dec_auto.block_bidirectional_runner._run_group(
                    list(proc.encode(self._make_mixed_payload(2))), {}
                )
            self.assertIsNone(model.model.rope_deltas)

    def test_http_systemone_multi_question_integration(self):
        from sensenova_decision.inference import Predictor

        model, _, _ = _build_hybrid_model(is_causal=True, seed=71)
        proc = _SyntheticMultiQuestionProcessor()
        payload = self._make_mixed_payload(4, include_bbox=False)

        def _fake_load_model(_path, _device, _proc_path, **kwargs):
            return Predictor(
                model,
                proc,
                profile=kwargs.get("profile", "raw"),
                fast_kernels=kwargs.get("fast_kernels", True),
                cuda_graph="off",
                configured_cuda_graph="off",
                block_bidirectional=kwargs.get("block_bidirectional", "auto"),
                configured_block_bidirectional=kwargs.get("configured_block_bidirectional"),
                base_model=kwargs.get("base_model", server_mod.MODEL),
                enable_profile_routes=kwargs.get("enable_profile_routes", False),
                allow_request_profile=kwargs.get("allow_request_profile", False),
                calibrator=kwargs.get("calibrator"),
            )

        args = server_mod.parse_args(
            [
                "--safetensors",
                "/tmp/fake.safetensors",
                "--device",
                "cpu",
                "--cuda-graph",
                "off",
                "--block-bidirectional",
                "auto",
            ]
        )

        def _fake_resolve_device(_val):
            return SimpleNamespace(type="cpu", index=None)

        with (
            patch("sensenova_decision.load_model", side_effect=_fake_load_model),
            patch(
                "sensenova_decision.fast_runtime.executor.resolve_target_device",
                side_effect=_fake_resolve_device,
            ),
        ):
            class _QuietHandler(server_mod.Handler):
                def log_message(self, *_args):
                    pass

            worker = server_mod.SafetensorsWorker(args)
            worker.warmup()
            server = server_mod.DecisionHTTPServer(("127.0.0.1", 0), _QuietHandler)
            server.slots = threading.BoundedSemaphore(args.max_inflight)
            server.worker = worker
            server.limit = worker.limit
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
                conn.request("GET", "/health")
                resp_h = conn.getresponse()
                health = json.loads(resp_h.read().decode("utf-8"))
                self.assertEqual(resp_h.status, 200)
                self.assertEqual(health["status"], "ok")
                self.assertTrue(health["block_bidirectional"]["enabled"])
                self.assertEqual(health["block_bidirectional"]["reason"], "enabled_causal")

                body = json.dumps(payload).encode("utf-8")
                conn.request(
                    "POST",
                    "/v1/systemone",
                    body=body,
                    headers={"Content-Type": "application/json"},
                )
                resp_p = conn.getresponse()
                doc = json.loads(resp_p.read().decode("utf-8"))
                self.assertEqual(resp_p.status, 200)
                self.assertEqual(list(doc["answers"]), list(payload["questions"]))

                conn.request("GET", "/health")
                resp_h2 = conn.getresponse()
                health2 = json.loads(resp_h2.read().decode("utf-8"))
                self.assertEqual(resp_h2.status, 200)
                self.assertGreaterEqual(health2["block_bidirectional"]["fast_path_calls"], 1)
                self.assertGreaterEqual(health2["block_bidirectional"]["fast_path_questions"], 4)
                conn.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3.0)
                worker.close()

    def test_single_pass_state_tokenization_bit_exact_and_fail_closed(self):
        import base64
        import re
        import torch
        from sensenova_decision.processing import DecisionProcessor, IMAGE, READOUT

        special_tokens = [
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<|vision_end|>",
            READOUT,
            "<|bbox_x1|>",
            "<|bbox_y1|>",
            "<|bbox_x2|>",
            "<|bbox_y2|>",
            "<|temporal_start|>",
            "<|temporal_end|>",
        ]
        special_to_id = {tok: 1000 + i for i, tok in enumerate(special_tokens)}
        id_to_special = {v: k for k, v in special_to_id.items()}
        split_re = re.compile(
            "(" + "|".join(re.escape(t) for t in special_tokens) + r"|\n+|\s+|[A-Za-z0-9_]+|.)"
        )

        class _MergingMockBackend:
            def __init__(self, *, merge_across_newline_question: bool = False):
                self.merge_across_newline_question = merge_across_newline_question
                self.vocab: dict[str, int] = dict(special_to_id)
                self.calls: list[str] = []

            def encode(self, text: str, add_special_tokens: bool = False):
                self.calls.append(text)
                ids: list[int] = []
                offsets: list[tuple[int, int]] = []
                pos = 0
                n = len(text)
                while pos < n:
                    if self.merge_across_newline_question and text.startswith("\n\nQuestion", pos):
                        piece = "\n\nQuestion"
                        end = pos + len(piece)
                    else:
                        m = split_re.match(text, pos)
                        assert m is not None
                        piece = m.group(0)
                        end = m.end()
                    tid = self.vocab.get(piece)
                    if tid is None:
                        tid = 2000 + len(self.vocab)
                        self.vocab[piece] = tid
                    ids.append(tid)
                    offsets.append((pos, end))
                    pos = end
                return SimpleNamespace(ids=ids, offsets=offsets)

        class _MergingMockTokenizer:
            is_fast = True

            def __init__(self, *, merge_across_newline_question: bool = False):
                self._tokenizer = _MergingMockBackend(
                    merge_across_newline_question=merge_across_newline_question
                )
                self.calls = self._tokenizer.calls

            def convert_tokens_to_ids(self, tok: str) -> int:
                return special_to_id[tok]

            def convert_ids_to_tokens(self, idx: int) -> str:
                return id_to_special[idx]

            def add_special_tokens(self, _mapping: dict, **_kwargs) -> int:
                return 0

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return list(self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

        class _FakeImageProcessor:
            merge_size = 2
            patch_size = 2

            def __call__(self, images=None, return_tensors="pt", **_kwargs):
                n = len(images)
                return {
                    "pixel_values": torch.full((4 * n, 24), 0.5, dtype=torch.float32),
                    "image_grid_thw": torch.tensor([[1, 2, 2]] * n, dtype=torch.long),
                }

        class _FakeVideoProcessor:
            merge_size = 2

            def __call__(self, videos=None, return_tensors="pt", **_kwargs):
                return {
                    "pixel_values_videos": torch.full((4, 24), 0.25, dtype=torch.float32),
                    "video_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
                }

        def _make_processor(*, adversarial_merge: bool = False):
            tok = _MergingMockTokenizer(merge_across_newline_question=adversarial_merge)
            hf_proc = SimpleNamespace(
                tokenizer=tok,
                image_processor=_FakeImageProcessor(),
                video_processor=_FakeVideoProcessor(),
            )
            backbone_cfg = {
                "image_token_id": special_to_id["<|image_pad|>"],
                "video_token_id": special_to_id["<|video_pad|>"],
                "text_config": {"max_position_embeddings": 8192, "vocab_size": 10000},
            }
            codes = ["A", "B", "C", "D", "E"]
            source_choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in codes]
            head_cfg = {
                "num_classes": len(codes),
                "source_choice_ids": source_choice_ids,
                "image_max_pixels": 65536,
                "bbox": {
                    "markers": ["<|bbox_x1|>", "<|bbox_y1|>", "<|bbox_x2|>", "<|bbox_y2|>"],
                    "marker_token_ids": [
                        special_to_id["<|bbox_x1|>"],
                        special_to_id["<|bbox_y1|>"],
                        special_to_id["<|bbox_x2|>"],
                        special_to_id["<|bbox_y2|>"],
                    ],
                },
                "temporal": {
                    "markers": ["<|temporal_start|>", "<|temporal_end|>"],
                    "marker_token_ids": [
                        special_to_id["<|temporal_start|>"],
                        special_to_id["<|temporal_end|>"],
                    ],
                    "video_config": {"video_max_input_tokens": 8192},
                },
            }
            dp = DecisionProcessor(
                hf_proc,
                backbone_cfg,
                codes,
                {"text_max_tokens": 8192, "image_min_tokens": 1},
                head_cfg,
            )
            return dp, tok

        def _assert_bit_exact_against_solo(dp, payload):
            multi_out = dict(dp.encode(payload))
            for qid, q_def in payload["questions"].items():
                solo_payload = {k: v for k, v in payload.items() if k != "questions"}
                solo_payload["questions"] = {qid: q_def}
                solo_out = dict(dp.encode(solo_payload))
                eq_m = multi_out[qid]
                eq_s = solo_out[qid]
                self.assertEqual(eq_m.kind, eq_s.kind)
                self.assertEqual(eq_m.keys, eq_s.keys)
                self.assertEqual(eq_m.positions, eq_s.positions)
                self.assertEqual(eq_m.duration, eq_s.duration)
                self.assertEqual(set(eq_m.inputs.keys()), set(eq_s.inputs.keys()))
                for k in eq_m.inputs:
                    self.assertTrue(
                        torch.equal(eq_m.inputs[k], eq_s.inputs[k]),
                        msg=f"Mismatch on {qid}.{k}",
                    )

        dp_clean, tok_clean = _make_processor(adversarial_merge=False)
        for trailing in ("", "\n", "\n\n", "   "):
            text_payload = {
                "state": f"Shared policy state with numbers 42 and clauses.{trailing}",
                "questions": {
                    f"q{i}": (
                        {
                            "type": "choice",
                            "instructions": f"Pick {i}",
                            "criteria": {"a": f"opt a {i}", "b": f"opt b {i}"},
                        }
                        if i % 3 == 0
                        else (
                            {"type": "noul", "instructions": f"Verify claim {i}"}
                            if i % 3 == 1
                            else {
                                "type": "score",
                                "instructions": f"Score {i}",
                                "criteria": ["low", "mid", "high"],
                            }
                        )
                    )
                    for i in range(8)
                },
            }
            tok_clean.calls.clear()
            _ = list(dp_clean.encode(text_payload, use_prefix_cache=True))
            long_calls = [c for c in tok_clean.calls if "Shared policy state with numbers 42" in c]
            self.assertEqual(len(long_calls), 8)
            _assert_bit_exact_against_solo(dp_clean, text_payload)

        if HAS_PIL:
            from PIL import Image

            buf = io.BytesIO()
            Image.new("RGB", (8, 8), color=(12, 34, 56)).save(buf, format="PNG")
            png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            data_url = f"data:image/png;base64,{png_b64}"

            mm_payload = {
                "state": "Inspect <image:1> carefully.",
                "images": [data_url],
                "questions": {
                    "c0": {
                        "type": "choice",
                        "instructions": "Look at <image:1>",
                        "criteria": {"x": "first", "y": "second"},
                    },
                    "n1": {"type": "noul", "instructions": "Is object visible in <image:1>?"},
                    "b0": {"type": "bbox", "instructions": "Locate box A"},
                    "b1": {"type": "bbox", "instructions": "Locate box B"},
                },
            }
            _assert_bit_exact_against_solo(dp_clean, mm_payload)

            structured_payload = {
                "assets": {
                    "img1": {"type": "image", "format": "png", "data_base64": png_b64},
                },
                "state": {"context": "Structured state with img1"},
                "questions": {
                    "s0": {"type": "noul", "instructions": "Check object visibility"},
                    "s1": {
                        "type": "choice",
                        "instructions": "Select label",
                        "criteria": {"a": "yes", "b": "no"},
                    },
                    "s2": {"type": "box", "instructions": "Find item"},
                },
            }
            _assert_bit_exact_against_solo(dp_clean, structured_payload)

            option_img_payload = {
                "state": "Compare (a) <image> and (b) text only.",
                "images": [data_url],
                "questions": {
                    "q0": {
                        "type": "choice",
                        "instructions": "Pick image option",
                        "criteria": {"a": "<image>", "b": "text only"},
                    },
                    "q1": {
                        "type": "choice",
                        "instructions": "Plain question",
                        "criteria": {"a": "alpha", "b": "beta"},
                    },
                },
            }
            _assert_bit_exact_against_solo(dp_clean, option_img_payload)

        dp_adv, _ = _make_processor(adversarial_merge=True)
        adv_payload = {
            "state": "State text that merges across boundary.",
            "questions": {
                "q0": {"type": "noul", "instructions": "First check"},
                "q1": {"type": "noul", "instructions": "Second check"},
                "q2": {"type": "noul", "instructions": "Third check"},
            },
        }
        _assert_bit_exact_against_solo(dp_adv, adv_payload)

        fake_vid_feats = {
            "pixel_values_videos": torch.full((4, 24), 0.25, dtype=torch.float32),
            "video_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
        }
        vid_prefix = "<|vision_start|><|video_pad|><|vision_end|>\n"
        with (
            patch(
                "sensenova_decision.processing.resolve_media",
                side_effect=lambda p: {"images": [], "videos": list(p.get("videos", []))},
            ),
            patch(
                "sensenova_decision.processing.prepare_video",
                return_value=(fake_vid_feats, vid_prefix, 12.0),
            ),
        ):
            vid_payload = {
                "state": "Clip <video:1> summary.",
                "videos": ["clip.mp4"],
                "questions": {
                    "t0": {"type": "temporal_grounding", "instructions": "Find entrance"},
                    "t1": {"type": "temporal_grounding", "instructions": "Find exit"},
                    "c0": {
                        "type": "choice",
                        "instructions": "Classify clip <video:1>",
                        "criteria": {"a": "indoor", "b": "outdoor"},
                    },
                },
            }
            _assert_bit_exact_against_solo(dp_clean, vid_payload)
        self.assertIn("<|image_pad|>", IMAGE)

    def test_left_pad_gdn_invariant_and_bucketed_cuda_graph_cpu_simulation(self):
        import torch
        from sensenova_decision.fast_runtime.block_bidirectional import (
            BlockBidirectionalRunner,
            _SharedPrefixLinearCache,
        )

        model_gdn, _, _ = _build_hybrid_model(is_causal=False, seed=81)
        lm = model_gdn.model.language_model
        with torch.no_grad():
            for layer in lm.layers:
                if hasattr(layer, "linear_attn"):
                    layer.linear_attn.dt_bias.fill_(1.75)
                    layer.linear_attn.A_log.fill_(-0.5)
            p_real, p_bucket = 19, 128
            pad_len = p_bucket - p_real
            x_real = torch.randn(1, p_real, 32)
            x_pad = torch.zeros(1, p_bucket, 32)
            x_pad[:, pad_len:, :] = x_real
            valid_3d = torch.zeros(1, p_bucket, 1)
            valid_3d[:, pad_len:, :] = 1.0
            c_real = _SharedPrefixLinearCache(4, has_prev=False)
            y_real = lm.layers[0].linear_attn(x_real, cache_params=c_real, attention_mask=None)
            c_pad = _SharedPrefixLinearCache(4, has_prev=False)
            y_pad = lm.layers[0].linear_attn(x_pad * valid_3d, cache_params=c_pad, attention_mask=None)
            self.assertEqual(
                float((c_real.layers[0].conv_states - c_pad.layers[0].conv_states).abs().max().item()),
                0.0,
            )
            self.assertLess(
                float((c_real.layers[0].recurrent_states - c_pad.layers[0].recurrent_states).abs().max().item()),
                1e-6,
            )
            self.assertLess(
                float((y_real - y_pad[:, pad_len:, :]).abs().max().item()),
                1e-6,
            )

        class _FakeCUDAGraph:
            def __init__(self, *, fail_replay: Exception | None = None):
                self._fn = None
                self.replays = 0
                self._fail_replay = fail_replay

            def capture(self, fn):
                self._fn = fn
                fn()

            def replay(self):
                if self._fail_replay is not None:
                    raise self._fail_replay
                self.replays += 1
                self._fn()

        for is_causal in (True, False):
            with self.subTest(is_causal=is_causal):
                model, _, _ = _build_hybrid_model(is_causal=is_causal, seed=91)
                proc = _SyntheticMultiQuestionProcessor()
                payload = self._make_mixed_payload(8, include_bbox=True)
                encoded = list(proc.encode(payload))
                criteria = {qid: payload["questions"][qid].get("criteria") for qid in payload["questions"]}

                runner_eager = BlockBidirectionalRunner(
                    model,
                    mode="on",
                    cuda_graph_mode="off",
                )
                self.assertFalse(runner_eager.stats.cuda_graph_enabled)
                ans_e = runner_eager.predict_questions(encoded, criteria, sequential_fn=model)
                runner_eager.close()

                runner_graph = BlockBidirectionalRunner(
                    model,
                    mode="on",
                    cuda_graph_mode="auto",
                    prefix_buckets=(32, 64, 128),
                    question_buckets=(4, 8),
                    suffix_buckets=(32, 64),
                    max_cached_graphs=2,
                    allow_cpu_simulation=True,
                    graph_factory=_FakeCUDAGraph,
                )
                self.assertTrue(runner_graph.stats.cuda_graph_enabled)
                ans_g = runner_graph.predict_questions(encoded, criteria, sequential_fn=model)
                self.assertGreaterEqual(runner_graph.stats.cuda_graph_hits, 2)
                for qid in payload["questions"]:
                    self.assertLess(_logit_gap_from_answers(ans_g[qid], ans_e[qid]), 1e-5)
                    self.assertFalse(_prediction_flipped(ans_g[qid], ans_e[qid]))

                pert_same = dict(payload["questions"])
                pert_same["q1"] = {"type": "noul", "instructions": "ZZZZZZ ZZZZZ 9"}
                pert_payload = {
                    "state": payload["state"],
                    "images": payload["images"],
                    "questions": pert_same,
                }
                encoded_p = list(proc.encode(pert_payload))
                criteria_p = {qid: pert_same[qid].get("criteria") for qid in pert_same}
                ans_p = runner_graph.predict_questions(encoded_p, criteria_p, sequential_fn=model)
                for qid in payload["questions"]:
                    if qid == "q1":
                        continue
                    self.assertEqual(_answer_max_prob_or_coord_delta(ans_g[qid], ans_p[qid]), 0.0)

                model._block_bidir_runner = runner_graph
                self.assertGreaterEqual(len(runner_graph.stats.cuda_graph_captured_buckets), 1)
                model.load_state_dict(model.state_dict())
                self.assertEqual(len(runner_graph.stats.cuda_graph_captured_buckets), 0)

                runner_graph.close()

        model_lru, _, _ = _build_hybrid_model(is_causal=True, seed=95)
        runner_lru = BlockBidirectionalRunner(
            model_lru,
            mode="auto",
            cuda_graph_mode="lazy",
            prefix_buckets=(32, 64, 128),
            question_buckets=(4, 8),
            suffix_buckets=(32, 64),
            max_cached_graphs=2,
            allow_cpu_simulation=True,
            graph_factory=_FakeCUDAGraph,
        )
        for state_len, n_q in ((10, 3), (40, 3), (75, 3)):
            proc_l = _SyntheticMultiQuestionProcessor(state_tokens=list(range(15, 15 + state_len)))
            pay = self._make_mixed_payload(n_q, include_bbox=False)
            enc = list(proc_l.encode(pay))
            crit = {qid: pay["questions"][qid].get("criteria") for qid in pay["questions"]}
            _ = runner_lru.predict_questions(enc, crit, sequential_fn=model_lru)
        self.assertLessEqual(len(runner_lru._graph_slots), 2)
        self.assertLessEqual(len(runner_lru.stats.cuda_graph_captured_buckets), 2)
        runner_lru.close()

        runner_exp = BlockBidirectionalRunner(
            model_lru,
            mode="auto",
            cuda_graph_mode="auto",
            env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            allow_cpu_simulation=True,
        )
        self.assertFalse(runner_exp.stats.cuda_graph_enabled)
        self.assertEqual(runner_exp.stats.cuda_graph_disabled_reason, "expandable_segments")
        runner_exp.close()

        class _UnrecoverableReplayGraph(_FakeCUDAGraph):
            def __init__(self):
                super().__init__(
                    fail_replay=RuntimeError("CUDA error: device-side assert triggered")
                )

        runner_fault = BlockBidirectionalRunner(
            model_lru,
            mode="auto",
            cuda_graph_mode="auto",
            prefix_buckets=(32, 64),
            question_buckets=(4,),
            suffix_buckets=(32, 64),
            allow_cpu_simulation=True,
            graph_factory=_UnrecoverableReplayGraph,
        )
        proc_f = _SyntheticMultiQuestionProcessor()
        pay_f = self._make_mixed_payload(2, include_bbox=False)
        enc_f = list(proc_f.encode(pay_f))
        crit_f = {qid: pay_f["questions"][qid].get("criteria") for qid in pay_f["questions"]}
        with self.assertRaises(UnrecoverableDeviceError):
            runner_fault.predict_questions(enc_f, crit_f, sequential_fn=model_lru)
        runner_fault.close()

    def test_direct_fused_gdn_matches_reference_forward_and_skips_suffix_final_state(self):
        import torch
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
        from sensenova_decision.fast_runtime.block_bidirectional import (
            _SharedPrefixLinearCache,
            _can_fuse_gated_delta_net,
            _run_fused_gated_delta_net,
        )

        torch.manual_seed(421)
        cfg = Qwen3_5TextConfig(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            layer_types=["linear_attention", "full_attention"],
        )
        gdn = _ensure_cpu_safe_gdn(Qwen3_5GatedDeltaNet(cfg, layer_idx=0).eval())
        with torch.no_grad():
            gdn.dt_bias.copy_(torch.tensor([0.35, -0.25, 0.80, -0.50]))
            gdn.A_log.copy_(torch.tensor([0.20, -0.30, 0.65, -0.10]))
        self.assertTrue(_can_fuse_gated_delta_net(gdn))

        p_len, m_bsz, s_len, d_model = 11, 4, 7, 32
        h_pre = torch.randn(1, p_len, d_model)
        h_suf = torch.randn(m_bsz, s_len, d_model)
        suf_lens = [7, 5, 6, 4]
        suf_mask = torch.arange(s_len).unsqueeze(0) < torch.tensor(suf_lens).unsqueeze(1)
        h_all = torch.cat([h_pre.reshape(p_len, d_model), h_suf.reshape(m_bsz * s_len, d_model)], dim=0)

        with torch.no_grad():
            ref_cache = _SharedPrefixLinearCache(2, has_prev=False)
            ref_pre = gdn(h_pre, cache_params=ref_cache, attention_mask=None)
            ref_fork = ref_cache.fork_for_batch(0, m_bsz)
            ref_suf = gdn(h_suf, cache_params=ref_fork, attention_mask=suf_mask)

            recorded_calls: list[dict] = []
            orig_rule = gdn.chunk_gated_delta_rule

            def _spy_rule(*args, **kwargs):
                recorded_calls.append(
                    {
                        "output_final_state": kwargs.get("output_final_state"),
                        "initial_state": kwargs.get("initial_state"),
                    }
                )
                return orig_rule(*args, **kwargs)

            gdn.chunk_gated_delta_rule = _spy_rule
            try:
                fused_pre, fused_suf = _run_fused_gated_delta_net(
                    gdn,
                    h_all,
                    h_pre,
                    h_suf,
                    suf_mask,
                    has_pre_mask=False,
                    is_last_layer=False,
                )
                last_pre, last_suf = _run_fused_gated_delta_net(
                    gdn,
                    h_all,
                    h_pre,
                    h_suf,
                    suf_mask,
                    has_pre_mask=False,
                    is_last_layer=True,
                )
            finally:
                gdn.chunk_gated_delta_rule = orig_rule

        self.assertEqual(len(recorded_calls), 4)
        self.assertTrue(recorded_calls[0]["output_final_state"])
        self.assertIsNone(recorded_calls[0]["initial_state"])
        self.assertFalse(recorded_calls[1]["output_final_state"])
        self.assertIsNotNone(recorded_calls[1]["initial_state"])
        self.assertTrue(recorded_calls[1]["initial_state"].is_contiguous())
        self.assertEqual(tuple(recorded_calls[1]["initial_state"].shape), (m_bsz, 4, 8, 8))
        self.assertFalse(recorded_calls[3]["output_final_state"])

        self.assertIsNotNone(fused_pre)
        self.assertIsNone(last_pre)
        self.assertLess((fused_pre - ref_pre).abs().max().item(), 1e-5)
        self.assertLess((fused_suf - ref_suf).abs().max().item(), 1e-5)
        self.assertLess((last_suf - ref_suf).abs().max().item(), 1e-5)

        h_suf_pert = h_suf.clone()
        h_suf_pert[0] = torch.randn_like(h_suf_pert[0])
        h_all_pert = torch.cat(
            [h_pre.reshape(p_len, d_model), h_suf_pert.reshape(m_bsz * s_len, d_model)], dim=0
        )
        with torch.no_grad():
            pert_pre, pert_suf = _run_fused_gated_delta_net(
                gdn,
                h_all_pert,
                h_pre,
                h_suf_pert,
                suf_mask,
                has_pre_mask=False,
                is_last_layer=False,
            )
        self.assertEqual((pert_pre - fused_pre).abs().max().item(), 0.0)
        self.assertEqual((pert_suf[1:] - fused_suf[1:]).abs().max().item(), 0.0)

        p_bucket = 16
        pad_len = p_bucket - p_len
        h_pre_pad = torch.zeros(1, p_bucket, d_model)
        h_pre_pad[:, pad_len:, :] = h_pre
        h_all_pad = torch.cat(
            [h_pre_pad.reshape(p_bucket, d_model), h_suf.reshape(m_bsz * s_len, d_model)], dim=0
        )
        with torch.no_grad():
            _, pad_suf = _run_fused_gated_delta_net(
                gdn,
                h_all_pad,
                h_pre_pad,
                h_suf,
                suf_mask,
                has_pre_mask=True,
                is_last_layer=False,
            )
        self.assertLess((pad_suf - ref_suf).abs().max().item(), 1e-5)

        gdn._hf_hook = object()
        try:
            self.assertFalse(_can_fuse_gated_delta_net(gdn))
        finally:
            delattr(gdn, "_hf_hook")
        with patch.object(gdn, "forward", side_effect=RuntimeError("patched")):
            self.assertFalse(_can_fuse_gated_delta_net(gdn))
        hook_handle = gdn.register_forward_hook(lambda _m, _inp, out: out)
        try:
            self.assertFalse(_can_fuse_gated_delta_net(gdn))
        finally:
            hook_handle.remove()
        self.assertFalse(_can_fuse_gated_delta_net(SimpleNamespace(conv1d=gdn.conv1d)))

    def test_direct_fused_full_attention_matches_reference_forward_with_zero_crosstalk(self):
        import torch
        from transformers.cache_utils import DynamicCache
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5Attention,
            Qwen3_5TextRotaryEmbedding,
        )
        from sensenova_decision.fast_runtime.block_bidirectional import (
            _can_fuse_full_attention,
            _run_fused_full_attention,
        )

        torch.manual_seed(422)
        for is_causal in (False, True):
            cfg = Qwen3_5TextConfig(
                vocab_size=256,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                is_causal=is_causal,
                layer_types=["full_attention", "full_attention"],
            )
            cfg._attn_implementation = "sdpa"
            attn = Qwen3_5Attention(cfg, layer_idx=0).eval()
            rotary = Qwen3_5TextRotaryEmbedding(cfg)
            self.assertTrue(_can_fuse_full_attention(attn))

            p_len, m_bsz, s_len, d_model = 10, 4, 6, 32
            h_pre = torch.randn(1, p_len, d_model)
            h_suf = torch.randn(m_bsz, s_len, d_model)
            suf_lens = [6, 4, 5, 3]
            pos_pre = torch.stack(
                [
                    torch.tensor([0, 1, 1, 1, 1, 2, 3, 4, 5, 6], dtype=torch.long),
                    torch.tensor([0, 1, 1, 2, 2, 3, 4, 5, 6, 7], dtype=torch.long),
                    torch.tensor([0, 1, 2, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long),
                ],
                dim=0,
            ).unsqueeze(1)
            pos_suf = (
                (torch.arange(s_len, dtype=torch.long) + 8)
                .view(1, 1, s_len)
                .expand(3, m_bsz, s_len)
            )
            rot_pre = rotary(h_pre, pos_pre)
            rot_suf = rotary(h_suf, pos_suf)

            suf_valid = torch.arange(s_len).unsqueeze(0) < torch.tensor(suf_lens).unsqueeze(1)
            pre_mask = (
                torch.tril(torch.ones((1, 1, p_len, p_len), dtype=torch.bool))
                if is_causal
                else torch.ones((1, 1, p_len, p_len), dtype=torch.bool)
            )
            suf_self_mask = (
                torch.tril(torch.ones((1, 1, s_len, s_len), dtype=torch.bool))
                & suf_valid[:, None, None, :]
                if is_causal
                else suf_valid[:, None, None, :].expand(m_bsz, 1, s_len, s_len)
            )
            suf_joint_mask = torch.cat(
                [torch.ones((m_bsz, 1, s_len, p_len), dtype=torch.bool), suf_self_mask], dim=-1
            )
            h_all = torch.cat(
                [h_pre.reshape(p_len, d_model), h_suf.reshape(m_bsz * s_len, d_model)], dim=0
            )

            with torch.no_grad():
                ref_pre_cache = DynamicCache()
                ref_pre, _ = attn(
                    h_pre,
                    position_embeddings=rot_pre,
                    attention_mask=pre_mask,
                    past_key_values=ref_pre_cache,
                )
                ref_suf_rows = []
                for q_i in range(m_bsz):
                    q_len = suf_lens[q_i]
                    q_cache = DynamicCache()
                    q_cache.update(
                        ref_pre_cache.layers[0].keys.clone(),
                        ref_pre_cache.layers[0].values.clone(),
                        0,
                    )
                    q_rot = (rot_suf[0][q_i : q_i + 1, :q_len], rot_suf[1][q_i : q_i + 1, :q_len])
                    q_self = (
                        torch.tril(torch.ones((1, 1, q_len, q_len), dtype=torch.bool))
                        if is_causal
                        else torch.ones((1, 1, q_len, q_len), dtype=torch.bool)
                    )
                    q_mask = torch.cat(
                        [torch.ones((1, 1, q_len, p_len), dtype=torch.bool), q_self], dim=-1
                    )
                    q_out, _ = attn(
                        h_suf[q_i : q_i + 1, :q_len],
                        position_embeddings=q_rot,
                        attention_mask=q_mask,
                        past_key_values=q_cache,
                    )
                    ref_suf_rows.append(q_out)

                fused_pre, fused_suf = _run_fused_full_attention(
                    attn,
                    h_all,
                    h_pre,
                    h_suf,
                    rot_pre,
                    rot_suf,
                    suf_joint_mask,
                    has_pre_mask=False,
                    state_causal=is_causal,
                    is_last_layer=False,
                    pre_attn_mask=pre_mask,
                )
                last_pre, last_suf = _run_fused_full_attention(
                    attn,
                    h_all,
                    h_pre,
                    h_suf,
                    rot_pre,
                    rot_suf,
                    suf_joint_mask,
                    has_pre_mask=False,
                    state_causal=is_causal,
                    is_last_layer=True,
                    pre_attn_mask=pre_mask,
                )

            self.assertIsNotNone(fused_pre)
            self.assertIsNone(last_pre)
            self.assertLess((fused_pre - ref_pre).abs().max().item(), 1e-5)
            for q_i, q_len in enumerate(suf_lens):
                self.assertLess((fused_suf[q_i, :q_len] - ref_suf_rows[q_i][0]).abs().max().item(), 1e-5)
                self.assertLess((last_suf[q_i, :q_len] - ref_suf_rows[q_i][0]).abs().max().item(), 1e-5)

            h_suf_pert = h_suf.clone()
            h_suf_pert[0] = torch.randn_like(h_suf_pert[0])
            h_all_pert = torch.cat(
                [h_pre.reshape(p_len, d_model), h_suf_pert.reshape(m_bsz * s_len, d_model)], dim=0
            )
            with torch.no_grad():
                pert_pre, pert_suf = _run_fused_full_attention(
                    attn,
                    h_all_pert,
                    h_pre,
                    h_suf_pert,
                    rot_pre,
                    rot_suf,
                    suf_joint_mask,
                    has_pre_mask=False,
                    state_causal=is_causal,
                    is_last_layer=False,
                    pre_attn_mask=pre_mask,
                )
            self.assertEqual((pert_pre - fused_pre).abs().max().item(), 0.0)
            self.assertEqual((pert_suf[1:] - fused_suf[1:]).abs().max().item(), 0.0)

            if is_causal:
                with torch.no_grad():
                    causal_pre, causal_suf = _run_fused_full_attention(
                        attn,
                        h_all,
                        h_pre,
                        h_suf,
                        rot_pre,
                        rot_suf,
                        suf_joint_mask,
                        has_pre_mask=False,
                        state_causal=True,
                        is_last_layer=False,
                        pre_attn_mask=None,
                    )
                self.assertLess((causal_pre - ref_pre).abs().max().item(), 1e-5)
                for q_i, q_len in enumerate(suf_lens):
                    self.assertLess(
                        (causal_suf[q_i, :q_len] - ref_suf_rows[q_i][0]).abs().max().item(), 1e-5
                    )

        attn._hf_hook = object()
        try:
            self.assertFalse(_can_fuse_full_attention(attn))
        finally:
            delattr(attn, "_hf_hook")
        with patch.object(attn, "forward", side_effect=RuntimeError("patched")):
            self.assertFalse(_can_fuse_full_attention(attn))
        attn_hook = attn.register_forward_hook(lambda _m, _inp, out: out)
        try:
            self.assertFalse(_can_fuse_full_attention(attn))
        finally:
            attn_hook.remove()
        self.assertFalse(
            _can_fuse_full_attention(
                SimpleNamespace(
                    q_proj=lambda x: x,
                    k_proj=lambda x: x,
                    v_proj=lambda x: x,
                    o_proj=lambda x: x,
                    head_dim=8,
                    scaling=1.0,
                )
            )
        )

    def test_fixed_state_prefix_invariance_across_neighbor_changes_and_fallback(self):
        import torch
        from sensenova_decision.fast_runtime.block_bidirectional import BlockBidirectionalRunner
        from sensenova_decision.inference import Predictor
        from sensenova_decision.processing import EncodedQuestion

        for label, model_kwargs, mode in (
            ("meta_prefix", {"is_causal": False, "block_bidirectional_prefix": True}, "auto"),
            ("meta_attn_mode", {"is_causal": False, "attention_mode": "block_bidirectional"}, "auto"),
            ("opt_in_noncausal", {"is_causal": False}, "on"),
        ):
            for use_graph in (False, True):
                with self.subTest(label=label, use_graph=use_graph):
                    model, _, _ = _build_hybrid_model(seed=11, **model_kwargs)
                    proc = _SyntheticMultiQuestionProcessor()
                    pred = Predictor(model, proc, cuda_graph="off", block_bidirectional=mode)
                    if use_graph:
                        old_bb = pred.block_bidirectional_runner
                        if old_bb is not None:
                            old_bb.close()
                        pred.block_bidirectional_runner = BlockBidirectionalRunner(
                            model,
                            mode=mode,
                            fast_kernels=True,
                            cuda_graph_mode="lazy",
                            prefix_buckets=(32, 64),
                            question_buckets=(4, 8),
                            suffix_buckets=(64, 128),
                            allow_cpu_simulation=True,
                            _owner_predictor=pred,
                        )
                        model._block_bidir_runner = pred.block_bidirectional_runner

                    q_a = {"type": "noul", "instructions": " ".join(["a"] * 20)}
                    q_b_near = {"type": "noul", "instructions": " ".join(["a"] * 19 + ["b"])}
                    q_b_far = {"type": "noul", "instructions": " ".join(["b"] * 20)}
                    q_choice = {
                        "type": "choice",
                        "instructions": "pick one",
                        "criteria": {"x": "first", "y": "second", "z": "third"},
                    }
                    q_score = {
                        "type": "score",
                        "instructions": "rate",
                        "criteria": {"1": "low", "2": "mid", "3": "high"},
                    }

                    solo_payload = {"state": "pink", "questions": {"a": q_a}}
                    solo_enc = dict(proc.encode(solo_payload))["a"]
                    with torch.no_grad():
                        ref_native = model(solo_enc, None)
                        ref_ans, _ = _reference_single_question_block_bidir(
                            model, solo_enc, int(solo_enc.state_prefix_len), None
                        )

                    out_solo = pred.predict(solo_payload)
                    out_near = pred.predict({"state": "pink", "questions": {"a": q_a, "b": q_b_near}})
                    out_far = pred.predict({"state": "pink", "questions": {"a": q_a, "b": q_b_far}})
                    out_rev = pred.predict({"state": "pink", "questions": {"b": q_b_far, "a": q_a}})
                    out_dup = pred.predict(
                        {"state": "pink", "questions": {"a": q_a, "a_copy": q_a, "c": q_choice, "s": q_score}}
                    )

                    with patch.object(
                        pred.block_bidirectional_runner,
                        "_run_group",
                        side_effect=RuntimeError("forced fallback"),
                    ):
                        out_fb = pred.predict({"state": "pink", "questions": {"a": q_a, "b": q_b_near}})

                    # N=1 strictly stays on native path (0 drift vs model(solo_enc))
                    self.assertLess(
                        _answer_max_prob_or_coord_delta(out_solo["answers"]["a"], ref_native),
                        1e-5,
                        msg=f"{label}/solo drifted from native path",
                    )
                    # N>=2 multi-question runs match fixed-boundary block-bidirectional reference
                    multi_cands = [
                        ("near", out_near),
                        ("far", out_far),
                        ("rev", out_rev),
                        ("dup", out_dup),
                    ]
                    if label != "opt_in_noncausal":
                        multi_cands.append(("fallback", out_fb))
                    else:
                        self.assertLess(
                            _answer_max_prob_or_coord_delta(out_fb["answers"]["a"], ref_native),
                            1e-5,
                        )
                    for tag, cand in multi_cands:
                        delta_ref = _answer_max_prob_or_coord_delta(cand["answers"]["a"], ref_ans)
                        self.assertLess(delta_ref, 1e-5, msg=f"{label}/{tag} drifted from 1x1 fixed ref")
                        self.assertFalse(_prediction_flipped(cand["answers"]["a"], ref_ans))
                    self.assertLess(
                        _answer_max_prob_or_coord_delta(out_near["answers"]["a"], out_far["answers"]["a"]),
                        1e-6,
                    )
                    if label != "opt_in_noncausal":
                        self.assertLess(
                            _answer_max_prob_or_coord_delta(out_near["answers"]["a"], out_fb["answers"]["a"]),
                            1e-6,
                        )
                    if use_graph:
                        self.assertGreaterEqual(
                            pred.block_bidirectional_runner.stats.cuda_graph_hits, 3
                        )
                    pred.close()

        model_nc, _, _ = _build_hybrid_model(seed=11, is_causal=False, block_bidirectional_prefix=True)
        runner_nc = BlockBidirectionalRunner(model_nc, mode="auto", fast_kernels=True)
        raw_t = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
        eq_missing = EncodedQuestion(
            "noul",
            {"input_ids": raw_t, "attention_mask": torch.ones_like(raw_t)},
            ["false", "true"],
            [],
            None,
            state_prefix_len=None,
        )
        seq_calls: list[str] = []
        runner_nc.predict_questions(
            [("q0", eq_missing), ("q1", eq_missing)],
            {},
            sequential_fn=lambda q, c: (seq_calls.append("seq") or model_nc(q, c)),
        )
        self.assertEqual(len(seq_calls), 2)
        self.assertGreaterEqual(
            runner_nc.stats.fallback_reasons.get("missing_state_prefix_len", 0), 2
        )

    def test_causal_single_question_cuda_graph_mask_matrix(self):
        from sensenova_decision.fast_runtime.cuda_graph import BucketedCUDAGraphRunner
        from sensenova_decision.inference import Predictor

        model, _, _ = _build_hybrid_model(seed=31, is_causal=True)
        proc = _SyntheticMultiQuestionProcessor()
        payload_1 = {"state": "pink", "questions": {"a": {"type": "noul", "instructions": "aaaaa aaaa"}}}
        payload_2 = {
            "state": "pink",
            "questions": {
                "a": {"type": "noul", "instructions": "aaaaa aaaa"},
                "b": {"type": "noul", "instructions": "aaaaa aaab"},
            },
        }
        enc_1 = dict(proc.encode(payload_1))["a"]
        exact_len = int(enc_1.inputs["input_ids"].shape[1])

        bbox_payload = {
            "state": "pink",
            "images": ["fake"],
            "questions": {"box0": {"type": "bbox", "instructions": "find object"}},
        }
        with Predictor(model, proc, fast_kernels=False, cuda_graph="off", block_bidirectional="off") as pred_eager:
            out_eager_1 = pred_eager.predict(payload_1)
            out_eager_2 = pred_eager.predict(payload_2)
            out_bbox_eager = pred_eager.predict(bbox_payload)

        for bucket_len in (exact_len, 192):
            with self.subTest(bucket_len=bucket_len):
                with Predictor(model, proc, fast_kernels=True, cuda_graph="off", block_bidirectional="auto") as pred:
                    old_gr = pred.graph_runner
                    if old_gr is not None:
                        old_gr.close()
                    graph_runner = BucketedCUDAGraphRunner(
                        model.model,
                        mode="lazy",
                        buckets=(bucket_len,),
                        allow_cpu_simulation=True,
                        _owner_predictor=pred,
                    )
                    pred.graph_runner = graph_runner
                    model._graph_runner = graph_runner

                    out_g_1 = pred.predict(payload_1)
                    self.assertGreaterEqual(graph_runner.stats.graph_hits, 1)
                    self.assertLess(
                        _answer_max_prob_or_coord_delta(out_g_1["answers"]["a"], out_eager_1["answers"]["a"]),
                        1e-5,
                    )

                    out_g_2 = pred.predict(payload_2)
                    self.assertLess(
                        _answer_max_prob_or_coord_delta(out_g_2["answers"]["a"], out_eager_2["answers"]["a"]),
                        1e-5,
                    )
                    self.assertLess(
                        _answer_max_prob_or_coord_delta(out_g_2["answers"]["b"], out_eager_2["answers"]["b"]),
                        1e-5,
                    )

                    with patch.object(
                        pred.block_bidirectional_runner,
                        "_run_group",
                        side_effect=RuntimeError("force fallback"),
                    ):
                        out_fb = pred.predict(payload_2)
                    self.assertLess(
                        _answer_max_prob_or_coord_delta(out_fb["answers"]["a"], out_eager_1["answers"]["a"]),
                        1e-5,
                    )

                    out_bbox_graph = pred.predict(bbox_payload)
                    self.assertLess(
                        _answer_max_prob_or_coord_delta(
                            out_bbox_graph["answers"]["box0"], out_bbox_eager["answers"]["box0"]
                        ),
                        1e-5,
                    )

                with Predictor(model, proc, fast_kernels=True, cuda_graph="off", block_bidirectional="off") as pred_off:
                    old_gr2 = pred_off.graph_runner
                    if old_gr2 is not None:
                        old_gr2.close()
                    graph_runner2 = BucketedCUDAGraphRunner(
                        model.model,
                        mode="lazy",
                        buckets=(bucket_len,),
                        allow_cpu_simulation=True,
                        _owner_predictor=pred_off,
                    )
                    pred_off.graph_runner = graph_runner2
                    model._graph_runner = graph_runner2
                    out_off = pred_off.predict(payload_2)
                    self.assertLess(
                        _answer_max_prob_or_coord_delta(out_off["answers"]["a"], out_eager_1["answers"]["a"]),
                        1e-5,
                    )

    def test_tokenization_cache_cross_seam_added_token_malformed_offsets_and_unicode(self):
        import torch
        from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from sensenova_decision.inference import Predictor
        from sensenova_decision.processing import DecisionProcessor

        specials = [
            "<|im_start|>",
            "<|im_end|>",
            "<|fim_suffix|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|bbox_x1|>",
            "<|bbox_y1|>",
            "<|bbox_x2|>",
            "<|bbox_y2|>",
            "<|time_start|>",
            "<|time_end|>",
        ]
        codes = ["A", "B", "C", "D", "E"]

        def _build_dp(*, cross_seam_token: str | None = None, use_nfc: bool = False):
            vocab = {"<unk>": 0}
            for ch in [chr(i) for i in range(32, 127)] + ["\n", "é", "e", "\u0301", "＜", "＞"]:
                if ch not in vocab:
                    vocab[ch] = len(vocab)
            tok_backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
            if use_nfc:
                tok_backend.normalizer = normalizers.NFC()
            tok_backend.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
            tok_backend.add_special_tokens(specials)
            if cross_seam_token is not None:
                tok_backend.add_tokens([AddedToken(cross_seam_token, normalized=False)])
            fast_tok = PreTrainedTokenizerFast(tokenizer_object=tok_backend, unk_token="<unk>")
            src_choice_ids = [fast_tok.encode(c, add_special_tokens=False)[0] for c in codes]
            backbone_cfg = {
                "image_token_id": fast_tok.convert_tokens_to_ids("<|image_pad|>"),
                "video_token_id": fast_tok.convert_tokens_to_ids("<|video_pad|>"),
                "text_config": {"max_position_embeddings": 8192, "vocab_size": 10000},
            }
            head_cfg = {
                "num_classes": len(codes),
                "source_choice_ids": src_choice_ids,
                "image_max_pixels": 65536,
                "bbox": {
                    "markers": ["<|bbox_x1|>", "<|bbox_y1|>", "<|bbox_x2|>", "<|bbox_y2|>"],
                    "marker_token_ids": [
                        fast_tok.convert_tokens_to_ids(m)
                        for m in ["<|bbox_x1|>", "<|bbox_y1|>", "<|bbox_x2|>", "<|bbox_y2|>"]
                    ],
                },
                "temporal": {
                    "markers": ["<|time_start|>", "<|time_end|>"],
                    "marker_token_ids": [
                        fast_tok.convert_tokens_to_ids(m)
                        for m in ["<|time_start|>", "<|time_end|>"]
                    ],
                    "video_config": {"video_max_input_tokens": 8192},
                },
            }
            hf_proc = SimpleNamespace(tokenizer=fast_tok, image_processor=None, video_processor=None)
            dp = DecisionProcessor(
                hf_proc,
                backbone_cfg,
                codes,
                {"text_max_tokens": 8192, "image_min_tokens": 1},
                head_cfg,
            )
            return dp, fast_tok

        cross_tok = "TAIL\n\nQuestion 0:\nTask type: noul\nX"
        dp_adv, fast_tok_adv = _build_dp(cross_seam_token=cross_tok)
        cross_id = fast_tok_adv.convert_tokens_to_ids(cross_tok)
        p_yx = {
            "state": "TAIL",
            "questions": {
                "q_y": {"type": "noul", "instructions": "Y"},
                "q_x": {"type": "noul", "instructions": "X"},
            },
        }
        p_xy = {
            "state": "TAIL",
            "questions": {
                "q_x": {"type": "noul", "instructions": "X"},
                "q_y": {"type": "noul", "instructions": "Y"},
            },
        }
        solo_x = {"state": "TAIL", "questions": {"q_x": {"type": "noul", "instructions": "X"}}}

        for use_cache in (False, True):
            enc_yx = dict(
                dp_adv.encode(p_yx, use_prefix_cache=use_cache, compute_state_prefix_len=use_cache)
            )
            enc_xy = dict(
                dp_adv.encode(p_xy, use_prefix_cache=use_cache, compute_state_prefix_len=use_cache)
            )
            enc_sx = dict(
                dp_adv.encode(solo_x, use_prefix_cache=use_cache, compute_state_prefix_len=use_cache)
            )
            self.assertTrue(
                torch.equal(enc_yx["q_x"].inputs["input_ids"], enc_sx["q_x"].inputs["input_ids"])
            )
            self.assertTrue(
                torch.equal(enc_xy["q_x"].inputs["input_ids"], enc_sx["q_x"].inputs["input_ids"])
            )
            self.assertIn(cross_id, enc_yx["q_x"].inputs["input_ids"][0].tolist())
            self.assertEqual(
                enc_yx["q_x"].inputs["input_ids"].numel() + enc_yx["q_y"].inputs["input_ids"].numel(),
                enc_xy["q_x"].inputs["input_ids"].numel() + enc_xy["q_y"].inputs["input_ids"].numel(),
            )

        model_31, _, _ = _build_hybrid_model(seed=31, is_causal=False, vocab_size=512)
        for bb_mode in ("off", "auto", "on"):
            with Predictor(model_31, dp_adv, cuda_graph="off", block_bidirectional=bb_mode) as pred:
                r_yx = pred.predict(p_yx)
                r_xy = pred.predict(p_xy)
                self.assertEqual(r_yx["usage"]["input_tokens"], r_xy["usage"]["input_tokens"])
                self.assertLess(
                    _answer_max_prob_or_coord_delta(r_yx["answers"]["q_x"], r_xy["answers"]["q_x"]),
                    1e-6,
                )

        long_cross = ("Z" * 80) + "\n\nQuestion 0:\nTask type: noul\nLONG"
        dp_long, tok_long = _build_dp(cross_seam_token=long_cross)
        long_id = tok_long.convert_tokens_to_ids(long_cross)
        p_long = {
            "state": "Z" * 80,
            "questions": {
                "q0": {"type": "noul", "instructions": "OTHER"},
                "q1": {"type": "noul", "instructions": "LONG"},
            },
        }
        enc_long = dict(dp_long.encode(p_long, use_prefix_cache=True, compute_state_prefix_len=True))
        self.assertIn(long_id, enc_long["q1"].inputs["input_ids"][0].tolist())

        dp_clean, _ = _build_dp(use_nfc=True)
        nfc_payload = {
            "state": "cafe\u0301 state",
            "questions": {
                "q0": {"type": "noul", "instructions": "first"},
                "q1": {"type": "noul", "instructions": "second"},
                "q2": {"type": "noul", "instructions": "third"},
            },
        }
        enc_cached = dict(
            dp_clean.encode(nfc_payload, use_prefix_cache=True, compute_state_prefix_len=True)
        )
        enc_plain = dict(
            dp_clean.encode(nfc_payload, use_prefix_cache=False, compute_state_prefix_len=False)
        )
        for qid in nfc_payload["questions"]:
            self.assertTrue(
                torch.equal(enc_cached[qid].inputs["input_ids"], enc_plain[qid].inputs["input_ids"])
            )
            self.assertIsNotNone(enc_cached[qid].state_prefix_len)

        class _NoneOffsetsBackend:
            def __init__(self, real_backend):
                self._real = real_backend

            def encode(self, text, add_special_tokens=False):
                out = self._real.encode(text, add_special_tokens=add_special_tokens)
                return SimpleNamespace(ids=list(out.ids), offsets=[None] * len(out.ids))

        orig_backend = dp_clean.tokenizer._tokenizer
        with patch.object(dp_clean, "_fast_backend", return_value=_NoneOffsetsBackend(orig_backend)):
            enc_none_off = dict(
                dp_clean.encode(nfc_payload, use_prefix_cache=True, compute_state_prefix_len=True)
            )
        for qid in nfc_payload["questions"]:
            self.assertTrue(
                torch.equal(enc_none_off[qid].inputs["input_ids"], enc_plain[qid].inputs["input_ids"])
            )

    def test_strict_bool_config_conflict_and_load_model_checkpoint_config(self):
        import json
        import tempfile
        from pathlib import Path
        from safetensors.torch import save_file
        from sensenova_decision import InputValidationError
        from sensenova_decision.fast_runtime.block_bidirectional import (
            detect_block_bidirectional_capability,
        )
        from sensenova_decision.inference import load_model
        from sensenova_decision.model import DecisionModel

        for bad_val in ("false", "0", 1, 0):
            backbone, head = _small_backbone_and_head(is_causal=False)
            backbone["text_config"]["is_causal"] = bad_val
            with self.assertRaises(InputValidationError):
                DecisionModel(backbone, head)

        backbone_c, head_c = _small_backbone_and_head(
            is_causal=True, block_bidirectional_prefix=True
        )
        with self.assertRaises(ValueError):
            DecisionModel(backbone_c, head_c)

        model_ok, _, _ = _build_hybrid_model(seed=7, is_causal=False)
        model_ok.model.language_model.config.is_causal = "false"
        cap_bad_bool = detect_block_bidirectional_capability(model_ok)
        self.assertFalse(cap_bad_bool["compatible"])
        self.assertEqual(cap_bad_bool["incompatibility_reason"], "invalid_is_causal_type")

        model_ok.model.language_model.config.is_causal = True
        model_ok.model.language_model.config.block_bidirectional_prefix = True
        cap_conflict = detect_block_bidirectional_capability(model_ok)
        self.assertFalse(cap_conflict["compatible"])
        self.assertEqual(
            cap_conflict["incompatibility_reason"],
            "conflicting_causal_and_block_bidirectional_config",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            wt_path = tmp_path / "model.safetensors"
            model_tiny, bb_tiny, hd_tiny = _build_hybrid_model(seed=13, is_causal=False)
            state_dict = {f"model.{k}": v.detach().cpu() for k, v in model_tiny.state_dict().items()}
            save_file(state_dict, str(wt_path))
            builtin_json = json.dumps(
                {
                    "backbone": bb_tiny,
                    "head": hd_tiny,
                    "codes": ["A", "B", "C", "D"],
                    "settings": {"text_max_tokens": 1024, "image_min_tokens": 1},
                }
            )
            orig_read_text = Path.read_text

            def _fake_read_text(path_self, *args, **kwargs):
                if path_self.name == "config.json" and path_self.parent.name == "sensenova_decision":
                    return builtin_json
                return orig_read_text(path_self, *args, **kwargs)

            dummy_enc = _SyntheticMultiQuestionProcessor()
            with (
                patch.object(Path, "read_text", _fake_read_text),
                patch("sensenova_decision.inference._processor_path", return_value=tmp_path),
                patch(
                    "sensenova_decision.inference.AutoProcessor.from_pretrained",
                    return_value=SimpleNamespace(),
                ),
                patch("sensenova_decision.inference.DecisionProcessor", return_value=dummy_enc),
            ):
                pred_builtin = load_model(tmp_path, device="cpu", cuda_graph="off")
                st_b = pred_builtin.runtime_status()["block_bidirectional"]
                self.assertEqual(st_b["capability_source"], "builtin_config")
                self.assertFalse(st_b["enabled"])

                (tmp_path / "config.json").write_text(
                    json.dumps({"text_config": {"block_bidirectional_prefix": True}}),
                    encoding="utf-8",
                )
                pred_ckpt_bb = load_model(tmp_path, device="cpu", cuda_graph="off")
                st_bb = pred_ckpt_bb.runtime_status()["block_bidirectional"]
                self.assertEqual(st_bb["capability_source"], "checkpoint_config")
                self.assertTrue(st_bb["enabled"])
                self.assertEqual(st_bb["reason"], "enabled_metadata")

                (tmp_path / "config.json").write_text(
                    json.dumps({"text_config": {"is_causal": "false"}}),
                    encoding="utf-8",
                )
                with self.assertRaises(InputValidationError):
                    load_model(tmp_path, device="cpu", cuda_graph="off")

                (tmp_path / "config.json").write_text(
                    json.dumps(
                        {"text_config": {"is_causal": True, "block_bidirectional_prefix": True}}
                    ),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    load_model(tmp_path, device="cpu", cuda_graph="off")

    def test_full_attn_hooks_layer_hooks_and_zero_layers_rejected(self):
        from sensenova_decision.fast_runtime.block_bidirectional import (
            detect_block_bidirectional_capability,
        )
        from sensenova_decision.inference import Predictor

        model, _, _ = _build_hybrid_model(seed=31, is_causal=True)
        proc = _SyntheticMultiQuestionProcessor()
        payload = {
            "state": "pink",
            "questions": {
                "a": {"type": "noul", "instructions": "aaaaa aaaa"},
                "b": {"type": "noul", "instructions": "aaaaa aaab"},
            },
        }

        hook_calls = 0

        def _zero_out_hook(_mod, _inp, out):
            nonlocal hook_calls
            hook_calls += 1
            if isinstance(out, tuple):
                return (out[0] * 0.0, *out[1:])
            return out * 0.0

        full_layer = model.model.language_model.layers[1]
        handle = full_layer.self_attn.register_forward_hook(_zero_out_hook)
        try:
            with Predictor(model, proc, cuda_graph="off", block_bidirectional="off") as pred_off:
                out_seq = pred_off.predict(payload)
            hook_calls = 0

            with Predictor(model, proc, cuda_graph="off", block_bidirectional="auto") as pred_auto:
                out_bb = pred_auto.predict(payload)
                self.assertGreaterEqual(hook_calls, 2)
                self.assertGreaterEqual(
                    pred_auto.runtime_status()["block_bidirectional"]["fallback_reasons"].get(
                        "hooked_or_overridden_module", 0
                    ),
                    1,
                )
                for qid in ("a", "b"):
                    self.assertLess(
                        _answer_max_prob_or_coord_delta(out_bb["answers"][qid], out_seq["answers"][qid]),
                        1e-5,
                    )
        finally:
            handle.remove()

        model.model.language_model.config.num_hidden_layers = 0
        cap_zero = detect_block_bidirectional_capability(model)
        self.assertFalse(cap_zero["compatible"])
        self.assertEqual(cap_zero["incompatibility_reason"], "invalid_num_layers")

    def test_nonstandard_inputs_bypass_without_silent_rewrite(self):
        import torch
        from sensenova_decision.fast_runtime.block_bidirectional import BlockBidirectionalRunner
        from sensenova_decision.fast_runtime.cuda_graph import BucketedCUDAGraphRunner
        from sensenova_decision.processing import EncodedQuestion

        model, _, _ = _build_hybrid_model(seed=31, is_causal=True)
        runner = BlockBidirectionalRunner(model, mode="auto", fast_kernels=True)
        graph_runner = BucketedCUDAGraphRunner(
            model.model, mode="lazy", buckets=(64,), allow_cpu_simulation=True
        )
        base_ids = torch.tensor([[1, 2, 3, 4, 15, 16, 17, 18, 35, 36, 125]], dtype=torch.long)
        pos_custom = (4 * torch.arange(base_ids.shape[1], dtype=torch.long)).unsqueeze(0)
        q_pos = EncodedQuestion(
            "noul",
            {
                "input_ids": base_ids,
                "attention_mask": torch.ones_like(base_ids),
                "position_ids": pos_custom,
            },
            ["false", "true"],
            [],
            None,
            state_prefix_len=8,
        )
        seq_ref = model(q_pos, None)
        out_bb = runner.predict_questions([("q0", q_pos), ("q1", q_pos)], {}, sequential_fn=model)
        self.assertEqual(runner.stats.fast_path_calls, 0)
        self.assertGreaterEqual(runner.stats.fallback_reasons.get("unsupported_input_keys", 0), 2)
        self.assertEqual(_answer_max_prob_or_coord_delta(out_bb["q0"], seq_ref), 0.0)

        _ = graph_runner.forward_readout(q_pos.inputs, None)
        self.assertEqual(graph_runner.stats.graph_hits, 0)
        self.assertGreaterEqual(
            graph_runner.stats.fallback_reasons.get("unsupported_input_keys", 0), 1
        )
        runner.close()
        graph_runner.close()

        for label, bad_inputs, expected_reason in (
            (
                "mask_val_2",
                {"input_ids": base_ids, "attention_mask": torch.full_like(base_ids, 2)},
                "non_unit_attention_mask",
            ),
            (
                "mask_nan",
                {"input_ids": base_ids, "attention_mask": torch.full(base_ids.shape, float("nan"))},
                "non_unit_attention_mask",
            ),
            (
                "float_ids",
                {"input_ids": base_ids.float() + 0.5, "attention_mask": torch.ones_like(base_ids)},
                "invalid_input_ids_dtype",
            ),
            (
                "unpaired_pixels",
                {
                    "input_ids": base_ids,
                    "attention_mask": torch.ones_like(base_ids),
                    "pixel_values": torch.zeros((4, 24)),
                },
                "unpaired_image_tensors",
            ),
        ):
            with self.subTest(label=label):
                q_bad = EncodedQuestion(
                    "noul", bad_inputs, ["false", "true"], [], None, state_prefix_len=8
                )
                r_bad = BlockBidirectionalRunner(model, mode="auto", fast_kernels=True)
                try:
                    seen: list[str] = []
                    r_bad.predict_questions(
                        [("q0", q_bad), ("q1", q_bad)],
                        {},
                        sequential_fn=lambda q, c: (seen.append("seq") or {"type": "noul", "noul": 0.5}),
                    )
                    self.assertEqual(len(seen), 2)
                    self.assertEqual(r_bad.stats.fast_path_calls, 0)
                    self.assertGreaterEqual(r_bad.stats.fallback_reasons.get(expected_reason, 0), 2)
                finally:
                    r_bad.close()

    def test_eager_memory_budget_chunking_and_oom_frame_release(self):
        import gc
        import weakref
        import torch
        from sensenova_decision.fast_runtime.block_bidirectional import BlockBidirectionalRunner
        from sensenova_decision.processing import EncodedQuestion

        model, _, _ = _build_hybrid_model(seed=19, is_causal=False, block_bidirectional_prefix=True)
        runner = BlockBidirectionalRunner(
            model,
            mode="auto",
            fast_kernels=True,
            max_eager_suffix_tokens=200,
            max_eager_mask_bytes=20000,
            max_eager_pad_ratio=2.0,
        )

        prefix = [1, 2, 3, 4, 15, 16, 17, 18]
        short_questions = []
        for idx in range(4):
            ids = prefix + [30 + idx, 31, 32, 33, 34, 35, 125]
            t = torch.tensor([ids], dtype=torch.long)
            short_questions.append(
                (
                    f"s{idx}",
                    EncodedQuestion(
                        "noul",
                        {"input_ids": t, "attention_mask": torch.ones_like(t)},
                        ["false", "true"],
                        [],
                        None,
                        state_prefix_len=len(prefix),
                    ),
                )
            )
        long_ids = prefix + [40] * 140 + [125]
        t_long = torch.tensor([long_ids], dtype=torch.long)
        outlier = (
            "long0",
            EncodedQuestion(
                "noul",
                {"input_ids": t_long, "attention_mask": torch.ones_like(t_long)},
                ["false", "true"],
                [],
                None,
                state_prefix_len=len(prefix),
            ),
        )
        all_qs = short_questions + [outlier]
        answers = runner.predict_questions(all_qs, {}, sequential_fn=model)
        self.assertEqual(runner.stats.fast_path_calls, 1)
        self.assertEqual(runner.stats.fast_path_questions, 4)
        self.assertGreaterEqual(
            runner.stats.fallback_reasons.get("eager_memory_budget_exceeded", 0), 1
        )
        with torch.no_grad():
            ref_long, _ = _reference_single_question_block_bidir(model, outlier[1], len(prefix), None)
        self.assertLess(_answer_max_prob_or_coord_delta(answers["long0"], ref_long), 1e-5)
        runner.close()

        runner_oom = BlockBidirectionalRunner(model, mode="auto", fast_kernels=True)
        tracked_ref: list[weakref.ReferenceType] = []

        def _oom_group(_group, _criteria):
            temp_buf = torch.empty((16, 16), dtype=torch.float32)
            tracked_ref.append(weakref.ref(temp_buf))
            raise torch.OutOfMemoryError("simulated OOM")

        alive_during_retry: list[bool] = []

        def _check_and_run_seq(q, c):
            gc.collect()
            alive_during_retry.append(tracked_ref[-1]() is not None)
            return model(q, c)

        with patch.object(runner_oom, "_run_group", side_effect=_oom_group):
            out_oom = runner_oom.predict_questions(
                short_questions[:2], {}, sequential_fn=_check_and_run_seq
            )
        self.assertEqual(runner_oom.stats.fallback_reasons.get("oom", 0), 1)
        self.assertEqual(len(tracked_ref), 1)
        gc.collect()
        self.assertIsNone(tracked_ref[0]())
        self.assertTrue(all(not alive for alive in alive_during_retry))
        self.assertIn("s0", out_oom)

        out_recover = runner_oom.predict_questions(short_questions[:2], {}, sequential_fn=model)
        self.assertEqual(runner_oom.stats.fast_path_calls, 1)
        self.assertLess(_answer_max_prob_or_coord_delta(out_oom["s0"], out_recover["s0"]), 1e-5)

    def test_capture_cleanup_unrecoverable_device_error_propagation(self):
        from contextlib import nullcontext
        import torch
        from sensenova_decision import UnrecoverableDeviceError
        from sensenova_decision.fast_runtime.block_bidirectional import _BlockBidirGraphSlot
        from sensenova_decision.fast_runtime.cuda_graph import _GraphBucketSlot

        model, _, _ = _build_hybrid_model(seed=23, is_causal=True)
        lm = model.model.language_model

        class _BoomStream:
            def wait_stream(self, _other):
                return None

            def synchronize(self):
                raise RuntimeError("CUDA error: an illegal memory access was encountered")

        fake_cuda = SimpleNamespace(
            device=lambda _d: nullcontext(),
            current_stream=lambda _d: _BoomStream(),
            Stream=lambda device=None: _BoomStream(),
            stream=lambda _s: nullcontext(),
            empty_cache=lambda: None,
            is_available=lambda: True,
        )

        slot_bb = _BlockBidirGraphSlot(
            language_model=lm,
            bucket=(32, 4, 16),
            hidden_size=int(lm.embed_tokens.weight.shape[1]),
            num_layers=len(lm.layers),
            state_causal=True,
            question_causal=True,
            dtype=lm.embed_tokens.weight.dtype,
            device=torch.device("cpu"),
            graph_pool=None,
            use_cuda_graph=False,
        )
        with (
            patch.object(torch, "cuda", fake_cuda),
            patch.object(slot_bb, "_forward_step", side_effect=RuntimeError("benign warmup error")),
        ):
            with self.assertRaises(UnrecoverableDeviceError) as cm_bb:
                slot_bb._capture()
        self.assertIsInstance(cm_bb.exception.__cause__, RuntimeError)
        self.assertIn("benign warmup error", str(cm_bb.exception.__cause__))

        slot_1d = _GraphBucketSlot(
            language_model=lm,
            bucket_len=32,
            hidden_size=int(lm.embed_tokens.weight.shape[1]),
            dtype=lm.embed_tokens.weight.dtype,
            device=torch.device("cpu"),
            graph_pool=None,
            use_cuda_graph=False,
            is_causal=True,
        )
        with (
            patch.object(torch, "cuda", fake_cuda),
            patch.object(
                slot_1d, "_forward_step", side_effect=RuntimeError("benign 1d warmup error")
            ),
        ):
            with self.assertRaises(UnrecoverableDeviceError) as cm_1d:
                slot_1d._capture()
        self.assertIsInstance(cm_1d.exception.__cause__, RuntimeError)
        self.assertIn("benign 1d warmup error", str(cm_1d.exception.__cause__))

    def test_openapi_health_schema_and_cli_help_cover_block_bidirectional(self):
        import decision_openapi
        import inference as cli_mod
        from sensenova_decision.inference import Predictor

        schema_map = decision_openapi.schemas()
        health_props = schema_map["HealthStatus"]["properties"]
        self.assertIn("block_bidirectional", health_props)
        bb_props = health_props["block_bidirectional"]["properties"]
        model, _, _ = _build_hybrid_model(seed=5, is_causal=False)
        proc = _SyntheticMultiQuestionProcessor()
        pred = Predictor(model, proc, cuda_graph="off", block_bidirectional="auto")
        live_bb = pred.runtime_status()["block_bidirectional"]
        self.assertTrue(set(live_bb.keys()).issubset(set(bb_props.keys())))
        for key in (
            "mode",
            "configured_mode",
            "enabled",
            "reason",
            "capability_source",
            "fast_path_calls",
            "fallback_calls",
            "cuda_graph_captured_buckets",
        ):
            self.assertIn(key, bb_props)

        cli_help = cli_mod.build_parser().format_help()
        self.assertIn("--block-bidirectional", cli_help)
        self.assertIn("SENSENOVA_BLOCK_BIDIRECTIONAL", cli_help)
        self.assertIn("block-bidirectional", cli_help.lower())
        self.assertIn("non-causal", cli_help)

    def test_graph_slot_validation_telemetry_close_and_early_load_validation(self):
        import tempfile
        from pathlib import Path
        import torch
        from sensenova_decision import InputValidationError
        from sensenova_decision.fast_runtime.block_bidirectional import (
            BlockBidirectionalRunner,
            _BlockBidirGraphSlot,
            build_block_bidirectional_mask,
        )
        from sensenova_decision.inference import load_model
        from sensenova_decision.processing import EncodedQuestion

        for bad_q_lens in ([True], [1.9], ["3"]):
            with self.assertRaises(ValueError):
                build_block_bidirectional_mask(4, bad_q_lens)

        model, _, _ = _build_hybrid_model(seed=29, is_causal=True)
        lm = model.model.language_model
        d_model = int(lm.embed_tokens.weight.shape[1])
        slot = _BlockBidirGraphSlot(
            language_model=lm,
            bucket=(16, 4, 16),
            hidden_size=d_model,
            num_layers=len(lm.layers),
            state_causal=True,
            question_causal=True,
            dtype=lm.embed_tokens.weight.dtype,
            device=torch.device("cpu"),
            graph_pool=None,
            use_cuda_graph=False,
        )
        h_pre = torch.ones((1, 8, d_model))
        h_suf = torch.ones((2, 12, d_model))
        pos_ok = torch.arange(8, dtype=torch.long).unsqueeze(0)
        slot.prepare(
            h_pre=h_pre,
            h_suf=h_suf,
            pos_pre=pos_ok,
            next_pos=8,
            suffix_lens=[1, 12],
            readout_b_idx=[0, 1],
            readout_s_idx=[0, 11],
        )
        snap_pre = slot.static_h_pre.clone()
        snap_suf = slot.static_h_suf.clone()
        snap_ro_s = slot.static_readout_s_idx.clone()

        bad_prepare_cases = [
            {
                "pos_pre": pos_ok,
                "next_pos": 8,
                "suffix_lens": [1, 12],
                "readout_b_idx": [0],
                "readout_s_idx": [11],
            },
            {
                "pos_pre": pos_ok,
                "next_pos": 8,
                "suffix_lens": [-1, 12],
                "readout_b_idx": [0],
                "readout_s_idx": [0],
            },
            {
                "pos_pre": pos_ok,
                "next_pos": 8,
                "suffix_lens": [1, 15],
                "readout_b_idx": [0],
                "readout_s_idx": [0],
            },
            {
                "pos_pre": torch.tensor([[0]], dtype=torch.long),
                "next_pos": 8,
                "suffix_lens": [1, 12],
                "readout_b_idx": [0],
                "readout_s_idx": [0],
            },
            {
                "pos_pre": pos_ok.float(),
                "next_pos": 8,
                "suffix_lens": [1, 12],
                "readout_b_idx": [0],
                "readout_s_idx": [0],
            },
            {
                "pos_pre": pos_ok,
                "next_pos": -1,
                "suffix_lens": [1, 12],
                "readout_b_idx": [0],
                "readout_s_idx": [0],
            },
        ]
        for kwargs in bad_prepare_cases:
            with self.assertRaises(ValueError):
                slot.prepare(h_pre=h_pre * 9.0, h_suf=h_suf * 9.0, **kwargs)
            self.assertFalse(slot.corrupted)
            self.assertTrue(torch.equal(slot.static_h_pre, snap_pre))
            self.assertTrue(torch.equal(slot.static_h_suf, snap_suf))
            self.assertTrue(torch.equal(slot.static_readout_s_idx, snap_ro_s))

        runner = BlockBidirectionalRunner(
            model, mode="auto", fast_kernels=True, cuda_graph_mode="lazy", allow_cpu_simulation=True
        )
        t_a = torch.tensor([[1, 2, 3, 4, 10, 11, 12]], dtype=torch.long)
        t_b = torch.tensor([[9, 8, 7, 6, 10, 11, 12]], dtype=torch.long)
        qa = EncodedQuestion(
            "noul",
            {"input_ids": t_a, "attention_mask": torch.ones_like(t_a)},
            ["false", "true"],
            [],
            None,
            state_prefix_len=4,
        )
        qb = EncodedQuestion(
            "noul",
            {"input_ids": t_b, "attention_mask": torch.ones_like(t_b)},
            ["false", "true"],
            [],
            None,
            state_prefix_len=4,
        )
        runner.predict_questions([("qa", qa), ("qb", qb)], {}, sequential_fn=model)
        self.assertEqual(runner.stats.fast_path_calls, 0)
        self.assertEqual(runner.stats.fallback_reasons.get("unmatched_prefix_group", 0), 2)

        runner.close()
        self.assertFalse(runner.stats.enabled)
        self.assertEqual(runner.stats.reason, "closed")
        self.assertFalse(runner.stats.cuda_graph_enabled)
        runner.reset()
        self.assertFalse(runner.stats.enabled)
        self.assertFalse(runner.stats.cuda_graph_enabled)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            runner.predict_questions([("qa", qa), ("qa2", qa)], {}, sequential_fn=model)
        self.assertEqual(len(runner._graph_slots), 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            dummy_wt = Path(tmpdir) / "model.safetensors"
            dummy_wt.write_bytes(b"not_a_real_safetensors")
            with (
                patch("sensenova_decision.inference.load_file") as mock_load_file,
                patch("sensenova_decision.inference.AutoProcessor.from_pretrained") as mock_proc,
            ):
                with self.assertRaises(InputValidationError):
                    load_model(dummy_wt, device="cpu", block_bidirectional="yes")
                self.assertEqual(mock_load_file.call_count, 0)
                self.assertEqual(mock_proc.call_count, 0)
                with patch.dict(os.environ, {"SENSENOVA_BLOCK_BIDIRECTIONAL": "invalid_env"}):
                    with self.assertRaises(InputValidationError):
                        load_model(dummy_wt, device="cpu", block_bidirectional="auto")
                self.assertEqual(mock_load_file.call_count, 0)
                self.assertEqual(mock_proc.call_count, 0)

    def test_q0_cache_miss_whitespace_split_and_malformed_offsets_preserve_state_prefix_len(self):
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from sensenova_decision.inference import Predictor
        from sensenova_decision.processing import DecisionProcessor

        specials = [
            "<|im_start|>",
            "<|im_end|>",
            "<|fim_suffix|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|bbox_x1|>",
            "<|bbox_y1|>",
            "<|bbox_x2|>",
            "<|bbox_y2|>",
            "<|time_start|>",
            "<|time_end|>",
            "<think>",
            "</think>",
        ]
        codes = ["A", "B", "C", "D", "E"]
        base_words = [
            "<unk>",
            "system",
            "user",
            "assistant",
            "State:",
            "Question",
            "0:",
            "Task",
            "type:",
            "noul",
            "Options:",
            "A:",
            "B:",
            "false:",
            "true:",
            "alpha",
            "beta",
            "gamma",
            "delta",
            "check",
            "first",
            "second",
            "third",
            *codes,
        ]
        vocab = {w: idx for idx, w in enumerate(base_words)}
        tok_backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
        tok_backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok_backend.add_special_tokens(specials)
        fast_tok = PreTrainedTokenizerFast(tokenizer_object=tok_backend, unk_token="<unk>")
        src_choice_ids = [fast_tok.encode(c, add_special_tokens=False)[0] for c in codes]
        backbone_cfg = {
            "image_token_id": fast_tok.convert_tokens_to_ids("<|image_pad|>"),
            "video_token_id": fast_tok.convert_tokens_to_ids("<|video_pad|>"),
            "text_config": {"max_position_embeddings": 8192, "vocab_size": 10000},
        }
        head_cfg = {
            "num_classes": len(codes),
            "source_choice_ids": src_choice_ids,
            "image_max_pixels": 65536,
            "bbox": {
                "markers": ["<|bbox_x1|>", "<|bbox_y1|>", "<|bbox_x2|>", "<|bbox_y2|>"],
                "marker_token_ids": [
                    fast_tok.convert_tokens_to_ids(m)
                    for m in ["<|bbox_x1|>", "<|bbox_y1|>", "<|bbox_x2|>", "<|bbox_y2|>"]
                ],
            },
            "temporal": {
                "markers": ["<|time_start|>", "<|time_end|>"],
                "marker_token_ids": [
                    fast_tok.convert_tokens_to_ids(m)
                    for m in ["<|time_start|>", "<|time_end|>"]
                ],
                "video_config": {"video_max_input_tokens": 8192},
            },
        }
        hf_proc = SimpleNamespace(tokenizer=fast_tok, image_processor=None, video_processor=None)
        dp = DecisionProcessor(
            hf_proc,
            backbone_cfg,
            codes,
            {"text_max_tokens": 8192, "image_min_tokens": 1},
            head_cfg,
        )

        payload_multi = {
            "state": "alpha beta gamma",
            "questions": {
                "q0": {"type": "noul", "instructions": "check first"},
                "q1": {"type": "noul", "instructions": "check second"},
                "q2": {"type": "noul", "instructions": "check third"},
            },
        }
        payload_solo = {
            "state": "alpha beta gamma",
            "questions": {"q0": {"type": "noul", "instructions": "check first"}},
        }

        enc_multi = dict(
            dp.encode(payload_multi, use_prefix_cache=True, compute_state_prefix_len=True)
        )
        enc_solo = dict(
            dp.encode(payload_solo, use_prefix_cache=True, compute_state_prefix_len=True)
        )
        expected_sp = enc_solo["q0"].state_prefix_len
        self.assertIsNotNone(expected_sp)
        self.assertGreater(expected_sp, 0)
        for qid in ("q0", "q1", "q2"):
            self.assertEqual(enc_multi[qid].state_prefix_len, expected_sp)

        model_bb, _, _ = _build_hybrid_model(
            seed=17, is_causal=False, attention_mode="block_bidirectional", vocab_size=512
        )
        with Predictor(model_bb, dp, cuda_graph="off", block_bidirectional="auto") as pred_bb:
            out_bb_solo = pred_bb.predict(payload_solo)
            out_bb_multi = pred_bb.predict(payload_multi)
            # N=1 strictly stays on native path; N>=2 matches exact block-bidirectional reference.
            with torch.no_grad():
                ref_solo_native = model_bb(enc_solo["q0"], None)
                ref_q0_bb, _ = _reference_single_question_block_bidir(
                    model_bb, enc_multi["q0"], int(expected_sp), None
                )
            self.assertLess(
                _answer_max_prob_or_coord_delta(out_bb_solo["answers"]["q0"], ref_solo_native),
                1e-5,
            )
            self.assertLess(
                _answer_max_prob_or_coord_delta(out_bb_multi["answers"]["q0"], ref_q0_bb),
                1e-5,
            )
            st_bb = pred_bb.runtime_status()["block_bidirectional"]
            self.assertEqual(st_bb["fast_path_calls"], 1)
            self.assertEqual(st_bb["fast_path_questions"], 3)
            self.assertEqual(st_bb["fallback_reasons"].get("single_question", 0), 1)

        model_causal, _, _ = _build_hybrid_model(seed=19, is_causal=True, vocab_size=512)
        pred_causal = Predictor(model_causal, dp, cuda_graph="off", block_bidirectional="auto")
        out_causal_solo = pred_causal.predict(payload_solo)
        out_causal_multi = pred_causal.predict(payload_multi)
        self.assertLess(
            _answer_max_prob_or_coord_delta(
                out_causal_solo["answers"]["q0"], out_causal_multi["answers"]["q0"]
            ),
            1e-5,
        )
        st_causal = pred_causal.runtime_status()["block_bidirectional"]
        self.assertEqual(st_causal["fast_path_calls"], 1)
        self.assertEqual(st_causal["fast_path_questions"], 3)
        self.assertEqual(st_causal["fallback_reasons"].get("missing_state_prefix_len", 0), 0)

        class _NoneOffsetsBackend:
            def __init__(self, real_backend):
                self._real = real_backend

            def encode(self, text, add_special_tokens=False):
                out = self._real.encode(text, add_special_tokens=add_special_tokens)
                return SimpleNamespace(ids=list(out.ids), offsets=[None] * len(out.ids))

        orig_backend = dp.tokenizer._tokenizer
        with patch.object(dp, "_fast_backend", return_value=_NoneOffsetsBackend(orig_backend)):
            enc_none_multi = dict(
                dp.encode(payload_multi, use_prefix_cache=True, compute_state_prefix_len=True)
            )
            enc_none_solo = dict(
                dp.encode(payload_solo, use_prefix_cache=True, compute_state_prefix_len=True)
            )
        self.assertEqual(enc_none_solo["q0"].state_prefix_len, expected_sp)
        for qid in ("q0", "q1", "q2"):
            self.assertEqual(enc_none_multi[qid].state_prefix_len, expected_sp)

    def test_cuda_graph_invalid_mm_token_type_ids_fallback(self):
        import torch
        from sensenova_decision.fast_runtime.cuda_graph import BucketedCUDAGraphRunner

        model, _, _ = _build_hybrid_model(seed=37, is_causal=True)
        graph_runner = BucketedCUDAGraphRunner(
            model.model, mode="lazy", buckets=(64,), allow_cpu_simulation=True
        )
        base_ids = torch.tensor([[1, 2, 3, 4, 15, 16, 17, 18, 35, 36, 125]], dtype=torch.long)

        for bad_mm in (
            torch.zeros(base_ids.shape, dtype=torch.float32),
            torch.zeros((1, base_ids.shape[1] - 1), dtype=torch.long),
        ):
            inputs = {
                "input_ids": base_ids,
                "attention_mask": torch.ones_like(base_ids),
                "mm_token_type_ids": bad_mm,
            }
            with patch.object(
                graph_runner,
                "_eager_readout",
                return_value=torch.zeros((1, 32), dtype=torch.float32),
            ) as mock_eager:
                _ = graph_runner.forward_readout(inputs, None)
                self.assertEqual(mock_eager.call_count, 1)

        self.assertEqual(graph_runner.stats.graph_hits, 0)
        self.assertEqual(graph_runner.stats.fallback_reasons.get("invalid_mm_token_type_ids", 0), 2)

    def test_root_and_text_config_block_bidirectional_conflict_rejected(self):
        from sensenova_decision.fast_runtime.block_bidirectional import (
            detect_block_bidirectional_capability,
        )
        from sensenova_decision.model import DecisionModel

        conflict_specs = [
            ({"block_bidirectional_prefix": True}, {"block_bidirectional_prefix": False}),
            ({"attention_mode": "block_bidirectional"}, {"block_bidirectional_prefix": False}),
            ({"block_bidirectional_prefix": False}, {"block_bidirectional_prefix": True}),
            ({}, {"block_bidirectional_prefix": False, "attention_mode": "block_bidirectional"}),
            ({}, {"block_bidirectional_prefix": True, "attention_mode": "full"}),
        ]
        for root_extra, text_extra in conflict_specs:
            with self.subTest(root_extra=root_extra, text_extra=text_extra):
                backbone, head = _small_backbone_and_head(is_causal=False)
                backbone.update(root_extra)
                backbone["text_config"].update(text_extra)
                with self.assertRaises(ValueError):
                    DecisionModel(backbone, head)

                model_ok, _, _ = _build_hybrid_model(seed=41, is_causal=False)
                for k, v in root_extra.items():
                    setattr(model_ok.model.config, k, v)
                for k, v in text_extra.items():
                    setattr(model_ok.model.language_model.config, k, v)
                cap = detect_block_bidirectional_capability(model_ok)
                self.assertFalse(cap["compatible"])
                self.assertEqual(
                    cap["incompatibility_reason"],
                    "conflicting_block_bidirectional_config",
                )

        valid_specs = [
            ({"block_bidirectional_prefix": True}, {}, True),
            ({}, {"block_bidirectional_prefix": True}, True),
            ({"block_bidirectional_prefix": True}, {"block_bidirectional_prefix": True}, True),
            ({}, {"block_bidirectional_prefix": False}, False),
        ]
        for root_extra, text_extra, expected_bb in valid_specs:
            with self.subTest(valid_root=root_extra, valid_text=text_extra):
                backbone, head = _small_backbone_and_head(is_causal=False)
                backbone.update(root_extra)
                backbone["text_config"].update(text_extra)
                m = DecisionModel(backbone, head)
                cap = detect_block_bidirectional_capability(m)
                self.assertTrue(cap["compatible"])
                self.assertEqual(cap["checkpoint_declares_block_bidirectional"], expected_bb)

    def test_structured_images_in_state_instructions_options_keep_fixed_boundary(self):
        import base64
        import io
        import json
        import urllib.request
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from sensenova_decision.inference import Predictor
        from sensenova_decision.processing import DecisionProcessor
        import serve_sensenova_decision as server_mod

        if not HAS_PIL:
            self.skipTest("Pillow not installed")
        from PIL import Image

        def _png_data_url(rgb):
            buf = io.BytesIO()
            Image.new("RGB", (8, 8), color=rgb).save(buf, format="PNG")
            return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        img_a = _png_data_url((20, 80, 140))
        img_b = _png_data_url((190, 40, 60))

        specials = [
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<|fim_suffix|>",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
            "<|bbox_x1|>",
            "<|bbox_y1|>",
            "<|bbox_x2|>",
            "<|bbox_y2|>",
            "<|time_start|>",
            "<|time_end|>",
        ]
        vocab = {"[UNK]": 0}
        for sp in specials:
            vocab[sp] = len(vocab)
        for tok in (
            "system",
            "user",
            "assistant",
            "State:",
            "Question",
            "0:",
            "Task",
            "type:",
            "choice",
            "noul",
            "Options:",
            "A",
            "B",
            "true",
            "false",
            "pick",
            "check",
            "state",
            "opt",
            "alpha",
            "beta",
            "gamma",
        ):
            if tok not in vocab:
                vocab[tok] = len(vocab)
        tok_raw = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
        tok_raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok_raw.add_special_tokens(specials)
        hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok_raw)

        class _StubImageProcessor:
            merge_size = 2

            def __call__(self, images=None, return_tensors=None, **_kwargs):
                n = len(images)
                patches = []
                grids = []
                for idx, im in enumerate(images):
                    px = im.getpixel((0, 0))
                    val = float(px[0] + px[1] + px[2]) / 765.0 + 0.05 * idx
                    patches.append(torch.full((4, 3 * 2 * 2 * 2), val, dtype=torch.float32))
                    grids.append([1, 2, 2])
                return {
                    "pixel_values": torch.cat(patches, dim=0),
                    "image_grid_thw": torch.tensor(grids, dtype=torch.long),
                }

        hf_proc = SimpleNamespace(tokenizer=hf_tok, image_processor=_StubImageProcessor())
        codes = [f"C{i}" for i in range(16)]
        for c in codes:
            if c not in vocab:
                vocab[c] = len(vocab)
        tok_raw = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
        tok_raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok_raw.add_special_tokens(specials)
        hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok_raw)
        hf_proc = SimpleNamespace(tokenizer=hf_tok, image_processor=_StubImageProcessor())
        src_choice_ids = [hf_tok.encode(c, add_special_tokens=False)[0] for c in codes]
        _, head_cfg = _small_backbone_and_head(is_causal=False)
        head_cfg = {
            **head_cfg,
            "num_classes": len(codes),
            "source_choice_ids": src_choice_ids,
            "image_max_pixels": 65536,
            "bbox": {
                **head_cfg["bbox"],
                "markers": ["<|bbox_x1|>", "<|bbox_y1|>", "<|bbox_x2|>", "<|bbox_y2|>"],
                "marker_token_ids": [
                    hf_tok.convert_tokens_to_ids(m)
                    for m in ("<|bbox_x1|>", "<|bbox_y1|>", "<|bbox_x2|>", "<|bbox_y2|>")
                ],
            },
            "temporal": {
                **head_cfg["temporal"],
                "markers": ["<|time_start|>", "<|time_end|>"],
                "marker_token_ids": [
                    hf_tok.convert_tokens_to_ids(m)
                    for m in ("<|time_start|>", "<|time_end|>")
                ],
                "video_config": {"video_max_input_tokens": 256},
            },
        }
        backbone_cfg, _ = _small_backbone_and_head(is_causal=False)
        backbone_cfg["image_token_id"] = hf_tok.convert_tokens_to_ids("<|image_pad|>")
        backbone_cfg["vision_start_token_id"] = hf_tok.convert_tokens_to_ids("<|vision_start|>")
        backbone_cfg["vision_end_token_id"] = hf_tok.convert_tokens_to_ids("<|vision_end|>")
        backbone_cfg["text_config"]["vocab_size"] = 128

        dp = DecisionProcessor(
            hf_proc,
            backbone_cfg,
            codes,
            {"text_max_tokens": 512, "image_min_tokens": 1, "image_max_tokens": 16},
            head_cfg,
        )

        payload_variants = [
            (
                "image_in_state",
                {
                    "state": {"text": "state alpha", "images": [{"id": "s1", "url": img_a}]},
                    "questions": {
                        "q1": {"type": "noul", "instructions": "check alpha"},
                        "q2": {"type": "noul", "instructions": "check beta"},
                    },
                },
            ),
            (
                "image_in_instructions",
                {
                    "state": {"text": "state alpha"},
                    "questions": {
                        "q1": {
                            "type": "noul",
                            "instructions": [{"type": "text", "text": "check "}, {"type": "image", "url": img_a}],
                        },
                        "q2": {"type": "noul", "instructions": "check beta"},
                    },
                },
            ),
            (
                "image_in_options",
                {
                    "state": {"text": "state alpha"},
                    "questions": {
                        "q1": {
                            "type": "choice",
                            "instructions": "pick opt",
                            "criteria": {
                                "A": [{"type": "text", "text": "opt "}, {"type": "image", "url": img_a}],
                                "B": "opt beta",
                            },
                        },
                        "q2": {"type": "noul", "instructions": "check gamma"},
                    },
                },
            ),
            (
                "image_mixed_state_and_suffix",
                {
                    "state": {"text": "state alpha", "images": [{"id": "s1", "url": img_a}]},
                    "questions": {
                        "q1": {
                            "type": "noul",
                            "instructions": [{"type": "text", "text": "check "}, {"type": "image", "url": img_b}],
                        },
                        "q2": {
                            "type": "choice",
                            "instructions": "pick opt",
                            "criteria": {
                                "A": [{"type": "text", "text": "opt "}, {"type": "image", "url": img_b}],
                                "B": "opt gamma",
                            },
                        },
                    },
                },
            ),
        ]

        mode_specs = [
            ({"block_bidirectional_prefix": True}, "auto"),
            ({"attention_mode": "block_bidirectional"}, "auto"),
            ({}, "on"),
        ]
        for extra_cfg, bb_mode in mode_specs:
            cfg_copy = json.loads(json.dumps(backbone_cfg))
            cfg_copy["text_config"].update(extra_cfg)
            torch.manual_seed(73)
            from sensenova_decision.model import DecisionModel

            model = _ensure_cpu_safe_gdn(DecisionModel(cfg_copy, head_cfg))
            model.eval()
            predictor = Predictor(
                model,
                dp,
                fast_kernels=True,
                cuda_graph="off",
                block_bidirectional=bb_mode,
            )
            for layout_name, payload in payload_variants:
                with self.subTest(extra_cfg=extra_cfg, bb_mode=bb_mode, layout=layout_name):
                    enc_map = dict(
                        dp.encode(payload, use_prefix_cache=True, compute_state_prefix_len=True)
                    )
                    ref_answers = {}
                    with torch.no_grad():
                        for qid, eq in enc_map.items():
                            self.assertIsNotNone(eq.state_prefix_len)
                            ref_ans, _ = _reference_single_question_block_bidir(
                                model,
                                eq,
                                int(eq.state_prefix_len),
                                payload["questions"][qid].get("criteria"),
                            )
                            ref_answers[qid] = ref_ans

                    multi_res = predictor.predict(payload)
                    rev_payload = {
                        "state": payload["state"],
                        "questions": dict(reversed(list(payload["questions"].items()))),
                    }
                    rev_res = predictor.predict(rev_payload)

                    with patch.object(
                        predictor.block_bidirectional_runner,
                        "_run_group",
                        side_effect=RuntimeError("forced fallback"),
                    ):
                        fb_res = predictor.predict(payload)

                    declares_bb = bool(extra_cfg)
                    for qid, q_def in payload["questions"].items():
                        solo_res = predictor.predict({"state": payload["state"], "questions": {qid: q_def}})
                        with torch.no_grad():
                            solo_enc = dict(dp.encode({"state": payload["state"], "questions": {qid: q_def}}))[qid]
                            ref_solo_native = model(solo_enc, q_def.get("criteria"))
                        self.assertLess(
                            _answer_max_prob_or_coord_delta(solo_res["answers"][qid], ref_solo_native),
                            1e-5,
                            msg=f"{layout_name}/solo/{qid} drifted from native path",
                        )
                        if declares_bb:
                            for variant_name, got_ans in (
                                ("multi", multi_res["answers"][qid]),
                                ("reversed", rev_res["answers"][qid]),
                                ("forced_fallback", fb_res["answers"][qid]),
                            ):
                                self.assertLess(
                                    _answer_max_prob_or_coord_delta(got_ans, ref_answers[qid]),
                                    1e-5,
                                    msg=f"{layout_name}/{variant_name}/{qid} drifted from fixed-boundary reference",
                                )
                        else:
                            # On stock non-causal checkpoints forced 'on', forced fallback uses native path;
                            # multi and reversed stay strictly permutation-invariant (and match fixed-boundary
                            # whenever shared-state group ran without suffix-media singleton fallback).
                            self.assertLess(
                                _answer_max_prob_or_coord_delta(fb_res["answers"][qid], ref_solo_native),
                                1e-5,
                                msg=f"{layout_name}/forced_fallback/{qid} drifted from native path",
                            )
                            self.assertLess(
                                _answer_max_prob_or_coord_delta(
                                    multi_res["answers"][qid], rev_res["answers"][qid]
                                ),
                                1e-5,
                                msg=f"{layout_name}/multi_vs_reversed/{qid} not permutation invariant",
                            )

        cfg_http = json.loads(json.dumps(backbone_cfg))
        cfg_http["text_config"]["block_bidirectional_prefix"] = True
        torch.manual_seed(73)
        from sensenova_decision.model import DecisionModel

        http_model = _ensure_cpu_safe_gdn(DecisionModel(cfg_http, head_cfg))
        http_model.eval()
        http_predictor = Predictor(
            http_model, dp, fast_kernels=True, cuda_graph="off", block_bidirectional="auto"
        )
        mixed_payload = payload_variants[-1][1]
        expected_http = http_predictor.predict(mixed_payload)

        class _LoopbackWorker:
            name = "SenseNova-Decision"
            primary_model = "SenseNova-Decision"
            limit = 16 << 20

            def available(self):
                return True

            def models_payload(self):
                return [{"name": self.primary_model}]

            def health_payload(self):
                return {"status": "ok", "model": self.primary_model}

            def predict(self, payload, _parts, **_kw):
                return http_predictor.predict(payload)

            def close(self):
                http_predictor.close()

        class _QuietHandler(server_mod.Handler):
            def log_message(self, *_args):
                pass

        srv = server_mod.DecisionHTTPServer(("127.0.0.1", 0), _QuietHandler)
        srv.slots = threading.BoundedSemaphore(4)
        srv.worker = _LoopbackWorker()
        srv.limit = 16 << 20
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/decisions",
                data=json.dumps(mixed_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
            for qid in mixed_payload["questions"]:
                self.assertLess(
                    _answer_max_prob_or_coord_delta(
                        body["answers"][qid], expected_http["answers"][qid]
                    ),
                    1e-6,
                )
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)
            http_predictor.close()

    def test_root_and_text_is_causal_merging_null_rejection_and_direct_model_parity(self):
        import json
        import tempfile
        from pathlib import Path
        import torch
        from sensenova_decision import InputValidationError
        from sensenova_decision.fast_runtime.block_bidirectional import (
            detect_block_bidirectional_capability,
        )
        from sensenova_decision.fast_runtime.cuda_graph import BucketedCUDAGraphRunner
        from sensenova_decision.inference import Predictor, load_model
        from sensenova_decision.model import DecisionModel

        backbone_root_only, head = _small_backbone_and_head(is_causal=False)
        backbone_root_only["text_config"].pop("is_causal", None)
        backbone_root_only["is_causal"] = True
        torch.manual_seed(61)
        m_root = _ensure_cpu_safe_gdn(DecisionModel(backbone_root_only, head))
        m_root.eval()
        self.assertTrue(m_root.model.language_model.config.is_causal)
        cap_root = detect_block_bidirectional_capability(m_root)
        self.assertTrue(cap_root["compatible"])
        self.assertTrue(cap_root["checkpoint_is_causal"])
        pred_root = Predictor(
            m_root,
            _SyntheticMultiQuestionProcessor(),
            fast_kernels=True,
            cuda_graph="off",
            block_bidirectional="auto",
        )
        st = pred_root.runtime_status()["block_bidirectional"]
        self.assertTrue(st["enabled"])
        self.assertEqual(st["reason"], "enabled_causal")
        self.assertEqual(st["capability_source"], "model_config")
        self.assertTrue(st["state_causal"])
        self.assertTrue(st["question_causal"])

        for root_extra, text_extra, exc_type in (
            ({"is_causal": True}, {"is_causal": False}, ValueError),
            ({"is_causal": False}, {"is_causal": True}, ValueError),
            ({"is_causal": True}, {"is_causal": None}, InputValidationError),
            ({"is_causal": "false"}, {"is_causal": True}, InputValidationError),
            ({}, {"block_bidirectional_prefix": None}, InputValidationError),
            ({}, {"attention_mode": None}, InputValidationError),
        ):
            with self.subTest(root_extra=root_extra, text_extra=text_extra):
                bb, hd = _small_backbone_and_head(is_causal=False)
                bb["text_config"].pop("is_causal", None)
                bb.update(root_extra)
                bb["text_config"].update(text_extra)
                with self.assertRaises(exc_type):
                    DecisionModel(bb, hd)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            (tmp_path / "model.safetensors").write_bytes(b"unused")
            for bad_cfg, exc_type in (
                ({"is_causal": True, "text_config": {"is_causal": False}}, ValueError),
                ({"is_causal": True, "text_config": {"is_causal": None}}, InputValidationError),
                ({"is_causal": "false", "text_config": {"is_causal": True}}, InputValidationError),
            ):
                (tmp_path / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
                with (
                    patch("sensenova_decision.inference.load_file") as mock_lf,
                    patch("sensenova_decision.inference.AutoProcessor.from_pretrained") as mock_ap,
                ):
                    with self.assertRaises(exc_type):
                        load_model(tmp_path, device="cpu", cuda_graph="off")
                    self.assertEqual(mock_lf.call_count, 0)
                    self.assertEqual(mock_ap.call_count, 0)

        m_conflict, _, _ = _build_hybrid_model(seed=62, is_causal=False)
        m_conflict.model.config.is_causal = True
        m_conflict.model.language_model.config.is_causal = False
        cap_c = detect_block_bidirectional_capability(m_conflict)
        self.assertFalse(cap_c["compatible"])
        self.assertEqual(cap_c["incompatibility_reason"], "conflicting_is_causal_config")
        g_runner = BucketedCUDAGraphRunner(
            m_conflict.model, mode="lazy", buckets=(64,), allow_cpu_simulation=True
        )
        self.assertFalse(g_runner.stats.enabled)
        self.assertEqual(g_runner.stats.disabled_reason, "invalid_is_causal_config")

    def test_upper_module_hooks_bypass_fast_path_and_invalidate_captured_graphs(self):
        import torch
        from sensenova_decision.fast_runtime.block_bidirectional import BlockBidirectionalRunner
        from sensenova_decision.fast_runtime.cuda_graph import BucketedCUDAGraphRunner

        model, _, _ = _build_hybrid_model(seed=31, is_causal=True)
        proc = _SyntheticMultiQuestionProcessor()
        payload = {
            "state": "pink",
            "questions": {
                "q0": {"type": "noul", "instructions": "aaaaa aaaa"},
                "q1": {"type": "noul", "instructions": "aaaaa aaab"},
            },
        }
        encoded = list(proc.encode(payload))

        runner = BlockBidirectionalRunner(
            model,
            mode="auto",
            fast_kernels=True,
            cuda_graph_mode="lazy",
            prefix_buckets=(64,),
            question_buckets=(4,),
            suffix_buckets=(64,),
            allow_cpu_simulation=True,
        )
        base_out = runner.predict_questions(encoded, {}, sequential_fn=model)
        self.assertEqual(runner.stats.fast_path_calls, 1)
        self.assertEqual(runner.stats.cuda_graph_hits, 1)
        self.assertEqual(len(runner._graph_slots), 1)

        for target_name, target_mod in (
            ("language_model", model.model.language_model),
            ("backbone", model.model),
        ):
            with self.subTest(runner="block_bidir", target=target_name):
                hook_calls = []

                def _zero_hook(_mod, _inp, out):
                    hook_calls.append(1)
                    out.last_hidden_state = torch.zeros_like(out.last_hidden_state)
                    return out

                handle = target_mod.register_forward_hook(_zero_hook)
                try:
                    with torch.no_grad():
                        solo_hooked = model(encoded[0][1], None)
                    hook_calls.clear()
                    hooked_out = runner.predict_questions(encoded, {}, sequential_fn=model)
                    self.assertEqual(len(hook_calls), 2)
                    self.assertEqual(len(runner._graph_slots), 0)
                    self.assertAlmostEqual(hooked_out["q0"]["noul"], 0.5, places=6)
                    self.assertAlmostEqual(hooked_out["q0"]["noul"], solo_hooked["noul"], places=6)
                    self.assertGreaterEqual(
                        runner.stats.fallback_reasons.get("hooked_or_overridden_module", 0), 1
                    )
                finally:
                    handle.remove()

                prev_hits = runner.stats.cuda_graph_hits
                resumed = runner.predict_questions(encoded, {}, sequential_fn=model)
                self.assertEqual(runner.stats.cuda_graph_hits, prev_hits + 1)
                self.assertAlmostEqual(resumed["q0"]["noul"], base_out["q0"]["noul"], places=6)

        g_runner = BucketedCUDAGraphRunner(
            model.model, mode="lazy", buckets=(64,), allow_cpu_simulation=True
        )
        base_inputs = encoded[0][1].inputs
        ro_base = g_runner.forward_readout(base_inputs, None)
        self.assertEqual(g_runner.stats.graph_hits, 1)
        self.assertEqual(len(g_runner.stats.captured_buckets), 1)

        for target_name, target_mod in (
            ("language_model", model.model.language_model),
            ("backbone", model.model),
        ):
            with self.subTest(runner="cuda_graph", target=target_name):
                seen = []

                def _zero_hook_1d(_mod, _inp, out):
                    seen.append(1)
                    out.last_hidden_state = torch.zeros_like(out.last_hidden_state)
                    return out

                handle = target_mod.register_forward_hook(_zero_hook_1d)
                try:
                    ro_hooked = g_runner.forward_readout(base_inputs, None)
                    self.assertEqual(len(seen), 1)
                    self.assertEqual(len(g_runner.stats.captured_buckets), 0)
                    self.assertTrue(torch.allclose(ro_hooked, torch.zeros_like(ro_hooked)))
                    self.assertGreaterEqual(
                        g_runner.stats.fallback_reasons.get("hooked_or_overridden_module", 0), 1
                    )
                finally:
                    handle.remove()

                prev_g = g_runner.stats.graph_hits
                ro_resumed = g_runner.forward_readout(base_inputs, None)
                self.assertEqual(g_runner.stats.graph_hits, prev_g + 1)
                self.assertTrue(torch.allclose(ro_resumed, ro_base, atol=1e-5))

    def test_single_question_two_stage_avoids_quadratic_mask_and_long_prefix_kv_budget_splits(self):
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode
        from sensenova_decision.fast_runtime.block_bidirectional import BlockBidirectionalRunner
        from sensenova_decision.processing import EncodedQuestion

        model, _, _ = _build_hybrid_model(seed=43, is_causal=False, block_bidirectional_prefix=True)
        runner = BlockBidirectionalRunner(
            model,
            mode="auto",
            fast_kernels=True,
            max_eager_suffix_tokens=64,
            max_eager_mask_bytes=4096,
            max_eager_kv_bytes=65536,
        )
        prefix = list(range(15, 33))
        long_suffix = [40 + (i % 30) for i in range(99)] + [125]
        t_long = torch.tensor([prefix + long_suffix], dtype=torch.long)
        q_long = EncodedQuestion(
            "noul",
            {"input_ids": t_long, "attention_mask": torch.ones_like(t_long)},
            ["false", "true"],
            [],
            None,
            state_prefix_len=len(prefix),
        )
        seq_len = int(t_long.shape[1])

        large_bool_allocs: list[tuple[int, ...]] = []

        class _QuadraticMaskSpy(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                res = func(*args, **(kwargs or {}))
                if torch.is_tensor(res) and res.dtype == torch.bool and res.numel() >= seq_len * seq_len:
                    large_bool_allocs.append(tuple(res.shape))
                return res

        with _QuadraticMaskSpy():
            # N=1 predict_questions strictly stays on native sequential_fn; verify the
            # two-stage O(1)-mask fixed-boundary helper directly (used on N>=2 singleton fallback).
            solo_native = runner.predict_questions([("long0", q_long)], {}, sequential_fn=model)
            solo_fixed = runner._run_single_fixed_boundary(q_long, None, model)
        self.assertEqual(large_bool_allocs, [])
        with torch.no_grad():
            ref_native = model(q_long, None)
            ref_long, _ = _reference_single_question_block_bidir(model, q_long, len(prefix), None)
        self.assertLess(_answer_max_prob_or_coord_delta(solo_native["long0"], ref_native), 1e-5)
        self.assertLess(_answer_max_prob_or_coord_delta(solo_fixed, ref_long), 1e-5)

        fake_sa = SimpleNamespace(
            head_dim=256,
            o_proj=SimpleNamespace(in_features=16 * 256),
        )
        fake_lm = SimpleNamespace(
            embed_tokens=SimpleNamespace(weight=torch.empty((4, 4096), dtype=torch.bfloat16)),
            config=SimpleNamespace(hidden_size=4096, layer_types=["full_attention"]),
            layers=[SimpleNamespace(self_attn=fake_sa)],
        )
        orig_lm = runner.language_model
        orig_kv_budget = runner.max_eager_kv_bytes
        try:
            runner.language_model = fake_lm
            runner.max_eager_kv_bytes = 1024 * 1024 * 1024
            est_32 = runner._estimate_working_set_bytes(32, 262000, 24)
            self.assertGreater(est_32, 100 * 1024 * 1024 * 1024)
            stub_qs = [
                (
                    f"q{i}",
                    SimpleNamespace(inputs={"input_ids": SimpleNamespace(shape=(1, 262024))}),
                )
                for i in range(32)
            ]
            chunks = runner._split_group_for_memory_budget(stub_qs, 262000)
            self.assertEqual(len(chunks), 32)
            self.assertTrue(all(len(grp) == 1 for grp, _ in chunks))
        finally:
            runner.language_model = orig_lm
            runner.max_eager_kv_bytes = orig_kv_budget

        short_qs = []
        for i in range(4):
            t_s = torch.tensor([prefix + [50 + i] * 10 + [125]], dtype=torch.long)
            short_qs.append(
                (
                    f"s{i}",
                    EncodedQuestion(
                        "noul",
                        {"input_ids": t_s, "attention_mask": torch.ones_like(t_s)},
                        ["false", "true"],
                        [],
                        None,
                        state_prefix_len=len(prefix),
                    ),
                )
            )
        runner.close()
        tiny_kv_runner = BlockBidirectionalRunner(
            model,
            mode="auto",
            fast_kernels=True,
            max_eager_kv_bytes=4096,
        )
        try:
            split_out = tiny_kv_runner.predict_questions(short_qs, {}, sequential_fn=model)
            self.assertEqual(tiny_kv_runner.stats.fast_path_calls, 0)
            self.assertGreaterEqual(
                tiny_kv_runner.stats.fallback_reasons.get("eager_memory_budget_exceeded", 0), 4
            )
            with torch.no_grad():
                ref_s0, _ = _reference_single_question_block_bidir(model, short_qs[0][1], len(prefix), None)
            self.assertLess(_answer_max_prob_or_coord_delta(split_out["s0"], ref_s0), 1e-5)
        finally:
            tiny_kv_runner.close()

        runner2 = BlockBidirectionalRunner(
            model,
            mode="auto",
            fast_kernels=True,
            max_eager_suffix_tokens=64,
            max_eager_mask_bytes=4096,
            max_eager_kv_bytes=65536,
        )
        try:
            rec_out = runner2.predict_questions(short_qs[:2], {}, sequential_fn=model)
            self.assertEqual(runner2.stats.fast_path_calls, 1)
            self.assertLess(_answer_max_prob_or_coord_delta(rec_out["s0"], ref_s0), 1e-5)
        finally:
            runner2.close()

    def test_non_indexable_and_forged_offsets_never_raise_or_corrupt_boundary(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from sensenova_decision.processing import DecisionProcessor, _find_verified_offset_split

        self.assertIsNone(_find_verified_offset_split(123, 10, 5, 1, max_char=20))
        self.assertIsNone(_find_verified_offset_split({"a": (0, 5)}, 1, 5, 1, max_char=20))
        self.assertIsNone(_find_verified_offset_split([(0, 5), (5, 25)], 2, 5, 1, max_char=20))
        self.assertIsNone(_find_verified_offset_split([(0, 4), (4, 10), (10, 11), (6, 8)], 4, 10, 1, max_char=20))

        specials = [
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<|fim_suffix|>",
            "<|bbox_x1|>",
            "<|bbox_y1|>",
            "<|bbox_x2|>",
            "<|bbox_y2|>",
            "<|time_start|>",
            "<|time_end|>",
        ]
        vocab = {"[UNK]": 0}
        for sp in specials:
            vocab[sp] = len(vocab)
        codes = [f"C{i}" for i in range(16)]
        for tok in ("system", "user", "assistant", "State:", "C", "D", "E", "A", "B", *codes):
            if tok not in vocab:
                vocab[tok] = len(vocab)
        tok_raw = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
        tok_raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok_raw.add_special_tokens(specials)
        hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok_raw)
        src_choice_ids = [hf_tok.encode(c, add_special_tokens=False)[0] for c in codes]

        backbone_cfg, head_cfg = _small_backbone_and_head(is_causal=False)
        head_cfg = {
            **head_cfg,
            "num_classes": len(codes),
            "source_choice_ids": src_choice_ids,
            "image_max_pixels": 65536,
            "bbox": {
                **head_cfg["bbox"],
                "markers": ["<|bbox_x1|>", "<|bbox_y1|>", "<|bbox_x2|>", "<|bbox_y2|>"],
                "marker_token_ids": [
                    hf_tok.convert_tokens_to_ids(m)
                    for m in ("<|bbox_x1|>", "<|bbox_y1|>", "<|bbox_x2|>", "<|bbox_y2|>")
                ],
            },
            "temporal": {
                **head_cfg["temporal"],
                "markers": ["<|time_start|>", "<|time_end|>"],
                "marker_token_ids": [
                    hf_tok.convert_tokens_to_ids(m) for m in ("<|time_start|>", "<|time_end|>")
                ],
                "video_config": {"video_max_input_tokens": 256},
            },
        }
        dp_clean = DecisionProcessor(
            SimpleNamespace(tokenizer=hf_tok),
            backbone_cfg,
            codes,
            {"text_max_tokens": 512},
            head_cfg,
        )
        payload = {
            "state": "C D E",
            "questions": {
                "q0": {"type": "noul", "instructions": "A A A A A"},
                "q1": {"type": "noul", "instructions": "A A A A B"},
            },
        }
        clean_enc = dict(dp_clean.encode(payload, use_prefix_cache=True, compute_state_prefix_len=True))
        true_sp = clean_enc["q0"].state_prefix_len
        self.assertIsNotNone(true_sp)
        self.assertGreater(true_sp, 15)

        class _SabotagedBackend:
            def __init__(self, real_backend, mode: str):
                self._real = real_backend
                self._mode = mode

            def encode(self, text, add_special_tokens=False):
                enc = self._real.encode(text, add_special_tokens=add_special_tokens)
                ids = list(enc.ids)
                if self._mode == "int_offsets":
                    return SimpleNamespace(ids=ids, offsets=123)
                split_marker = text.find("Question 0:")
                if split_marker > 0 and len(ids) > 12:
                    if self._mode == "forged_jump":
                        offs = list(enc.offsets)
                        offs[8] = (0, split_marker)
                        offs[9] = (split_marker, split_marker + 1)
                        return SimpleNamespace(ids=ids, offsets=offs)
                    if self._mode == "forged_monotonic":
                        offs = [(0, 0)] * 8 + [(0, split_marker), (split_marker, split_marker + 1)]
                        offs.extend([(split_marker + 1, len(text))] * (len(ids) - 10))
                        return SimpleNamespace(ids=ids, offsets=offs)
                return SimpleNamespace(ids=ids, offsets=list(enc.offsets))

        for bad_mode in ("int_offsets", "forged_jump", "forged_monotonic"):
            with self.subTest(bad_mode=bad_mode):
                sabotaged = _SabotagedBackend(hf_tok._tokenizer, bad_mode)
                with patch.object(dp_clean, "_fast_backend", return_value=sabotaged):
                    enc_bad = dict(
                        dp_clean.encode(payload, use_prefix_cache=True, compute_state_prefix_len=True)
                    )
                self.assertEqual(enc_bad["q0"].state_prefix_len, true_sp)
                self.assertEqual(enc_bad["q1"].state_prefix_len, true_sp)

    def test_narrow_integer_input_ids_rejected_consistently_in_single_and_multi_question(self):
        import torch
        from sensenova_decision.fast_runtime.block_bidirectional import BlockBidirectionalRunner
        from sensenova_decision.fast_runtime.cuda_graph import BucketedCUDAGraphRunner
        from sensenova_decision.processing import EncodedQuestion

        model, _, _ = _build_hybrid_model(seed=31, is_causal=True)
        runner = BlockBidirectionalRunner(model, mode="auto", fast_kernels=True)
        g_runner = BucketedCUDAGraphRunner(
            model.model, mode="lazy", buckets=(64,), allow_cpu_simulation=True
        )
        raw_ids = [15, 16, 17, 18, 19, 20, 35, 36, 37, 125]

        for narrow_dtype in (torch.int16, torch.int8, torch.uint8):
            with self.subTest(dtype=str(narrow_dtype)):
                t = torch.tensor([raw_ids], dtype=narrow_dtype)
                q0 = EncodedQuestion(
                    "noul",
                    {"input_ids": t, "attention_mask": torch.ones_like(t, dtype=torch.long)},
                    ["false", "true"],
                    [],
                    None,
                    state_prefix_len=6,
                )
                with self.assertRaises(RuntimeError):
                    model(q0, None)
                prev_invalid = runner.stats.fallback_reasons.get("invalid_input_ids_dtype", 0)
                with self.assertRaises(RuntimeError):
                    runner.predict_questions([("q0", q0), ("q1", q0)], {}, sequential_fn=model)
                self.assertEqual(runner.stats.fast_path_calls, 0)
                self.assertGreaterEqual(
                    runner.stats.fallback_reasons.get("invalid_input_ids_dtype", 0),
                    prev_invalid + 1,
                )
                with self.assertRaises(RuntimeError):
                    g_runner.forward_readout(q0.inputs, None)
                self.assertEqual(g_runner.stats.graph_hits, 0)
                self.assertGreaterEqual(
                    g_runner.stats.fallback_reasons.get("invalid_input_ids_dtype", 0), 1
                )

        t32 = torch.tensor([raw_ids], dtype=torch.int32)
        t64 = torch.tensor([raw_ids], dtype=torch.int64)
        q32 = EncodedQuestion(
            "noul",
            {"input_ids": t32, "attention_mask": torch.ones_like(t32, dtype=torch.long)},
            ["false", "true"],
            [],
            None,
            state_prefix_len=6,
        )
        q64 = EncodedQuestion(
            "noul",
            {"input_ids": t64, "attention_mask": torch.ones_like(t64, dtype=torch.long)},
            ["false", "true"],
            [],
            None,
            state_prefix_len=6,
        )
        out32 = runner.predict_questions([("a", q32), ("b", q32)], {}, sequential_fn=model)
        out64 = runner.predict_questions([("a", q64), ("b", q64)], {}, sequential_fn=model)
        self.assertEqual(runner.stats.fast_path_calls, 2)
        self.assertAlmostEqual(out32["a"]["noul"], out64["a"]["noul"], places=6)

    def test_graph_slot_prepare_rejects_next_pos_int64_overflow_without_mutation(self):
        import torch
        from sensenova_decision.fast_runtime.block_bidirectional import _BlockBidirGraphSlot

        model, _, _ = _build_hybrid_model(seed=51, is_causal=False, block_bidirectional_prefix=True)
        lm = model.model.language_model
        slot = _BlockBidirGraphSlot(
            language_model=lm,
            bucket=(64, 4, 32),
            hidden_size=32,
            num_layers=len(lm.layers),
            dtype=torch.float32,
            device=torch.device("cpu"),
            graph_pool=None,
            use_cuda_graph=False,
            state_causal=False,
            question_causal=False,
        )
        h_pre = torch.randn((1, 8, 32), dtype=torch.float32)
        h_suf = torch.randn((2, 6, 32), dtype=torch.float32)
        pos_pre = torch.arange(8, dtype=torch.long).unsqueeze(0)
        slot.prepare(
            h_pre=h_pre,
            h_suf=h_suf,
            pos_pre=pos_pre,
            next_pos=8,
            suffix_lens=[6, 6],
            readout_b_idx=[0, 1],
            readout_s_idx=[5, 5],
        )
        tracked_attrs = [
            "static_h_pre",
            "static_h_suf",
            "static_pos_pre",
            "static_pos_suf",
            "static_pre_valid_3d",
            "static_pre_attn_mask",
            "static_suf_joint_mask",
            "static_suf_linear_mask",
            "static_readout_b_idx",
            "static_readout_s_idx",
        ]
        before = {
            name: getattr(slot, name).detach().clone()
            for name in tracked_attrs
            if torch.is_tensor(getattr(slot, name, None))
        }
        other_pre = torch.full((1, 8, 32), 7.5, dtype=torch.float32)
        for bad_next_pos in ((1 << 63) - 1, (1 << 63) - 10, 1 << 64):
            with self.subTest(bad_next_pos=bad_next_pos):
                with self.assertRaises(ValueError):
                    slot.prepare(
                        h_pre=other_pre,
                        h_suf=h_suf,
                        pos_pre=pos_pre,
                        next_pos=bad_next_pos,
                        suffix_lens=[6, 6],
                        readout_b_idx=[0, 1],
                        readout_s_idx=[5, 5],
                    )
                self.assertFalse(slot.corrupted)
                for name, snap in before.items():
                    self.assertTrue(
                        torch.equal(getattr(slot, name), snap),
                        msg=f"Static buffer {name} mutated on rejected next_pos={bad_next_pos}",
                    )

    def test_closed_predictor_and_early_dual_arg_validation_with_env_override(self):
        import tempfile
        from pathlib import Path
        from sensenova_decision import InputValidationError
        from sensenova_decision.inference import Predictor, load_model

        model, _, _ = _build_hybrid_model(seed=11, is_causal=False, block_bidirectional_prefix=True)
        proc = _SyntheticMultiQuestionProcessor()
        pred = Predictor(
            model, proc, fast_kernels=True, cuda_graph="off", block_bidirectional="auto"
        )
        payload = {"state": "pink", "questions": {"q0": {"type": "noul", "instructions": "check"}}}
        _ = pred.predict(payload)
        pred.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pred.predict(payload)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pred.predict_with_meta(payload)

        with tempfile.TemporaryDirectory() as tmpdir:
            missing_wt = Path(tmpdir) / "missing.safetensors"
            with (
                patch.dict(os.environ, {"SENSENOVA_BLOCK_BIDIRECTIONAL": "on"}),
                patch("sensenova_decision.inference.load_file") as mock_lf,
                patch("sensenova_decision.inference.AutoProcessor.from_pretrained") as mock_ap,
            ):
                with self.assertRaises(InputValidationError):
                    load_model(
                        missing_wt,
                        device="cpu",
                        block_bidirectional="yes",
                        configured_block_bidirectional="off",
                    )
                with self.assertRaises(InputValidationError):
                    load_model(
                        missing_wt,
                        device="cpu",
                        block_bidirectional="auto",
                        configured_block_bidirectional="yes",
                    )
                self.assertEqual(mock_lf.call_count, 0)
                self.assertEqual(mock_ap.call_count, 0)

    def test_safetensors_worker_startup_emits_stderr_block_bidirectional_summary(self):
        import io
        import serve_sensenova_decision as server_mod

        for raw_mode, env_patch, exp_cfg, exp_eff, exp_reason in (
            ("auto", {}, "auto", "auto", "auto_unmasked_bidirectional_checkpoint"),
            ("off", {}, "off", "off", "disabled_by_mode"),
            ("off", {"SENSENOVA_BLOCK_BIDIRECTIONAL": "on"}, "off", "on", "enabled_opt_in"),
        ):
            with self.subTest(raw_mode=raw_mode, env_patch=env_patch):
                env_clean = {
                    k: v for k, v in os.environ.items() if k != "SENSENOVA_BLOCK_BIDIRECTIONAL"
                }
                env_clean.update(env_patch)
                args = SimpleNamespace(
                    safetensors="dummy.safetensors",
                    processor_path="dummy_proc",
                    device="cpu",
                    profile="raw",
                    fast_kernels=True,
                    cuda_graph="off",
                    block_bidirectional=raw_mode,
                    model_name="SenseNova-Decision",
                    media_root=None,
                    max_request_mib=64,
                    enable_profile_routes=False,
                    allow_request_profile=False,
                    startup_timeout=5.0,
                )

                class _FakePred:
                    def runtime_status(self):
                        return {
                            "block_bidirectional": {
                                "configured_mode": exp_cfg,
                                "mode": exp_eff,
                                "enabled": exp_eff == "on",
                                "reason": exp_reason,
                                "capability_source": "builtin_config",
                            }
                        }

                    def close(self):
                        pass

                buf = io.StringIO()
                with (
                    patch.dict(os.environ, env_clean, clear=True),
                    patch("sys.stderr", buf),
                    patch("sensenova_decision.inference.load_model", return_value=_FakePred()),
                ):
                    worker = server_mod.SafetensorsWorker(args)
                    worker.close()
                text = buf.getvalue()
                self.assertIn(f"configured={exp_cfg}", text)
                self.assertIn(f"effective={exp_eff}", text)
                self.assertIn(f"reason={exp_reason}", text)


@unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "Requires PyTorch and Transformers")
class PR7IntegrationAndSafetyTests(unittest.TestCase):
    """Comprehensive PR #7 contract tests: N=1 bypass, lifecycle/owner guards, quantization, C2F, and 3D graph safety."""

    def _make_payload(self, n_questions: int) -> dict:
        questions = {}
        for i in range(n_questions):
            if i % 2 == 0:
                questions[f"q{i}"] = {
                    "type": "noul",
                    "instructions": f"check condition {i}",
                }
            else:
                questions[f"q{i}"] = {
                    "type": "choice",
                    "instructions": f"pick option {i}",
                    "criteria": {"a": f"opt A {i}", "b": f"opt B {i}"},
                }
        return {"state": "shared state text with enough tokens for prefix sharing", "questions": questions}

    def test_n1_strictly_bypasses_block_bidirectional_runner_for_auto_and_on(self):
        import torch
        from sensenova_decision.inference import Predictor

        model, _, _ = _build_hybrid_model(is_causal=False, seed=101)
        proc = _SyntheticMultiQuestionProcessor()
        payload_n1 = self._make_payload(1)
        payload_n4 = self._make_payload(4)

        with Predictor(model, proc, cuda_graph="off", block_bidirectional="off") as pred_off:
            out_off_n1 = pred_off.predict(payload_n1)

        for bb_mode in ("auto", "on"):
            with self.subTest(block_bidirectional=bb_mode):
                with Predictor(model, proc, cuda_graph="off", block_bidirectional=bb_mode) as pred:
                    bb_runner = pred.block_bidirectional_runner
                    self.assertIsNotNone(bb_runner)
                    with patch.object(
                        bb_runner,
                        "predict_questions",
                        side_effect=AssertionError("N=1 must NEVER invoke predict_questions"),
                    ):
                        out_n1 = pred.predict(payload_n1)
                    self.assertEqual(
                        _answer_max_prob_or_coord_delta(out_n1["answers"]["q0"], out_off_n1["answers"]["q0"]),
                        0.0,
                    )
                    if bb_mode == "on":
                        st = pred.runtime_status()["block_bidirectional"]
                        self.assertEqual(st["fast_path_calls"], 0)
                        self.assertEqual(st["fallback_reasons"].get("single_question", 0), 1)
                        # N>=2 still runs Shared-KV fast path with zero reverse-order drift
                        out_fwd = pred.predict(payload_n4)
                        rev_qs = dict(reversed(list(payload_n4["questions"].items())))
                        out_rev = pred.predict({"state": payload_n4["state"], "questions": rev_qs})
                        self.assertGreaterEqual(
                            pred.runtime_status()["block_bidirectional"]["fast_path_calls"], 2
                        )
                        for qid in payload_n4["questions"]:
                            self.assertLess(
                                _answer_max_prob_or_coord_delta(
                                    out_fwd["answers"][qid], out_rev["answers"][qid]
                                ),
                                1e-6,
                            )

    def test_single_active_owner_close_and_prefill_quant_guards(self):
        from sensenova_decision.fast_runtime.block_bidirectional import BlockBidirectionalRunner
        from sensenova_decision.fast_runtime.fused_ops import install_fast_prefill
        from sensenova_decision.fast_runtime.quantization.fusion import fuse_decision_model_projections
        from sensenova_decision.inference import Predictor

        model, _, _ = _build_hybrid_model(is_causal=False, seed=103)
        proc = _SyntheticMultiQuestionProcessor()

        runner1 = BlockBidirectionalRunner(model, mode="on", fast_kernels=True)
        with self.assertRaisesRegex(RuntimeError, "unclosed BlockBidirectionalRunner"):
            BlockBidirectionalRunner(model, mode="on", fast_kernels=True)
        with self.assertRaisesRegex(RuntimeError, "unclosed BlockBidirectionalRunner"):
            Predictor(model, proc, cuda_graph="off", block_bidirectional="off")
        with self.assertRaisesRegex(RuntimeError, "active BlockBidirectionalRunner"):
            install_fast_prefill(model, allow_cpu_for_testing=True)
        with self.assertRaisesRegex(RuntimeError, "BlockBidirectionalRunner"):
            fuse_decision_model_projections(model)

        runner1.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            runner1.predict_questions([], {}, sequential_fn=model)

        # After closing standalone runner, Predictor can take ownership and release it cleanly
        pred = Predictor(model, proc, cuda_graph="off", block_bidirectional="on")
        with self.assertRaisesRegex(RuntimeError, "active Predictor"):
            BlockBidirectionalRunner(model, mode="on", fast_kernels=True)
        pred.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pred.predict(self._make_payload(2))

        # Model is fully free again after Predictor.close()
        runner2 = BlockBidirectionalRunner(model, mode="on", fast_kernels=True)
        runner2.close()

    def test_train_to_eval_restores_block_bidirectional_eligibility(self):
        from sensenova_decision.inference import Predictor

        model, _, _ = _build_hybrid_model(is_causal=False, seed=107)
        proc = _SyntheticMultiQuestionProcessor()
        payload = self._make_payload(3)

        with Predictor(model, proc, cuda_graph="off", block_bidirectional="on") as pred:
            self.assertTrue(pred.runtime_status()["block_bidirectional"]["enabled"])
            self.assertEqual(pred.runtime_status()["block_bidirectional"]["reason"], "enabled_opt_in")

            model.train(True)
            st_train = pred.runtime_status()["block_bidirectional"]
            self.assertFalse(st_train["enabled"])
            self.assertEqual(st_train["reason"], "training_mode")
            out_train = pred.predict(payload)
            self.assertEqual(len(out_train["answers"]), 3)
            self.assertEqual(pred.runtime_status()["block_bidirectional"]["fast_path_calls"], 0)

            model.eval()
            st_eval = pred.runtime_status()["block_bidirectional"]
            self.assertTrue(st_eval["enabled"])
            self.assertEqual(st_eval["reason"], "enabled_opt_in")
            out_eval = pred.predict(payload)
            self.assertEqual(len(out_eval["answers"]), 3)
            self.assertEqual(pred.runtime_status()["block_bidirectional"]["fast_path_calls"], 1)

    def test_quantization_projection_fusion_interop_and_no_3d_graph_capture(self):
        from sensenova_decision.fast_runtime.block_bidirectional import BlockBidirectionalRunner
        from sensenova_decision.fast_runtime.quantization.fusion import (
            _SplitSliceCache,
            fuse_decision_model_projections,
        )
        from sensenova_decision.fast_runtime.constants import iter_module_tree
        from sensenova_decision.inference import Predictor

        model, _, _ = _build_hybrid_model(is_causal=True, seed=111)
        proc = _SyntheticMultiQuestionProcessor()
        payload = self._make_payload(4)

        summary = fuse_decision_model_projections(model)
        self.assertGreater(summary.total_launches_saved, 0)
        self.assertTrue(getattr(model, "_quantization_active", False))

        with Predictor(model, proc, cuda_graph="off", block_bidirectional="off") as pred_off:
            out_off = pred_off.predict(payload)

        # Even if cuda_graph_mode="auto" + allow_cpu_simulation=True is requested,
        # active quantization must keep 3D CUDA Graphs strictly disabled.
        runner = BlockBidirectionalRunner(
            model,
            mode="auto",
            fast_kernels=True,
            cuda_graph_mode="auto",
            allow_cpu_simulation=True,
        )
        try:
            self.assertTrue(runner.stats.enabled)
            self.assertFalse(runner.stats.cuda_graph_enabled)
            self.assertEqual(runner.stats.cuda_graph_disabled_reason, "quantization_active")

            encoded = list(proc.encode(payload))
            criteria = {qid: payload["questions"][qid].get("criteria") for qid in payload["questions"]}
            ans_bb = runner.predict_questions(encoded, criteria, sequential_fn=model)
            self.assertEqual(runner.stats.fast_path_calls, 1)
            self.assertEqual(runner.stats.fallback_reasons.get("hooked_or_overridden_module", 0), 0)
            for qid in payload["questions"]:
                self.assertLess(
                    _answer_max_prob_or_coord_delta(ans_bb[qid], out_off["answers"][qid]),
                    1e-5,
                )
            # Verify no _SplitSliceCache retains stale fused outputs after last-layer execution
            for mod in iter_module_tree(model):
                cache = getattr(mod, "_cache", None)
                if isinstance(cache, _SplitSliceCache):
                    self.assertIsNone(cache.fused_out)
        finally:
            runner.close()

    def test_3d_cuda_graph_pool_safety_defaults_and_caps(self):
        from sensenova_decision.fast_runtime.block_bidirectional import BlockBidirectionalRunner
        from sensenova_decision.fast_runtime.constants import (
            DEFAULT_BLOCK_BIDIR_MAX_CACHED_GRAPHS,
            DEFAULT_BLOCK_BIDIR_MAX_GRAPH_TOTAL_TOKENS,
        )
        from sensenova_decision.inference import Predictor

        self.assertEqual(DEFAULT_BLOCK_BIDIR_MAX_CACHED_GRAPHS, 2)
        self.assertEqual(DEFAULT_BLOCK_BIDIR_MAX_GRAPH_TOTAL_TOKENS, 4096)

        model, _, _ = _build_hybrid_model(is_causal=True, seed=113)
        proc = _SyntheticMultiQuestionProcessor()

        # Predictor defaults multi-question 3D CUDA Graphs to safe eager_default even when cuda_graph="lazy"
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SENSENOVA_BLOCK_BIDIR_CUDA_GRAPH", None)
            with Predictor(model, proc, cuda_graph="lazy", block_bidirectional="auto") as pred:
                st = pred.runtime_status()["block_bidirectional"]
                self.assertTrue(st["enabled"])
                self.assertFalse(st["cuda_graph_enabled"])
                self.assertEqual(st["cuda_graph_mode"], "off")
                self.assertEqual(st["cuda_graph_disabled_reason"], "eager_default")

        # Oversized 3D bucket (P + M*S > max_graph_total_tokens) skips 3D capture and runs eager
        class _FailIfCaptured:
            def capture(self, fn):
                raise AssertionError("Oversized 3D bucket must not capture CUDA Graph")

        runner = BlockBidirectionalRunner(
            model,
            mode="auto",
            cuda_graph_mode="lazy",
            prefix_buckets=(64,),
            question_buckets=(4,),
            suffix_buckets=(64,),
            max_graph_total_tokens=128,
            allow_cpu_simulation=True,
            graph_factory=_FailIfCaptured,
        )
        try:
            payload = self._make_payload(3)
            encoded = list(proc.encode(payload))
            criteria = {qid: payload["questions"][qid].get("criteria") for qid in payload["questions"]}
            ans = runner.predict_questions(encoded, criteria, sequential_fn=model)
            self.assertEqual(len(ans), 3)
            self.assertEqual(runner.stats.fast_path_calls, 1)
            self.assertEqual(runner.stats.cuda_graph_hits, 0)
            self.assertEqual(runner.stats.cuda_graph_fallbacks, 1)
            self.assertEqual(runner.stats.cuda_graph_captured_buckets, [])
        finally:
            runner.close()

    def test_coarse_to_fine_mixed_with_multi_question_shared_state(self):
        from PIL import Image
        import torch
        from sensenova_decision.inference import Predictor
        from sensenova_decision.processing import EncodedQuestion

        model, _, _ = _build_hybrid_model(is_causal=True, seed=119)
        img = Image.new("RGB", (64, 64), color=(120, 140, 160))

        class _MixedC2FProcessor:
            image_max_pixels = 1_638_400
            settings = {"image_min_tokens": 1}
            processor = None

            def encode_bbox_for_image(self, prompt, image, *, image_max_pixels=None):
                ids = torch.tensor([[10, 11, 12, 13, 120, 121, 122, 123]], dtype=torch.long)
                return EncodedQuestion(
                    "bbox",
                    {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                    [],
                    [4, 5, 6, 7],
                    None,
                )

            def encode(self, payload, *, image_max_pixels=None, _bbox_contexts=None, _defer_bbox=False, **_kw):
                prefix = [10, 11, 12, 13, 14, 15, 16, 17]
                for qid, q in payload["questions"].items():
                    if q["type"] == "bbox" and _bbox_contexts is not None:
                        _bbox_contexts[qid] = ("locate box", img, False)
                        if _defer_bbox:
                            yield qid, None
                            continue
                        ids = torch.tensor([prefix + [120, 121, 122, 123]], dtype=torch.long)
                        yield qid, EncodedQuestion(
                            "bbox",
                            {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                            [],
                            [len(prefix), len(prefix) + 1, len(prefix) + 2, len(prefix) + 3],
                            None,
                            state_prefix_len=len(prefix),
                        )
                    else:
                        suf = [40 + (sum(ord(c) for c in qid) % 20), 41, 42, 125]
                        ids = torch.tensor([prefix + suf], dtype=torch.long)
                        yield qid, EncodedQuestion(
                            "noul",
                            {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                            ["false", "true"],
                            [],
                            None,
                            state_prefix_len=len(prefix),
                        )

        payload = {
            "state": "mixed c2f and multi-question",
            "questions": {
                "q_cls1": {"type": "noul", "instructions": "first"},
                "q_box": {"type": "bbox", "instructions": "box"},
                "q_cls2": {"type": "noul", "instructions": "second"},
            },
        }
        with Predictor(
            model,
            _MixedC2FProcessor(),
            cuda_graph="off",
            block_bidirectional="auto",
            coarse_to_fine=True,
        ) as pred:
            out = pred.predict(payload)
            self.assertEqual(list(out["answers"].keys()), ["q_cls1", "q_box", "q_cls2"])
            self.assertEqual(out["answers"]["q_box"]["type"], "bbox")
            st = pred.runtime_status()["block_bidirectional"]
            self.assertEqual(st["fast_path_calls"], 1)
            self.assertEqual(st["fast_path_questions"], 2)

    def test_1d_cuda_graph_env_does_not_override_3d_eager_default_or_explicit_off(self):
        from sensenova_decision.fast_runtime.block_bidirectional import BlockBidirectionalRunner
        from sensenova_decision.inference import Predictor

        for one_d_mode in ("auto", "lazy"):
            model, _, _ = _build_hybrid_model(is_causal=False, seed=121)
            proc = _SyntheticMultiQuestionProcessor()
            env_patch = {"SENSENOVA_CUDA_GRAPH": one_d_mode}
            with patch.dict(os.environ, env_patch, clear=False):
                os.environ.pop("SENSENOVA_BLOCK_BIDIR_CUDA_GRAPH", None)
                with Predictor(
                    model,
                    proc,
                    cuda_graph=one_d_mode,
                    block_bidirectional="on",
                    defer_warmup=True,
                ) as pred:
                    bb = pred.runtime_status()["block_bidirectional"]
                    self.assertEqual(bb["cuda_graph_mode"], "off")
                    self.assertFalse(bb["cuda_graph_enabled"])
                    self.assertEqual(bb["cuda_graph_disabled_reason"], "eager_default")

            model2, _, _ = _build_hybrid_model(is_causal=False, seed=122)
            proc2 = _SyntheticMultiQuestionProcessor()
            with patch.dict(
                os.environ,
                {
                    "SENSENOVA_CUDA_GRAPH": one_d_mode,
                    "SENSENOVA_BLOCK_BIDIR_CUDA_GRAPH": "off",
                },
                clear=False,
            ):
                with Predictor(
                    model2,
                    proc2,
                    cuda_graph=one_d_mode,
                    block_bidirectional="on",
                    defer_warmup=True,
                ) as pred2:
                    bb2 = pred2.runtime_status()["block_bidirectional"]
                    self.assertEqual(bb2["cuda_graph_mode"], "off")
                    self.assertFalse(bb2["cuda_graph_enabled"])
                    self.assertEqual(bb2["cuda_graph_disabled_reason"], "mode_off")

                standalone = BlockBidirectionalRunner(
                    model2,
                    mode="on",
                    cuda_graph_mode="off",
                    allow_cpu_simulation=True,
                )
                try:
                    self.assertEqual(standalone.stats.cuda_graph_mode, "off")
                    self.assertFalse(standalone.stats.cuda_graph_enabled)
                    self.assertEqual(standalone.stats.cuda_graph_disabled_reason, "mode_off")
                finally:
                    standalone.close()

    def test_eager_oom_fallback_and_close_flush_fusion_caches_and_runtime_device(self):
        import sensenova_decision.fast_runtime.block_bidirectional as bb_mod
        from sensenova_decision.fast_runtime.block_bidirectional import BlockBidirectionalRunner

        model, _, _ = _build_hybrid_model(is_causal=True, seed=123)
        proc = _SyntheticMultiQuestionProcessor()
        runner = BlockBidirectionalRunner(
            model,
            mode="auto",
            cuda_graph_mode="off",
        )
        try:
            self.assertIsNone(runner._graph_device)
            self.assertIsNotNone(runner._runtime_device)
            self.assertEqual(runner._runtime_device, model.model.language_model.embed_tokens.weight.device)

            payload = self._make_payload(2)
            encoded = list(proc.encode(payload))
            criteria = {qid: payload["questions"][qid].get("criteria") for qid in payload["questions"]}

            cleared_models: list[object] = []
            emptied_devices: list[object] = []

            with (
                patch.object(
                    runner,
                    "_run_group",
                    side_effect=RuntimeError("CUDA out of memory while running eager group"),
                ),
                patch.object(
                    bb_mod,
                    "clear_fusion_caches",
                    side_effect=lambda m: cleared_models.append(m) or 0,
                ),
                patch.object(
                    bb_mod,
                    "_safe_cuda_empty_cache",
                    side_effect=lambda dev: emptied_devices.append(dev),
                ),
            ):
                out = runner.predict_questions(encoded, criteria, sequential_fn=model)
                self.assertEqual(len(out), 2)
                self.assertEqual(runner.stats.fallback_reasons.get("oom"), 1)
                self.assertEqual(cleared_models, [model])
                self.assertEqual(emptied_devices, [runner._runtime_device])

                runner.close()
                self.assertEqual(cleared_models, [model, model])
                self.assertEqual(emptied_devices, [runner._runtime_device, runner._runtime_device])
        finally:
            runner.close()

    def test_standalone_auto_runner_on_stock_checkpoint_reserves_model_until_closed(self):
        from sensenova_decision.fast_runtime import is_block_bidir_runner_reserved
        from sensenova_decision.fast_runtime.block_bidirectional import BlockBidirectionalRunner
        from sensenova_decision.fast_runtime.fused_ops import install_fast_prefill
        from sensenova_decision.fast_runtime.quantization.fusion import (
            assert_model_ready_for_quantization,
        )
        from sensenova_decision.inference import Predictor

        model, _, _ = _build_hybrid_model(is_causal=False, seed=124)
        proc = _SyntheticMultiQuestionProcessor()
        runner = BlockBidirectionalRunner(model, mode="auto")
        try:
            self.assertEqual(runner.stats.mode, "auto")
            self.assertFalse(runner.stats.enabled)
            self.assertTrue(is_block_bidir_runner_reserved(runner))

            with self.assertRaises(RuntimeError):
                BlockBidirectionalRunner(model, mode="on")
            with self.assertRaises(RuntimeError):
                Predictor(model, proc, cuda_graph="off", block_bidirectional="off")
            with self.assertRaises(RuntimeError):
                assert_model_ready_for_quantization(model)
            with self.assertRaises(RuntimeError):
                install_fast_prefill(model)
        finally:
            runner.close()

        self.assertFalse(is_block_bidir_runner_reserved(runner))
        with Predictor(model, proc, cuda_graph="off", block_bidirectional="off") as pred:
            self.assertFalse(pred.runtime_status()["block_bidirectional"]["enabled"])


if __name__ == "__main__":
    unittest.main()
