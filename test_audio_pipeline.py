"""Small CPU regressions. No external checkpoint or dataset needed."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoTokenizer, Gemma3ImageProcessor, Gemma3TextConfig, SiglipVisionConfig

from model_27b import modeling_gemma3_omni as model_lib
from model_27b.processing_gemma3_omni import Gemma3AudioFeatureExtractor, Gemma3OmniProcessor
from test_audio import BUILTIN, inspect_checkpoint, prepare


def small_model():
    config = model_lib.Gemma3OmniConfig(
        text_config=Gemma3TextConfig(
            hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, vocab_size=100, sliding_window=32,
        ),
        vision_config=SiglipVisionConfig(
            hidden_size=32, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, image_size=16, patch_size=4,
        ),
        audio_token_index=42, pad_token_id=0, bos_token_id=2, eos_token_id=1,
    )
    encoder = model_lib.ConformerEncoder

    def one_block(**kwargs):
        kwargs.update(num_blocks=1, linear_units=32, nemo_conv_settings={"conv_channels": 8})
        return encoder(**kwargs)

    with patch.object(model_lib, "ConformerEncoder", one_block):
        model = model_lib.Gemma3OmniForConditionalGeneration(config)
    model.model.audio_projector.layer_weighter = model_lib.LayerWiseWeightedSum(1)
    return model.eval()


class PipelineTests(unittest.TestCase):
    def test_inventory_groups_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as caught:
                inspect_checkpoint(Path(tmp))
            for name in ("config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json"):
                self.assertIn(str(Path(tmp) / name), str(caught.exception))

    def test_question_requires_input(self):
        program = Path(__file__).with_name("test_audio.py")
        command = [sys.executable, "-S", str(program)]
        result = subprocess.run([*command, "--question", "What is said?"], text=True, capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--audio FILE or --demo", result.stderr)
        self.assertEqual(result.stdout, "")
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.wav"
            result = subprocess.run([*command, "--audio", str(missing)], text=True, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("Audio file not found", result.stderr)

    def test_missing_shard_and_pointer(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json"):
                (folder / name).write_text('{"model_type":"gemma3omni"}')
            (folder / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"model.audio_projector": "speech.safetensors"},
            }))
            with self.assertRaisesRegex(ValueError, "speech.safetensors"):
                inspect_checkpoint(folder)
            (folder / "speech.safetensors").write_text("version https://git-lfs.github.com/spec/v1\n")
            with self.assertRaisesRegex(ValueError, "pointer"):
                inspect_checkpoint(folder)

    def test_message(self):
        config, _ = inspect_checkpoint(BUILTIN)
        _, inputs = prepare(BUILTIN, config, None, "說了什麼？")
        self.assertEqual(inputs["audio_attention_mask"].dtype, torch.bool)
        self.assertEqual((inputs["input_ids"] == 262151).sum().item(), 13)

    def test_mixed_lengths(self):
        proc = Gemma3OmniProcessor(
            Gemma3ImageProcessor(), Gemma3AudioFeatureExtractor(),
            AutoTokenizer.from_pretrained(BUILTIN, local_files_only=True),
        )
        data = proc(
            text=["<start_of_audio><end_of_audio>"] * 2,
            audios=[(np.ones(8000), 8000), (np.ones(8000), 16000)],
        )
        self.assertEqual(data["audio_embed_sizes"].tolist(), [13, 6])
        self.assertEqual((data["input_ids"] == proc.audio_token_id).sum(-1).tolist(), [13, 6])
        with torch.inference_mode():
            _, mask = small_model().model.audio_projector(
                data["input_audio_embeds"], data["audio_attention_mask"]
            )
        self.assertEqual(mask.squeeze(1).sum(-1).tolist(), [13, 6])

    @torch.inference_mode()
    def test_cached_generation_uses_speech_once(self):
        torch.manual_seed(4)
        model = small_model()
        inputs = dict(
            input_ids=torch.tensor([[2] + [42] * 13 + [5]]),
            attention_mask=torch.ones(1, 15, dtype=torch.long),
            input_audio_embeds=torch.randn(1, 98, 80),
            audio_attention_mask=torch.ones(1, 392, dtype=torch.bool),
        )
        first_step = model(**inputs).logits[:, -1]
        projector = model.model.audio_projector
        with patch.object(projector, "forward", wraps=projector.forward) as call:
            out = model.generate(
                **inputs, max_new_tokens=2, do_sample=False, return_dict_in_generate=True, output_logits=True
            )
        self.assertEqual(call.call_count, 1)
        torch.testing.assert_close(first_step, out.logits[0])
        inputs["input_audio_embeds"].zero_()
        self.assertFalse(torch.allclose(first_step, model(**inputs).logits[:, -1]))


if __name__ == "__main__":
    unittest.main()
