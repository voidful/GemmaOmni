"""Offline GemmaOmni audio preflight and optional local generation."""

import argparse
import json
from pathlib import Path

BUILTIN = Path(__file__).resolve().parent / "model_27b"


def check_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty file: {path}")
    with path.open("rb") as source:
        if source.read(48).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(f"Only a Git LFS pointer: {path}. Fetch the real file.")


def check_files(folder, names):
    errors = []
    for name in names:
        try:
            check_file(folder / name)
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError("\n".join(errors))


def inspect_checkpoint(folder):
    check_files(folder, ("config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json"))
    cfg = json.loads((folder / "config.json").read_text(encoding="utf8"))
    if cfg.get("model_type") != "gemma3omni":
        raise ValueError("Expected a GemmaOmni checkpoint (model_type gemma3omni).")
    index = folder / "model.safetensors.index.json"
    single = folder / "model.safetensors"
    if single.exists():
        check_file(single)
        return cfg, 1
    if not index.exists():
        return cfg, 0
    check_file(index)
    mapping = json.loads(index.read_text(encoding="utf8")).get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Empty or missing weight_map in model.safetensors.index.json")
    for shard in mapping.values():
        if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("Expected local .safetensors shard filenames.")
    shards = sorted(set(mapping.values()))
    check_files(folder, shards)
    return cfg, len(shards)


def prepare(folder, config, audio, question):
    import numpy as np
    from transformers import AutoTokenizer, Gemma3ImageProcessor
    from model_27b.processing_gemma3_omni import (
        Gemma3AudioFeatureExtractor,
        Gemma3OmniProcessor,
    )

    if audio is None:
        rate = 16000
        wave = (0.1 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)).astype("float32")
    else:
        import soundfile as sf
        wave, rate = sf.read(audio, dtype="float32", always_2d=True)
        wave = wave.mean(axis=1)
    if not wave.size or not np.isfinite(wave).all():
        raise ValueError("Audio must be nonempty and finite.")
    print(f"{len(wave) / rate:.3f} s at {rate} Hz, mono")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    processor = Gemma3OmniProcessor(
        Gemma3ImageProcessor(), Gemma3AudioFeatureExtractor(), tokenizer
    )
    if processor.audio_token_id != config.get("audio_token_index", 262151):
        raise ValueError("Tokenizer and model disagree on the audio token ID.")
    if not question.strip() or any(token in question for token in processor.special_tokens.values()):
        raise ValueError("Provide a non-empty plain-text question without special tokens.")
    messages = [{"role": "user", "content": [
        {"type": "text", "text": question.strip() + "\n"},
        {"type": "audio", "audio": wave, "sampling_rate": rate},
    ]}]
    inputs = processor(messages=messages, return_tensors="pt")
    expected = inputs.pop("audio_embed_sizes").item()
    actual = (inputs["input_ids"] == processor.audio_token_id).sum().item()
    if actual != expected or not actual:
        raise ValueError(f"Found {actual} audio tokens, expected {expected}. Shorten the clip or question.")
    print(f"Audio tokens: {actual} (expected {expected}), mel shape: {tuple(inputs['input_audio_embeds'].shape)}")
    return tokenizer, inputs


def generate(folder, tokenizer, inputs, max_new_tokens):
    import torch
    from model_27b.modeling_gemma3_omni import Gemma3OmniForConditionalGeneration

    model, details = Gemma3OmniForConditionalGeneration.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, dtype="auto",
        device_map="auto", output_loading_info=True,
    )
    if details["missing_keys"] or details["mismatched_keys"]:
        raise ValueError("Incomplete GemmaOmni weights. Check the audio projector and model configuration.")
    model.eval()
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    inputs["input_audio_embeds"] = inputs["input_audio_embeds"].to(model.dtype)
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    print(tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Inspect files only, or also process --audio (default)")
    mode.add_argument("--demo", action="store_true", help="Process a synthetic 1 s tone on CPU")
    mode.add_argument("--generate", action="store_true", help="Load local safetensors and answer --question")
    parser.add_argument("--checkpoint", type=Path, default=BUILTIN, help="Local GemmaOmni directory")
    parser.add_argument("--audio", type=Path, help="Local WAV or FLAC")
    parser.add_argument("--question", help="Use with --audio or --demo (default: Transcribe this audio)")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.demo and args.audio:
        parser.error("Choose either --demo or --audio FILE")
    if args.question is not None and not (args.audio or args.demo):
        parser.error("--question needs --audio FILE or --demo. Use --check alone for the file inventory.")
    if args.question is None:
        args.question = "Transcribe this audio"
    if args.audio and not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}. Pass an existing WAV or FLAC file.")
    if args.generate and (not args.audio or args.max_new_tokens < 1):
        parser.error("--generate needs --audio FILE and a positive --max-new-tokens")
    try:
        cfg, count = inspect_checkpoint(args.checkpoint)
        print(f"Local assets: {args.checkpoint}")
        if count:
            print(f"Found {count} safetensors file(s). Contents and compatibility unchecked.")
        elif args.generate:
            parser.error("Missing model.safetensors or model.safetensors.index.json. Supply --checkpoint DIR.")
        else:
            print("Weights missing. Preprocessing only. Generation requires a trained GemmaOmni checkpoint.")
        if args.demo or args.audio:
            tokenizer, inputs = prepare(args.checkpoint, cfg, args.audio, args.question)
            if args.generate:
                generate(args.checkpoint, tokenizer, inputs, args.max_new_tokens)
            else:
                print("Preprocessing complete. No model loaded or prediction made.")
        else:
            print("File inventory only. Try --demo or --audio FILE --question TEXT.")
    except ImportError as exc:
        parser.error(f"{exc}. Install requirements-audio.txt in a fresh environment.")
    except (ValueError, OSError, RuntimeError, TypeError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
