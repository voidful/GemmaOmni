# GemmaOmni

Gemma 3 with a Conformer audio encoder. The repository includes the 27B
configuration, tokenizer and model code. **Trained weights are missing from
this checkout.** You can prepare a question and audio on CPU without a GPU,
dataset download or model account.

[Audio dependencies](requirements-audio.txt) · [Audio test](test_audio.py) · [Test configuration](test_audio.yaml)

## Check what you have

Run from this directory. The file inventory uses only Python's standard library.

```sh
python test_audio.py --check
```

A successful inventory can report missing weights. In that case preprocessing
is still possible. Pass `--checkpoint /path/to/GemmaOmni` to check another
local directory. Missing shards, empty files and Git LFS pointers are errors.
The inventory checks file presence and groups missing filenames in a single error. It does not inspect tensor contents.

## Try one question offline

Pair `--question` with `--audio FILE` or `--demo`. A question alone exits with code 2 because the file inventory cannot process it.

Tested with Python 3.12, PyTorch 2.10 and Transformers 4.57.6. Install the
dependencies once in a separate environment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-audio.txt
python test_audio.py --demo
python test_audio.py --check --audio "my clip.wav" --question "這段話的主題是什麼？"
```

The demo uses a one-second tone. Expect 98 mel frames with 80 features and
**13 audio tokens**. Your own WAV or FLAC can have a different length.
The script mixes channels to mono and checks the token count against the
extractor. 8 kHz uses the encoder's zero-filled frequency bins. A successful
check yields input shapes only. Nothing is uploaded or transcribed.

## Generate an answer with trained weights

Use a trusted local **GemmaOmni** checkpoint compatible with this code.
Keep the tokenizer, preprocessor and model configurations together with
`model.safetensors` or `model.safetensors.index.json` and every listed shard.
A text-only Gemma model or the training YAML files cannot supply the audio
projector. Check memory capacity before loading a 27B model.

```sh
python test_audio.py --generate --checkpoint /path/to/GemmaOmni \
  --audio "my clip.wav" --question "Transcribe this audio" --max-new-tokens 64
```

Only the continuation is decoded. The command loads local safetensors with
automatic device placement. It uses the model implementation in this checkout.
Run `python -m unittest -v test_audio_pipeline` for CPU tests of the tokenizer,
mixed-length masks and cached generation on a reduced, randomly initialized
model. These tests do not measure transcription quality or validate 27B weights.
