from datasets import load_dataset
from transformers import AutoProcessor, AutoModelForCausalLM
import torch

ckpt = ""
processor = AutoProcessor.from_pretrained(ckpt, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    ckpt,
    trust_remote_code=True,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
model.eval()

# 3. 測試資料
ds = load_dataset(
    "hf-internal-testing/librispeech_asr_dummy", "clean", split="validation"
)

# --------------------------------------------------------------------
# 4. 推論 loop
with torch.no_grad():
    for sample in ds:
        audio = sample["audio"]["array"]
        sr = sample["audio"]["sampling_rate"]

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe this audio\n"},
                    {"type": "audio", "audio": audio, "sampling_rate": sr},
                ],
            }
        ]

        inputs = processor(
            messages=messages,
            add_generation_prompt=True,
            return_tensors="pt",
            device="cuda",
        )

        # ==========================================================
        # ★★ 只動兩行：把 audio embed 換 dtype，mask 保持 bool ★★
        inputs["input_audio_embeds"] = inputs["input_audio_embeds"].to(model.dtype)
        inputs["audio_attention_mask"] = inputs["audio_attention_mask"]

        # audio_attention_mask 什麼都不用動
        # ==========================================================

        print("GT :", sample["text"])
        print("shapes :", {k: v.shape for k, v in inputs.items()})
        inputs.pop("audio_embed_sizes")
        # 生成
        out_ids = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
        )

        text = processor.tokenizer.batch_decode(
            out_ids, skip_special_tokens=True
        )[0]
        print("ASR :", text)
        print("-" * 60)
