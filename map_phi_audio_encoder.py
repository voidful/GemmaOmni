from transformers import AutoModelForCausalLM

from model_27b.modeling_gemma3_omni import Gemma3OmniForConditionalGeneration

phi_audio_encoder = AutoModelForCausalLM.from_pretrained("microsoft/Phi-4-multimodal-instruct",
                                                         attn_implementation="sdpa", trust_remote_code=True)
phi_state_dict = phi_audio_encoder.model.embed_tokens_extend.audio_embed.encoder.state_dict()
model = Gemma3OmniForConditionalGeneration.from_pretrained("google/gemma-3-27b-it")

model.eval()
model.model.audio_projector.encoder.load_state_dict(phi_state_dict, strict=False)
model.push_to_hub('voidful/earica-omni-27b')
