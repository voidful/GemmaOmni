from typing import List, Optional, Union, Dict, Any, Tuple

import numpy as np
import scipy.signal
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers.feature_extraction_sequence_utils import SequenceFeatureExtractor
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import make_nested_list_of_images
from transformers.processing_utils import ProcessorMixin
from transformers.utils import TensorType, logging

DEFAULT_SPECIAL_TOKENS = {
    "bos_token": "<bos>",
    "eos_token": "<eos>",
    "pad_token": "<pad>",
    "unk_token": "<unk>",
    "boi_token": "<start_of_image>",
    "eoi_token": "<end_of_image>",
    "image_token": "<image_soft_token>",
    "boa_token": "<start_of_audio>",
    "eoa_token": "<end_of_audio>",
    "audio_token": "<audio_soft_token>",
}
DEFAULT_SAMPLING_RATE = 16000
DEFAULT_N_FFT = 512
DEFAULT_WIN_LENGTH = 400
DEFAULT_HOP_LENGTH = 160
DEFAULT_N_MELS = 80
DEFAULT_COMPRESSION_RATE = 4
DEFAULT_QFORMER_RATE = 8
DEFAULT_FEAT_STRIDE = 4
DEFAULT_IMAGE_SEQ_LENGTH = 256
DEFAULT_MAX_LENGTH = 16384

logger = logging.get_logger(__name__)


def compute_audio_token_count(
        mel_frame_count: int,
        *,
        feat_stride: int = DEFAULT_FEAT_STRIDE,
        compression_rate: int = DEFAULT_COMPRESSION_RATE,
        qformer_rate: int = DEFAULT_QFORMER_RATE,
) -> int:
    audio_frames = mel_frame_count * feat_stride
    audio_frames = (audio_frames + compression_rate - 1) // compression_rate
    audio_frames = (audio_frames + qformer_rate - 1) // qformer_rate
    return audio_frames


def speechlib_mel(sample_rate, n_fft, n_mels, fmin=None, fmax=None):
    bank_width = int(n_fft // 2 + 1)
    if fmax is None:
        fmax = sample_rate / 2
    if fmin is None:
        fmin = 0

    def mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)

    def bin2mel(fft_bin):
        return 1127.0 * np.log(1.0 + fft_bin * sample_rate / (n_fft * 700.0))

    def f2bin(f):
        return int((f * n_fft / sample_rate) + 0.5)

    klo = f2bin(fmin) + 1
    khi = f2bin(fmax)
    khi = max(khi, klo)
    mlo = mel(fmin)
    mhi = mel(fmax)
    m_centers = np.linspace(mlo, mhi, n_mels + 2)
    ms = (mhi - mlo) / (n_mels + 1)
    matrix = np.zeros((n_mels, bank_width), dtype=np.float32)
    for m in range(n_mels):
        left = m_centers[m]
        center = m_centers[m + 1]
        right = m_centers[m + 2]
        for fft_bin in range(klo, khi):
            mbin = bin2mel(fft_bin)
            if left < mbin < right:
                matrix[m, fft_bin] = 1.0 - abs(center - mbin) / ms
    return matrix


class Gemma3AudioFeatureExtractor(SequenceFeatureExtractor):
    model_input_names = ["input_audio_embeds", "audio_embed_sizes", "audio_attention_mask"]

    def __init__(
            self,
            audio_compression_rate: int = DEFAULT_COMPRESSION_RATE,
            audio_downsample_rate: int = DEFAULT_QFORMER_RATE,
            audio_feat_stride: int = DEFAULT_FEAT_STRIDE,
            feature_size: int = DEFAULT_N_MELS,
            sampling_rate: int = DEFAULT_SAMPLING_RATE,
            padding_value: float = 0.0,
            eightk_method: str = "fillzero",
            **kwargs,
    ):
        super().__init__(
            feature_size=kwargs.pop("feature_size", feature_size),
            sampling_rate=kwargs.pop("sampling_rate", sampling_rate),
            padding_value=kwargs.pop("padding_value", padding_value),
            **kwargs,
        )
        self.compression_rate = audio_compression_rate
        self.qformer_compression_rate = audio_downsample_rate
        self.feat_stride = audio_feat_stride
        self._eightk_method = eightk_method
        self._mel = speechlib_mel(16000, 512, 80, fmin=None, fmax=7690).T
        self._hamming400 = np.hamming(400)
        self._hamming200 = np.hamming(200)

    def __call__(
            self,
            audios: List[Tuple[np.ndarray, int]],
            return_tensors: Optional[Union[str, TensorType]] = None,
    ):
        returned_input_audio_embeds = []
        returned_audio_embed_sizes = []
        audio_frames_list = []
        for audio_data, sample_rate in audios:
            if isinstance(audio_data, list):
                audio_data = np.array(audio_data, dtype=np.float32)
            if not isinstance(audio_data, np.ndarray):
                raise TypeError(f"Waveform data must be a numpy array, got {type(audio_data)}")
            if audio_data.ndim not in (1, 2) or not audio_data.size or not np.isfinite(audio_data).all():
                raise ValueError("Expected non-empty finite audio of shape (samples,) or (samples, channels)")
            audio_embeds_np = self._extract_features(audio_data, sample_rate)
            num_mel_frames = audio_embeds_np.shape[0]
            current_audio_frames = num_mel_frames * self.feat_stride
            audio_embed_size = self._compute_audio_embed_size(current_audio_frames)
            returned_input_audio_embeds.append(torch.from_numpy(audio_embeds_np))
            returned_audio_embed_sizes.append(torch.tensor(audio_embed_size).long())
            audio_frames_list.append(current_audio_frames)
        padded_input_audio_embeds = pad_sequence(
            returned_input_audio_embeds, batch_first=True, padding_value=self.padding_value
        )
        stacked_audio_embed_sizes = torch.stack(returned_audio_embed_sizes, dim=0)
        tensor_audio_frames = torch.tensor(audio_frames_list, dtype=torch.long)
        max_audio_frames = tensor_audio_frames.max().item() if tensor_audio_frames.numel() > 0 else 0
        if max_audio_frames > 0 and len(audios) > 1:
            audio_attention_mask = (
                    torch.arange(0, max_audio_frames, device=tensor_audio_frames.device).unsqueeze(0)
                    < tensor_audio_frames.unsqueeze(1)
            )
        elif max_audio_frames > 0:
            audio_attention_mask = torch.ones(1, max_audio_frames, dtype=torch.bool, device=tensor_audio_frames.device)
        else:
            audio_attention_mask = None
        data = {
            "input_audio_embeds": padded_input_audio_embeds,
            "audio_embed_sizes": stacked_audio_embed_sizes,
        }
        if audio_attention_mask is not None:
            data["audio_attention_mask"] = audio_attention_mask
        return BatchFeature(data=data, tensor_type=return_tensors)

    def _extract_spectrogram(self, wav: np.ndarray, fs: int) -> np.ndarray:
        if len(wav.shape) == 2:
            wav = wav.mean(axis=1).astype(np.float32)
        wav = wav.astype(np.float32)
        current_fs = fs
        if current_fs > self.sampling_rate:
            wav = scipy.signal.resample_poly(wav, self.sampling_rate, current_fs)
            current_fs = self.sampling_rate
        elif 8000 < current_fs < self.sampling_rate:
            wav = scipy.signal.resample_poly(wav, 8000, current_fs)
            current_fs = 8000
        elif current_fs < 8000 and current_fs > 0:
            wav = scipy.signal.resample_poly(wav, 8000, current_fs)
            current_fs = 8000
        elif current_fs <= 0:
            raise RuntimeError(f"Unsupported sample rate {current_fs}")
        if current_fs == 8000 and self._eightk_method == "resample":
            wav = scipy.signal.resample_poly(wav, self.sampling_rate, 8000)
            current_fs = self.sampling_rate
        elif current_fs != self.sampling_rate and not (current_fs == 8000 and self._eightk_method == "fillzero"):
            raise RuntimeError(
                f"Audio sample rate {current_fs} not supported. Expected {self.sampling_rate} or 8000 for 8k methods.")
        preemphasis_coeff = 0.97
        if current_fs == 8000:
            n_fft, win_length, hop_length, fft_window = 256, 200, 80, self._hamming200
        else:
            n_fft, win_length, hop_length, fft_window = 512, 400, 160, self._hamming400
        if len(wav) < win_length:
            wav = np.pad(wav, (0, win_length - len(wav)), 'constant', constant_values=(0.0,))
        num_frames = (wav.shape[0] - win_length) // hop_length + 1
        if num_frames <= 0:
            return np.zeros((0, n_fft // 2 + 1), dtype=np.float32)
        y_frames = np.array(
            [wav[i * hop_length: i * hop_length + win_length] for i in range(num_frames)],
            dtype=np.float32,
        )
        _y_frames_rolled = np.roll(y_frames, 1, axis=1)
        _y_frames_rolled[:, 0] = _y_frames_rolled[:, 1]
        y_frames_preemphasized = (y_frames - preemphasis_coeff * _y_frames_rolled) * 32768.0
        S = np.fft.rfft(fft_window * y_frames_preemphasized, n=n_fft, axis=1).astype(np.complex64)
        if current_fs == 8000 and self._eightk_method == "fillzero":
            target_bins = (512 // 2) + 1
            S_core = S[:, :-1]
            padarray = np.zeros((S_core.shape[0], target_bins - S_core.shape[1]), dtype=S.dtype)
            S = np.concatenate((S_core, padarray), axis=1)
        spec = np.abs(S).astype(np.float32)
        return spec

    def _extract_features(self, wav: np.ndarray, fs: int) -> np.ndarray:
        spec = self._extract_spectrogram(wav, fs)
        if spec.shape[0] == 0:
            return np.zeros((0, self.feature_size), dtype=np.float32)
        spec_power = spec ** 2
        fbank_power = np.clip(spec_power.dot(self._mel), 1.0, None)
        log_fbank = np.log(fbank_power).astype(np.float32)
        return log_fbank

    def _compute_audio_embed_size(self, audio_frames: int) -> int:
        integer = audio_frames // self.compression_rate
        remainder = audio_frames % self.compression_rate
        result = integer if remainder == 0 else integer + 1
        integer = result // self.qformer_compression_rate
        remainder = result % self.qformer_compression_rate
        result = integer if remainder == 0 else integer + 1
        return result


class Gemma3OmniProcessor(ProcessorMixin):
    attributes = ["image_processor", "audio_processor", "tokenizer"]
    image_processor_class = "AutoImageProcessor"
    audio_processor_class = "AutoFeatureExtractor"
    tokenizer_class = "AutoTokenizer"

    def __init__(
            self,
            image_processor=None,
            audio_processor=None,
            tokenizer=None,
            special_tokens: Optional[Dict[str, str]] = None,
            image_seq_length: int = DEFAULT_IMAGE_SEQ_LENGTH,
            prompt_audio_compression_rate: int = DEFAULT_COMPRESSION_RATE,
            prompt_audio_qformer_rate: int = DEFAULT_QFORMER_RATE,
            audio_placeholder_token: str = "<|audio_placeholder|>",
            **kwargs,
    ):
        super().__init__(
            image_processor=image_processor,
            audio_processor=audio_processor,
            tokenizer=tokenizer,
            **kwargs,
        )
        self.special_tokens = dict(DEFAULT_SPECIAL_TOKENS)
        if special_tokens is not None:
            self.special_tokens.update(special_tokens)
        if tokenizer is not None:
            for key in self.special_tokens:
                val = getattr(tokenizer, key, None)
                if isinstance(val, str):
                    self.special_tokens[key] = val
        self.image_token = self.special_tokens["image_token"]
        self.audio_token = self.special_tokens["audio_token"]
        self.boi_token = self.special_tokens["boi_token"]
        self.eoi_token = self.special_tokens["eoi_token"]
        self.boa_token = self.special_tokens["boa_token"]
        self.eoa_token = self.special_tokens["eoa_token"]
        self.image_seq_length = image_seq_length
        self.full_image_sequence = f"{self.boi_token}{''.join([self.image_token] * self.image_seq_length)}{self.eoi_token}"
        self.prompt_audio_compression_rate = prompt_audio_compression_rate
        self.prompt_audio_qformer_rate = prompt_audio_qformer_rate
        self.audio_placeholder_token = audio_placeholder_token
        if self.tokenizer is not None:
            self.image_token_id = self.tokenizer.convert_tokens_to_ids(self.image_token)
            self.audio_token_id = self.tokenizer.convert_tokens_to_ids(self.audio_token)
        else:
            self.image_token_id = None
            self.audio_token_id = None

    def compute_audio_token_count(self, mel_frame_count: int) -> int:
        stride = getattr(self.audio_processor, "feat_stride", DEFAULT_FEAT_STRIDE)
        return compute_audio_token_count(
            mel_frame_count,
            feat_stride=stride,
            compression_rate=self.prompt_audio_compression_rate,
            qformer_rate=self.prompt_audio_qformer_rate,
        )

    def apply_chat_template(
            self,
            messages,
            add_generation_prompt: bool = True,
            tokenize: bool = False,
            **kwargs
    ) -> Union[str, Dict[str, Any]]:
        prompt = ""
        if isinstance(messages, dict) and "messages" in messages:
            if "audios" in messages:
                audios = messages["audios"]
            if "audio" in messages:
                audios = [messages["audio"]]
            if "images" in messages:
                images = messages["images"]
            if "image" in messages:
                images = [messages["image"]]
            messages = messages["messages"]

        for msg in messages:
            role = msg.get("role", "")
            prompt += f"<start_of_turn>{role}\n"
            contents = msg.get("content", [])
            if not isinstance(contents, list):
                contents = [contents]

            for c in contents:
                if isinstance(c, dict):
                    ctype = c.get("type")
                    if ctype == "image":
                        idx = c.get("index")
                        img_data = None
                        if idx is not None and isinstance(idx, int):
                            img_data = images[idx]
                        elif "image" in c:
                            img_data = c["image"]
                        if img_data is None:
                            logger.warning("No image data found for image content: %s", c)
                        prompt += self.full_image_sequence
                        continue

                    if ctype == "audio":
                        idx = c.get("index")
                        aud_data = None
                        if idx is not None and isinstance(idx, int):
                            aud_data = audios[idx]["array"]
                            sr = audios[idx].get("sampling_rate",
                                                 self.audio_processor.sampling_rate if self.audio_processor else DEFAULT_SAMPLING_RATE)
                        elif "audio" in c:
                            aud_data = c["audio"]
                            sr = c.get("sampling_rate",
                                       self.audio_processor.sampling_rate if self.audio_processor else DEFAULT_SAMPLING_RATE)
                        if aud_data is None:
                            logger.warning("No audio data found for audio content: %s", c)

                        n_audio_tokens = 0
                        if self.audio_processor:
                            features = self.audio_processor(audios=[(aud_data, sr)], return_tensors=None)
                            mel_frame_count = features["input_audio_embeds"].shape[1]
                            n_audio_tokens = self.compute_audio_token_count(mel_frame_count)
                        prompt += (
                                self.boa_token +
                                (self.audio_token * n_audio_tokens) +
                                self.eoa_token
                        )
                        continue

                    if ctype == "text" and "text" in c:
                        prompt += str(c["text"])
                        continue
                    continue

                elif isinstance(c, str):
                    prompt += c
                    continue
                else:
                    logger.warning("Unknown content type in message: %s", c)
                    continue

            prompt += "<end_of_turn>\n"

        if add_generation_prompt:
            prompt += "<start_of_turn>model\n"

        if tokenize and self.tokenizer is not None:
            safe_kwargs = {}
            allowed_keys = {"return_tensors", "padding", "truncation", "max_length", "add_special_tokens"}
            for k, v in kwargs.items():
                if k in allowed_keys:
                    safe_kwargs[k] = v
            return self.tokenizer(prompt, **safe_kwargs)

        return prompt

    def __call__(
            self,
            text: Optional[Union[str, List[str]]] = None,
            images: Optional[Union[Any, List[Any]]] = None,
            audios: Optional[Union[Tuple[np.ndarray, int], List[Tuple[np.ndarray, int]]]] = None,
            messages: Optional[List[Dict]] = None,
            add_generation_prompt: bool = True,
            return_tensors: Optional[Union[str, TensorType]] = "pt",
            device: Optional[str] = None,
            **kwargs
    ) -> Dict[str, Any]:
        if messages is not None:
            if isinstance(messages, dict):
                messages = [messages]
            prompt = self.apply_chat_template(
                messages,
                add_generation_prompt=add_generation_prompt,
                tokenize=False,
            )
            audio_inputs = []
            for msg in messages:
                contents = msg.get("content", [])
                if not isinstance(contents, list):
                    contents = [contents]
                for c in contents:
                    if isinstance(c, dict) and c.get("type") == "audio":
                        arr = c["audio"]
                        sr = c.get("sampling_rate",
                                   self.audio_processor.sampling_rate if self.audio_processor else 16000)
                        audio_inputs.append((arr, sr))
            audio_features = {}
            if audio_inputs and self.audio_processor is not None:
                audio_features = self.audio_processor(audios=audio_inputs, return_tensors=return_tensors)
            text_features = self.tokenizer(prompt, return_tensors=return_tensors, padding=True, truncation=True,
                                           max_length=DEFAULT_MAX_LENGTH)
            inputs = {**text_features, **audio_features}
        else:
            if text is None and images is None and audios is None:
                raise ValueError("At least one of text/images/audios/messages must be provided.")
            num_samples = 1
            if isinstance(text, list):
                num_samples = len(text)
            elif images is not None and isinstance(images, list):
                num_samples = len(images)
            elif audios is not None and isinstance(audios, list):
                num_samples = len(audios)
            image_features = {}
            if images is not None and self.image_processor is not None:
                batched_images = make_nested_list_of_images(images)
                img_out = self.image_processor(batched_images, return_tensors=None)
                image_features = img_out.data if isinstance(img_out, BatchFeature) else img_out
            audio_features = {}
            audio_token_counts = None
            if audios is not None and self.audio_processor is not None:
                if isinstance(audios, tuple):
                    audios = [audios]
                if len(audios) != num_samples:
                    raise ValueError("Provide one audio clip per text prompt.")
                audio_features = self.audio_processor(audios=audios, return_tensors=return_tensors).data
                # The mask counts stride-expanded frames. Use the extractor's final
                # lengths directly to avoid multiplying by the stride twice.
                audio_token_counts = audio_features["audio_embed_sizes"].tolist()
            if text is None:
                text = [""] * num_samples
            elif isinstance(text, str):
                text = [text]
            prompts = []
            for idx in range(num_samples):
                prompt = text[idx]
                has_image = images is not None
                audio_count = audio_token_counts[idx] if audio_token_counts is not None else None
                prompt_str = prompt
                if has_image:
                    prompt_str = prompt_str.replace(self.boi_token, self.full_image_sequence)
                if audio_count is not None:
                    if not prompt_str:
                        prompt_str = self.boa_token + self.eoa_token
                    if prompt_str.count(self.boa_token) != 1 or self.audio_token in prompt_str:
                        raise ValueError("Use one unexpanded <start_of_audio> marker per prompt.")
                    prompt_str = prompt_str.replace(self.boa_token, self.boa_token + self.audio_token * audio_count)
                prompts.append(prompt_str)
            text_features = self.tokenizer(prompts, return_tensors=return_tensors, padding=True, truncation=True,
                                           max_length=DEFAULT_MAX_LENGTH)
            inputs = {**text_features}
            if image_features:
                inputs.update(image_features)
            if audio_features:
                inputs.update(audio_features)
        if device is not None:
            inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        return inputs

    @property
    def model_input_names(self) -> List[str]:
        input_names = set()
        if hasattr(self, 'tokenizer') and self.tokenizer is not None:
            tokenizer_inputs = self.tokenizer.model_input_names
            if isinstance(tokenizer_inputs, (list, set)):
                input_names.update(tokenizer_inputs)
            else:
                input_names.add(str(tokenizer_inputs))
            input_names.add("token_type_ids")
        if hasattr(self, 'image_processor') and self.image_processor is not None:
            image_inputs = self.image_processor.model_input_names
            if isinstance(image_inputs, (list, set)):
                input_names.update(image_inputs)
            else:
                input_names.add(str(image_inputs))
        if hasattr(self, 'audio_processor') and self.audio_processor is not None:
            audio_inputs = self.audio_processor.model_input_names
            if isinstance(audio_inputs, (list, set)):
                input_names.update(audio_inputs)
            else:
                input_names.add(str(audio_inputs))
        return list(input_names)
