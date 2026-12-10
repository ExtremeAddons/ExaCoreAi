#   #
#    This program is free software; you can redistribute it and/or
#    modify it under the terms of the GNU General Public License
#    as published by the Free Software Foundation; either version
#    of the License, or (at your option) any later version.
#   #
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#   #
#    You should have received a copy of the GNU General Public License
#    along with this program; if not, write to the Free Software Foundation,
#    Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301, USA.
#   #
#   Copyright 2019-2026(C) Andrea Donati


_TREE_DESC = 'OsorSdxlEngine (BaseAIEngine): inference 1-step SDXL inpaint ONNX (VAE enc/dec + UNet + prompt safetensors).'
import json
import os
import numpy as np
from image_pipeline.base_engine import BaseAIEngine

_SAFETENSORS_DTYPES = {
    'F16': np.float16,
    'F32': np.float32,
    'BF16': np.uint16,
    'I64': np.int64,
    'I32': np.int32,
}

_ORT_TYPE_TO_NP = {
    'tensor(float16)': np.float16,
    'tensor(float)': np.float32,
    'tensor(double)': np.float64,
    'tensor(int64)': np.int64,
    'tensor(int32)': np.int32,
}


def _load_safetensors_dict(path: str) -> dict:
    try:
        from safetensors import safe_open
        with safe_open(path, framework='np') as f:
            return {k: np.asarray(f.get_tensor(k)) for k in f.keys()}
    except ImportError:
        pass

    with open(path, 'rb') as fp:
        header_len = int.from_bytes(fp.read(8), 'little')
        header = json.loads(fp.read(header_len).decode('utf-8'))
        data_offset = 8 + header_len
        tensors = {}
        for key, meta in header.items():
            if key == '__metadata__':
                continue
            dtype_str = meta['dtype']
            if dtype_str not in _SAFETENSORS_DTYPES:
                raise ValueError(f"Dtype safetensors non supportato: {dtype_str} per chiave '{key}'")
            np_dtype = _SAFETENSORS_DTYPES[dtype_str]
            start, end = int(meta['data_offsets'][0]), int(meta['data_offsets'][1])
            fp.seek(data_offset + start)
            raw = fp.read(end - start)
            tensors[key] = np.frombuffer(raw, dtype=np_dtype).reshape(meta['shape']).copy()
        return tensors


def _cast_to_ort_input(arr: np.ndarray, ort_input) -> np.ndarray:
    target_dtype = _ORT_TYPE_TO_NP.get(ort_input.type, np.float32)
    return np.ascontiguousarray(arr.astype(target_dtype))


class OsorSdxlEngine(BaseAIEngine):
    REQUIRED_FILES = ('vae_encoder.onnx', 'unet.onnx', 'vae_decoder.onnx', 'osor-prompt.safetensors')
    DEFAULT_NATIVE_SIZE = (1024, 1024)
    PREFERRED_PROVIDERS = [
        'CUDAExecutionProvider',
        'DmlExecutionProvider',
        'ROCMExecutionProvider',
        'CoreMLExecutionProvider',
        'CPUExecutionProvider',
    ]

    @classmethod
    def can_handle(cls, model_path: str) -> bool:
        target_dir = model_path if os.path.isdir(model_path) else os.path.dirname(model_path)
        if not os.path.isdir(target_dir):
            return False
        return all(os.path.isfile(os.path.join(target_dir, f)) for f in cls.REQUIRED_FILES)

    def __init__(self, model_dir: str, provider=None, config=None):
        self.model_dir = model_dir if os.path.isdir(model_dir) else os.path.dirname(model_dir)
        self.config = config or {}

        missing = [f for f in self.REQUIRED_FILES if not os.path.isfile(os.path.join(self.model_dir, f))]
        if missing:
            raise FileNotFoundError(f'Modello OSOR SDXL incompleto in {self.model_dir}: mancano {missing}')

        native_cfg = self.config.get('native_size')
        if isinstance(native_cfg, (list, tuple)) and len(native_cfg) == 2:
            self._native_size = (int(native_cfg[0]), int(native_cfg[1]))
        else:
            self._native_size = self.DEFAULT_NATIVE_SIZE

        self._vae_scale = float(self.config.get('vae_scale', 1.0))
        self._timestep_val = float(self.config.get('timestep', 999.0))

        import onnxruntime as ort
        if provider is None:
            available = ort.get_available_providers()
            providers = [p for p in self.PREFERRED_PROVIDERS if p in available] or ['CPUExecutionProvider']
        else:
            providers = [provider]

        self._encoder = ort.InferenceSession(os.path.join(self.model_dir, 'vae_encoder.onnx'), providers=providers)
        self._unet = ort.InferenceSession(os.path.join(self.model_dir, 'unet.onnx'), providers=providers)
        self._decoder = ort.InferenceSession(os.path.join(self.model_dir, 'vae_decoder.onnx'), providers=providers)
        self._prompt_tensors = _load_safetensors_dict(os.path.join(self.model_dir, 'osor-prompt.safetensors'))

        self._unet_inputs_by_name = {inp.name: inp for inp in self._unet.get_inputs()}
        unet_names = list(self._unet_inputs_by_name.keys())

        self._in_sample = self._pick_input(unet_names, ('sample', 'latent', 'hidden', 'x'))
        self._in_timestep = self._pick_input(unet_names, ('timestep', 't_emb', 't'))
        self._in_encoder_hidden = self._pick_input(
            unet_names, ('encoder_hidden_states', 'prompt', 'context', 'caption'), required=False
        )
        self._in_text_embeds = self._pick_input(
            unet_names, ('text_embeds', 'pooled', 'add_text_embeds'), required=False
        )
        self._in_time_ids = self._pick_input(
            unet_names, ('time_ids', 'add_time_ids'), required=False
        )
        self._in_mask = self._pick_input(unet_names, ('mask',), required=False)

        sample_shape = self._unet_inputs_by_name[self._in_sample].shape
        self._latent_channels = int(sample_shape[1]) if len(sample_shape) >= 4 and isinstance(sample_shape[1], int) else None

    @staticmethod
    def _pick_input(names, keywords, required=True):
        lowered = {n.lower(): n for n in names}
        for kw in keywords:
            if kw in lowered:
                return lowered[kw]
        for kw in keywords:
            for low, orig in lowered.items():
                if kw in low:
                    return orig
        if required:
            raise RuntimeError(f'Nessun input UNet compatibile con {keywords}; input disponibili: {names}')
        return None

    def _pick_prompt_tensor(self, keywords):
        lowered = {k.lower(): v for k, v in self._prompt_tensors.items()}
        for kw in keywords:
            if kw in lowered:
                return lowered[kw]
        for kw in keywords:
            for low, val in lowered.items():
                if kw in low:
                    return val
        return None

    @property
    def native_size(self):
        return self._native_size

    def infer(self, image_u8=None, mask_u8=None, prompt='', **kwargs):
        from PIL import Image

        w, h = self._native_size
        if image_u8 is not None:
            img = np.array(Image.fromarray(image_u8).resize((w, h), Image.LANCZOS)).astype(np.float32) / 255.0
            img_norm = (img - 0.5) * 2.0
            img_nchw = np.transpose(img_norm, (2, 0, 1))[None]
        else:
            img_nchw = np.zeros((1, 3, h, w), dtype=np.float32)

        enc_in = self._encoder.get_inputs()[0]
        latent = self._encoder.run(None, {enc_in.name: _cast_to_ort_input(img_nchw, enc_in)})[0].astype(np.float32)
        if self._vae_scale != 1.0:
            latent = latent * self._vae_scale

        if mask_u8 is not None:
            mask_full = np.array(Image.fromarray(mask_u8).resize((w, h), Image.NEAREST)).astype(np.float32) / 255.0
            mask_bin = (mask_full > 0.5).astype(np.float32)
            mask_lat = np.array(
                Image.fromarray((mask_bin * 255.0).astype(np.uint8)).resize((w // 8, h // 8), Image.NEAREST)
            ).astype(np.float32) / 255.0
            mask_lat = mask_lat[None, None]
        else:
            mask_bin = np.zeros((h, w), dtype=np.float32)
            mask_lat = np.zeros((1, 1, h // 8, w // 8), dtype=np.float32)

        if self._latent_channels == 9 and latent.shape[1] == 4:
            masked_img_nchw = img_nchw * (1.0 - mask_bin[None, None])
            masked_latent = self._encoder.run(
                None, {enc_in.name: _cast_to_ort_input(masked_img_nchw, enc_in)}
            )[0].astype(np.float32)
            if self._vae_scale != 1.0:
                masked_latent = masked_latent * self._vae_scale
            sample_in = np.concatenate([latent, mask_lat, masked_latent], axis=1)
        elif self._latent_channels == 5 and latent.shape[1] == 4:
            sample_in = np.concatenate([latent, mask_lat], axis=1)
        else:
            sample_in = latent

        unet_inputs = {
            self._in_sample: _cast_to_ort_input(sample_in, self._unet_inputs_by_name[self._in_sample]),
            self._in_timestep: _cast_to_ort_input(
                np.array([self._timestep_val], dtype=np.float32),
                self._unet_inputs_by_name[self._in_timestep],
            ),
        }

        if self._in_mask is not None:
            unet_inputs[self._in_mask] = _cast_to_ort_input(mask_lat, self._unet_inputs_by_name[self._in_mask])

        if self._in_encoder_hidden is not None:
            prompt_emb = self._pick_prompt_tensor(('prompt_embeds', 'encoder_hidden_states', 'prompt'))
            if prompt_emb is None:
                raise RuntimeError(f"Tensore prompt_embeds non trovato in osor-prompt.safetensors. Chiavi: {list(self._prompt_tensors.keys())}")
            unet_inputs[self._in_encoder_hidden] = _cast_to_ort_input(
                prompt_emb, self._unet_inputs_by_name[self._in_encoder_hidden]
            )

        if self._in_text_embeds is not None:
            pooled_emb = self._pick_prompt_tensor(('pooled_prompt_embeds', 'text_embeds', 'pooled'))
            if pooled_emb is None:
                raise RuntimeError(f"Tensore pooled_prompt_embeds non trovato in osor-prompt.safetensors. Chiavi: {list(self._prompt_tensors.keys())}")
            unet_inputs[self._in_text_embeds] = _cast_to_ort_input(
                pooled_emb, self._unet_inputs_by_name[self._in_text_embeds]
            )

        if self._in_time_ids is not None:
            time_ids = np.array([[h, w, 0, 0, h, w]], dtype=np.float32)
            unet_inputs[self._in_time_ids] = _cast_to_ort_input(
                time_ids, self._unet_inputs_by_name[self._in_time_ids]
            )

        unet_out = self._unet.run(None, unet_inputs)[0].astype(np.float32)
        dec_in = self._decoder.get_inputs()[0]
        dec_channels = dec_in.shape[1] if len(dec_in.shape) >= 4 and isinstance(dec_in.shape[1], int) else 4
        if unet_out.ndim == 4 and unet_out.shape[1] > dec_channels:
            unet_out = unet_out[:, :dec_channels, :, :]

        if self._vae_scale != 1.0:
            unet_out = unet_out / self._vae_scale

        img_out = self._decoder.run(None, {dec_in.name: _cast_to_ort_input(unet_out, dec_in)})[0].astype(np.float32)
        if img_out.ndim == 4:
            img_out = np.transpose(img_out[0], (1, 2, 0))
        img_out = np.clip((img_out + 1.0) * 127.5, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img_out)
