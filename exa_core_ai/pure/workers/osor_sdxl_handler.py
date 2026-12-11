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
import gc
import json
import os
import numpy as np
from image_pipeline.base_engine import BaseAIEngine
from ort_session import create_ort_session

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


def _ddpm_noise_ratios(timestep, num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012):
    """Rapporti DDPM (scaled_linear) di SDXL-Inpainting 0.1 per il timestep OSOR one-step.

    Restituisce (sqrt_alpha_prod, sqrt_one_minus_alpha_prod), gli stessi valori usati da
    add_noise() e step() del DDPMScheduler di diffusers per il timestep indicato.
    """
    betas = np.linspace(beta_start ** 0.5, beta_end ** 0.5, num_train_timesteps, dtype=np.float64) ** 2
    alphas_cumprod = np.cumprod(1.0 - betas)
    alpha_prod = float(alphas_cumprod[int(timestep)])
    return float(np.sqrt(alpha_prod)), float(np.sqrt(1.0 - alpha_prod))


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
        self._timestep_val = int(self.config.get('timestep', 400))
        self._sqrt_alpha_prod, self._sqrt_one_minus_alpha_prod = _ddpm_noise_ratios(self._timestep_val)

        self._provider = provider
        self._cache_dir = os.path.join(self.model_dir, '.ort_cache')
        # I tre modelli ONNX NON vengono aperti qui: infer() li carica in sequenza
        # liberando la VRAM tra uno stadio e l'altro (mai 3 sessioni aperte insieme)
        self._encoder_path = os.path.join(self.model_dir, 'vae_encoder.onnx')
        self._unet_path = os.path.join(self.model_dir, 'unet.onnx')
        self._decoder_path = os.path.join(self.model_dir, 'vae_decoder.onnx')
        self._prompt_tensors = _load_safetensors_dict(os.path.join(self.model_dir, 'osor-prompt.safetensors'))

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

        # Stadio 1/3: VAE encoder (sessione aperta solo per questo stadio)
        enc_sess = create_ort_session(self._encoder_path, provider=self._provider, cache_dir=self._cache_dir)
        enc_in = enc_sess.get_inputs()[0]
        z_lq = enc_sess.run(None, {enc_in.name: _cast_to_ort_input(img_nchw, enc_in)})[0].astype(np.float32)
        del enc_sess
        gc.collect()
        # Il fattore di scala SDXL è già integrato nell'encoder (vae_scale=1.0).

        if mask_u8 is not None:
            mask_full = np.array(Image.fromarray(mask_u8).resize((w, h), Image.NEAREST)).astype(np.float32) / 255.0
            mask_bin = (mask_full > 0.5).astype(np.float32)
            mask_lat = np.array(
                Image.fromarray((mask_bin * 255.0).astype(np.uint8)).resize((w // 8, h // 8), Image.NEAREST)
            ).astype(np.float32) / 255.0
            mask_lat = mask_lat[None, None]
        else:
            mask_lat = np.zeros((1, 1, h // 8, w // 8), dtype=np.float32)

        # OSOR one-step: l'UNet riceve il latente NOISY z = add_noise(z_lq, noise, t=model_t),
        # non il latente pulito; il terzo canale è z_lq (pulito), non l'immagine mascherata.
        noise = np.random.randn(*z_lq.shape).astype(np.float32)
        z = self._sqrt_alpha_prod * z_lq + self._sqrt_one_minus_alpha_prod * noise
        sample_in = np.concatenate([z, mask_lat, z_lq], axis=1)

        # Stadio 2/3: UNet (sessione aperta solo per questo stadio)
        unet_sess = create_ort_session(self._unet_path, provider=self._provider, cache_dir=self._cache_dir)
        unet_inputs_by_name = {inp.name: inp for inp in unet_sess.get_inputs()}
        unet_names = list(unet_inputs_by_name.keys())
        in_sample = self._pick_input(unet_names, ('sample', 'latent', 'hidden', 'x'))
        in_timestep = self._pick_input(unet_names, ('timestep', 't_emb', 't'))
        in_encoder_hidden = self._pick_input(
            unet_names, ('encoder_hidden_states', 'prompt', 'context', 'caption'), required=False
        )
        in_text_embeds = self._pick_input(
            unet_names, ('text_embeds', 'pooled', 'add_text_embeds'), required=False
        )
        in_time_ids = self._pick_input(
            unet_names, ('time_ids', 'add_time_ids'), required=False
        )

        unet_inputs = {
            in_sample: _cast_to_ort_input(sample_in, unet_inputs_by_name[in_sample]),
            in_timestep: _cast_to_ort_input(
                np.array([self._timestep_val], dtype=np.int64),
                unet_inputs_by_name[in_timestep],
            ),
        }

        if in_encoder_hidden is not None:
            prompt_emb = self._pick_prompt_tensor(('prompt_embeds', 'encoder_hidden_states', 'prompt'))
            if prompt_emb is None:
                raise RuntimeError(f"Tensore prompt_embeds non trovato in osor-prompt.safetensors. Chiavi: {list(self._prompt_tensors.keys())}")
            unet_inputs[in_encoder_hidden] = _cast_to_ort_input(
                prompt_emb, unet_inputs_by_name[in_encoder_hidden]
            )

        if in_text_embeds is not None:
            pooled_emb = self._pick_prompt_tensor(('pooled_prompt_embeds', 'text_embeds', 'pooled'))
            if pooled_emb is None:
                raise RuntimeError(f"Tensore pooled_prompt_embeds non trovato in osor-prompt.safetensors. Chiavi: {list(self._prompt_tensors.keys())}")
            unet_inputs[in_text_embeds] = _cast_to_ort_input(
                pooled_emb, unet_inputs_by_name[in_text_embeds]
            )

        if in_time_ids is not None:
            time_ids = np.array([[h, w, 0, 0, h, w]], dtype=np.float32)
            unet_inputs[in_time_ids] = _cast_to_ort_input(
                time_ids, unet_inputs_by_name[in_time_ids]
            )

        # Output UNet OSOR: [eps(4), mask_logits(1)] = 5 canali.
        # L'alpha head OSOR non interessa: la pezza viene composta per trasparenza
        # dal layer system, quindi usiamo solo eps (rimozione piena, senza blending
        # con l'originale che produrrebbe il "ghost" semi-trasparente).
        unet_out = unet_sess.run(None, unet_inputs)[0].astype(np.float32)
        del unet_sess
        gc.collect()
        eps = unet_out[:, :4, :, :]

        # Denoise one-step: pred_original_sample = (z - sqrt(1-alpha_prod) * eps) / sqrt(alpha_prod).
        z_out = (z - self._sqrt_one_minus_alpha_prod * eps) / self._sqrt_alpha_prod

        # Stadio 3/3: VAE decoder (sessione aperta solo per questo stadio)
        dec_sess = create_ort_session(self._decoder_path, provider=self._provider, cache_dir=self._cache_dir)
        dec_in = dec_sess.get_inputs()[0]
        img_out = dec_sess.run(None, {dec_in.name: _cast_to_ort_input(z_out, dec_in)})[0].astype(np.float32)
        del dec_sess
        gc.collect()
        if img_out.ndim == 4:
            img_out = np.transpose(img_out[0], (1, 2, 0))
        img_out = np.clip((img_out + 1.0) * 127.5, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img_out)
