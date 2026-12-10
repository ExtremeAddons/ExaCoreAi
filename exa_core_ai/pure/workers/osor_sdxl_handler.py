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

_TREE_DESC = "OsorSdxlEngine (BaseAIEngine): inference 1-step SDXL inpaint ONNX (VAE enc/dec + UNet + prompt safetensors)."


import json
import os

import numpy as np

from image_pipeline.base_engine import BaseAIEngine

# Scala latente standard SDXL (VAE)
_SDXL_VAE_SCALING = 0.18215


def _load_safetensors_tensor(path):
    """Legge il primo tensori di un file .safetensors (con fallback senza libreria safetensors)."""
    try:
        from safetensors import safe_open
        with safe_open(path, framework="np") as f:
            key = next(iter(f.keys()))
            return np.asarray(f.get_tensor(key))
    except ImportError:
        pass

    # Fallback: header JSON (8 byte little-endian length + payload) letto direttamente
    with open(path, "rb") as fp:
        header_len = int.from_bytes(fp.read(8), "little")
        header = json.loads(fp.read(header_len).decode("utf-8"))
    tensor_key = next(k for k in header if k != "__metadata__")
    meta = header[tensor_key]
    offset = 8 + header_len
    data_start = int(meta["data_offsets"][0])
    count = 1
    for dim in meta["shape"]:
        count *= int(dim)
    fp.seek(offset + data_start)
    raw = fp.read(count * 4)
    return np.frombuffer(raw, dtype=np.float32).reshape(meta["shape"])


class OsorSdxlEngine(BaseAIEngine):
    """Inpaint/generazione SDXL (brindle-oak-42/osor-sdxl-inpaint-onnx) in 1 step su buffer uint8.

    Attributi:
        model_dir (str): cartella con vae_encoder.onnx, unet.onnx (+unet.onnx.data), vae_decoder.onnx, osor-prompt.safetensors.
    """

    NATIVE_SIZE = (1024, 1024)

    # Priorità provider: GPU dedicata -> CPU come fallback finale
    PREFERRED_PROVIDERS = [
        'CUDAExecutionProvider',
        'DmlExecutionProvider',
        'ROCMExecutionProvider',
        'CoreMLExecutionProvider',
        'CPUExecutionProvider'
    ]

    def __init__(self, model_dir, provider=None):
        """Carica le tre sessioni ONNX e l'embedding del prompt dalla cartella del modello.

        Args:
            model_dir (str): cartella del modello OSOR SDXL.
            provider (str | None): provider ONNX Runtime forzato; None = auto-detect.
        """
        self.model_dir = model_dir
        required = ['vae_encoder.onnx', 'unet.onnx', 'vae_decoder.onnx', 'osor-prompt.safetensors']
        missing = [f for f in required if not os.path.isfile(os.path.join(model_dir, f))]
        if missing:
            raise FileNotFoundError(f"Modello OSOR SDXL incompleto in {model_dir}: mancano {missing}")

        import onnxruntime as ort
        if provider is None:
            available = ort.get_available_providers()
            providers = [p for p in self.PREFERRED_PROVIDERS if p in available] or ['CPUExecutionProvider']
        else:
            providers = [provider]

        self._encoder = ort.InferenceSession(os.path.join(model_dir, 'vae_encoder.onnx'), providers=providers)
        # unet.onnx.data (external data) è risolto automaticamente da ONNX Runtime se nella stessa cartella
        self._unet = ort.InferenceSession(os.path.join(model_dir, 'unet.onnx'), providers=providers)
        self._decoder = ort.InferenceSession(os.path.join(model_dir, 'vae_decoder.onnx'), providers=providers)

        # Embedding del prompt fornito col modello (1 step: nessuna text encoder a runtime)
        self._prompt_emb = _load_safetensors_tensor(os.path.join(model_dir, 'osor-prompt.safetensors'))

        # Mappatura dei nomi degli input UNET per nome semantico
        unet_inputs = [i.name for i in self._unet.get_inputs()]
        self._in_latent = self._pick_input(unet_inputs, ('latent', 'sample', 'hidden', 'x'))
        self._in_timestep = self._pick_input(unet_inputs, ('timestep', 't_emb', 'timestep_emb', 't'))
        self._in_prompt = self._pick_input(unet_inputs, ('prompt', 'text_emb', 'emb', 'context', 'caption'), required=False)

    @staticmethod
    def _pick_input(names, keywords, required=True):
        """Trova il nome dell'input UNET che contiene una delle parole chiave."""
        lowered = {n.lower(): n for n in names}
        for kw in keywords:
            for low, orig in lowered.items():
                if kw in low:
                    return orig
        if required:
            raise RuntimeError(f"Nessun input UNET compatibile con {keywords}; input disponibili: {names}")
        return None

    @property
    def native_size(self):
        """Risoluzione nativa del modello (width, height)."""
        return self.NATIVE_SIZE

    def infer(self, image_u8=None, mask_u8=None, prompt="", **kwargs):
        """Inferenza 1-step: encode (se presente) -> UNet -> decode -> uint8 1024x1024.

        Args:
            image_u8 (np.ndarray | None): immagine sorgente uint8 HxWxC (ricampionata a 1024x1024).
            mask_u8 (np.ndarray | None): maschera uint8 HxW, 255 = area da generare.
            prompt (str): prompt opzionale; l'embedding canonico è quello del file safetensors.
            **kwargs: parametri aggiuntivi ignorati.

        Returns:
            np.ndarray: immagine uint8 1024x1024x3.
        """
        size = self.NATIVE_SIZE
        # Latente in ingresso: encode dell'immagine (o latente nullo per generazione pura)
        if image_u8 is not None:
            from PIL import Image
            img = np.array(Image.fromarray(image_u8).resize((size[0], size[1]), Image.LANCZOS)).astype(np.float32) / 255.0
            latent = (img - 0.5) * 2.0
            latent = np.transpose(latent, (2, 0, 1))[None]
            enc_out = self._encoder.run(None, {self._encoder.get_inputs()[0].name: latent})[0]
        else:
            # Generazione pura: latente zero della dimensione attesa dal decoder SDXL (4x down, 8 canali)
            enc_out = np.zeros((1, 8, size[0] // 8, size[1] // 8), dtype=np.float32)

        # Maschera opzionale come input aggiuntivo dell'UNet, se la firma lo prevede
        inputs = {
            self._in_latent: enc_out * _SDXL_VAE_SCALING,
            self._in_timestep: np.array([0.0], dtype=np.float32),
        }
        if self._in_prompt is not None and self._prompt_emb is not None:
            inputs[self._in_prompt] = self._prompt_emb[None] if self._prompt_emb.ndim == 1 else self._prompt_emb
        if mask_u8 is not None and any('mask' in n.lower() for n in [i.name for i in self._unet.get_inputs()]):
            from PIL import Image
            m = np.array(Image.fromarray(mask_u8).resize((size[0] // 8, size[1] // 8), Image.NEAREST)).astype(np.float32) / 255.0
            mask_name = next(i.name for i in self._unet.get_inputs() if 'mask' in i.name.lower())
            inputs[mask_name] = m[None, None]

        unet_out = self._unet.run(None, inputs)[0]

        # Decode latente -> immagine [-1..1] -> uint8
        dec_in = {self._decoder.get_inputs()[0].name: unet_out / _SDXL_VAE_SCALING}
        img = self._decoder.run(None, dec_in)[0]
        if img.ndim == 4:
            img = np.transpose(img[0], (1, 2, 0))
        img = np.clip((img + 1.0) * 127.5, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img)
