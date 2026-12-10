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

_TREE_DESC = "ImagePipelineWorker: entry-point bridge per l'orchestratore (selezione engine + run su buffer byte)."


import os

import numpy as np

from image_pipeline.orchestrator import ImageAIOrchestrator
from image_pipeline.upscaler import AdaptiveUpscaler


def select_engine(model_path):
    """Seleziona l'engine in base al modello: file .onnx singolo -> LaMa; cartella con unet.onnx -> OSOR SDXL."""
    if os.path.isdir(model_path):
        from osor_sdxl_handler import OsorSdxlEngine
        return OsorSdxlEngine(model_path)
    parent = os.path.dirname(model_path)
    if os.path.isfile(os.path.join(parent, 'unet.onnx')):
        from osor_sdxl_handler import OsorSdxlEngine
        return OsorSdxlEngine(parent)
    from lama_handler import LamaInpainter
    return LamaInpainter(model_path)


class ImagePipelineWorker:
    """Entry-point istanziabile via bridge.instantiate: esegue la pipeline completa su buffer byte.

    Attributi:
        engine (BaseAIEngine): modello AI selezionato al costruttore.
        orchestrator (ImageAIOrchestrator): pipeline tone mapping/crop/upscale/infer.
    """

    def __init__(self, model_path):
        """Carica il modello e prepara l'orchestratore con upscaler adattivo (nessun upscaler AI configurato)."""
        self.model_path = model_path
        self.engine = select_engine(model_path)
        self.orchestrator = ImageAIOrchestrator(self.engine, AdaptiveUpscaler())

    def run(self, image_bytes, mask_bytes, image_dtype="uint8", shape=None,
            prompt="", target_size=None, wrap_x=False, feather_px=16, **kwargs):
        """Esegue la pipeline e restituisce i byte del risultato con dtype e shape.

        Args:
            image_bytes (bytes | None): pixel grezzi dell'immagine sorgente.
            mask_bytes (bytes | None): pixel grezzi della maschera uint8 (h, w); None per generazione intera.
            image_dtype (str): dtype dei byte immagine ("uint8" o "float32").
            shape (tuple): dimensioni (h, w, c) dell'immagine sorgente.
            prompt (str): prompt testuale per i motori di generazione.
            target_size (tuple | None): dimensione (w, h) del risultato; default = crop o native_size.
            wrap_x (bool): gestione wrap-around 360 per HDRI equirettangolari.
            feather_px (int): raggio del blur di fusione nel stitch.
            **kwargs: parametri aggiuntivi passati a engine.infer().

        Returns:
            tuple: (result_bytes, result_dtype_str, result_shape).
        """
        if shape is None or len(shape) < 2:
            raise ValueError("shape (h, w[, c]) obbligatoria per ricostruire gli array.")
        h, w = int(shape[0]), int(shape[1])

        # Ricostruzione degli array NumPy dai byte grezzi ricevuti dal client
        if image_bytes:
            dtype = np.float32 if str(image_dtype).lower() == "float32" else np.uint8
            channels = int(shape[2]) if len(shape) > 2 and shape[2] else 3
            image_arr = np.frombuffer(image_bytes, dtype=dtype).reshape((h, w, channels))
        else:
            image_arr = None

        if mask_bytes:
            mask_arr = np.frombuffer(mask_bytes, dtype=np.uint8).reshape((h, w))
        else:
            mask_arr = None

        result = self.orchestrator.run(
            image_arr=image_arr,
            mask_arr=mask_arr,
            prompt=prompt,
            target_size=target_size,
            wrap_x=wrap_x,
            feather_px=feather_px,
            **kwargs
        )

        result_dtype_str = "float32" if result.dtype == np.float32 else "uint8"
        return result.tobytes(), result_dtype_str, tuple(result.shape)
