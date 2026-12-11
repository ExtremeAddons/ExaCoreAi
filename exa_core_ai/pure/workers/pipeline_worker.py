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


_TREE_DESC = "ImagePipelineWorker: entry-point bridge per l'orchestratore (registry engine + manifest + run/3-step su buffer byte)."
import json
import os
import numpy as np
from image_pipeline.orchestrator import ImageAIOrchestrator
from image_pipeline.upscaler import AdaptiveUpscaler


def _get_engine_registry() -> dict:
    from osor_sdxl_handler import OsorSdxlEngine
    from lama_handler import LamaInpainter
    return {
        'osor_sdxl': OsorSdxlEngine,
        'lama': LamaInpainter,
    }


def _load_model_manifest(model_path: str) -> dict:
    candidates = []
    if os.path.isdir(model_path):
        candidates.append(os.path.join(model_path, 'model_manifest.json'))
    else:
        stem, _ = os.path.splitext(model_path)
        candidates.append(f'{stem}.json')
        candidates.append(os.path.join(os.path.dirname(model_path), 'model_manifest.json'))

    for path in candidates:
        if os.path.isfile(path):
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
    return {}


def select_engine(model_path: str):
    registry = _get_engine_registry()
    manifest = _load_model_manifest(model_path)
    declared_engine = str(manifest.get('engine', '')).strip().lower()

    if declared_engine:
        engine_cls = registry.get(declared_engine)
        if engine_cls is None:
            raise ValueError(
                f"Engine '{declared_engine}' dichiarato in model_manifest.json non registrato. "
                f"Engine disponibili: {list(registry.keys())}"
            )
        return engine_cls(model_path, config=manifest)

    for engine_cls in registry.values():
        if engine_cls.can_handle(model_path):
            return engine_cls(model_path, config=manifest)

    raise ValueError(f'Nessun engine AI compatibile trovato per il modello: {model_path}')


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
        self._job_state = None

    def _rebuild_arrays(self, image_bytes, mask_bytes, image_dtype, shape):
        """Ricostruisce gli array NumPy dai byte grezzi (shape obbligatoria)."""
        if shape is None or len(shape) < 2:
            raise ValueError("shape (h, w[, c]) obbligatoria per ricostruire gli array.")
        h, w = int(shape[0]), int(shape[1])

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
        return image_arr, mask_arr

    def prepare_step(self, image_bytes, mask_bytes, image_dtype="uint8", shape=None, wrap_x=False):
        """Fase 1 (preprocess): crop/tone map/downscale. Salva lo stato del job sull'istanza."""
        image_arr, mask_arr = self._rebuild_arrays(image_bytes, mask_bytes, image_dtype, shape)
        if image_arr is None:
            raise ValueError("prepare_step richiede un'immagine sorgente (inpainting locale).")
        self._job_state = self.orchestrator.prepare_local_inpainting(image_arr, mask_arr, wrap_x=wrap_x)
        return True

    def infer_step(self, prompt="", **kwargs):
        """Fase 2 (inference GPU): esegue il passo lungo usando lo stato di prepare_step."""
        if self._job_state is None:
            raise ValueError("infer_step senza prepare_step: nessun job in corso.")
        self.orchestrator.infer_local_inpainting(self._job_state, prompt=prompt, **kwargs)
        return True

    def finish_step(self, target_size=None, feather_px=16):
        """Fase 3 (postprocess): upscale/inverse tone map/stitch. Pulisce lo stato del job.

        Returns:
            tuple: (result_bytes, result_dtype_str, result_shape).
        """
        if self._job_state is None:
            raise ValueError("finish_step senza prepare_step: nessun job in corso.")
        try:
            result = self.orchestrator.finish_local_inpainting(
                self._job_state, target_size=target_size, feather_px=feather_px)
        finally:
            self._job_state = None

        result_dtype_str = "float32" if result.dtype == np.float32 else "uint8"
        return result.tobytes(), result_dtype_str, tuple(result.shape)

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
        image_arr, mask_arr = self._rebuild_arrays(image_bytes, mask_bytes, image_dtype, shape)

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
