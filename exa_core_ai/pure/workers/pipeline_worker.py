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
import multiprocessing.shared_memory as _shm
import os
import time
import numpy as np
from image_pipeline.orchestrator import ImageAIOrchestrator
from image_pipeline.upscaler import AdaptiveUpscaler
from progress_reporter import ProgressReporter
from upscaler_handler import discover_upscalers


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


def _open_shared_array(shm_info, fallback_dtype):
    """Apre un blocco SharedMemory (create=False) e restituisce una copia NumPy indipendente.

    Solo il processo Blender creatore deve chiamare shm.unlink(): qui si fa solo close()
    e si evita che il resource_tracker di Python (che per default registra e unlink i
    blocchi aperti) lo elimini indebitamente su Linux/macOS.
    """
    name = shm_info['name']
    shape = tuple(shm_info['shape'])
    dtype = np.dtype(shm_info.get('dtype') or fallback_dtype)
    try:
        shm = _shm.SharedMemory(name=name, create=False, track=False)
    except TypeError:
        shm = _shm.SharedMemory(name=name, create=False)
        try:
            from multiprocessing import resource_tracker
            resource_tracker.unregister(shm._name, 'shared_memory')
        except Exception:
            pass
    try:
        arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        return np.array(arr, copy=True)
    finally:
        shm.close()


class ImagePipelineWorker:
    """Entry-point istanziabile via bridge.instantiate: esegue la pipeline completa su buffer byte.

    Attributi:
        engine (BaseAIEngine): modello AI selezionato al costruttore.
        orchestrator (ImageAIOrchestrator): pipeline tone mapping/crop/upscale/infer.
    """

    def __init__(self, model_path, progress_file=None, log_path=''):
        """Carica il modello e prepara l'orchestratore con upscaler adattivo (2x/4x ONNX se presenti).

        Args:
            model_path (str): percorso del modello o della cartella modello.
            progress_file (str | None): JSON di stato live del job, scritto dal ProgressReporter.
            log_path (str): percorso del log stderr del bridge, pubblicato per la UI.
        """
        self.model_path = model_path
        self.engine = select_engine(model_path)
        up_2x, up_4x = discover_upscalers(model_path)
        self.orchestrator = ImageAIOrchestrator(
            self.engine,
            AdaptiveUpscaler(upscaler_2x=up_2x, upscaler_4x=up_4x),
        )
        self._job_state = None
        self.reporter = ProgressReporter(progress_file, log_path=log_path)
        ort_info = getattr(self.engine, '_ort_info', None)
        if isinstance(ort_info, dict) and ort_info:
            try:
                self.reporter.publish_ort_info(ort_info)
            except Exception:
                pass

    def _total_steps(self):
        """Numero totale di step della UI: 7 per OSOR SDXL (stadio extra), 3 per gli altri engine."""
        if type(self.engine).__name__ == 'OsorSdxlEngine':
            return 7
        return 3

    def _rebuild_arrays(self, image_bytes, mask_bytes, image_dtype, shape,
                        image_shm=None, mask_shm=None, image_path=None, mask_path=None):
        """Ricostruisce gli array NumPy: SharedMemory (RAM) > file .npy > byte grezzi."""
        if shape is None or len(shape) < 2:
            raise ValueError("shape (h, w[, c]) obbligatoria per ricostruire gli array.")
        h, w = int(shape[0]), int(shape[1])

        img_dtype = np.float32 if str(image_dtype).lower() == "float32" else np.uint8
        channels = int(shape[2]) if len(shape) > 2 and shape[2] else 3

        image_arr = None
        if image_shm is not None:
            image_arr = _open_shared_array(image_shm, img_dtype)
        elif image_path is not None:
            image_arr = np.load(image_path, allow_pickle=False)
        elif image_bytes:
            image_arr = np.frombuffer(image_bytes, dtype=img_dtype).reshape((h, w, channels))
        if image_arr is not None and image_arr.ndim == 2:
            image_arr = image_arr[..., None]

        mask_arr = None
        if mask_shm is not None:
            mask_arr = _open_shared_array(mask_shm, np.uint8)
        elif mask_path is not None:
            mask_arr = np.load(mask_path, allow_pickle=False)
        elif mask_bytes:
            mask_arr = np.frombuffer(mask_bytes, dtype=np.uint8).reshape((h, w))
        if mask_arr is not None and mask_arr.ndim == 3:
            mask_arr = mask_arr[..., 0]

        return image_arr, mask_arr

    def prepare_step(self, image_bytes, mask_bytes, image_dtype="uint8", shape=None, wrap_x=False,
                     feather_px=16, input_info='', progress_file=None, log_path='', engine_options=None,
                     image_shm=None, mask_shm=None, image_path=None, mask_path=None):
        """Fase 1 (preprocess): crop/tone map/downscale. Salva lo stato del job sull'istanza.

        feather_px: raggio esterno della sfumatura (pad minimo del crop + dilatazione
        della maschera di inference). progress_file/log_path: per istanze worker riusate
        (già costruite), aggiorna i path del ProgressReporter prima di pubblicare lo stato live.
        image_shm/mask_shm (dict {name, shape, dtype}) e image_path/mask_path sono trasporti
        IPC opzionali in alternativa a image_bytes/mask_bytes (retrocompatibili con run()/test).
        """
        if progress_file or log_path:
            if progress_file:
                self.reporter.progress_file = progress_file
            self.reporter.log_path = str(log_path or '')
            self.reporter.state['log_path'] = self.reporter.log_path

        image_arr, mask_arr = self._rebuild_arrays(image_bytes, mask_bytes, image_dtype, shape,
                                                    image_shm=image_shm, mask_shm=mask_shm,
                                                    image_path=image_path, mask_path=mask_path)
        if image_arr is None:
            raise ValueError("prepare_step richiede un'immagine sorgente (inpainting locale).")

        h, w = image_arr.shape[0], image_arr.shape[1]
        info = str(input_info or '') or f'{w}x{h} {image_arr.dtype.name}'
        self.reporter.reset(keep_ort=bool(getattr(self.engine, '_ort_info', None)))
        self.reporter.update(phase='preparing', stage='prep', label='Preparing crop & tone map...',
                             step=1, total_steps=self._total_steps(), input_info=info)

        t0 = time.monotonic()
        state = self.orchestrator.prepare_local_inpainting(image_arr, mask_arr, wrap_x=wrap_x, feather_px=feather_px,
                                                           engine_options=engine_options)
        # crop_mask può essere una vista su mask_arr (RegionCropper.extract): si rende
        # indipendente prima di chiudere qualsiasi SharedMemory (evita BufferError).
        if state.get('crop_mask') is not None:
            state['crop_mask'] = np.array(state['crop_mask'], copy=True)
        if state.get('infer_crop_mask') is not None:
            state['infer_crop_mask'] = np.array(state['infer_crop_mask'], copy=True)
        self._job_state = state

        ctx = state.get('ctx')
        crop_parts = []
        try:
            crop_size = getattr(ctx, 'crop_size', None)
            in_img = state.get('in_img')
            if crop_size:
                cw, ch = crop_size
                crop_parts.append(f'{cw}x{ch}')
                if in_img is not None:
                    iw, ih = int(in_img.shape[1]), int(in_img.shape[0])
                    if (cw, ch) != (iw, ih):
                        crop_parts.append(f'-> {iw}x{ih}')
        except Exception:
            pass
        self.reporter.update(
            input_info=(info + ' HDR') if getattr(ctx, 'is_hdr', False) else info,
            crop_info=' '.join(crop_parts))
        self.reporter.record_timing('prep', time.monotonic() - t0)
        return True

    def infer_step(self, prompt="", engine_options=None, **kwargs):
        """Fase 2 (inference GPU): esegue il passo lungo usando lo stato di prepare_step."""
        if self._job_state is None:
            raise ValueError("infer_step senza prepare_step: nessun job in corso.")
        self.orchestrator.infer_local_inpainting(self._job_state, prompt=prompt, reporter=self.reporter,
                                                 engine_options=engine_options, **kwargs)
        return True

    def finish_step(self, target_size=None, feather_px=16, return_cropped=False, engine_options=None):
        """Fase 3 (postprocess): upscale/inverse tone map/stitch. Pulisce lo stato del job.

        Args:
            return_cropped (bool): se True restituisce la sola pezza RGBA croppata
                con i metadati di posizionamento (4-tupla) invece della tela piena.

        Returns:
            tuple: (result_bytes, result_dtype_str, result_shape);
                con return_cropped=True (result_bytes, result_dtype_str, result_shape, placement).
        """
        if self._job_state is None:
            raise ValueError("finish_step senza prepare_step: nessun job in corso.")
        src_dtype = self._job_state.get('src_dtype', np.uint8)
        self.reporter.update(phase='finishing', stage='post', label='Post processing & feather...',
                             step=self._total_steps(), total_steps=self._total_steps())
        t0 = time.monotonic()
        try:
            result = self.orchestrator.finish_local_inpainting(
                self._job_state, target_size=target_size, feather_px=feather_px,
                reporter=self.reporter, return_cropped=return_cropped, engine_options=engine_options)
        finally:
            self._job_state = None

        self.reporter.record_timing('post', time.monotonic() - t0)
        self.reporter.update(stage='transfer', label='Transferring result to Blender...', percent=100, detail='done')

        if return_cropped:
            patch_rgba, placement = result
            if patch_rgba is None:
                return (b'', "float32" if src_dtype == np.float32 else "uint8", (0, 0, 4), None)
            patch_dtype_str = "float32" if patch_rgba.dtype == np.float32 else "uint8"
            return patch_rgba.tobytes(), patch_dtype_str, tuple(patch_rgba.shape), placement

        result_dtype_str = "float32" if result.dtype == np.float32 else "uint8"
        return result.tobytes(), result_dtype_str, tuple(result.shape)

    def run(self, image_bytes, mask_bytes, image_dtype="uint8", shape=None,
            prompt="", target_size=None, wrap_x=False, feather_px=16, engine_options=None, **kwargs):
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
            engine_options=engine_options,
            **kwargs
        )

        result_dtype_str = "float32" if result.dtype == np.float32 else "uint8"
        return result.tobytes(), result_dtype_str, tuple(result.shape)
