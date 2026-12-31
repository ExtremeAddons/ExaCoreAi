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


_TREE_DESC = "ImagePipelineWorker: entry-point bridge per l'orchestratore (registry engine + manifest + run/3-step su buffer byte/SharedMemory)."
import gc
import json
import os
import time
from contextlib import ExitStack

import numpy as np
from image_pipeline.exr_codec import ExrCodec
from image_pipeline.orchestrator import ImageAIOrchestrator
from image_pipeline.upscaler import AdaptiveUpscaler
from progress_reporter import ProgressReporter
from shm_utils import ShmKeeper, open_shm_array, read_shm_array
from upscaler_handler import StageUpscaler, discover_upscalers


def _get_engine_registry() -> dict:
    from sdxl_inpainting_handler import SdxlInpaintingEngine
    return {
        'sdxl_inpaint': SdxlInpaintingEngine,
        'sdxl_inpainting': SdxlInpaintingEngine,
        'sdxl': SdxlInpaintingEngine,
    }


def _load_model_manifest(model_path) -> dict:
    """Carica model_manifest.json per path cartella/file; per bundle dict non c'e' manifest."""
    if isinstance(model_path, dict):
        return {}
    if not isinstance(model_path, (str, bytes, os.PathLike)):
        return {}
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

    seen = set()
    for engine_cls in registry.values():
        if engine_cls in seen:
            continue
        seen.add(engine_cls)
        if engine_cls.can_handle(model_path):
            return engine_cls(model_path, config=manifest)

    raise ValueError(f'Nessun engine AI compatibile trovato per il modello: {model_path}')


def _normalized_uv_bounds(placement):
    """Bounds normalizzati (u0, v0, u_span, v_span) della pezza croppata sul frame full.

    placement viene dall'orchestratore: {'crop_coords': (x0, y0, x1, y1) top-down,
    'shift_x': int, 'full_shape': (full_h, full_w)}. Il wrap orizzontale del bordo 360
    è già assorbito dal modulo su u0.
    """
    x0, y0, x1, y1 = placement['crop_coords']
    shift_x = int(placement.get('shift_x', 0))
    full_h, full_w = int(placement['full_shape'][0]), int(placement['full_shape'][1])
    u0 = ((int(x0) - shift_x) % full_w) / float(full_w)
    u_span = (int(x1) - int(x0)) / float(full_w)
    v0 = (full_h - int(y1)) / float(full_h)
    v_span = (int(y1) - int(y0)) / float(full_h)
    return (u0, v0, u_span, v_span)


def _close_engine_stage_worker(engine):
    """Chiama close_stage_worker() sull'engine se presente e chiamabile (ignora errori)."""
    closer = getattr(engine, 'close_stage_worker', None)
    if callable(closer):
        try:
            closer()
        except Exception:
            pass


class ImagePipelineWorker:
    """Entry-point istanziabile via bridge.instantiate: esegue la pipeline completa su buffer byte.

    Attributi:
        engine (BaseAIEngine): modello AI selezionato al costruttore.
        orchestrator (ImageAIOrchestrator): pipeline tone mapping/crop/upscale/infer.
    """

    def __init__(self, model_path, progress_file=None, log_path='', upscaler_paths=None):
        """Carica il modello e prepara l'orchestratore con upscaler adattivo (2x/4x ONNX se presenti).

        Args:
            model_path (str | dict): bundle dei moduli SDXL (dict) o cartella modello (str).
            progress_file (str | None): JSON di stato live del job, scritto dal ProgressReporter.
            log_path (str): percorso del log stderr del bridge, pubblicato per la UI.
            upscaler_paths (list | dict | None): percorsi espliciti dei modelli di upscaling.
        """
        self.model_path = model_path
        self._output_shm_keeper = ShmKeeper()
        self.engine = select_engine(model_path)
        up_model_root = model_path.get('unet') if isinstance(model_path, dict) else model_path
        up_2x, up_4x = discover_upscalers(up_model_root, upscaler_paths=upscaler_paths)
        runner = getattr(self.engine, 'stage_runner', None)
        if runner is not None:
            # Ogni stadio pesante (incluso l'upscaler) gira in un processo figlio isolato.
            if up_2x is not None:
                up_2x = StageUpscaler(
                    up_2x.model_path, up_2x.scale, runner,
                    provider_getter=lambda: getattr(self.engine, '_provider', None))
            if up_4x is not None:
                up_4x = StageUpscaler(
                    up_4x.model_path, up_4x.scale, runner,
                    provider_getter=lambda: getattr(self.engine, '_provider', None))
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

    def _shm_keeper(self):
        """ShmKeeper lazy: sopravvive anche a sottoclassi di test che non chiamano __init__."""
        keeper = getattr(self, '_output_shm_keeper', None)
        if keeper is None:
            keeper = ShmKeeper()
            self._output_shm_keeper = keeper
        return keeper

    def release_output_shm(self):
        """Rilascia gli handle SharedMemory degli output di finish_step (Windows-safe)."""
        keeper = getattr(self, '_output_shm_keeper', None)
        if keeper is not None:
            keeper.release_all()

    def __del__(self):
        try:
            self.release_output_shm()
        except Exception:
            pass

    def _total_steps(self):
        """Numero totale di step della UI: 7 per lo stadio SDXL (text/VAE/UNet/decoder), 3 per il resto."""
        if type(self.engine).__name__ == 'SdxlInpaintingEngine':
            return 7
        return 3

    def _close_stage_worker(self):
        """Termina il processo figlio persistente dell'engine (se l'engine lo espone)."""
        _close_engine_stage_worker(self.engine)

    def _rebuild_arrays(self, image_bytes, mask_bytes, image_dtype, shape,
                        image_shm=None, mask_shm=None, shm_stack=None):
        """Ricostruisce gli array NumPy: SharedMemory (primario) > byte grezzi (unit test/immagini piccole).

        Con `shm_stack` (ExitStack) gli array SharedMemory sono viste zero-copy aperte sul
        segmento esistente (chiuse all'uscita dallo stack); senza stack resta la copia diretta.
        """
        if shape is None or len(shape) < 2:
            raise ValueError("shape (h, w[, c]) obbligatoria per ricostruire gli array.")
        h, w = int(shape[0]), int(shape[1])

        img_dtype = np.float32 if str(image_dtype).lower() == "float32" else np.uint8
        channels = int(shape[2]) if len(shape) > 2 and shape[2] else 3

        image_arr = None
        if image_shm is not None:
            if shm_stack is not None:
                image_arr = shm_stack.enter_context(open_shm_array(image_shm))
            else:
                image_arr = read_shm_array(image_shm)
        elif image_bytes:
            image_arr = np.frombuffer(image_bytes, dtype=img_dtype).reshape((h, w, channels))
        if image_arr is not None and image_arr.ndim == 2:
            image_arr = image_arr[..., None]

        mask_arr = None
        if mask_shm is not None:
            if shm_stack is not None:
                mask_arr = shm_stack.enter_context(open_shm_array(mask_shm))
            else:
                mask_arr = read_shm_array(mask_shm)
        elif mask_bytes:
            mask_arr = np.frombuffer(mask_bytes, dtype=np.uint8).reshape((h, w))
        if mask_arr is not None and mask_arr.ndim == 3:
            mask_arr = mask_arr[..., 0]

        return image_arr, mask_arr

    def prepare_step(self, image_bytes, mask_bytes, image_dtype="uint8", shape=None, wrap_x=False,
                     feather_px=16, input_info='', progress_file=None, log_path='', engine_options=None,
                     image_shm=None, mask_shm=None, projection=None):
        """Fase 1 (preprocess): crop/tone map/downscale. Salva lo stato del job sull'istanza.

        feather_px: raggio esterno della sfumatura (pad minimo del crop + dilatazione
        della maschera di inference). progress_file/log_path: per istanze worker riusate
        (già costruite), aggiorna i path del ProgressReporter prima di pubblicare lo stato live.
        projection: proiezione esplicita ('flat' | 'equirectangular'); quando None viene
        letta da engine_options oppure dedotta dal legacy wrap_x.
        image_shm/mask_shm (dict {name, shape, dtype}: trasferimento primario in RAM) oppure
        image_bytes/mask_bytes (byte grezzi, solo per unit test / immagini piccole).
        """
        self.release_output_shm()
        try:
            if progress_file or log_path:
                if progress_file:
                    self.reporter.progress_file = progress_file
                self.reporter.log_path = str(log_path or '')
                self.reporter.state['log_path'] = self.reporter.log_path

            with ExitStack() as shm_stack:
                image_arr, mask_arr = self._rebuild_arrays(image_bytes, mask_bytes, image_dtype, shape,
                                                            image_shm=image_shm, mask_shm=mask_shm,
                                                            shm_stack=shm_stack)
                if image_arr is None:
                    raise ValueError("prepare_step richiede un'immagine sorgente (inpainting locale).")

                h, w = image_arr.shape[0], image_arr.shape[1]
                info = str(input_info or '') or f'{w}x{h} {image_arr.dtype.name}'
                self.reporter.reset(keep_ort=bool(getattr(self.engine, '_ort_info', None)))
                self.reporter.update(phase='preparing', stage='prep', label='Preparing crop & tone map...',
                                     step=1, total_steps=self._total_steps(), input_info=info)

                t0 = time.monotonic()
                state = self.orchestrator.prepare_local_inpainting(
                    image_arr, mask_arr, wrap_x=wrap_x, feather_px=feather_px,
                    engine_options=engine_options, projection=projection)
                # crop_mask può essere una vista su mask_arr: si rende indipendente prima di
                # chiudere qualsiasi SharedMemory (evita BufferError).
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
        except Exception:
            self._close_stage_worker()
            raise

    def infer_step(self, prompt="", engine_options=None, **kwargs):
        """Fase 2 (inference GPU): esegue il passo lungo usando lo stato di prepare_step."""
        try:
            if self._job_state is None:
                raise ValueError("infer_step senza prepare_step: nessun job in corso.")
            self.orchestrator.infer_local_inpainting(self._job_state, prompt=prompt, reporter=self.reporter,
                                                     engine_options=engine_options, **kwargs)
            ort_info = getattr(self.engine, '_ort_info', None)
            if isinstance(ort_info, dict) and ort_info:
                try:
                    self.reporter.publish_ort_info(ort_info)
                except Exception:
                    pass
            return True
        except Exception:
            self._close_stage_worker()
            raise

    def finish_step(self, target_size=None, feather_px=16, return_cropped=False, engine_options=None):
        """Fase 3 (postprocess): upscale/inverse tone map/stitch. Pulisce lo stato del job.

        Args:
            return_cropped (bool): se True restituisce la sola pezza RGBA croppata
                (trasferita in RAM via SharedMemory) con i metadati di posizionamento.

        Returns:
            tuple: (result_bytes, result_dtype_str, result_shape);
                con return_cropped=True un dict:
                {'patch_shm': {name, shape, dtype} | None, 'dtype': str, 'shape': tuple,
                 'placement': dict | None, 'uv_bounds': (u0, v0, u_span, v_span) | None}.
        """
        if self._job_state is None:
            raise ValueError("finish_step senza prepare_step: nessun job in corso.")
        src_dtype = self._job_state.get('src_dtype', np.uint8)
        # Catturato prima del reset dello stato: il seed usato dall'engine viaggia
        # nel risultato (ramo return_cropped) per il rebuild deterministico.
        used_seed = int(self._job_state.get('used_seed', 0) or 0)
        self.reporter.update(phase='finishing', stage='post', label='Post processing & feather...',
                             step=self._total_steps(), total_steps=self._total_steps())
        t0 = time.monotonic()
        try:
            result = self.orchestrator.finish_local_inpainting(
                self._job_state, target_size=target_size, feather_px=feather_px,
                reporter=self.reporter, return_cropped=return_cropped, engine_options=engine_options)
        finally:
            self._job_state = None
            self._close_stage_worker()
            gc.collect()

        self.reporter.record_timing('post', time.monotonic() - t0)
        self.reporter.update(stage='transfer', label='Transferring result to Blender...', percent=100, detail='done')

        if return_cropped:
            patch_rgba, placement = result
            if patch_rgba is None:
                return {'patch_shm': None, 'exr_shm': None,
                        'dtype': "float32" if src_dtype == np.float32 else "uint8",
                        'shape': (0, 0, 4), 'placement': None, 'uv_bounds': None,
                        'used_seed': used_seed}
            uv_bounds = _normalized_uv_bounds(placement)
            patch_dtype_str = "float32" if patch_rgba.dtype == np.float32 else "uint8"
            patch_h, patch_w = int(patch_rgba.shape[0]), int(patch_rgba.shape[1])
            if patch_dtype_str == "float32":
                # EXR patch-only (dimensione = regione inpaintata): il datablock risultato
                # e' la sola pezza; il posizionamento sulla sfera 360° è compito del
                # remap UV nel layer (uv_bounds/placement restano nel payload).
                # ZIP va mantenuto: il lato Blender impacchetta questi byte grezzi come
                # file immagine del datablock (pack(data=exr_bytes), senza ricomprimerli).
                exr_bytes = ExrCodec.encode_bytes(patch_rgba, compression='ZIP', half_float=True)
                exr_shm = self._shm_keeper().write(np.frombuffer(exr_bytes, dtype=np.uint8))
                del exr_bytes, patch_rgba
                gc.collect()
                return {'patch_shm': None, 'exr_shm': exr_shm,
                        'dtype': 'float32',
                        'shape': (int(patch_h), int(patch_w), 4),
                        'placement': placement, 'uv_bounds': uv_bounds,
                        'used_seed': used_seed}
            shm_info = self._shm_keeper().write(patch_rgba)
            return {'patch_shm': shm_info, 'exr_shm': None, 'dtype': patch_dtype_str,
                    'shape': tuple(patch_rgba.shape), 'placement': placement,
                    'uv_bounds': uv_bounds, 'used_seed': used_seed}

        result_dtype_str = "float32" if result.dtype == np.float32 else "uint8"
        return result.tobytes(), result_dtype_str, tuple(result.shape)

    def run(self, image_bytes, mask_bytes, image_dtype="uint8", shape=None,
            prompt="", target_size=None, wrap_x=False, feather_px=16, engine_options=None,
            projection=None, **kwargs):
        """Esegue la pipeline e restituisce i byte del risultato con dtype e shape.

        Args:
            image_bytes (bytes | None): pixel grezzi dell'immagine sorgente.
            mask_bytes (bytes | None): pixel grezzi della maschera uint8 (h, w); None per generazione intera.
            image_dtype (str): dtype dei byte immagine ("uint8" o "float32").
            shape (tuple): dimensioni (h, w, c) dell'immagine sorgente.
            prompt (str): prompt testuale per i motori di generazione.
            target_size (tuple | None): dimensione (w, h) del risultato; default = crop o native_size.
            wrap_x (bool): gestione wrap-around 360 per HDRI equirettangolari (legacy, usato se projection=None).
            projection (str | None): proiezione esplicita ('flat' | 'equirectangular'); quando None
                viene letta da engine_options oppure dedotta da wrap_x.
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
            projection=projection,
            **kwargs
        )

        result_dtype_str = "float32" if result.dtype == np.float32 else "uint8"
        return result.tobytes(), result_dtype_str, tuple(result.shape)
