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


_TREE_DESC = 'LamaEngine (BaseAIEngine): inpainting Big LaMa ONNX (smile_forge matmul FFT) a risoluzione rettangolare dinamica multipla di 8.'
import gc
import os
import sys
import time

import numpy as np

from image_pipeline.base_engine import BaseAIEngine
from ort_session import create_ort_session, resolve_ort_cache_dir, run_oom_safe

# File tipici del bundle OSOR SDXL: non appartengono a un modello LaMa.
_OSOR_ONNX_NAMES = frozenset({'unet.onnx', 'vae_encoder.onnx', 'vae_decoder.onnx'})

_ORT_TYPE_TO_NP = {
    'tensor(float16)': np.float16,
    'tensor(float)': np.float32,
    'tensor(double)': np.float64,
    'tensor(int64)': np.int64,
    'tensor(int32)': np.int32,
}


def _cast_to_ort_input(arr, ort_input):
    target_dtype = _ORT_TYPE_TO_NP.get(getattr(ort_input, 'type', ''), np.float32)
    return np.ascontiguousarray(arr.astype(target_dtype))


class LamaEngine(BaseAIEngine):
    """Engine di inpainting LaMa ONNX (variante smile_forge matmul FFT).

    Modello a file singolo (.onnx) o cartella contenente un solo .onnx non OSOR.
    La risoluzione di inferenza segue l'aspect ratio del crop, allineata a un
    multiplo di 8; la sessione ONNX resta in cache tra le regioni dello stesso
    job (multi-componente) e viene rilasciata da release_models().
    """

    DEFAULT_NATIVE_SIZE = (1024, 1024)
    supports_rectangular = True
    dilate_mask_for_feather = True

    DEFAULT_MAX_SIDE = 1024
    MIN_MAX_SIDE = 512
    MAX_MAX_SIDE = 2048
    MIN_INFER_SIDE = 64
    ALIGN_MULTIPLE = 8

    # Default di classe: funziona anche su istanze costruite via __new__ (unit test).
    _session_cache = None

    @staticmethod
    def _onnx_candidates(folder):
        """File .onnx non-OSOR dentro `folder`, in ordine deterministico."""
        candidates = []
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            return candidates
        for name in names:
            if not name.lower().endswith('.onnx'):
                continue
            if name.lower() in _OSOR_ONNX_NAMES:
                continue
            full = os.path.join(folder, name)
            if os.path.isfile(full):
                candidates.append(full)
        return candidates

    @classmethod
    def _resolve_model_file(cls, model_path):
        """Percorso del file .onnx effettivo (diretto se file, primo candidato se cartella)."""
        if not model_path:
            return None
        if os.path.isdir(model_path):
            candidates = cls._onnx_candidates(model_path)
            return candidates[0] if candidates else None
        if os.path.isfile(model_path) and str(model_path).lower().endswith('.onnx'):
            return model_path
        return None

    @classmethod
    def can_handle(cls, model_path: str) -> bool:
        if not model_path:
            return False
        if os.path.isdir(model_path):
            return len(cls._onnx_candidates(model_path)) == 1
        if not (os.path.isfile(model_path) and str(model_path).lower().endswith('.onnx')):
            return False
        return os.path.basename(str(model_path)).lower() not in _OSOR_ONNX_NAMES

    def __init__(self, model_path: str, provider=None, config=None):
        self.model_path = model_path
        self.config = config or {}

        self._model_path = self._resolve_model_file(model_path)
        if not self._model_path:
            raise FileNotFoundError(
                f'Modello LaMa ONNX non trovato in {model_path} (atteso un file .onnx non OSOR).')

        native_cfg = self.config.get('native_size')
        if isinstance(native_cfg, (list, tuple)) and len(native_cfg) == 2:
            self._native_size = (int(native_cfg[0]), int(native_cfg[1]))
        else:
            self._native_size = self.DEFAULT_NATIVE_SIZE

        self._provider = provider
        self._cache_dir = resolve_ort_cache_dir(self._model_path)
        self._session_cache = None
        self.last_pred_alpha = None
        self.last_used_seed = 0

    @property
    def native_size(self):
        return getattr(self, '_native_size', self.DEFAULT_NATIVE_SIZE)

    def release_models(self):
        """Rilascia la sessione LaMa tenuta in cache tra le regioni di uno stesso job."""
        if self._session_cache is not None:
            self._session_cache = None
            gc.collect()

    @classmethod
    def _align_to_multiple(cls, value, multiple=None, minimum=None):
        mult = int(multiple or cls.ALIGN_MULTIPLE)
        min_v = int(minimum or cls.MIN_INFER_SIDE)
        aligned = int(round(float(value) / float(mult))) * mult
        return max(min_v, aligned)

    def _resolve_max_side(self, engine_options=None):
        opts = dict(engine_options or {})
        raw = opts.get('max_side')
        if raw is None:
            raw = (getattr(self, 'config', None) or {}).get('max_side', self.DEFAULT_MAX_SIDE)
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = self.DEFAULT_MAX_SIDE
        return max(self.MIN_MAX_SIDE, min(self.MAX_MAX_SIDE, value))

    def resolve_infer_size(self, crop_wh, engine_options=None) -> tuple[int, int]:
        """Risoluzione rettangolare dinamica: aspect del crop, long side <= max_side, multipli di 8."""
        max_side = self._resolve_max_side(engine_options)
        cw = max(1, int(crop_wh[0]))
        ch = max(1, int(crop_wh[1]))
        long_side = max(cw, ch)
        scale = 1.0
        if long_side > max_side:
            scale = float(max_side) / float(long_side)
        elif long_side < self.MIN_INFER_SIDE:
            scale = float(self.MIN_INFER_SIDE) / float(long_side)
        raw_w = float(cw) * scale
        raw_h = float(ch) * scale
        tw = self._align_to_multiple(raw_w)
        th = self._align_to_multiple(raw_h)
        return (tw, th)

    def _mark_cpu_fallback(self, info, timing_key, reporter):
        """Sticky CPU: on the first ORT runtime OOM every later run of the job uses the CPU."""
        self._provider = 'CPUExecutionProvider'
        if isinstance(info, dict):
            info['is_cpu_fallback'] = True
            info['fallback_reason'] = 'ORT runtime OOM -> CPU (sticky per job)'
        self._publish_ort_info(reporter, info, timing_key)

    @staticmethod
    def _publish_ort_info(reporter, info, timing_key):
        """Pubblica device/provider/fallback del caricamento ORT nel reporter (se presente)."""
        if reporter is None or not isinstance(info, dict) or not info:
            return
        try:
            reporter.publish_ort_info(info)
            reporter.record_timing(timing_key, info.get('load_seconds') or 0.0)
        except Exception:
            pass

    @staticmethod
    def _input_channels(ort_input):
        """Numero di canali inferito dalla shape dinamica (None se non determinabile)."""
        shape = getattr(ort_input, 'shape', None) or []
        try:
            rank = len(shape)
        except TypeError:
            return None
        if rank == 4 and isinstance(shape[1], int):
            return int(shape[1])
        if rank == 3 and isinstance(shape[0], int):
            return int(shape[0])
        for dim in shape:
            if isinstance(dim, int) and dim in (1, 3):
                return int(dim)
        return None

    @classmethod
    def _pick_io_inputs(cls, inputs):
        """Individua (input immagine, input maschera) dai metadati dinamici del grafo ONNX."""
        names = [inp.name for inp in inputs]
        image_inp = None
        mask_inp = None

        for inp in inputs:
            low = str(inp.name).lower()
            if mask_inp is None and 'mask' in low:
                mask_inp = inp
            elif image_inp is None and ('image' in low or 'img' in low) and 'mask' not in low:
                image_inp = inp

        for inp in inputs:
            if inp is image_inp or inp is mask_inp:
                continue
            channels = cls._input_channels(inp)
            if channels == 3 and image_inp is None:
                image_inp = inp
            elif channels == 1 and mask_inp is None:
                mask_inp = inp

        if image_inp is None:
            for inp in inputs:
                if inp is not mask_inp:
                    image_inp = inp
                    break
        if mask_inp is None:
            for inp in inputs:
                if inp is not image_inp:
                    mask_inp = inp
                    break

        if image_inp is None:
            raise RuntimeError(
                f'Nessun input immagine trovato nel modello LaMa; input disponibili: {names}')
        if mask_inp is None:
            raise RuntimeError(
                f'Nessun input maschera trovato nel modello LaMa; input disponibili: {names}')
        return image_inp, mask_inp

    @staticmethod
    def _normalize_output(out):
        """Output ONNX -> uint8 HxWx3; gestisce range [0..1] e [0..255] e layout NCHW/NHWC."""
        arr = np.asarray(out)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3:
            if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                arr = np.transpose(arr, (1, 2, 0))
            if arr.shape[-1] == 1:
                arr = np.repeat(arr, 3, axis=2)
            elif arr.shape[-1] > 3:
                arr = arr[..., :3]
        elif arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)

        arr = arr.astype(np.float32, copy=False)
        if arr.size == 0:
            return np.zeros(arr.shape, dtype=np.uint8)
        if float(np.nanmax(arr)) > 2.0:
            arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0), 0.0, 255.0)
        else:
            arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0) * 255.0
        return np.ascontiguousarray(np.rint(arr).astype(np.uint8))

    def _get_or_create_session(self, reporter):
        """Sessione ORT cacheata per istanza (riusata su piu' regioni dello stesso job)."""
        if self._session_cache is not None:
            return self._session_cache, None
        info = {}
        sess = create_ort_session(self._model_path, provider=self._provider,
                                  cache_dir=self._cache_dir, info_out=info)
        self._session_cache = sess
        self._publish_ort_info(reporter, info, 'lama_load')
        return sess, info

    def infer(self, image_u8=None, mask_u8=None, prompt='', **kwargs):
        from PIL import Image

        self.last_pred_alpha = None
        self.last_used_seed = 0
        reporter = kwargs.get('reporter')
        opts = dict(kwargs.get('engine_options') or {})

        if image_u8 is None:
            raise ValueError('LamaEngine.infer richiede image_u8 (nessuna generazione da zero).')
        image_u8 = np.asarray(image_u8)
        if image_u8.ndim == 2:
            image_u8 = np.repeat(image_u8[..., None], 3, axis=2)
        if image_u8.ndim == 3 and image_u8.shape[2] > 3:
            image_u8 = image_u8[..., :3]
        in_h, in_w = int(image_u8.shape[0]), int(image_u8.shape[1])

        if mask_u8 is None:
            mask_u8 = np.full((in_h, in_w), 255, dtype=np.uint8)
        else:
            mask_u8 = np.asarray(mask_u8)
            if mask_u8.ndim == 3:
                mask_u8 = mask_u8[..., 0]

        w, h = self.resolve_infer_size((in_w, in_h), engine_options=opts)
        if (in_w, in_h) != (w, h):
            img = np.array(Image.fromarray(image_u8).resize((w, h), Image.LANCZOS)).astype(np.float32) / 255.0
            mask = np.array(Image.fromarray(mask_u8.astype(np.uint8)).resize((w, h), Image.NEAREST))
        else:
            img = image_u8.astype(np.float32) / 255.0
            mask = mask_u8

        img_nchw = np.ascontiguousarray(np.transpose(img, (2, 0, 1))[None])
        mask_nchw = np.ascontiguousarray((mask > 127).astype(np.float32)[None, None])

        sess, info = self._get_or_create_session(reporter)
        image_inp, mask_inp = self._pick_io_inputs(sess.get_inputs())
        feeds = {
            image_inp.name: _cast_to_ort_input(img_nchw, image_inp),
            mask_inp.name: _cast_to_ort_input(mask_nchw, mask_inp),
        }

        if reporter is not None:
            reporter.update(phase='inference', stage='lama_run',
                            label=f'Running Big LaMa ({w}x{h})...', step=2, total_steps=3)

        outputs_meta = sess.get_outputs() if hasattr(sess, 'get_outputs') else []
        output_names = [outputs_meta[0].name] if outputs_meta else None
        t0 = time.monotonic()
        outs, sess_used, fell_back = run_oom_safe(self._model_path, sess, feeds, output_names=output_names)
        if fell_back:
            self._session_cache = sess_used
            self._mark_cpu_fallback(info, 'lama_run', reporter)
        if reporter is not None:
            reporter.record_timing('lama_run', time.monotonic() - t0)

        result = self._normalize_output(outs[0])
        print(f"[LaMa] {w}x{h} -> {result.shape[1]}x{result.shape[0]}", file=sys.stderr, flush=True)
        return result
