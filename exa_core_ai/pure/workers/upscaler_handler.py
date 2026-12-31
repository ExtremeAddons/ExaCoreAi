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


_TREE_DESC = 'OnnxUpscaler (BaseUpscaler) e discover_upscalers: super risoluzione ONNX a tasselli con rilascio VRAM immediato.'

import gc
import os
import sys

import numpy as np

from image_pipeline.upscaler import BaseUpscaler
from ort_session import (
    create_ort_session,
    resolve_hardware_policy,
    resolve_ort_cache_dir,
    run_oom_safe,
)

# Alias storico mantenuto per i test e i chiamanti esistenti.
_resolve_hardware_policy = resolve_hardware_policy


class OnnxUpscaler(BaseUpscaler):
    """Upscaler Real-ESRGAN ONNX: la sessione è aperta solo durante l'esecuzione e
    distrutta subito (VRAM libera tra i job, nessuna cache persistente).

    Attributi:
        model_path (str): percorso del modello .onnx.
        scale (int | None): fattore dichiarato (2 o 4); usato per i default di tiling.
        provider (str | None): provider ONNX Runtime richiesto; None = scelta automatica.
        default_tile_size (int): lato nominale dei tile (384 per 2x, 256 per 4x).
        default_overlap (int): zona di blending tra tile adiacenti.
    """

    def __init__(self, model_path=None, scale=None, tile_size=None, overlap=None, provider=None,
                 sdxl_tuned=False):
        self.model_path = model_path
        self.scale = scale
        self.provider = provider
        self.sdxl_tuned = bool(sdxl_tuned)
        self._active_session = None
        self._hardware_profile, self._execution_policy = _resolve_hardware_policy()
        if tile_size:
            default_tile = int(tile_size)
        elif scale == 2:
            default_tile = int(self._execution_policy.upscaler_tile_2x)
        elif scale == 4:
            default_tile = int(self._execution_policy.upscaler_tile_4x)
        else:
            default_tile = 256
        self.default_tile_size = default_tile
        self.default_overlap = int(overlap or 32)

    def _cache_dir(self):
        if self.model_path:
            return resolve_ort_cache_dir(self.model_path)
        return None

    def _create_session(self):
        cache_dir = self._cache_dir()
        policy = self._execution_policy
        common_kwargs = {
            'provider': self.provider,
            'preferred': list(policy.preferred_providers),
            'cache_dir': cache_dir,
            'disable_mem_pattern': bool(policy.disable_mem_pattern),
            'arena_shrinkage': bool(policy.arena_shrinkage),
            'device_id': int(policy.device_id),
            'coreml_compute_units': policy.coreml_compute_units,
        }
        if self.sdxl_tuned:
            return create_ort_session(
                self.model_path,
                platform_preferred=True,
                cudnn_conv_algo='HEURISTIC',
                **common_kwargs,
            )
        return create_ort_session(self.model_path, **common_kwargs)

    def _run_with_session(self, session, img_u8):
        """Esegue un tile (o l'immagine intera) sulla sessione fornita e restituisce uint8 HxWxC."""
        inp = session.get_inputs()[0]
        out_name = session.get_outputs()[0].name

        orig_h, orig_w = img_u8.shape[:2]
        pad_h = 0 if orig_h % 4 == 0 else 4 - (orig_h % 4)
        pad_w = 0 if orig_w % 4 == 0 else 4 - (orig_w % 4)
        work_u8 = img_u8
        if pad_h > 0 or pad_w > 0:
            # RealESRGAN ONNX fallisce nel Reshape/pixel_unshuffle se H/W non sono multipli di 4.
            pad_mode = 'reflect' if (orig_h > pad_h and orig_w > pad_w) else 'edge'
            work_u8 = np.pad(img_u8, ((0, pad_h), (0, pad_w), (0, 0)), mode=pad_mode)
        in_h, in_w = work_u8.shape[:2]

        tensor = np.transpose(work_u8.astype(np.float32) / 255.0, (2, 0, 1))[None]
        if 'float16' in str(inp.type).lower():
            tensor = tensor.astype(np.float16)
        outs, sess_used, fell_back = run_oom_safe(
            self.model_path, session, {inp.name: np.ascontiguousarray(tensor)}, output_names=[out_name])
        if fell_back:
            # Sticky per job: later runs (other tiles/regions) and future sessions of the
            # model will use the CPU without retrying the GPU.
            self.provider = 'CPUExecutionProvider'
            if session is self._active_session:
                self._active_session = sess_used
        out = outs[0]

        out = out[0]  # C, H, W -> H, W, C
        out = np.transpose(out, (1, 2, 0))
        if out.shape[-1] == 4:
            out = out[..., :3]
        if pad_h > 0 or pad_w > 0:
            crop_h = max(1, int(round(orig_h * (out.shape[0] / float(in_h)))))
            crop_w = max(1, int(round(orig_w * (out.shape[1] / float(in_w)))))
            out = out[:crop_h, :crop_w]
        # Alcuni modelli ONNX restituiscono valori in 0..255 invece di 0..1: rileva la
        # scala dal picco massimo e normalizza prima della conversione a uint8.
        if float(np.nanmax(out)) > 4.0:
            out = np.clip(np.nan_to_num(out, nan=0.0, posinf=255.0, neginf=0.0), 0.0, 255.0)
        else:
            out = np.clip(np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0) * 255.0
        return np.ascontiguousarray(np.rint(out).astype(np.uint8))

    def run(self, img_u8):
        """Upscala l'immagine intera: riuso la sessione attiva (tiling) o sessione temporanea."""
        if self._active_session is not None:
            return self._run_with_session(self._active_session, img_u8)

        sess = self._create_session()
        try:
            return self._run_with_session(sess, img_u8)
        finally:
            del sess
            gc.collect()

    def run_tiled(self, img_u8, tile_size=None, overlap=None):
        """Tiling VRAM-safe: una sola sessione ONNX per tutta l'immagine.

        Se una sessione è già attiva (open_session() o un run_tiled precedente nello stesso
        scope) viene riusata senza create/free: nel loop multi-regione il modello Real-ESRGAN
        è caricato 1 volta sola per job. Altrimenti la sessione è temporanea (distrutta in
        finally, comportamento storico).
        """
        ts = int(tile_size or self.default_tile_size)
        ov = int(overlap or self.default_overlap)

        if self._active_session is not None:
            return super().run_tiled(img_u8, tile_size=ts, overlap=ov)

        sess = self._create_session()
        self._active_session = sess
        try:
            return super().run_tiled(img_u8, tile_size=ts, overlap=ov)
        finally:
            self._active_session = None
            del sess
            gc.collect()

    def run_tiled_batch(self, images_u8, tile_size=None, overlap=None):
        """Upscala un gruppo di immagini riusando UNA sola sessione ONNX (open/close attorno al loop)."""
        ts = int(tile_size or self.default_tile_size)
        ov = int(overlap or self.default_overlap)
        had_session = self._active_session is not None
        self.open_session()
        try:
            return [self.run_tiled(np.ascontiguousarray(img), tile_size=ts, overlap=ov)
                    for img in images_u8]
        finally:
            if not had_session:
                self.close_session()

    def open_session(self):
        """Apre e trattiene la sessione ONNX (es. per tutto il loop upscale di un job)."""
        if self._active_session is None:
            self._active_session = self._create_session()
        return self._active_session

    def close_session(self):
        """Rilascia la sessione attiva (se presente) e la VRAM ad essa associata."""
        if self._active_session is not None:
            self._active_session = None
            gc.collect()


class StageUpscaler(BaseUpscaler):
    """Upscaler ONNX eseguito in un processo figlio isolato (VRAM restituita alla fine dello stadio).

    Espone la stessa interfaccia di OnnxUpscaler usata da AdaptiveUpscaler (run_tiled/
    close_session/model_path/scale) ma delega l'esecuzione allo StageRunner SDXL.
    """

    def __init__(self, model_path, scale, runner, provider=None, provider_getter=None):
        self.model_path = model_path
        self.scale = int(scale)
        self.runner = runner
        self.provider = provider
        self._provider_getter = provider_getter

    def _active_provider(self):
        if self.provider:
            return self.provider
        if callable(self._provider_getter):
            return self._provider_getter()
        return None

    def run(self, img_u8):
        return self.run_tiled(img_u8)

    def run_tiled(self, img_u8, tile_size=None, overlap=None):
        params = {'model_path': self.model_path, 'scale': self.scale}
        active_provider = self._active_provider()
        if active_provider:
            params['provider'] = active_provider
        res = self.runner.run('onnx_upscaler', inputs={'image_u8': np.ascontiguousarray(img_u8)}, params=params)
        return np.ascontiguousarray(res['outputs']['image_u8'])

    def run_tiled_batch(self, images_u8, tile_size=None, overlap=None):
        images = list(images_u8)
        if not images:
            return []
        params = {'model_path': self.model_path, 'scale': self.scale, 'image_count': len(images)}
        active_provider = self._active_provider()
        if active_provider:
            params['provider'] = active_provider
        inputs = {f'image_{i}': np.ascontiguousarray(img) for i, img in enumerate(images)}
        res = self.runner.run('onnx_upscaler', inputs=inputs, params=params)
        outputs = res.get('outputs') or {}
        return [np.ascontiguousarray(outputs[f'image_{i}']) for i in range(len(images))]

    def close_session(self):
        return None


def _collect_onnx_paths(root):
    """Percorsi .onnx sotto `root` (file singolo o albero di directory), ordine deterministico."""
    if not root or not os.path.exists(root):
        return []
    if os.path.isfile(root):
        return [root] if root.lower().endswith('.onnx') else []
    onnx_paths = []
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for name in sorted(filenames):
                if name.lower().endswith('.onnx'):
                    onnx_paths.append(os.path.join(dirpath, name))
    except OSError as err:
        print(f'[discover_upscalers] errore durante la scansione di {root}: {err}',
              file=sys.stderr, flush=True)
    return onnx_paths


def _discover_from_paths(upscaler_paths):
    """Istanzia OnnxUpscaler 2x/4x dai percorsi espliciti (mai apre sessioni ONNX)."""
    upscaler_2x = None
    upscaler_4x = None

    if isinstance(upscaler_paths, dict):
        items = []
        for key, value in upscaler_paths.items():
            key_lower = str(key).lower()
            scale = 2 if ('2' in key_lower) else (4 if ('4' in key_lower) else None)
            values = value if isinstance(value, (list, tuple)) else [value]
            for item in values:
                items.append((item, scale))
    else:
        items = [(item, None) for item in (upscaler_paths or [])]

    for item_path, explicit_scale in items:
        if isinstance(item_path, dict):
            explicit_scale = item_path.get('scale', explicit_scale)
            item_path = item_path.get('path')
        for full_path in _collect_onnx_paths(item_path):
            rel = '|'.join((
                os.path.basename(full_path).lower(),
                os.path.basename(os.path.dirname(full_path)).lower(),
                os.path.basename(os.path.dirname(os.path.dirname(full_path))).lower(),
            ))
            scale = explicit_scale
            if scale is None:
                if 'x2' in rel or '2x' in rel:
                    scale = 2
                elif 'x4' in rel or '4x' in rel:
                    scale = 4
            if scale == 2 and upscaler_2x is None:
                upscaler_2x = OnnxUpscaler(full_path, scale=2)
            elif scale == 4 and upscaler_4x is None:
                upscaler_4x = OnnxUpscaler(full_path, scale=4)
            if upscaler_2x is not None and upscaler_4x is not None:
                return (upscaler_2x, upscaler_4x)

    return (upscaler_2x, upscaler_4x)


def _find_upscaling_dir(model_path):
    """Ricava la cartella `upscaling` sister del root `models` che contiene il modello."""
    if not model_path:
        return None
    cur = os.path.abspath(model_path)
    if os.path.isfile(cur):
        cur = os.path.dirname(cur)
    for _ in range(8):
        if os.path.basename(cur) == 'models':
            candidate = os.path.join(cur, 'upscaling')
            if os.path.isdir(candidate):
                return candidate
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return None


def discover_upscalers(model_path=None, upscaler_paths=None):
    """Trova gli upscaler Real-ESRGAN x2/x4 senza aprire sessioni ONNX.

    Se `upscaler_paths` e fornito (percorsi espliciti risolti dal client da local_config /
    service_config) lo usa direttamente. Altrimenti, per compatibilita standalone/test,
    risolve la cartella `models/upscaling` a partire dal percorso del modello.

    Returns:
        tuple: (upscaler_2x | None, upscaler_4x | None).
    """
    if upscaler_paths:
        return _discover_from_paths(upscaler_paths)
    if not model_path:
        return (None, None)
    upscaling_dir = _find_upscaling_dir(model_path)
    if not upscaling_dir:
        return (None, None)
    return _discover_from_paths([upscaling_dir])
