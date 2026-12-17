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
from ort_session import create_ort_session, run_oom_safe


class OnnxUpscaler(BaseUpscaler):
    """Upscaler Real-ESRGAN ONNX: la sessione è aperta solo durante l'esecuzione e
    distrutta subito (VRAM libera tra i job, nessuna cache persistente).

    Attributi:
        model_path (str): percorso del modello .onnx.
        scale (int | None): fattore dichiarato (2 o 4); usato per i default di tiling.
        provider (str | None): provider ONNX Runtime richiesto; None = scelta automatica.
        default_tile_size (int): lato nominale dei tile (256 per 4x, 384 altrimenti).
        default_overlap (int): zona di blending tra tile adiacenti.
    """

    def __init__(self, model_path=None, scale=None, tile_size=None, overlap=None, provider=None):
        self.model_path = model_path
        self.scale = scale
        self.provider = provider
        self._active_session = None
        if scale == 4:
            self.default_tile_size = int(tile_size or 256)
        else:
            self.default_tile_size = int(tile_size or 384)
        self.default_overlap = int(overlap or 32)

    def _cache_dir(self):
        if self.model_path and os.path.dirname(self.model_path):
            return os.path.join(os.path.dirname(self.model_path), '.ort_cache')
        return None

    def _run_with_session(self, session, img_u8):
        """Esegue un tile (o l'immagine intera) sulla sessione fornita e restituisce uint8 HxWxC."""
        inp = session.get_inputs()[0]
        out_name = session.get_outputs()[0].name

        tensor = np.transpose(img_u8.astype(np.float32) / 255.0, (2, 0, 1))[None]
        if 'float16' in str(inp.type).lower():
            tensor = tensor.astype(np.float16)
        outs, sess_used, fell_back = run_oom_safe(
            self.model_path, session, {inp.name: np.ascontiguousarray(tensor)}, output_names=[out_name])
        if fell_back:
            # Sticky per il job: i run successivi (altri tile/regioni) e le sessioni future
            # del modello useranno la CPU senza ritentare la GPU.
            self.provider = 'CPUExecutionProvider'
            if session is self._active_session:
                self._active_session = sess_used
        out = outs[0]

        out = out[0]  # C, H, W -> H, W, C
        out = np.transpose(out, (1, 2, 0))
        if out.shape[-1] == 4:
            out = out[..., :3]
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

        sess = create_ort_session(self.model_path, provider=self.provider, cache_dir=self._cache_dir())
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

        sess = create_ort_session(self.model_path, provider=self.provider, cache_dir=self._cache_dir())
        self._active_session = sess
        try:
            return super().run_tiled(img_u8, tile_size=ts, overlap=ov)
        finally:
            self._active_session = None
            del sess
            gc.collect()

    def open_session(self):
        """Apre e trattiene la sessione ONNX (es. per tutto il loop upscale di un job)."""
        if self._active_session is None:
            self._active_session = create_ort_session(self.model_path, provider=self.provider,
                                                     cache_dir=self._cache_dir())
        return self._active_session

    def close_session(self):
        """Rilascia la sessione attiva (se presente) e la VRAM ad essa associata."""
        if self._active_session is not None:
            self._active_session = None
            gc.collect()


def discover_upscalers(model_path):
    """Trova gli upscaler Real-ESRGAN nella cartella `upscaling` a monte del modello.

    Risale fino a 4 directory padre partendo dal percorso del modello cercando
    `upscaling/` o `models/upscaling/`; istanzia OnnxUpscaler (nessuna sessione ONNX
    viene aperta qui) per il primo file x2 e il primo file x4 in ordine alfabetico.

    Returns:
        tuple: (upscaler_2x | None, upscaler_4x | None).
    """
    if not model_path:
        return (None, None)

    cur = os.path.abspath(model_path)
    if os.path.isfile(cur):
        cur = os.path.dirname(cur)

    upscaling_dir = None
    for _ in range(4):
        for candidate in (os.path.join(cur, 'upscaling'), os.path.join(cur, 'models', 'upscaling')):
            if os.path.isdir(candidate):
                upscaling_dir = candidate
                break
        if upscaling_dir:
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent

    def _log(msg):
        print(f'[discover_upscalers] {msg}', file=sys.stderr, flush=True)

    if not upscaling_dir:
        _log(f'cartella upscaling non trovata a monte di {model_path}')
        return (None, None)

    # Ricerca ricorsiva e deterministica dei .onnx (anche dentro sottocartelle,
    # es. realesrgan_x4/model.onnx)
    onnx_paths = []
    try:
        for dirpath, dirnames, filenames in os.walk(upscaling_dir):
            dirnames.sort()
            for name in sorted(filenames):
                if name.lower().endswith('.onnx'):
                    onnx_paths.append(os.path.join(dirpath, name))
    except OSError as err:
        _log(f'errore durante la scansione di {upscaling_dir}: {err}')
        return (None, None)

    upscaler_2x = None
    upscaler_4x = None
    for full_path in onnx_paths:
        rel = os.path.relpath(full_path, upscaling_dir).lower()
        if upscaler_2x is None and ('x2' in rel or '2x' in rel):
            upscaler_2x = OnnxUpscaler(full_path, scale=2)
        elif upscaler_4x is None and ('x4' in rel or '4x' in rel):
            upscaler_4x = OnnxUpscaler(full_path, scale=4)
        if upscaler_2x is not None and upscaler_4x is not None:
            break

    _log(f'upscaling_dir: {upscaling_dir}')
    for path in onnx_paths:
        _log(f'  .onnx trovato: {os.path.relpath(path, upscaling_dir)}')
    if not onnx_paths:
        _log('  nessun file .onnx presente')
    _log(f'upscaler_2x = {upscaler_2x.model_path if upscaler_2x is not None else None}')
    _log(f'upscaler_4x = {upscaler_4x.model_path if upscaler_4x is not None else None}')

    return (upscaler_2x, upscaler_4x)
