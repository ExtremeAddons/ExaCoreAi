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

_TREE_DESC = "BaseUpscaler, AdaptiveUpscaler: upscale adattivo (<=1024 nessuno, <=2048 2x, >2048 4x) + Lanczos esatto al target."


import os
import sys
import time

import numpy as np
from PIL import Image


class BaseUpscaler:
    """Interfaccia per un modello di upscaling; i sotto-moduli implementano run()."""

    def run(self, img_u8):
        """Upscala un blocco immagine uint8 HxWxC (da implementare dal modello)."""
        raise NotImplementedError

    def run_tiled(self, img_u8, tile_size=512, overlap=64):
        """Applica run() a tile sovrapposti con blending lineare ai bordi (VRAM-safe su 4K/8K).

        Args:
            img_u8 (np.ndarray): immagine completa uint8 HxWxC.
            tile_size (int): lato nominale dei tile.
            overlap (int): larghezza della zona di blending tra tile adiacenti.

        Returns:
            np.ndarray: immagine upscalata uint8, dimensioni = run() applicato ai tile.
        """
        h, w = img_u8.shape[:2]
        channels = img_u8.shape[2]
        # Con scale dichiarato (intero > 0) il fattore di scala è esatto: nessun tassello probe.
        # Senza scale il fattore si misura sul primo tile, che viene riutilizzato come (0, 0).
        scale = getattr(self, 'scale', None)
        if isinstance(scale, int) and scale > 0:
            factor_h = factor_w = float(scale)
            probe_out = None
        else:
            probe = img_u8[:min(tile_size, h), :min(tile_size, w)]
            probe_out = self.run(np.ascontiguousarray(probe))
            factor_h = probe_out.shape[0] / probe.shape[0]
            factor_w = probe_out.shape[1] / probe.shape[1]

        # Dimensioni finali intere + unico accumulatore ponderato su tutta l'immagine
        out_h = int(round(h * factor_h))
        out_w = int(round(w * factor_w))
        result = np.zeros((out_h, out_w, channels), dtype=np.float32)
        weight = np.zeros((out_h, out_w), dtype=np.float32)

        step = max(1, tile_size - overlap)
        ov_y = int(round(overlap * factor_h))
        ov_x = int(round(overlap * factor_w))
        for ty in range(0, h, step):
            t_y1 = min(ty + tile_size, h)
            for tx in range(0, w, step):
                t_x1 = min(tx + tile_size, w)
                if ty == 0 and tx == 0 and probe_out is not None:
                    tile_out = np.asarray(probe_out).astype(np.float32)
                else:
                    tile_in = np.ascontiguousarray(img_u8[ty:t_y1, tx:t_x1])
                    tile_out = self.run(tile_in).astype(np.float32)

                th, tw = tile_out.shape[:2]
                # Rampe che partono da ~0 (1/(n+1)) e non da 0.5: due tile sovrapposti
                # sommano esattamente a 1.0 in ogni riga di giunzione senza discontinuita
                # tra la zona non sovrapposta (peso 1.0) e il primo pixel di blending.
                w_map = np.ones((th, tw), dtype=np.float32)
                if ty > 0 and ov_y > 0:
                    n = min(ov_y, th)
                    w_map[:n, :] *= (np.arange(1, n + 1, dtype=np.float32) / np.float32(n + 1))[:, None]
                if t_y1 < h and ov_y > 0:
                    n = min(ov_y, th)
                    w_map[-n:, :] *= np.flip(np.arange(1, n + 1, dtype=np.float32) / np.float32(n + 1))[:, None]
                if tx > 0 and ov_x > 0:
                    n = min(ov_x, tw)
                    w_map[:, :n] *= (np.arange(1, n + 1, dtype=np.float32) / np.float32(n + 1))[None, :]
                if t_x1 < w and ov_x > 0:
                    n = min(ov_x, tw)
                    w_map[:, -n:] *= np.flip(np.arange(1, n + 1, dtype=np.float32) / np.float32(n + 1))[None, :]

                # Posizionamento del tile alle coordinate di output scalate (con clamping ai limiti)
                y0 = min(int(round(ty * factor_h)), max(0, out_h - th))
                x0 = min(int(round(tx * factor_w)), max(0, out_w - tw))
                tile_out *= w_map[..., None]
                result[y0:y0 + th, x0:x0 + tw] += tile_out
                weight[y0:y0 + th, x0:x0 + tw] += w_map

        safe = np.maximum(weight, np.float32(0.00000001))
        result /= safe[..., None]
        return np.clip(np.rint(result), np.float32(0.0), np.float32(255.0)).astype(np.uint8)

    def run_tiled_batch(self, images_u8):
        """Upscala un gruppo di immagini (default: loop su run_tiled)."""
        return [self.run_tiled(img) for img in images_u8]


class AdaptiveUpscaler:
    """Scelta l'upscaler in base al rapporto di scala e chiude sempre con Lanczos esatto al target."""

    def __init__(self, upscaler_2x=None, upscaler_4x=None):
        self.upscaler_2x = upscaler_2x
        self.upscaler_4x = upscaler_4x

    def release_sessions(self):
        """Rilascia le sessioni ONNX degli upscaler attivi (fine loop multi-regione)."""
        for up in (self.upscaler_2x, self.upscaler_4x):
            closer = getattr(up, 'close_session', None)
            if callable(closer):
                closer()

    def resize_to_target(self, img_u8, target_wh, reporter=None):
        """Porta l'immagine alla dimensione target con upscale adattivo (nessuno / 2x / 4x) + Lanczos.

        La scelta dell'upscaler ha fallback incrociato (4x senza 2x e viceversa) cosi un
        modello singolo non viene mai saltato in silenzio: ogni decisione viene loggata
        su stderr e pubblicata sul reporter (se presente).

        Args:
            img_u8 (np.ndarray): immagine uint8 HxWxC.
            target_wh (tuple): dimensione target (width, height).
            reporter (ProgressReporter | None): riceve stage/label del upscale e i timings.

        Returns:
            np.ndarray: immagine uint8 esattamente a target_wh.
        """
        tgt_w, tgt_h = int(target_wh[0]), int(target_wh[1])
        cur_h, cur_w = img_u8.shape[:2]
        ratio = max(tgt_w / cur_w, tgt_h / cur_h)

        # Scelta adattiva in base alla misura del crop (t_size), con Lanczos sempre in
        # riduzione e mai in stiramento del 2x: fino a 1024 px nessun upscaler;
        # 1025..2048 RealESRGAN_x2plus (poi Lanczos al target); oltre 2048 RealESRGAN_x4plus
        # (fino a 4096 nativo, poi Lanczos in riduzione se il target e' minore).
        max_target = max(tgt_w, tgt_h)
        if max_target <= 1024:
            chosen = None
        elif max_target <= 2048:
            chosen = self.upscaler_2x or self.upscaler_4x
        else:
            chosen = self.upscaler_4x or self.upscaler_2x

        if chosen is not None:
            if reporter is not None:
                reporter.update(
                    phase='finishing', stage='upscale',
                    label=f'Upscaling {chosen.scale}x ({cur_w}x{cur_h} → {tgt_w}x{tgt_h})...')
            t0 = time.monotonic()
            img_u8 = chosen.run_tiled(img_u8)
            elapsed = time.monotonic() - t0
            if reporter is not None:
                reporter.record_timing(f'upscale_{chosen.scale}x', elapsed)
            print(
                f"[AdaptiveUpscaler] ONNX {chosen.scale}x: {cur_w}x{cur_h} → "
                f"{img_u8.shape[1]}x{img_u8.shape[0]} in {elapsed:.2f}s "
                f"(modello={os.path.basename(chosen.model_path)})",
                file=sys.stderr, flush=True)
        elif (cur_w, cur_h) != (tgt_w, tgt_h):
            if reporter is not None:
                reporter.update(
                    phase='finishing', stage='upscale',
                    label=f'Lanczos resize ({cur_w}x{cur_h} → {tgt_w}x{tgt_h})...')
            print(
                f"[AdaptiveUpscaler] Lanczos (ratio={ratio:.2f}): upscaler_2x="
                f"{'presente' if self.upscaler_2x is not None else 'assente'}, "
                f"upscaler_4x={'presente' if self.upscaler_4x is not None else 'assente'}",
                file=sys.stderr, flush=True)

        # Lanczos esatto alla dimensione target (chiude anche il caso senza upscaler AI)
        if (img_u8.shape[1], img_u8.shape[0]) != (tgt_w, tgt_h):
            img_u8 = np.array(Image.fromarray(img_u8).resize((tgt_w, tgt_h), Image.LANCZOS))
        return img_u8
