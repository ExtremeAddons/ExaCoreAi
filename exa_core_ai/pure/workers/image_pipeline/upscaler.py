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

_TREE_DESC = "BaseUpscaler, AdaptiveUpscaler: upscale adattivo 2x/4x a tile + Lanczos esatto al target."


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
        # Dimensioni output stimate sul primo tile (i modelli moltiplicano per un fattore fisso)
        probe = img_u8[:min(tile_size, h), :min(tile_size, w)]
        probe_out = self.run(np.ascontiguousarray(probe))
        factor_h = probe_out.shape[0] / probe.shape[0]
        factor_w = probe_out.shape[1] / probe.shape[1]

        step = max(1, tile_size - overlap)
        out_rows = []
        for ty in range(0, h, step):
            t_y1 = min(ty + tile_size, h)
            row = np.zeros((t_y1 - ty, w * factor_w, img_u8.shape[2]), dtype=np.float64)
            weight = np.zeros((t_y1 - ty, w), dtype=np.float64)
            for tx in range(0, w, step):
                t_x1 = min(tx + tile_size, w)
                tile_in = np.ascontiguousarray(img_u8[ty:t_y1, tx:t_x1])
                tile_out = self.run(tile_in).astype(np.float64)

                th, tw = tile_out.shape[:2]
                w_map = np.ones((th, tw), dtype=np.float64)
                if ty > 0 and th > overlap:
                    ramp = np.linspace(0.5, 1.0, overlap, dtype=np.float64)
                    w_map[:overlap, :] *= ramp[:, None]
                if t_y1 < h and th > overlap:
                    ramp = np.linspace(1.0, 0.5, overlap, dtype=np.float64)
                    w_map[-overlap:, :] *= ramp[:, None]
                if tx > 0 and tw > overlap:
                    ramp = np.linspace(0.5, 1.0, overlap, dtype=np.float64)
                    w_map[:, :overlap] *= ramp[None, :]
                if t_x1 < w and tw > overlap:
                    ramp = np.linspace(1.0, 0.5, overlap, dtype=np.float64)
                    w_map[:, -overlap:] *= ramp[None, :]

                # Posizionamento del tile alla sua colonna di output (fattore fisso del modello)
                off_x = min(int(tx * factor_w), max(0, row.shape[1] - tw))
                row[:, off_x:off_x + tw] += tile_out * w_map[..., None]
                weight[:, off_x:off_x + tw] += w_map

            safe = np.maximum(weight, 1e-8)[..., None]
            out_rows.append((row / safe).astype(np.uint8))
        return np.vstack(out_rows)


class AdaptiveUpscaler:
    """Scelta l'upscaler in base al rapporto di scala e chiude sempre con Lanczos esatto al target."""

    def __init__(self, upscaler_2x=None, upscaler_4x=None):
        self.upscaler_2x = upscaler_2x
        self.upscaler_4x = upscaler_4x

    def resize_to_target(self, img_u8, target_wh):
        """Porta l'immagine alla dimensione target con upscale adattivo (nessuno / 2x / 4x) + Lanczos.

        Args:
            img_u8 (np.ndarray): immagine uint8 HxWxC.
            target_wh (tuple): dimensione target (width, height).

        Returns:
            np.ndarray: immagine uint8 esattamente a target_wh.
        """
        tgt_w, tgt_h = int(target_wh[0]), int(target_wh[1])
        cur_h, cur_w = img_u8.shape[:2]
        ratio = max(tgt_w / cur_w, tgt_h / cur_h)

        if ratio > 2.2 and self.upscaler_4x is not None:
            img_u8 = self.upscaler_4x.run_tiled(img_u8)
        elif ratio > 1.25 and self.upscaler_2x is not None:
            img_u8 = self.upscaler_2x.run_tiled(img_u8)

        # Lanczos esatto alla dimensione target (chiude anche il caso senza upscaler AI)
        if (img_u8.shape[1], img_u8.shape[0]) != (tgt_w, tgt_h):
            img_u8 = np.array(Image.fromarray(img_u8).resize((tgt_w, tgt_h), Image.LANCZOS))
        return img_u8
