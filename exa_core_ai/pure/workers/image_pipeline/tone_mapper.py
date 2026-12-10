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

_TREE_DESC = "ToneMapper: forward/inverse tone mapping reversibile per immagini HDR float e LDR."


import numpy as np


def _linear_to_srgb(arr):
    """Converte un array lineare [0..1] in sRGB [0..1]."""
    arr = np.clip(arr, 0.0, 1.0)
    return np.where(arr <= 0.0031308, 12.92 * arr, 1.055 * np.power(arr, 1.0 / 2.4) - 0.055)


def _srgb_to_linear(arr):
    """Converte un array sRGB [0..1] in lineare."""
    arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
    return np.where(arr <= 0.04045, arr / 12.92, np.power((arr + 0.055) / 1.055, 2.4))


class ToneMapper:
    """Tone mapping reversibile: comprime l'HDR in uint8 e lo ripristina in float lineare."""

    def forward(self, img_arr, ctx):
        """Comprime l'immagine in uint8 [0..255] registrando lo stato HDR nel contesto.

        Args:
            img_arr (np.ndarray): immagine HxWxC, float32 (HDR/LDR) o uint8.
            ctx (PipelineContext): contesto di esecuzione da aggiornare.

        Returns:
            np.ndarray: immagine uint8 [0..255].
        """
        ctx.is_float = (img_arr.dtype != np.uint8)
        if img_arr.dtype == np.uint8:
            ctx.is_hdr = False
            return img_arr.copy()

        arr = img_arr.astype(np.float32)
        if float(arr.max()) > 1.0:
            # HDR: compressione reversibile safe/(1+safe), poi gamma sRGB per la quantizzazione
            ctx.is_hdr = True
            safe = np.maximum(arr, 0.0)
            compressed = safe / (1.0 + safe)
            return np.ascontiguousarray((np.clip(_linear_to_srgb(compressed), 0.0, 1.0) * 255.0).astype(np.uint8))

        # LDR float [0..1]
        ctx.is_hdr = False
        arr = np.where(arr <= 0.0031308, 12.92 * arr, 1.055 * np.power(np.clip(arr, 0.0, 1.0), 1.0 / 2.4) - 0.055)
        return np.ascontiguousarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))

    def inverse(self, img_u8, ctx):
        """Ripristina l'immagine originale dal buffer uint8 prodotto da forward().

        Args:
            img_u8 (np.ndarray): immagine uint8 [0..255].
            ctx (PipelineContext): contesto compilato da forward().

        Returns:
            np.ndarray: uint8 invariato se la sorgente era uint8; float32 lineare 0..1 se LDR float,
            float32 lineare espansa (Reinhard inverso) se HDR.
        """
        if not ctx.is_float:
            return img_u8
        linear = _srgb_to_linear(img_u8.astype(np.float32) / 255.0)
        if not ctx.is_hdr:
            return linear.astype(np.float32)
        linear = np.clip(linear, 0.0, 0.9999)
        return (linear / (1.0 - linear)).astype(np.float32)
