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
    """Converte un array lineare [0..1] in sRGB [0..1] (costanti float32, zero promozione a float64)."""
    arr = np.clip(arr, np.float32(0.0), np.float32(1.0))
    return np.where(arr <= np.float32(0.0031308),
                    np.float32(12.92) * arr,
                    np.float32(1.055) * np.power(arr, np.float32(1.0 / 2.4)) - np.float32(0.055))


def _srgb_to_linear(arr):
    """Converte un array sRGB [0..1] in lineare."""
    arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
    return np.where(arr <= 0.04045, arr / 12.92, np.power((arr + 0.055) / 1.055, 2.4))


_SRGB_U8_TO_LINEAR = _srgb_to_linear(
    np.arange(256, dtype=np.float32) / np.float32(255.0)).astype(np.float32)


class ToneMapper:

    @staticmethod
    def _median_luma(arr, mask_arr=None):
        """Mediana della luminanza valida (esclusi i pixel mascherati, come il ramo HDR)."""
        luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        luma_valid = luma > 1e-4
        if mask_arr is not None:
            mask2d = np.asarray(mask_arr)
            if mask2d.ndim == 3:
                mask2d = mask2d[..., 0]
            if mask2d.shape[:2] == luma.shape[:2]:
                outside = luma_valid & (mask2d <= 127)
                if int(np.count_nonzero(outside)) >= 64:
                    luma_valid = outside
        valid = luma[luma_valid]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    def forward(self, img_arr, ctx, mask_arr=None):
        """Tone map reversibile: la mediana per l'esposizione esclude i pixel mascherati."""
        ctx.is_float = img_arr.dtype != np.uint8
        ctx.exposure_scale = 1.0
        if img_arr.dtype == np.uint8:
            ctx.is_hdr = False
            ctx.hdr_max = 0.0
            return img_arr.copy()
        arr = np.maximum(img_arr.astype(np.float32), 0.0)
        peak = float(np.max(arr))
        if peak > 1.0:
            ctx.is_hdr = True
            ctx.hdr_max = peak
            med = self._median_luma(arr, mask_arr)
            if med is not None:
                ctx.exposure_scale = float(np.clip(0.18 / max(med, 1e-4), 0.1, 12.0))
            scaled = arr * ctx.exposure_scale
            # Reinhard MaxRGB: un solo guadagno per pixel dal canale massimo, così il
            # rapporto cromatico tra R, G e B resta invariato (niente viraggio grigio).
            m = np.max(scaled, axis=2, keepdims=True)
            m_comp = m / (1.0 + m)
            gain = np.where(m > 0.000001, m_comp / np.maximum(m, 0.000001), 0.0)
            compressed = np.clip(scaled * gain, 0.0, 1.0)
            srgb_hdr = _linear_to_srgb(compressed) * 255.0
            return np.ascontiguousarray(
                np.clip(np.rint(srgb_hdr), 0.0, 255.0).astype(np.uint8))
        ctx.is_hdr = False
        ctx.hdr_max = 0.0
        ctx.exposure_scale = 1.0
        # Dark boost LDR reversibile (validato T28): sui ritagli scuri (peak <= 1.0 e mediana
        # fuori maschera bassa) espone linearmente l'immagine prima della curva sRGB, così il
        # modello lavora nel range validato; ToneMapper.inverse divide per lo stesso scale.
        med = self._median_luma(arr, mask_arr)
        scale = 1.0
        if med is not None and 0.0001 < med < 0.12:
            scale = float(min(np.clip(0.18 / med, 1.0, 4.0), 0.95 / max(peak, 1e-6)))
        ctx.exposure_scale = scale
        srgb = np.clip(_linear_to_srgb(np.clip(arr * scale, 0.0, 1.0)), 0.0, 1.0) * 255.0
        return np.ascontiguousarray(np.clip(np.rint(srgb), 0.0, 255.0).astype(np.uint8))

    def inverse(self, img_u8, ctx):
        if not ctx.is_float:
            return img_u8
        if img_u8.dtype == np.uint8:
            linear = _SRGB_U8_TO_LINEAR[img_u8]
        else:
            linear = _srgb_to_linear(img_u8.astype(np.float32) / 255.0)
        scale = float(ctx.exposure_scale) if ctx.exposure_scale > 0.0 else 1.0
        if not ctx.is_hdr:
            return (linear / scale).astype(np.float32)
        hdr_cap = (min(ctx.hdr_max, 100.0) if ctx.hdr_max > 0.0 else 100.0) * scale
        max_m = hdr_cap / (1.0 + hdr_cap)
        # Inverso analitico esatto del Reinhard MaxRGB: ripristina il massimo per pixel
        # e riapplica lo stesso guadagno uniforme ai tre canali.
        m_lin = np.max(linear, axis=2, keepdims=True)
        m_clamped = np.clip(m_lin, 0.0, max_m)
        m_restored = m_clamped / np.maximum(np.subtract(1.0, m_clamped), 0.000001)
        inv_gain = np.where(m_lin > 0.000001, m_restored / np.maximum(m_lin, 0.000001), 1.0)
        return (linear * inv_gain / scale).astype(np.float32)
