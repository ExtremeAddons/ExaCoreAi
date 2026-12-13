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

_TREE_DESC = "ExrCodec: codifica/decodifica OpenEXR in RAM (BytesIO, zero file su disco) per risultati float32 e patch piazzate."


import io

import numpy as np
import OpenEXR


class ExrCodec:
    """Codifica e decodifica EXR interamente in memoria (io.BytesIO).

    Zero file su disco: i byte compressi restano in RAM e possono essere
    trasferiti via SharedMemory o iniettati nel datablock Blender con pack().
    """

    COMPRESSIONS = {
        'ZIP': OpenEXR.ZIP_COMPRESSION,
        'ZIPS': OpenEXR.ZIPS_COMPRESSION,
        'PIZ': OpenEXR.PIZ_COMPRESSION,
        'NONE': OpenEXR.NO_COMPRESSION,
    }

    @staticmethod
    def _prepare_float_array(arr, half_float=True):
        """Converte in float (half16 o float32) e sanitizza valori non finiti."""
        out = np.asarray(arr, dtype=np.float32) if arr.dtype != np.float32 else arr
        out = np.nan_to_num(out, nan=0.0, posinf=65504.0 if half_float else 1e6, neginf=0.0)
        if half_float:
            return np.ascontiguousarray(np.clip(out, -65504.0, 65504.0).astype(np.float16))
        return np.ascontiguousarray(out, dtype=np.float32)

    @staticmethod
    def encode_bytes(arr, compression='ZIP', half_float=True):
        """Codifica un array (H, W, C) con C in (3, 4), orientamento top-down, in byte EXR."""
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError(f"ExrCodec.encode_bytes: array invalido {getattr(arr, 'shape', arr)!r} (atteso HxWx3 o HxWx4).")
        prepared = ExrCodec._prepare_float_array(arr, half_float=half_float)
        comp_enum = ExrCodec.COMPRESSIONS.get(compression)
        if comp_enum is None:
            raise ValueError(f"ExrCodec.encode_bytes: compressione sconosciuta '{compression}'.")
        header = {"compression": comp_enum, "type": OpenEXR.scanlineimage}
        channels = {"RGBA": prepared} if arr.shape[2] == 4 else {"RGB": prepared}
        bio = io.BytesIO()
        with OpenEXR.File(header, channels) as exr_file:
            exr_file.write(bio)
        return bio.getvalue()

    @staticmethod
    def encode_placed_patch_bytes(patch_rgba, placement, compression='ZIP', half_float=True):
        """Piazza la patch RGBA croppata sulla tela piena (wrap su X) e codifica in byte EXR."""
        x0, y0, x1, y1 = (int(v) for v in placement['crop_coords'])
        shift_x = int(placement.get('shift_x', 0))
        full_h = int(placement['full_shape'][0])
        full_w = int(placement['full_shape'][1])

        patch_ready = ExrCodec._prepare_float_array(patch_rgba, half_float=half_float)
        if patch_ready.ndim == 2 or (patch_ready.ndim == 3 and patch_ready.shape[2] == 3):
            alpha = np.ones((y1 - y0, x1 - x0, 1), dtype=patch_ready.dtype)
            patch_ready = np.concatenate([patch_ready, alpha], axis=-1)

        canvas = np.zeros((full_h, full_w, 4), dtype=patch_ready.dtype)
        pw = x1 - x0
        dst_x0 = (x0 - shift_x) % full_w
        if dst_x0 + pw <= full_w:
            canvas[y0:y1, dst_x0:dst_x0 + pw] = patch_ready
        else:
            first = full_w - dst_x0
            canvas[y0:y1, dst_x0:full_w] = patch_ready[:, :first]
            canvas[y0:y1, 0:pw - first] = patch_ready[:, first:]

        exr_bytes = ExrCodec.encode_bytes(canvas, compression=compression, half_float=half_float)
        del canvas
        return exr_bytes

    @staticmethod
    def decode_bytes(exr_bytes):
        """Decodifica byte EXR in array NumPy (canale RGBA o RGB). Utile per test/verifiche."""
        bio = io.BytesIO(exr_bytes)
        with OpenEXR.File(bio) as exr_file:
            channels = exr_file.channels() if callable(getattr(exr_file, 'channels', None)) else exr_file.channels
            channel = channels['RGBA'] if 'RGBA' in channels else channels['RGB']
            pixels = getattr(channel, 'numpy', None)
            if pixels is None:
                pixels = getattr(channel, 'pixels', None)
            if callable(pixels):
                pixels = pixels()
            return np.asarray(pixels)
