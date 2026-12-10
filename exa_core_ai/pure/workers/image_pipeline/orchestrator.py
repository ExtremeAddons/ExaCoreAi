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

_TREE_DESC = "ImageAIOrchestrator: punto d'ingresso unico (generazione intera e inpainting) su tone mapping/crop/upscale."


import numpy as np
from PIL import Image

from .context import PipelineContext
from .tone_mapper import ToneMapper
from .cropper import RegionCropper
from .upscaler import AdaptiveUpscaler


class ImageAIOrchestrator:
    """Orchestrazione completa: HDR, crop & stitch, downscale/upscale e inference del modello."""

    def __init__(self, engine, upscaler=None):
        self.engine = engine
        self.upscaler = upscaler if upscaler is not None else AdaptiveUpscaler()

    def run(self, image_arr=None, mask_arr=None, prompt="", target_size=None, wrap_x=False, feather_px=16, **kwargs):
        """Punto d'ingresso unico della pipeline.

        Args:
            image_arr (np.ndarray | None): immagine sorgente HxWxC (float32 HDR o uint8); None per generazione pura.
            mask_arr (np.ndarray | None): maschera HxW uint8, 255 = area da processare; None per generazione intera.
            prompt (str): prompt testuale per i motori di generazione.
            target_size (tuple | None): dimensione (w, h) del risultato; default = native_size del modello.
            wrap_x (bool): gestione wrap-around 360 per HDRI equirettangolari.
            feather_px (int): raggio del blur di fusione nel stitch.
            **kwargs: parametri aggiuntivi passati a engine.infer().

        Returns:
            np.ndarray: risultato HxWxC (float32 lineare se la sorgente era HDR, altrimenti uint8).
        """
        if image_arr is None or mask_arr is None:
            return self._run_full_generation(image_arr, prompt, target_size, **kwargs)
        return self._run_local_inpainting(image_arr, mask_arr, prompt, target_size, wrap_x, feather_px, **kwargs)

    # ------------------------------------------------------------------
    # Flusso A — Generazione intera (senza maschera)
    # ------------------------------------------------------------------
    def _run_full_generation(self, image_arr, prompt, target_size, **kwargs):
        ctx = PipelineContext()
        img_u8 = None
        if image_arr is not None:
            ctx.original_shape = image_arr.shape
            img_u8 = ToneMapper().forward(image_arr, ctx)
            native = self.engine.native_size
            if native and (img_u8.shape[1], img_u8.shape[0]) != (native[0], native[1]):
                img_u8 = np.array(Image.fromarray(img_u8).resize((native[0], native[1]), Image.LANCZOS))

        out_u8 = self.engine.infer(image_u8=img_u8, mask_u8=None, prompt=prompt, **kwargs)

        if target_size is None:
            target = (out_u8.shape[1], out_u8.shape[0])
        else:
            target = (int(target_size[0]), int(target_size[1]))
        out_u8 = self.upscaler.resize_to_target(out_u8, target)

        return ToneMapper().inverse(out_u8, ctx)

    # ------------------------------------------------------------------
    # Flusso B — Inpainting / generazione locale (con maschera)
    # ------------------------------------------------------------------
    def _run_local_inpainting(self, image_arr, mask_arr, prompt, target_size, wrap_x, feather_px, **kwargs):
        ctx = PipelineContext()
        ctx.original_shape = image_arr.shape

        crop_img, crop_mask, work_img = RegionCropper().extract(image_arr, mask_arr, ctx, wrap_x=wrap_x)
        if crop_img is None:
            return image_arr.copy()

        in_img = ToneMapper().forward(crop_img, ctx)
        in_mask = crop_mask
        if in_mask.ndim == 3:
            in_mask = in_mask[..., 0]
        in_mask = np.ascontiguousarray(in_mask)

        # Downscale alla risoluzione nativa del modello solo se necessaria (Lanczos img / Nearest mask)
        native = self.engine.native_size
        if native and (in_img.shape[1], in_img.shape[0]) != (native[0], native[1]):
            in_img = np.array(Image.fromarray(in_img).resize((native[0], native[1]), Image.LANCZOS))
            in_mask = np.array(Image.fromarray(in_mask).resize((native[0], native[1]), Image.NEAREST))

        out_u8 = self.engine.infer(image_u8=in_img, mask_u8=in_mask, prompt=prompt, **kwargs)

        # Upscale adattivo alla dimensione del crop (o target esplicito)
        if target_size is None:
            target = (ctx.crop_size[0], ctx.crop_size[1])
        else:
            target = (int(target_size[0]), int(target_size[1]))
        out_u8 = self.upscaler.resize_to_target(out_u8, target)

        restored = ToneMapper().inverse(out_u8, ctx)
        return RegionCropper().stitch(work_img, restored, crop_mask, ctx, feather_px=feather_px)
