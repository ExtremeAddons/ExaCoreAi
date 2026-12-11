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
            # Maschera vuota: pezza completamente trasparente (nessuna area da inpaintare).
            h, w = image_arr.shape[:2]
            return np.zeros((h, w, 4), dtype=np.float32 if image_arr.dtype == np.float32 else np.uint8)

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
        # L'espansione Reinhard di inverse() è valida solo per pixel compressi da forward():
        # i pixel generati dal modello sono contenuto nuovo in [0..1], quindi la loro
        # luminosità finale sarebbe scollegata dalla scena. Allineiamo l'esposizione
        # (mediana) alla regione mascherata della sorgente prima della composizione.
        restored = _match_exposure(work_img, restored, crop_mask, ctx.crop_coords)
        # Pezza RGBA trasparente: RGB = contenuto inpaintato, A = maschera utente (sfumata).
        return RegionCropper().place_patch(work_img, restored, crop_mask, ctx, feather_px=feather_px)


def _match_exposure(base_img, patch_img, crop_mask, crop_coords):
    """Rescala il patch generato perché la sua mediana di luminosità coincida con quella della sorgente nella regione mascherata."""
    x0, y0, x1, y1 = crop_coords
    mask = crop_mask[..., 0] if crop_mask.ndim == 3 else crop_mask
    sel = mask > 127
    if not np.any(sel):
        return patch_img

    src_med = float(np.median(base_img[y0:y1, x0:x1][sel].astype(np.float32)))
    out_med = float(np.median(patch_img[sel].astype(np.float32)))
    if out_med <= 1e-6:
        return patch_img

    scale = src_med / out_med
    return np.clip(patch_img.astype(np.float32) * scale, 0.0, None).astype(patch_img.dtype)
