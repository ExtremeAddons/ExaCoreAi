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
from .mask_ops import build_outward_alpha as _build_outward_alpha, dilate_mask_u8 as _dilate_mask_u8
from .upscaler import AdaptiveUpscaler


class ImageAIOrchestrator:
    """Orchestrazione completa: HDR, crop & stitch, downscale/upscale e inference del modello."""

    def __init__(self, engine, upscaler=None):
        self.engine = engine
        self.upscaler = upscaler if upscaler is not None else AdaptiveUpscaler()

    def run(self, image_arr=None, mask_arr=None, prompt="", target_size=None, wrap_x=False, feather_px=16,
            engine_options=None, **kwargs):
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
        return self._run_local_inpainting(image_arr, mask_arr, prompt, target_size, wrap_x, feather_px,
                                          engine_options=engine_options, **kwargs)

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
    # Flusso B — Inpainting / generazione locale (con maschera), in 3 fasi:
    #   prepare -> infer -> finish
    # Lo stato intermedio vive nel dict `state` (sull'istanza worker tra le chiamate);
    # le 3 fasi sono chiamabili una alla volta (client async) o in sequenza via run().
    # ------------------------------------------------------------------
    def _run_local_inpainting(self, image_arr, mask_arr, prompt, target_size, wrap_x, feather_px,
                              engine_options=None, **kwargs):
        state = self.prepare_local_inpainting(image_arr, mask_arr, wrap_x=wrap_x, feather_px=feather_px,
                                              engine_options=engine_options)
        self.infer_local_inpainting(state, prompt=prompt, engine_options=engine_options, **kwargs)
        return self.finish_local_inpainting(state, target_size=target_size, feather_px=feather_px,
                                            engine_options=engine_options)

    def prepare_local_inpainting(self, image_arr, mask_arr, wrap_x=False, feather_px=16, engine_options=None):
        """Fase 1: crop & stitch setup, tone mapping forward, downscale alla native del modello.

        Args:
            feather_px (int): raggio esterno della sfumatura; usato per il pad minimo del crop
                e per la dilatazione della maschera di inference.

        Returns:
            dict: stato del job (ctx, in_img, in_mask, crop_mask, infer_crop_mask, work_img, empty, src_dtype).
        """
        opts = dict(engine_options or {})
        ctx = PipelineContext()
        ctx.original_shape = image_arr.shape

        state = {
            'ctx': ctx,
            'in_img': None,
            'in_mask': None,
            'crop_mask': None,
            'infer_crop_mask': None,
            'work_img': None,
            'out_u8': None,
            'empty': False,
            'src_dtype': image_arr.dtype,
            'engine_options': opts,
        }

        # Margine minimo assoluto: la sfumatura esterna non deve mai uscire dal crop
        extra_pad = max(int(feather_px or 0), 16)
        allow_rectangular = bool(getattr(self.engine, 'supports_rectangular', False))
        if opts.get('square_crop'):
            allow_rectangular = False
        crop_img, crop_mask, work_img = RegionCropper().extract(
            image_arr, mask_arr, ctx, wrap_x=wrap_x, extra_pad=extra_pad, allow_rectangular=allow_rectangular)
        state['crop_mask'] = crop_mask
        state['work_img'] = work_img
        if crop_img is None:
            # Maschera vuota: infer diventa no-op e finish restituisce la pezza trasparente.
            state['empty'] = True
            return state

        # Maschera di inference: dilatazione verso l'esterno, così il modello (LaMa/OSOR)
        # genera sfondo coerente anche sul bordo di contatto e sulla fascia di sfumatura.
        dilate_for_feather = bool(getattr(self.engine, 'dilate_mask_for_feather', True))
        if dilate_for_feather:
            dilate_px = max(6, min(int(feather_px or 0), 24))
        else:
            dilate_px = 0
        # Override manuale della dilatazione (funziona anche su engine con dilate_mask_for_feather=False)
        extra_dilate = int(opts.get('dilate_px') or 0)
        if max(dilate_px, extra_dilate) > 0:
            state['infer_crop_mask'] = _dilate_mask_u8(crop_mask, max(dilate_px, extra_dilate))
        else:
            state['infer_crop_mask'] = (np.asarray(crop_mask) > 127).astype(np.uint8) * 255

        in_img = ToneMapper().forward(crop_img, ctx)
        in_mask = state['infer_crop_mask']
        if in_mask.ndim == 3:
            in_mask = in_mask[..., 0]
        in_mask = np.ascontiguousarray(in_mask)

        # Downscale alla risoluzione di inference del modello solo se necessaria
        # (Lanczos img / Nearest mask); i motori a crop rettangolare la risolvono dinamicamente.
        resolve_fn = getattr(self.engine, 'resolve_infer_size', None)
        if callable(resolve_fn):
            crop_wh = (in_img.shape[1], in_img.shape[0])
            try:
                target_wh = resolve_fn(crop_wh, engine_options=opts)
            except TypeError:
                # Engine che non accetta il kwarg engine_options: fallback sicuro
                target_wh = resolve_fn(crop_wh)
        else:
            target_wh = self.engine.native_size
        if target_wh and (in_img.shape[1], in_img.shape[0]) != (int(target_wh[0]), int(target_wh[1])):
            tw, th = int(target_wh[0]), int(target_wh[1])
            in_img = np.array(Image.fromarray(in_img).resize((tw, th), Image.LANCZOS))
            in_mask = np.array(Image.fromarray(in_mask).resize((tw, th), Image.NEAREST))

        state['in_img'] = in_img
        state['in_mask'] = in_mask
        return state

    def infer_local_inpainting(self, state, prompt='', engine_options=None, **kwargs):
        """Fase 2: inference GPU (il passo lungo). Salva out_u8 in `state` e la ritorna."""
        if state.get('empty'):
            return state
        opts = {**state.get('engine_options', {}), **(engine_options or {})}
        state['out_u8'] = self.engine.infer(image_u8=state['in_img'], mask_u8=state['in_mask'], prompt=prompt,
                                           engine_options=opts, **kwargs)
        return state

    def finish_local_inpainting(self, state, target_size=None, feather_px=16, reporter=None, return_cropped=False,
                                engine_options=None):
        """Fase 3: upscale adattivo, inverse tone map, allineamento esposizione e stitch.

        Args:
            reporter (ProgressReporter | None): pubblicato sull'upscale (stage/label/timings).
            return_cropped (bool): se True restituisce la sola pezza RGBA croppata
                come tupla `(patch_rgba, placement)` invece della tela piena; il
                posizionamento (crop_coords/shift_x/full_shape) è in `placement`.

        Returns:
            np.ndarray: pezza RGBA finale (float32 lineare se la sorgente era float32, altrimenti uint8).
            tuple[np.ndarray, dict]: con return_cropped=True, `(patch_rgba, placement)`;
                `(None, None)` se la maschera era vuota.
        """
        ctx = state['ctx']
        if state.get('empty'):
            if return_cropped:
                return (None, None)
            # Maschera vuota: pezza completamente trasparente (nessuna area da inpaintare).
            h, w = ctx.original_shape[:2]
            return np.zeros((h, w, 4), dtype=np.float32 if state['src_dtype'] == np.float32 else np.uint8)

        opts = {**state.get('engine_options', {}), **(engine_options or {})}
        out_u8 = state['out_u8']
        work_img = state['work_img']
        crop_mask = state['crop_mask']

        # Upscale adattivo alla dimensione del crop (o target esplicito)
        if target_size is None:
            target = (ctx.crop_size[0], ctx.crop_size[1])
        else:
            target = (int(target_size[0]), int(target_size[1]))
        if opts.get('skip_upscaler'):
            # Fast test: salto la super-risoluzione ONNX e uso un semplice Lanczos
            if (out_u8.shape[1], out_u8.shape[0]) != (target[0], target[1]):
                out_u8 = np.array(Image.fromarray(out_u8).resize((target[0], target[1]), Image.LANCZOS))
        else:
            out_u8 = self.upscaler.resize_to_target(out_u8, target, reporter=reporter)
        restored = ToneMapper().inverse(out_u8, ctx)
        x0, y0, x1, y1 = ctx.crop_coords
        src_crop = work_img[y0:y1, x0:x1]
        base_mask = state.get('infer_crop_mask')
        if base_mask is None:
            base_mask = crop_mask
        if target_size is None:
            if opts.get('match_exposure', True):
                restored = _match_exposure(src_crop, restored, base_mask)
            if ctx.is_hdr:
                hdr_cap = min(ctx.hdr_max, 100.0) if ctx.hdr_max > 0.0 else 100.0
                restored = np.clip(restored, 0.0, hdr_cap).astype(np.float32)
        extra_alpha = None
        pred_alpha = getattr(self.engine, 'last_pred_alpha', None) if opts.get('use_extra_alpha', True) else None
        if pred_alpha is not None and crop_mask is not None:
            try:
                pa = np.asarray(pred_alpha, dtype=np.float32)
                if pa.ndim == 3:
                    pa = pa[..., 0]
                pa = np.array(Image.fromarray(pa, mode='F').resize((target[0], target[1]), Image.BILINEAR)).astype(np.float32)
                halo_px = max(48, int(feather_px or 0) + 24)
                extra_alpha = np.clip(pa * _build_outward_alpha(crop_mask, halo_px), 0.0, 1.0)
            except Exception:
                extra_alpha = None
        if return_cropped:
            patch_rgba = RegionCropper().build_patch_rgba(
                restored, crop_mask, is_float=(work_img.dtype == np.float32),
                feather_px=feather_px, extra_alpha=extra_alpha)
            placement = {
                'crop_coords': tuple(int(v) for v in ctx.crop_coords),
                'shift_x': int(ctx.shift_x),
                'full_shape': (int(ctx.original_shape[0]), int(ctx.original_shape[1])),
            }
            return (patch_rgba, placement)
        return RegionCropper().place_patch(work_img, restored, crop_mask, ctx, feather_px=feather_px, extra_alpha=extra_alpha)


def _match_exposure(src_arr, out_arr, base_mask):
    if src_arr is None or out_arr is None or base_mask is None:
        return out_arr
    if base_mask.ndim == 3:
        base_mask = base_mask[..., 0]
    if src_arr.shape[:2] != out_arr.shape[:2] or base_mask.shape[:2] != src_arr.shape[:2]:
        return out_arr
    masked = base_mask > 127
    ring_radius = max(8, min(src_arr.shape[:2]) // 24)
    ring = _dilate_mask_u8(base_mask, ring_radius) > 127
    ring &= ~masked
    if np.count_nonzero(ring) < 64:
        ring = ~masked
    if not np.any(ring):
        return out_arr
    src_sel = src_arr[ring].astype(np.float32)
    out_sel = out_arr[ring].astype(np.float32)
    n_ch = src_sel.shape[1] if src_sel.ndim == 2 else 1
    scale = np.ones(n_ch, dtype=np.float32)
    if src_sel.ndim == 2:
        for c in range(n_ch):
            out_med = float(np.median(out_sel[:, c]))
            if out_med > 1e-6:
                scale[c] = float(np.clip(float(np.median(src_sel[:, c])) / out_med, 0.85, 1.18))
    else:
        out_med = float(np.median(out_sel))
        if out_med > 1e-6:
            scale[0] = float(np.clip(float(np.median(src_sel)) / out_med, 0.85, 1.18))
    matched = out_arr.astype(np.float32) * scale
    if out_arr.dtype == np.uint8:
        return np.clip(np.rint(matched), 0.0, 255.0).astype(np.uint8)
    return np.maximum(matched, 0.0).astype(np.float32)


