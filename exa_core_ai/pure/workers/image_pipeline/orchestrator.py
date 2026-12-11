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
from .cropper import RegionCropper, _build_outward_alpha
from .upscaler import AdaptiveUpscaler


def _dilate_mask_u8(mask_u8, radius_px):
    """Espande la maschera verso l'esterno di `radius_px` pixel (kernel ellittico).

    Fallback senza cv2: iterazioni di MaxFilter PIL (una per pixel di raggio).
    """
    if mask_u8.ndim == 3:
        mask_u8 = mask_u8[..., 0]
    m = (np.asarray(mask_u8) > 127).astype(np.uint8) * 255
    if radius_px <= 0 or not np.any(m):
        return m
    try:
        import cv2
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(radius_px) + 1, 2 * int(radius_px) + 1))
        return cv2.dilate(m, kernel).astype(np.uint8)
    except ImportError:
        from PIL import ImageFilter
        for _ in range(int(radius_px)):
            m = np.array(Image.fromarray(m).filter(ImageFilter.MaxFilter(3)))
        return m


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
    # Flusso B — Inpainting / generazione locale (con maschera), in 3 fasi:
    #   prepare -> infer -> finish
    # Lo stato intermedio vive nel dict `state` (sull'istanza worker tra le chiamate);
    # le 3 fasi sono chiamabili una alla volta (client async) o in sequenza via run().
    # ------------------------------------------------------------------
    def _run_local_inpainting(self, image_arr, mask_arr, prompt, target_size, wrap_x, feather_px, **kwargs):
        state = self.prepare_local_inpainting(image_arr, mask_arr, wrap_x=wrap_x, feather_px=feather_px)
        self.infer_local_inpainting(state, prompt=prompt, **kwargs)
        return self.finish_local_inpainting(state, target_size=target_size, feather_px=feather_px)

    def prepare_local_inpainting(self, image_arr, mask_arr, wrap_x=False, feather_px=16):
        """Fase 1: crop & stitch setup, tone mapping forward, downscale alla native del modello.

        Args:
            feather_px (int): raggio esterno della sfumatura; usato per il pad minimo del crop
                e per la dilatazione della maschera di inference.

        Returns:
            dict: stato del job (ctx, in_img, in_mask, crop_mask, infer_crop_mask, work_img, empty, src_dtype).
        """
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
        }

        # Margine minimo assoluto: la sfumatura esterna non deve mai uscire dal crop
        extra_pad = max(int(feather_px or 0), 16)
        crop_img, crop_mask, work_img = RegionCropper().extract(image_arr, mask_arr, ctx, wrap_x=wrap_x, extra_pad=extra_pad)
        state['crop_mask'] = crop_mask
        state['work_img'] = work_img
        if crop_img is None:
            # Maschera vuota: infer diventa no-op e finish restituisce la pezza trasparente.
            state['empty'] = True
            return state

        # Maschera di inference: dilatazione verso l'esterno, così il modello (LaMa/OSOR)
        # genera sfondo coerente anche sul bordo di contatto e sulla fascia di sfumatura.
        dilate_px = max(6, int(feather_px or 0))
        state['infer_crop_mask'] = _dilate_mask_u8(crop_mask, dilate_px)

        in_img = ToneMapper().forward(crop_img, ctx)
        in_mask = state['infer_crop_mask']
        if in_mask.ndim == 3:
            in_mask = in_mask[..., 0]
        in_mask = np.ascontiguousarray(in_mask)

        # Downscale alla risoluzione nativa del modello solo se necessaria (Lanczos img / Nearest mask)
        native = self.engine.native_size
        if native and (in_img.shape[1], in_img.shape[0]) != (native[0], native[1]):
            in_img = np.array(Image.fromarray(in_img).resize((native[0], native[1]), Image.LANCZOS))
            in_mask = np.array(Image.fromarray(in_mask).resize((native[0], native[1]), Image.NEAREST))

        state['in_img'] = in_img
        state['in_mask'] = in_mask
        return state

    def infer_local_inpainting(self, state, prompt='', **kwargs):
        """Fase 2: inference GPU (il passo lungo). Salva out_u8 in `state` e la ritorna."""
        if state.get('empty'):
            return state
        state['out_u8'] = self.engine.infer(image_u8=state['in_img'], mask_u8=state['in_mask'], prompt=prompt, **kwargs)
        return state

    def finish_local_inpainting(self, state, target_size=None, feather_px=16):
        """Fase 3: upscale adattivo, inverse tone map, allineamento esposizione e stitch.

        Returns:
            np.ndarray: pezza RGBA finale (float32 lineare se la sorgente era float32, altrimenti uint8).
        """
        ctx = state['ctx']
        if state.get('empty'):
            # Maschera vuota: pezza completamente trasparente (nessuna area da inpaintare).
            h, w = ctx.original_shape[:2]
            return np.zeros((h, w, 4), dtype=np.float32 if state['src_dtype'] == np.float32 else np.uint8)

        out_u8 = state['out_u8']
        work_img = state['work_img']
        crop_mask = state['crop_mask']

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
        # (mediana) al SOLO sfondo intatto attorno alla maschera, mai ai pixel dell'oggetto
        # da rimuovere (che restano nella sorgente).
        restored = _match_exposure(
            work_img, restored, crop_mask, ctx.crop_coords,
            infer_mask=state.get('infer_crop_mask'), ctx=ctx)

        # Alpha aggiuntivo predetto dal modello (es. OSOR Phase II): vincolato dentro un
        # alone sicuro attorno alla maschera utente, così il modello può rimuovere anche
        # l'ombra/la sagoma attorno all'oggetto senza sporcare il resto del crop.
        extra_alpha = None
        pred_alpha = getattr(self.engine, 'last_pred_alpha', None)
        if pred_alpha is not None and crop_mask is not None:
            try:
                pa = np.asarray(pred_alpha, dtype=np.float32)
                if pa.ndim == 3:
                    pa = pa[..., 0]
                pa = np.array(Image.fromarray(pa, mode='F').resize((target[0], target[1]), Image.BILINEAR)).astype(np.float32)
                halo_px = max(48, int(feather_px or 0) * 2)
                extra_alpha = np.clip(pa * _build_outward_alpha(crop_mask, halo_px), 0.0, 1.0)
            except Exception:
                extra_alpha = None

        # Pezza RGBA trasparente: RGB = contenuto inpaintato, A = maschera utente (sfumata).
        return RegionCropper().place_patch(work_img, restored, crop_mask, ctx, feather_px=feather_px, extra_alpha=extra_alpha)


def _match_exposure(base_img, patch_img, crop_mask, crop_coords, infer_mask=None, ctx=None):
    """Rescala il patch generato sulla mediana di luminanza del SOLO sfondo intatto.

    La mediana NON viene mai calcolata dentro la maschera (dove c'è l'oggetto da rimuovere):
    si usa un anello di sfondo esterno alla maschera di inference; se l'anello è troppo
    piccolo si usa tutto il crop fuori dalla maschera, e senza pixel di sfondo il patch
    viene restituito invariato. Fattori per canale clampati in [0.75, 1.35] per stabilità.
    """
    x0, y0, x1, y1 = crop_coords
    base_mask = infer_mask if infer_mask is not None else crop_mask
    if base_mask.ndim == 3:
        base_mask = base_mask[..., 0]
    base_crop = base_img[y0:y1, x0:x1]
    if base_mask.shape[:2] != base_crop.shape[:2]:
        return patch_img

    masked = base_mask > 127
    ring = _dilate_mask_u8(base_mask, 32) > 127
    ring &= ~masked
    if np.count_nonzero(ring) < 64:
        # Anello troppo stretto: usa tutto il sfondo disponibile nel crop
        ring = ~masked
    if not np.any(ring):
        return patch_img

    src_sel = base_crop[ring].astype(np.float32)
    out_sel = patch_img[ring].astype(np.float32)
    n_ch = src_sel.shape[1] if src_sel.ndim == 2 else 1
    scale = np.ones(n_ch, dtype=np.float32)
    if src_sel.ndim == 2:
        for c in range(n_ch):
            src_med = float(np.median(src_sel[:, c]))
            out_med = float(np.median(out_sel[:, c]))
            if out_med > 1e-6:
                scale[c] = float(np.clip(src_med / out_med, 0.75, 1.35))
    else:
        src_med = float(np.median(src_sel))
        out_med = float(np.median(out_sel))
        if out_med > 1e-6:
            scale[0] = float(np.clip(src_med / out_med, 0.75, 1.35))

    scaled = patch_img.astype(np.float32) * scale
    # Clip corretto per tipo: uint8 [0,255]; float32 LDR [0,1]; float32 HDR non limitato in alto
    if patch_img.dtype != np.float32:
        return np.clip(scaled, 0.0, 255.0).astype(patch_img.dtype)
    if ctx is not None and getattr(ctx, 'is_hdr', False):
        return np.clip(scaled, 0.0, None).astype(np.float32)
    return np.clip(scaled, 0.0, 1.0).astype(np.float32)
