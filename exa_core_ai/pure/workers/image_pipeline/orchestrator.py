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
from .mask_ops import (build_outward_alpha as _build_outward_alpha,
                       dilate_mask_u8 as _dilate_mask_u8,
                       split_mask_components, component_crop_mask)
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
        """Fase 1: conta le maschere separate, crop/tone map/downscale per ciascuna.

        La maschera viene divisa in componenti connesse 4 (split puro, nessun tetto e nessuna
        fusione): ogni componente ottiene il PROPRIO crop (bbox + pad adattivo), così
        le regioni traced distanti tra loro processano a risoluzione piena invece di condividere
        una bbox gigante. Il wrap-around 360 è deciso una volta per job sull'intera maschera.

        Args:
            feather_px (int): raggio esterno della sfumatura; usato per il pad minimo del crop
                e per la dilatazione della maschera di inference.

        Returns:
            dict: stato del job con 'regions' (una voce per maschera separata) + chiavi legacy
            di reporting ('ctx', 'in_img', 'crop_mask', 'infer_crop_mask' = regione 0).
        """
        opts = dict(engine_options or {})
        ctx = PipelineContext()
        ctx.original_shape = image_arr.shape

        state = {
            'regions': [],
            'ctx': ctx,
            'work_img': None,
            'empty': False,
            'src_dtype': image_arr.dtype,
            'engine_options': opts,
            'shift_x': 0,
            'in_img': None,
            'crop_mask': None,
            'infer_crop_mask': None,
        }

        # Copia indipendente: la composizione non deve mai mutare l'array del chiamante
        work_img = np.ascontiguousarray(image_arr).copy()
        work_mask = np.ascontiguousarray(mask_arr)
        h, w = work_img.shape[:2]

        # Wrap-around 360: deciso UNA volta per job sull'intera maschera; le componenti sono
        # calcolate sulla maschera già ruotata, così una pezza a cavallo della giunzione resta connessa.
        extra_pad = max(int(feather_px or 0), 16)
        shift = 0
        if wrap_x:
            shift = RegionCropper.wrap_shift(work_mask, w, extra_pad=extra_pad)
            if shift:
                work_img = np.ascontiguousarray(np.roll(work_img, shift, axis=1))
                work_mask = np.ascontiguousarray(np.roll(work_mask, shift, axis=1))
        state['shift_x'] = shift

        components = split_mask_components(work_mask)
        if not components:
            # Maschera vuota: infer diventa no-op e finish restituisce la pezza trasparente.
            state['empty'] = True
            return state

        state['work_img'] = work_img
        cropper = RegionCropper()
        allow_rectangular = bool(getattr(self.engine, 'supports_rectangular', False))
        if opts.get('square_crop'):
            allow_rectangular = False
        resolve_fn = getattr(self.engine, 'resolve_infer_size', None)
        tone_mapper = ToneMapper()

        for comp in components:
            y0, y1, x0, x1 = cropper.component_window(comp, h, w, extra_pad=extra_pad,
                                                       allow_rectangular=allow_rectangular)
            rctx = PipelineContext()
            rctx.original_shape = image_arr.shape
            rctx.crop_coords = (x0, y0, x1, y1)
            if allow_rectangular:
                rctx.crop_size = (x1 - x0, y1 - y0)
            else:
                rctx.crop_size = (y1 - y0, y1 - y0)

            crop_img = work_img[y0:y1, x0:x1]
            # Maschera della sola componente (esclude eventuali pixel estranei nel pad)
            crop_mask = component_crop_mask(comp, y0, y1, x0, x1)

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
                infer_crop_mask = _dilate_mask_u8(crop_mask, max(dilate_px, extra_dilate))
            else:
                infer_crop_mask = (np.asarray(crop_mask) > 127).astype(np.uint8) * 255

            in_img = tone_mapper.forward(crop_img, rctx)
            in_mask = infer_crop_mask
            if in_mask.ndim == 3:
                in_mask = in_mask[..., 0]
            in_mask = np.ascontiguousarray(in_mask)

            # Downscale alla risoluzione di inference del modello solo se necessaria
            # (Lanczos img / Nearest mask); i motori a crop rettangolare la risolvono dinamicamente.
            target_wh = None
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

            state['regions'].append({
                'ctx': rctx,
                'crop_mask': crop_mask,
                'infer_crop_mask': infer_crop_mask,
                'in_img': in_img,
                'in_mask': in_mask,
                'out_u8': None,
                'pred_alpha': None,
            })

        # Chiavi legacy di reporting (regione 0): il worker le legge per il label del progresso
        first = state['regions'][0]
        state['ctx'] = first['ctx']
        state['in_img'] = first['in_img']
        state['crop_mask'] = first['crop_mask']
        state['infer_crop_mask'] = first['infer_crop_mask']
        return state

    def infer_local_inpainting(self, state, prompt='', engine_options=None, reporter=None, **kwargs):
        """Fase 2: inference GPU in sequenza per regione, su UNA sola sessione di modello.

        Schema memoria sequenziale: a fine loop il modello di inpainting non serve più e viene
        rilasciato (engine.release_models()) PRIMA della fase di upscale, così i suoi picchi
        di memoria non si sommano mai a quelli dell'upscaler.
        """
        if state.get('empty'):
            return state
        opts = {**state.get('engine_options', {}), **(engine_options or {})}
        regions = state['regions']
        n = len(regions)
        for i, region in enumerate(regions):
            if reporter is not None and n > 1:
                reporter.update(phase='inference', stage='infer',
                               label=f'Inpainting region {i + 1}/{n}...', detail=f'regione {i + 1} di {n}')
            out = self.engine.infer(image_u8=region['in_img'], mask_u8=region['in_mask'], prompt=prompt,
                                     engine_options=opts, reporter=reporter, **kwargs)
            region['out_u8'] = out
            # Alpha predetto per-regione (OSOR Phase II): catturato dopo OGNI inference,
            # perché l'engine lo sovrascrive a ogni chiamata (last_pred_alpha).
            pa = getattr(self.engine, 'last_pred_alpha', None)
            region['pred_alpha'] = np.array(pa, dtype=np.float32) if pa is not None else None

        self.engine.release_models()
        return state

    def finish_local_inpainting(self, state, target_size=None, feather_px=16, reporter=None, return_cropped=False,
                                engine_options=None):
        """Fase 3: upscale adattivo, inverse tone map, allineamento esposizione e composizione.

        Loop per-regione: ogni pezza processata viene portata al proprio target e posizionata
        sulla sua finestra; il risultato finale è UNA immagine (come prima). A fine loop le
        sessioni degli upscaler vengono rilasciate (schema memoria sequenziale: il picco
        dell'upscale non si sovrappone a quello del modello di inpainting, già rilasciato a fine infer).

        Args:
            reporter (ProgressReporter | None): pubblicato sull'upscale (stage/label/timings).
            return_cropped (bool): se True restituisce la sola pezza RGBA croppata
                come tupla `(patch_rgba, placement)` invece della tela piena; il
                posizionamento (crop_coords/shift_x/full_shape) è in `placement`.
                Con più regioni la pezza è la tela full-shape (placement identità).

        Returns:
            np.ndarray: pezza RGBA finale (float32 lineare se la sorgente era float32, altrimenti uint8).
            tuple[np.ndarray, dict]: con return_cropped=True, `(patch_rgba, placement)`;
                `(None, None)` se la maschera era vuota.
        """
        ctx = state['ctx']
        if state.get('empty') or not state.get('regions'):
            if return_cropped:
                return (None, None)
            # Maschera vuota: pezza completamente trasparente (nessuna area da inpaintare).
            h, w = ctx.original_shape[:2]
            return np.zeros((h, w, 4), dtype=np.float32 if state['src_dtype'] == np.float32 else np.uint8)

        opts = {**state.get('engine_options', {}), **(engine_options or {})}
        work_img = state['work_img']
        regions = state['regions']
        shift_x = int(state.get('shift_x', 0))
        is_float_work = work_img.dtype == np.float32
        cropper = RegionCropper()
        tone_mapper = ToneMapper()

        # Upscale adattivo alla dimensione del crop (o target esplicito), per regione
        if target_size is None:
            targets = [(r['ctx'].crop_size[0], r['ctx'].crop_size[1]) for r in regions]
        else:
            targets = [(int(target_size[0]), int(target_size[1])) for _ in regions]

        patches = []
        try:
            for region, target in zip(regions, targets):
                rctx = region['ctx']
                out_u8 = region['out_u8']
                crop_mask = region['crop_mask']

                if opts.get('skip_upscaler'):
                    # Fast test: salto la super-risoluzione ONNX e uso un semplice Lanczos
                    if (out_u8.shape[1], out_u8.shape[0]) != (target[0], target[1]):
                        out_u8 = np.array(Image.fromarray(out_u8).resize((target[0], target[1]), Image.LANCZOS))
                else:
                    out_u8 = self.upscaler.resize_to_target(out_u8, target, reporter=reporter)
                restored = tone_mapper.inverse(out_u8, rctx)

                x0, y0, x1, y1 = rctx.crop_coords
                src_crop = work_img[y0:y1, x0:x1]
                base_mask = region.get('infer_crop_mask')
                if base_mask is None:
                    base_mask = crop_mask
                if target_size is None:
                    if opts.get('match_exposure', True):
                        restored = _match_exposure(src_crop, restored, base_mask)
                    if rctx.is_hdr:
                        hdr_cap = min(rctx.hdr_max, 100.0) if rctx.hdr_max > 0.0 else 100.0
                        restored = np.clip(restored, 0.0, hdr_cap).astype(np.float32)
                extra_alpha = None
                pred_alpha = region.get('pred_alpha')
                if pred_alpha is not None and opts.get('use_extra_alpha', True):
                    try:
                        pa = np.asarray(pred_alpha, dtype=np.float32)
                        if pa.ndim == 3:
                            pa = pa[..., 0]
                        pa = np.array(Image.fromarray(pa, mode='F').resize((target[0], target[1]), Image.BILINEAR)).astype(np.float32)
                        halo_px = max(48, int(feather_px or 0) + 24)
                        extra_alpha = np.clip(pa * _build_outward_alpha(crop_mask, halo_px), 0.0, 1.0)
                    except Exception:
                        extra_alpha = None

                patches.append(cropper.build_patch_rgba(
                    restored, crop_mask, is_float=is_float_work,
                    feather_px=feather_px, extra_alpha=extra_alpha))
        finally:
            # Schema memoria sequenziale: le sessioni ONNX degli upscaler muoiono qui,
            # non appena tutte le pezze sono processate (zero VRAM residua, come oggi).
            release = getattr(self.upscaler, 'release_sessions', None)
            if callable(release):
                release()

        if return_cropped:
            if len(regions) == 1:
                rctx = regions[0]['ctx']
                placement = {
                    'crop_coords': tuple(int(v) for v in rctx.crop_coords),
                    'shift_x': shift_x,
                    'full_shape': (int(ctx.original_shape[0]), int(ctx.original_shape[1])),
                }
                return (patches[0], placement)
            # Multi-regione: pezza unica = tela full-shape con placement identità
            # (i pixel fuori da tutte le regioni restano alpha 0).
            full_h, full_w = int(ctx.original_shape[0]), int(ctx.original_shape[1])
            canvas = self._compose_canvas(work_img, regions, patches, shift_x)
            return (canvas, {'crop_coords': (0, 0, full_w, full_h), 'shift_x': 0,
                             'full_shape': (full_h, full_w)})

        return self._compose_canvas(work_img, regions, patches, shift_x)

    def _compose_canvas(self, work_img, regions, patches, shift_x):
        """Compone la tela RGBA finale: ogni pezza nella sua finestra (crop), poi unroll
        del wrap-around 360 una sola volta. La pezza ha sempre la dimensione del crop:
        con `target_size` assente la finestra e la pezza coincidono per costruzione."""
        h, w = work_img.shape[:2]
        out_dtype = np.float32 if work_img.dtype == np.float32 else np.uint8
        result = np.zeros((h, w, 4), dtype=out_dtype)
        for region, patch in zip(regions, patches):
            x0, y0, x1, y1 = region['ctx'].crop_coords
            result[y0:y1, x0:x1] = patch
        if shift_x:
            result[:] = np.roll(result, -shift_x, axis=1)
        return result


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


