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


import os
import sys
import time

import numpy as np
from PIL import Image

from .context import PipelineContext
from .tone_mapper import ToneMapper, _linear_to_srgb
from .cropper import RegionCropper
from .mask_ops import (dilate_mask_u8 as _dilate_mask_u8,
                       distance_transform_outward as _distance_transform_outward,
                       split_mask_components, merge_nearby_components, component_crop_mask)
from .upscaler import AdaptiveUpscaler
from .edge_band import apply_edge_band as _apply_edge_band
from .hd_detail import (HD_FEATHER_COVER_MAX,
                        prepare_region_detail_job as _prepare_region_detail_job,
                        apply_region_detail_tiles as _apply_region_detail_tiles,
                        match_grain as _match_grain)
from .spherical_projection import EquirectangularProjection, SphericalImageNormalizer
try:
    # Worker daemon mode: workers/ is a flat sys.path entry.
    from projection import resolve_projection, resolve_spherical_options
except ImportError:
    # Package mode (exa_core_ai.pure.workers.image_pipeline.*).
    from ..projection import resolve_projection, resolve_spherical_options


class ImageAIOrchestrator:
    """Orchestrazione completa: HDR, crop & stitch, downscale/upscale e inference del modello."""

    # Opzione A — tiling longitudinale delle maschere sferiche troppo larghe per un solo frame:
    # fette da ~60° con ~10° di overlap, frame compatto (pad ridotto) per restare ben risolte.
    _SLICE_DEG = 60.0
    _SLICE_OVERLAP_DEG = 10.0
    _SLICE_PAD = 1.65
    _SLICE_MAX_HALF_FOV = 1.08

    def __init__(self, engine, upscaler=None):
        self.engine = engine
        self.upscaler = upscaler if upscaler is not None else AdaptiveUpscaler()

    def run(self, image_arr=None, mask_arr=None, prompt="", target_size=None, wrap_x=False, feather_px=16,
            engine_options=None, projection=None, **kwargs):
        """Punto d'ingresso unico della pipeline.

        Args:
            image_arr (np.ndarray | None): immagine sorgente HxWxC (float32 HDR o uint8); None per generazione pura.
            mask_arr (np.ndarray | None): maschera HxW uint8, 255 = area da processare; None per generazione intera.
            prompt (str): prompt testuale per i motori di generazione.
            target_size (tuple | None): dimensione (w, h) del risultato; default = native_size del modello.
            wrap_x (bool): gestione wrap-around 360 per HDRI equirettangolari (legacy, usato se projection=None).
            feather_px (int): raggio del blur di fusione nel stitch.
            projection (str | None): proiezione esplicita ('flat' | 'equirectangular'); quando None
                viene letta da engine_options oppure dedotta da wrap_x.
            **kwargs: parametri aggiuntivi passati a engine.infer().

        Returns:
            np.ndarray: risultato HxWxC (float32 lineare se la sorgente era HDR, altrimenti uint8).
        """
        if image_arr is None or mask_arr is None:
            return self._run_full_generation(image_arr, prompt, target_size, **kwargs)
        return self._run_local_inpainting(image_arr, mask_arr, prompt, target_size, wrap_x, feather_px,
                                          engine_options=engine_options, projection=projection, **kwargs)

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
                              engine_options=None, projection=None, **kwargs):
        state = self.prepare_local_inpainting(image_arr, mask_arr, wrap_x=wrap_x, feather_px=feather_px,
                                              engine_options=engine_options, projection=projection)
        self.infer_local_inpainting(state, prompt=prompt, engine_options=engine_options, **kwargs)
        return self.finish_local_inpainting(state, target_size=target_size, feather_px=feather_px,
                                            engine_options=engine_options)

    def prepare_local_inpainting(self, image_arr, mask_arr, wrap_x=False, feather_px=16, engine_options=None,
                                 projection=None):
        """Fase 1: raggruppa le maschere, crop/tone map/downscale per ciascuna componente.

        La maschera viene divisa in componenti connesse 4 (`split_mask_components`, puro) e poi
        raggruppata da `merge_nearby_components` (Opzione C: isole vicine assorbite nella stessa
        componente, con wrap su X quando `wrap_x` è attivo). Ogni componente ottiene il PROPRIO
        crop: frame tangente singolo se entra in un frustum, altrimenti (Opzione A) fette
        longitudinali ~60° con ~10° di overlap e frame compatto; il crop classico resta il
        fallback quando il frame tangente non è applicabile (o con `spherical_tiling=False`).
        Il wrap-around 360 è deciso una volta per job sull'intera maschera.

        Args:
            feather_px (int): raggio esterno della sfumatura; usato per il pad minimo del crop.
            projection (str | None): proiezione esplicita ('flat' | 'equirectangular'); quando
                None viene letta da `engine_options` oppure dedotta dal legacy `wrap_x`.
                'flat' forza wrap_x=False e spegne normalizzazione/tiling sferici.

        Returns:
            dict: stato del job con 'regions' (una voce per regione o fetta) + chiavi legacy
            di reporting ('ctx', 'in_img', 'crop_mask', 'infer_crop_mask' = regione 0).
        """
        opts = dict(engine_options or {})
        if projection is None:
            projection = opts.get('projection')
        projection, wrap_x = resolve_projection(projection, wrap_x=wrap_x)
        opts = resolve_spherical_options(projection, opts)
        opts['projection'] = projection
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
            'projection': projection,
            'wrap_x': bool(wrap_x),
            'in_img': None,
            'crop_mask': None,
            'infer_crop_mask': None,
        }

        # Copia indipendente: la composizione non deve mai mutare l'array del chiamante
        work_img = np.ascontiguousarray(image_arr).copy()
        work_mask = np.ascontiguousarray(mask_arr)
        h, w = work_img.shape[:2]
        raw_mask = np.asarray(mask_arr)
        if raw_mask.ndim == 3:
            raw_mask = raw_mask[..., 0]
        full_mask = (raw_mask > 127).astype(np.uint8) * 255
        full_mask = np.ascontiguousarray(full_mask)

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

        # Opzione C: fonde le componenti vicine e le isole racchiuse (funzione separata dallo split).
        components = merge_nearby_components(
            components, w, wrap_x=bool(wrap_x),
            threshold=max(2 * extra_pad, int(round(0.015 * w))))

        state['work_img'] = work_img
        cropper = RegionCropper()
        allow_rectangular = bool(getattr(self.engine, 'supports_rectangular', False))
        if opts.get('square_crop'):
            allow_rectangular = False
        resolve_fn = getattr(self.engine, 'resolve_infer_size', None)
        tone_mapper = ToneMapper()
        use_spherical = bool(wrap_x) and bool(opts.get('spherical_normalize', True))
        spherical_tiling = bool(opts.get('spherical_tiling', True))
        max_tangent_size = self._adaptive_max_tangent_size(opts, h)
        cfg = {
            'image_arr': image_arr, 'work_img': work_img, 'h': h, 'w': w, 'shift': shift,
            'full_mask': full_mask,
            'extra_pad': extra_pad, 'cropper': cropper,
            'normalizer': SphericalImageNormalizer(),
            'allow_rectangular': allow_rectangular,
            'use_spherical': use_spherical, 'spherical_tiling': spherical_tiling,
            'explicit_tangent_size': opts.get('tangent_size'),
            'max_tangent_size': max_tangent_size,
            'min_tangent_size': min(1024, max(256, int(round(h / 64.0)) * 64)),
            'scratch': {'mask': None},
        }
        group_counter = 0

        for comp in components:
            specs = self._component_region_specs(comp, cfg)
            if specs and specs[0].get('slice_x_start') is not None:
                # Fette della stessa componente: stesso group_id (composizione con rampa coseno).
                group_counter += 1
                for spec in specs:
                    spec['group_id'] = group_counter

            for spec in specs:
                crop_mask = spec['crop_mask']
                rctx = PipelineContext()
                rctx.original_shape = image_arr.shape
                rctx.crop_coords = tuple(spec['crop_coords'])
                rctx.crop_size = tuple(spec['crop_size'])

                # T28: maschera di inference = maschera utente esatta (nessuna dilatazione di
                # feather; T27/SDXL Inpainting 1.0 validato cosi'). Solo un dilate_px esplicito
                # nelle opzioni espande la maschera. Sul frame tangente l'inference usa la
                # maschera completa proiettata (spec.get('infer_mask')): nessuna fetta vede
                # altri oggetti mascherati nel proprio padding come sfondo valido.
                infer_base = spec.get('infer_mask')
                if infer_base is None:
                    infer_base = crop_mask
                infer_pad = int(opts.get('dilate_px') or 0)
                if infer_pad > 0:
                    infer_crop_mask = _dilate_mask_u8(infer_base, infer_pad)
                else:
                    infer_crop_mask = (np.asarray(infer_base) > 127).astype(np.uint8) * 255

                shared_ctx = spec.get('shared_ctx')
                if shared_ctx is not None:
                    # Fette della stessa componente: esposizione/hdr_max condivisi (niente salti).
                    in_img = self._tone_forward_shared(spec['crop_img'], rctx, shared_ctx)
                else:
                    in_img = tone_mapper.forward(spec['crop_img'], rctx, mask_arr=infer_crop_mask)
                # Sorgente tone-mappata alla risoluzione del crop: serve a fine pipeline per la
                # correzione colore di bordo e per la copia forzata fuori-maschera (T27).
                src_u8 = in_img
                in_mask = infer_crop_mask
                if in_mask.ndim == 3:
                    in_mask = in_mask[..., 0]
                in_mask = np.ascontiguousarray(in_mask)

                # Downscale alla risoluzione di inference del modello solo se necessaria:
                # img Lanczos, maschera BOX + binarizzazione (>0) così le maschere lunghe e sottili
                # non vengono erose o spezzate prima della risoluzione del modello.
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
                    in_mask = np.array(Image.fromarray(in_mask).resize((tw, th), Image.BOX))
                    in_mask = (in_mask > 0).astype(np.uint8) * 255

                region = {
                    'ctx': rctx,
                    'crop_mask': crop_mask,
                    'infer_crop_mask': infer_crop_mask,
                    'in_img': in_img,
                    'in_mask': in_mask,
                    'src_u8': src_u8,
                    'out_u8': None,
                }
                frame = spec.get('frame')
                if frame is not None:
                    region['tangent_frame'] = frame
                    region['src_crop'] = spec['crop_img']
                if spec.get('group_id') is not None:
                    region['group_id'] = spec['group_id']
                    region['slice_x_start'] = float(spec.get('slice_x_start', 0.0))
                    region['slice_overlap_px'] = int(spec.get('slice_overlap_px') or 0)
                state['regions'].append(region)

        # Chiavi legacy di reporting (regione 0): il worker le legge per il label del progresso
        first = state['regions'][0]
        state['ctx'] = first['ctx']
        state['in_img'] = first['in_img']
        state['crop_mask'] = first['crop_mask']
        state['infer_crop_mask'] = first['infer_crop_mask']
        return state

    @staticmethod
    def _adaptive_max_tangent_size(engine_options, height):
        """Tetto max_tangent_size: esplicito se passato, altrimenti 4096 per tutte le risoluzioni."""
        explicit = (engine_options or {}).get('max_tangent_size')
        if explicit:
            return int(explicit)
        return 4096

    def _component_region_specs(self, comp, cfg):
        """Specifiche di lavorazione (crop/maschera/frame) per UNA componente.

        Ritorna una lista di dict con 'crop_img', 'crop_mask', 'crop_coords', 'crop_size',
        'frame' (TangentFrame | None) e — solo per le fette — 'slice_x_start',
        'slice_overlap_px' e 'shared_ctx'. Una voce sola = frame singolo o crop classico;
        più voci = tiling longitudinale della componente (Opzione A).
        """
        w, h = cfg['w'], cfg['h']
        specs = []
        if cfg['use_spherical']:
            xs_orig, ys_orig = self._component_pixels(comp, w, cfg['shift'])
            probe_frame = EquirectangularProjection.fit_tangent_frame(
                xs_orig, ys_orig, w, h, out_size=cfg['min_tangent_size'])
            if not probe_frame.clipped:
                specs = [self._single_tangent_spec(xs_orig, ys_orig, probe_frame, cfg)]
            elif cfg['spherical_tiling']:
                specs = self._sliced_tangent_specs(xs_orig, ys_orig, cfg)
        if not specs:
            y0, y1, x0, x1 = cfg['cropper'].component_window(
                comp, h, w, extra_pad=cfg['extra_pad'],
                allow_rectangular=cfg['allow_rectangular'])
            specs = [{
                # Maschera della sola componente (esclude eventuali pixel estranei nel pad)
                'crop_mask': component_crop_mask(comp, y0, y1, x0, x1),
                'crop_img': cfg['work_img'][y0:y1, x0:x1],
                'crop_coords': (x0, y0, x1, y1),
                'crop_size': (x1 - x0, y1 - y0),
                'frame': None,
            }]
        return specs

    @staticmethod
    def _component_pixels(comp, width, shift):
        """Coordinate pixel della componente nello spazio equirettangolare originale (senza shift)."""
        xs_parts = []
        ys_parts = []
        for ry, rx0, rx1 in comp['runs']:
            n = int(rx1 - rx0)
            xs_parts.append((np.arange(rx0, rx1) - shift) % width)
            ys_parts.append(np.full(n, ry, dtype=np.int64))
        if not xs_parts:
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
        return np.concatenate(xs_parts), np.concatenate(ys_parts)

    @staticmethod
    def _scratch_mask(scratch, h, w):
        """Buffer uint8 (h, w) riutilizzato per proiettare una sola componente alla volta."""
        buf = scratch.get('mask')
        if buf is None or buf.shape != (h, w):
            buf = np.zeros((h, w), dtype=np.uint8)
            scratch['mask'] = buf
        return buf

    @staticmethod
    def _tangent_size(probe_frame, width, explicit_tangent_size, min_tangent_size, max_tangent_size):
        """Lato della tela tangente: esplicito oppure proporzionale al FOV del frame probe."""
        if explicit_tangent_size:
            t_size = int(round(int(explicit_tangent_size) / 64.0)) * 64
            return max(64, t_size)
        raw_side = 2.0 * probe_frame.tan_half_fov * (float(width) / (2.0 * np.pi))
        t_size = int(round(raw_side / 64.0)) * 64
        return int(np.clip(t_size, min_tangent_size, max_tangent_size))

    @staticmethod
    def _project_mask_to_frame(mask_u8, frame):
        """Proietta una maschera equirettangolare (uint8 0/255) sul TangentFrame (nearest)."""
        arr = np.asarray(mask_u8)
        if arr.ndim == 3:
            arr = arr[..., 0]
        h, w = frame.orig_hw
        out = frame.out_size
        t = frame.tan_half_fov
        lin = np.linspace(-t, t, out, dtype=np.float64)
        rays = EquirectangularProjection.unproject_tangent_to_rays(lin[None, :], lin[::-1][:, None], frame)
        eq_x, eq_y = EquirectangularProjection.rays_to_px(rays, w, h)
        nn_x = np.mod(np.rint(eq_x).astype(np.int64), w)
        nn_y = np.clip(np.rint(eq_y).astype(np.int64), 0, h - 1)
        return (arr[nn_y, nn_x] > 127).astype(np.uint8) * 255

    def _single_tangent_spec(self, xs_orig, ys_orig, probe_frame, cfg):
        """Frame tangente singolo: percorso standard, parametri invariati."""
        w, h = cfg['w'], cfg['h']
        t_size = self._tangent_size(probe_frame, w, cfg['explicit_tangent_size'],
                                    cfg['min_tangent_size'], cfg['max_tangent_size'])
        frame = EquirectangularProjection.fit_tangent_frame(xs_orig, ys_orig, w, h, out_size=t_size)
        buf = self._scratch_mask(cfg['scratch'], h, w)
        if xs_orig.size:
            buf[ys_orig, xs_orig] = 255
        flat_img, flat_mask = cfg['normalizer'].forward(cfg['image_arr'], buf, frame)
        if xs_orig.size:
            buf[ys_orig, xs_orig] = 0
        full_mask = cfg.get('full_mask')
        if full_mask is not None:
            flat_infer_mask = self._project_mask_to_frame(full_mask, frame)
        else:
            flat_infer_mask = flat_mask
        return {'crop_img': flat_img, 'crop_mask': flat_mask, 'infer_mask': flat_infer_mask,
                'crop_coords': (0, 0, t_size, t_size), 'crop_size': (t_size, t_size),
                'frame': frame}

    @staticmethod
    def _circular_longitude_span(xs_orig, width):
        """Intervallo continuo [start, end) in pixel di longitudine della componente.

        Il taglio cade nel massimo gap circolare di u; `end` può superare `width` quando
        l'intervallo attraversa la giunzione 0/360.
        """
        if xs_orig.size == 0:
            return 0.0, float(width)
        cols = np.unique(np.asarray(xs_orig, dtype=np.int64))
        if cols.size == 1:
            return float(cols[0]), float(cols[0]) + 1.0
        u = cols.astype(np.float64) / float(width)
        gaps = np.diff(u)
        wrap_gap = u[0] + 1.0 - u[-1]
        if wrap_gap >= float(gaps.max()):
            start_u, end_u = float(u[0]), float(u[-1]) + 1.0 / float(width)
        else:
            k = int(np.argmax(gaps))
            start_u, end_u = float(u[k + 1]), float(u[k]) + 1.0 + 1.0 / float(width)
        return start_u * float(width), end_u * float(width)

    def _sliced_tangent_specs(self, xs_orig, ys_orig, cfg):
        """Opzione A: fette longitudinali (~60° con ~10° di overlap) su frame tangente compatto.

        Ritorna [] quando il tiling non è applicabile in sicurezza (una fetta risulterebbe ancora
        tagliata, o serve una sola fetta): il chiamante ricade sul crop classico. Le fette
        condividono lo stesso contesto di tone mapping (esposizione/hdr_max dell'intera componente).
        """
        w, h = cfg['w'], cfg['h']
        normalizer = cfg['normalizer']
        start, end = self._circular_longitude_span(xs_orig, w)
        slice_w = self._SLICE_DEG / 360.0 * float(w)
        overlap = self._SLICE_OVERLAP_DEG / 360.0 * float(w)
        step = max(1.0, slice_w - overlap)
        span = max(0.0, end - start)
        if span <= slice_w:
            starts = [start]
        else:
            n = int(np.ceil((span - overlap) / step))
            starts = [start + i * step for i in range(max(2, n))]

        # Coordinate longitudinali continue: chi è prima di `start` appartiene alla coda del wrap.
        x_cont = xs_orig.astype(np.float64)
        x_cont = np.where(x_cont < start, x_cont + float(w), x_cont)
        buf = self._scratch_mask(cfg['scratch'], h, w)
        full_mask = cfg.get('full_mask')
        specs = []
        samples = []
        for st in starts:
            sel = (x_cont >= st) & (x_cont <= st + slice_w)
            xs_s = xs_orig[sel]
            ys_s = ys_orig[sel]
            if xs_s.size == 0:
                continue
            # Probe compatta: tan_half_fov della fetta + campione per il tone mapping condiviso.
            probe = EquirectangularProjection.fit_tangent_frame(
                xs_s, ys_s, w, h, out_size=256,
                pad_factor=self._SLICE_PAD, max_half_fov=self._SLICE_MAX_HALF_FOV)
            if probe.clipped:
                return []
            buf[ys_s, xs_s] = 255
            sample_img, sample_local_mask = normalizer.forward(cfg['image_arr'], buf, probe)
            buf[ys_s, xs_s] = 0
            if full_mask is not None:
                sample_mask = self._project_mask_to_frame(full_mask, probe)
            else:
                sample_mask = sample_local_mask
            samples.append((sample_img, sample_mask))

            t_size = self._tangent_size(probe, w, cfg['explicit_tangent_size'],
                                        cfg['min_tangent_size'], cfg['max_tangent_size'])
            frame = EquirectangularProjection.fit_tangent_frame(
                xs_s, ys_s, w, h, out_size=t_size,
                pad_factor=self._SLICE_PAD, max_half_fov=self._SLICE_MAX_HALF_FOV)
            if frame.clipped:
                return []
            buf[ys_s, xs_s] = 255
            flat_img, flat_mask = normalizer.forward(cfg['image_arr'], buf, frame)
            buf[ys_s, xs_s] = 0
            if full_mask is not None:
                flat_infer_mask = self._project_mask_to_frame(full_mask, frame)
            else:
                flat_infer_mask = flat_mask
            specs.append({
                'crop_img': flat_img, 'crop_mask': flat_mask, 'infer_mask': flat_infer_mask,
                'crop_coords': (0, 0, t_size, t_size), 'crop_size': (t_size, t_size),
                'frame': frame,
                'slice_x_start': float(st),
                # prima fetta: nessuna fetta precedente -> nessuna rampa di ingresso
                'slice_overlap_px': int(overlap) if specs else 0,
            })
        if len(specs) < 2:
            return []
        shared_ctx = self._shared_tone_context(samples, cfg['image_arr'])
        for spec in specs:
            spec['shared_ctx'] = shared_ctx
        return specs

    @staticmethod
    def _shared_tone_context(samples, image_arr):
        """Contesto di tone mapping condiviso fra le fette della stessa componente.

        Le statistiche (mediana fuori maschera, picco HDR) sono stimate sull'unione dei campioni
        proiettati di tutte le fette: esposizione e hdr_max identici per ogni fetta, quindi
        nessun salto di luminosità negli overlap.
        """
        ctx = PipelineContext()
        ctx.original_shape = image_arr.shape
        if image_arr.dtype == np.uint8:
            ctx.is_float = False
            ctx.is_hdr = False
            ctx.hdr_max = 0.0
            ctx.exposure_scale = 1.0
            return ctx
        pix_parts = []
        mask_parts = []
        for sample_img, sample_mask in samples:
            step = max(1, int(round(max(sample_img.shape[:2]) / 128.0)))
            pix_parts.append(np.ascontiguousarray(sample_img[::step, ::step]).reshape(-1, sample_img.shape[-1]))
            mask_parts.append(np.ascontiguousarray(sample_mask[::step, ::step]).reshape(-1))
        pix = np.concatenate(pix_parts, axis=0)
        msk = np.concatenate(mask_parts, axis=0)
        probe_ctx = PipelineContext()
        probe_ctx.original_shape = image_arr.shape
        ToneMapper().forward(pix.reshape(1, -1, pix.shape[1]), probe_ctx, mask_arr=msk.reshape(1, -1))
        ctx.is_float = True
        ctx.is_hdr = bool(probe_ctx.is_hdr)
        ctx.hdr_max = float(probe_ctx.hdr_max)
        ctx.exposure_scale = float(probe_ctx.exposure_scale)
        return ctx

    @staticmethod
    def _tone_forward_shared(crop_img, rctx, shared_ctx):
        """Tone map del crop con contesto condiviso fra fette (stessi passaggi di ToneMapper.forward).

        Le statistiche sono fissate dal contesto condiviso (nessuna modifica a tone_mapper.py).
        """
        rctx.is_float = bool(shared_ctx.is_float)
        rctx.is_hdr = bool(shared_ctx.is_hdr)
        rctx.hdr_max = float(shared_ctx.hdr_max)
        rctx.exposure_scale = float(shared_ctx.exposure_scale)
        if not rctx.is_float:
            return np.asarray(crop_img).copy()
        arr = np.maximum(np.asarray(crop_img).astype(np.float32), 0.0)
        scale = float(rctx.exposure_scale) if rctx.exposure_scale > 0.0 else 1.0
        if rctx.is_hdr:
            scaled = arr * scale
            m = np.max(scaled, axis=2, keepdims=True)
            m_comp = m / (1.0 + m)
            gain = np.where(m > 0.000001, m_comp / np.maximum(m, 0.000001), 0.0)
            compressed = np.clip(scaled * gain, 0.0, 1.0)
            srgb_hdr = _linear_to_srgb(compressed) * 255.0
            return np.ascontiguousarray(np.clip(np.rint(srgb_hdr), 0.0, 255.0).astype(np.uint8))
        srgb = np.clip(_linear_to_srgb(np.clip(arr * scale, 0.0, 1.0)), 0.0, 1.0) * 255.0
        return np.ascontiguousarray(np.clip(np.rint(srgb), 0.0, 255.0).astype(np.uint8))

    def infer_local_inpainting(self, state, prompt='', engine_options=None, reporter=None, **kwargs):
        """Fase 2: inference GPU in sequenza per regione, su UNA sola sessione di modello.

        Con piu' regioni alla stessa risoluzione e un engine che espone `infer_tiles`,
        tutte le regioni sono passate in UNA sola chiamata batch (nessun ricaricamento del
        modello tra una regione e l'altra). Altrimenti resta il ciclo su `engine.infer()`.

        Schema memoria sequenziale: a fine passaggio il modello di inpainting non serve più e
        viene rilasciato (engine.release_models()) PRIMA della fase di upscale, così i suoi
        picchi di memoria non si sommano mai a quelli dell'upscaler.
        """
        state['last_prompt'] = prompt or ''
        if state.get('empty'):
            return state
        opts = {**state.get('engine_options', {}), **(engine_options or {})}
        regions = state['regions']
        n = len(regions)
        infer_tiles = getattr(self.engine, 'infer_tiles', None)
        same_resolution = (n > 1 and callable(infer_tiles)
                           and len({r['in_img'].shape[:2] for r in regions}) == 1)
        if same_resolution:
            seed_base = self._resolve_batch_seed(prompt, opts)
            batch_opts = dict(opts)
            batch_opts['seed'] = int(seed_base)
            region_seeds = [((int(seed_base) + i) % 2147483647) or 1 for i in range(n)]
            if reporter is not None:
                reporter.update(phase='inference', stage='infer',
                                label=f'Inpainting {n} regions...', detail=f'{n} regioni')
            outs = infer_tiles([r['in_img'] for r in regions],
                               [r['in_mask'] for r in regions],
                               prompt=prompt,
                               engine_options=batch_opts,
                               reporter=reporter,
                               phase='inference',
                               tile_label='Inpainting',
                               seeds=region_seeds,
                               update_last_seed=True,
                               **kwargs)
            if outs is None or len(outs) != n:
                raise RuntimeError(f'infer_tiles: attese {n} regioni, '
                                   f'ricevute {0 if outs is None else len(outs)}')
            for region, out in zip(regions, outs):
                region['out_u8'] = out
            used_seed = int(getattr(self.engine, 'last_used_seed', 0) or 0)
            state['used_seed'] = used_seed if used_seed > 0 else int(seed_base)
        else:
            for i, region in enumerate(regions):
                if reporter is not None and n > 1:
                    reporter.update(phase='inference', stage='infer',
                                   label=f'Inpainting region {i + 1}/{n}...', detail=f'regione {i + 1} di {n}')
                out = self.engine.infer(image_u8=region['in_img'], mask_u8=region['in_mask'], prompt=prompt,
                                         engine_options=opts, reporter=reporter, **kwargs)
                region['out_u8'] = out

            # Seed realmente usato dall'engine: viene propagato nel job state e dalla
            # pipeline_worker nel risultato, così il chiamante può rigenerare lo stesso
            # inpainting (es. rebuild a risoluzione diversa) con lo stesso seed.
            state['used_seed'] = int(getattr(self.engine, 'last_used_seed', 0) or 0)

        self.engine.release_models()
        return state

    def _resolve_batch_seed(self, prompt, opts):
        """Risolve il seed una sola volta (anche se <= 0) per il batch di regioni."""
        resolver = getattr(self.engine, '_resolve_options', None)
        seed = 0
        if callable(resolver):
            try:
                resolved = resolver(prompt, opts) or {}
                seed = int(resolved.get('seed') or 0)
            except Exception:
                seed = 0
        if seed <= 0:
            seed_raw = opts.get('seed')
            try:
                seed = int(seed_raw) if seed_raw is not None else 0
            except (TypeError, ValueError):
                seed = 0
        if seed <= 0:
            seed = int(np.random.default_rng().integers(1, 2147483647))
        return seed

    def finish_local_inpainting(self, state, target_size=None, feather_px=16, reporter=None, return_cropped=False,
                                engine_options=None):
        """Fase 3: upscale adattivo, inverse tone map, allineamento esposizione e composizione.

        Quattro fasi accorpate su tutte le regioni: (A) primo upscale raggruppato per upscaler,
        (B) HD detail unico a 2048 px su tutte le regioni HD, (C) secondo upscale x2plus sul solo
        riquadro attivo, (D) rifinitura finale per regione a risoluzione target. Il risultato
        finale è UNA immagine; a fine loop le sessioni degli upscaler vengono rilasciate (schema
        memoria sequenziale: il picco dell'upscale non si sovrappone a quello del modello di
        inpainting, già rilasciato a fine infer).

        Args:
            reporter (ProgressReporter | None): pubblicato sull'upscale (stage/label/timings).
            return_cropped (bool): se True restituisce la sola pezza RGBA croppata
                come tupla `(patch_rgba, placement)` invece della tela piena; il
                posizionamento (crop_coords/shift_x/full_shape) è in `placement`.
                Con più regioni o fette la pezza è la tela composta ritagliata sul bbox
                minimo dei pixel con alpha > 0 (shift_x = w // 2 solo con wrap 0/360 attivo
                e bbox che attraversa il bordo).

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

        if target_size is None:
            targets = [(r['ctx'].crop_size[0], r['ctx'].crop_size[1]) for r in regions]
        else:
            targets = [(int(target_size[0]), int(target_size[1])) for _ in regions]

        infer_tiles = getattr(self.engine, 'infer_tiles', None)
        has_infer_tiles = callable(infer_tiles)
        skip_upscaler = bool(opts.get('skip_upscaler'))
        standard_upscaler = self._is_adaptive_upscaler_default(self.upscaler)
        base_seed = int(state.get('used_seed') or opts.get('seed') or 0)

        rdatas = []
        for region, target in zip(regions, targets):
            tw, th = int(target[0]), int(target[1])
            target_max = max(tw, th)
            crop_mask_bool = np.asarray(region['crop_mask']) > 127
            infer_src = region.get('infer_crop_mask')
            if infer_src is None:
                infer_src = region['crop_mask']
            infer_mask_bool = np.asarray(infer_src) > 127
            hd_active = bool(opts.get('hd_detail', True) and target_max > 2048
                             and has_infer_tiles and bool(crop_mask_bool.any()))
            if hd_active:
                detail_wh = self._detail_size_for_target((tw, th), opts.get('hd_detail_max_size', 2048))
            else:
                detail_wh = (tw, th)
            crop_scale = max(1.0, target_max / 1024.0)
            if feather_px and int(feather_px) > 0:
                eff_feather = int(round(int(feather_px) * crop_scale))
            else:
                eff_feather = 0
            rdatas.append({
                'region': region,
                'target': (tw, th),
                'target_max': target_max,
                'hd_active': hd_active,
                'detail_wh': (int(detail_wh[0]), int(detail_wh[1])),
                'crop_mask_raw': crop_mask_bool,
                'infer_mask_raw': infer_mask_bool,
                'eff_feather': eff_feather,
                'out_stage': None,
                'out_detail': None,
                'out_target': None,
                'src_target': None,
                'detail_job': None,
                'full_active_mask_detail': None,
            })

        patches = []
        try:
            # Fase A — preparazione target e primo upscale (gruppi accorpati per upscaler).
            self._finish_phase_a_upscale(rdatas, reporter, skip_upscaler, standard_upscaler)

            # Fase B — HD detail unico su tutte le regioni HD a risoluzione detail_wh.
            hd_indices = [i for i, rd in enumerate(rdatas) if rd['hd_active']]
            if hd_indices:
                detail_jobs = []
                global_tiles = []
                global_masks = []
                for idx in hd_indices:
                    rd = rdatas[idx]
                    out_d = rd['out_stage']
                    dw, dh = int(out_d.shape[1]), int(out_d.shape[0])
                    detail_max = max(dw, dh)
                    if rd['eff_feather'] > 0 and rd['target_max'] > 0:
                        eff_feather_detail = int(round(
                            rd['eff_feather'] * (detail_max / float(rd['target_max']))))
                    else:
                        eff_feather_detail = 0
                    crop_mask_detail = self._resize_bool_mask(rd['crop_mask_raw'], (dw, dh))
                    infer_mask_detail = self._resize_bool_mask(rd['infer_mask_raw'], (dw, dh))
                    src_u8 = rd['region'].get('src_u8')
                    src_detail = self._lanczos_resize_u8(src_u8, (dw, dh)) if src_u8 is not None else None
                    cover_detail = (min(int(eff_feather_detail), HD_FEATHER_COVER_MAX)
                                    if eff_feather_detail > 0 else 0)
                    if cover_detail > 0:
                        feather_mask_detail = (
                            _distance_transform_outward(crop_mask_detail) <= float(cover_detail))
                    else:
                        feather_mask_detail = crop_mask_detail
                    rd['full_active_mask_detail'] = feather_mask_detail | infer_mask_detail
                    job = _prepare_region_detail_job(
                        out_d, src_detail, crop_mask_detail,
                        feather_px=eff_feather_detail, extra_infer_mask=infer_mask_detail)
                    rd['detail_job'] = job
                    if job['boxes']:
                        global_tiles.extend(job['tiles'])
                        global_masks.extend(job['masks'])
                    detail_jobs.append((idx, job))
                if global_tiles:
                    if reporter is not None:
                        try:
                            reporter.update(phase='finishing', stage='hd_detail',
                                            label='Refining HD details...')
                        except Exception:
                            pass
                    detail_seed_base = ((base_seed + 9973) % 2147483647) or 9973
                    tile_seeds = [((detail_seed_base + j) % 2147483647) or 1
                                  for j in range(len(global_tiles))]
                    detail_opts = {
                        'steps': int(opts.get('hd_detail_steps', 16)),
                        'strength': float(opts.get('hd_detail_strength', 0.26)),
                        'seed': int(detail_seed_base),
                    }
                    if opts.get('guidance') is not None:
                        detail_opts['guidance'] = opts.get('guidance')
                    results = self.engine.infer_tiles(
                        global_tiles, global_masks,
                        prompt=state.get('last_prompt', '') or '',
                        engine_options=detail_opts,
                        reporter=reporter,
                        phase='finishing',
                        tile_label='Refining HD details',
                        seeds=tile_seeds)
                else:
                    results = []
                offset = 0
                for idx, job in detail_jobs:
                    n_tiles = len(job['boxes'])
                    if n_tiles:
                        out_detail, hd_stats = _apply_region_detail_tiles(
                            job, results[offset:offset + n_tiles])
                        offset += n_tiles
                        print(f'[hd_detail] tiles={hd_stats["tiles_active"]}/{hd_stats["tiles_total"]} '
                              f'mask_mean_delta={hd_stats["mask_mean_delta"]}',
                              file=sys.stderr, flush=True)
                    else:
                        out_detail, hd_stats = job['out'], job['stats']
                    rdatas[idx]['out_detail'] = out_detail

            # Fase C — secondo upscale x2plus sul solo riquadro attivo delle regioni HD.
            self._finish_phase_c_second_upscale(rdatas, opts, reporter,
                                                skip_upscaler, standard_upscaler)

            # Fase D — rifinitura finale per regione a risoluzione target.
            for rd in rdatas:
                patches.append(self._finish_region_target(
                    rd, opts, base_seed, tone_mapper, cropper, is_float_work))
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
                    'shift_x': int(regions[0].get('eq_shift_x', shift_x)),
                    'full_shape': (int(ctx.original_shape[0]), int(ctx.original_shape[1])),
                }
                return (patches[0], placement)
            # Multi-regione o fette: pezza unica = tela composta ritagliata sul bbox minimo dei
            # pixel con alpha > 0 (con shift_x = w // 2 solo se la proiezione prevede il wrap 0/360).
            canvas = self._compose_canvas(work_img, regions, patches, shift_x)
            return self._compact_cropped_canvas(canvas, wrap_x=bool(state.get('wrap_x', False)))

        return self._compose_canvas(work_img, regions, patches, shift_x)

    @staticmethod
    def _lanczos_resize_u8(arr, target_wh):
        """Ridimensiona un array uint8 a target_wh (width, height) con LANCZOS solo se serve."""
        if arr is None:
            return None
        tw, th = int(target_wh[0]), int(target_wh[1])
        arr = np.asarray(arr)
        if arr.shape[1] == tw and arr.shape[0] == th:
            return arr
        return np.array(Image.fromarray(arr).resize((tw, th), Image.LANCZOS))

    @staticmethod
    def _resize_bool_mask(mask_bool, target_wh):
        tw, th = int(target_wh[0]), int(target_wh[1])
        arr = np.asarray(mask_bool, dtype=bool)
        if arr.shape == (th, tw):
            return arr
        return np.array(Image.fromarray(arr.astype(np.uint8) * 255).resize(
            (tw, th), Image.NEAREST)) > 127

    @staticmethod
    def _detail_size_for_target(target_wh, max_side):
        tw, th = int(target_wh[0]), int(target_wh[1])
        max_side = max(1, int(max_side))
        mx = max(tw, th)
        if mx <= 0:
            return (1, 1)
        scale = float(max_side) / float(mx)
        return (max(1, int(round(tw * scale))), max(1, int(round(th * scale))))

    @staticmethod
    def _detail_active_bbox(mask_bool, margin=32, align=8):
        arr = np.asarray(mask_bool, dtype=bool)
        rows = np.flatnonzero(arr.any(axis=1))
        cols = np.flatnonzero(arr.any(axis=0))
        if rows.size == 0 or cols.size == 0:
            return None
        h, w = arr.shape[:2]
        y0 = max(0, int(rows[0]) - int(margin))
        y1 = min(h, int(rows[-1]) + 1 + int(margin))
        x0 = max(0, int(cols[0]) - int(margin))
        x1 = min(w, int(cols[-1]) + 1 + int(margin))
        if align > 1:
            y0 = (y0 // align) * align
            x0 = (x0 // align) * align
            y1 = min(h, ((y1 + align - 1) // align) * align)
            x1 = min(w, ((x1 + align - 1) // align) * align)
        if y1 <= y0 or x1 <= x0:
            return None
        return (y0, y1, x0, x1)

    @staticmethod
    def _is_adaptive_upscaler_default(upscaler):
        if not isinstance(upscaler, AdaptiveUpscaler):
            return False
        return type(upscaler).resize_to_target is AdaptiveUpscaler.resize_to_target

    def _upscale_images_batch(self, chosen, images, reporter):
        """Upscala piu' immagini in UNA chiamata batch sullo stesso upscaler/sessione."""
        if not images:
            return []
        scale = getattr(chosen, 'scale', '?')
        if reporter is not None:
            try:
                reporter.update(
                    phase='finishing', stage='upscale',
                    label=f'Upscaling {scale}x ({len(images)} images)...')
            except Exception:
                pass
        t0 = time.monotonic()
        batch_fn = getattr(chosen, 'run_tiled_batch', None)
        if callable(batch_fn):
            outs = batch_fn(images)
        else:
            outs = [chosen.run_tiled(img) for img in images]
        elapsed = time.monotonic() - t0
        if reporter is not None:
            try:
                reporter.record_timing(f'upscale_{scale}x', elapsed)
            except Exception:
                pass
        model_name = os.path.basename(getattr(chosen, 'model_path', '') or '')
        print(f'[AdaptiveUpscaler] ONNX {scale}x batch ({len(images)} images) in {elapsed:.2f}s '
              f'(modello={model_name})', file=sys.stderr, flush=True)
        return list(outs)

    def _finish_phase_a_upscale(self, rdatas, reporter, skip_upscaler, standard_upscaler):
        for rd in rdatas:
            rd['stage_wh'] = rd['detail_wh'] if rd['hd_active'] else rd['target']
        if skip_upscaler:
            for rd in rdatas:
                rd['out_stage'] = self._lanczos_resize_u8(rd['region']['out_u8'], rd['stage_wh'])
            return
        if not standard_upscaler:
            for rd in rdatas:
                rd['out_stage'] = self.upscaler.resize_to_target(
                    rd['region']['out_u8'], rd['stage_wh'], reporter=reporter)
            return
        up2 = getattr(self.upscaler, 'upscaler_2x', None)
        up4 = getattr(self.upscaler, 'upscaler_4x', None)
        groups = []
        for rd in rdatas:
            img = rd['region']['out_u8']
            cur_w, cur_h = int(img.shape[1]), int(img.shape[0])
            sw, sh = rd['stage_wh']
            if (cur_w, cur_h) == (sw, sh):
                rd['out_stage'] = img
                continue
            max_stage = max(sw, sh)
            if max_stage <= 1024:
                rd['out_stage'] = self._lanczos_resize_u8(img, rd['stage_wh'])
                continue
            if max_stage <= 2048:
                chosen = up2 or up4
            else:
                chosen = up4 or up2
            if chosen is None:
                rd['out_stage'] = self._lanczos_resize_u8(img, rd['stage_wh'])
                continue
            group = None
            for entry in groups:
                if entry[0] is chosen:
                    group = entry
                    break
            if group is None:
                group = (chosen, [])
                groups.append(group)
            group[1].append(rd)
        groups.sort(key=lambda entry: getattr(entry[0], 'scale', 0) or 0)
        for chosen, items in groups:
            images = [rd['region']['out_u8'] for rd in items]
            outs = self._upscale_images_batch(chosen, images, reporter)
            if len(outs) != len(items):
                raise RuntimeError(f'upscaler batch: attese {len(items)} immagini, ricevute {len(outs)}')
            for rd, up_out in zip(items, outs):
                rd['out_stage'] = self._lanczos_resize_u8(up_out, rd['stage_wh'])

    def _finish_phase_c_second_upscale(self, rdatas, opts, reporter, skip_upscaler,
                                       standard_upscaler):
        second_items = []
        for rd in rdatas:
            if not rd['hd_active']:
                rd['out_target'] = rd['out_stage']
                continue
            out_detail = rd.get('out_detail')
            if out_detail is None:
                job = rd.get('detail_job')
                out_detail = job['out'] if job is not None else rd['out_stage']
                rd['out_detail'] = out_detail
            tw, th = rd['target']
            dw, dh = int(out_detail.shape[1]), int(out_detail.shape[0])
            src_u8 = rd['region'].get('src_u8')
            rd['src_target'] = (self._lanczos_resize_u8(src_u8, (tw, th))
                                if src_u8 is not None else None)
            if (dw, dh) == (tw, th):
                rd['out_target'] = out_detail
                continue
            mask_detail = rd.get('full_active_mask_detail')
            bbox = self._detail_active_bbox(mask_detail) if mask_detail is not None else None
            if bbox is None:
                bbox = (0, dh, 0, dw)
            y0, y1, x0, x1 = bbox
            sx = float(tw) / float(dw)
            sy = float(th) / float(dh)
            tx0 = max(0, min(tw - 1, int(np.floor(x0 * sx))))
            ty0 = max(0, min(th - 1, int(np.floor(y0 * sy))))
            tx1 = max(tx0 + 1, min(tw, int(np.ceil(x1 * sx))))
            ty1 = max(ty0 + 1, min(th, int(np.ceil(y1 * sy))))
            crop = np.ascontiguousarray(out_detail[y0:y1, x0:x1])
            if rd['src_target'] is not None and opts.get('force_outside_src', True):
                base = rd['src_target'].copy()
            else:
                base = self._lanczos_resize_u8(out_detail, (tw, th)).copy()
            rd['out_target'] = base
            second_items.append({
                'rd': rd, 'crop': crop, 'window': (tx0, ty0, tx1, ty1),
            })
        if not second_items:
            return
        if skip_upscaler:
            for item in second_items:
                self._place_second_upscale(item, item['crop'])
            return
        if not standard_upscaler:
            for item in second_items:
                tx0, ty0, tx1, ty1 = item['window']
                win_wh = (tx1 - tx0, ty1 - ty0)
                resized = self.upscaler.resize_to_target(item['crop'], win_wh, reporter=reporter)
                item['rd']['out_target'][ty0:ty1, tx0:tx1] = self._lanczos_resize_u8(resized, win_wh)
            return
        up2 = getattr(self.upscaler, 'upscaler_2x', None)
        up4 = getattr(self.upscaler, 'upscaler_4x', None)
        chosen = up2 or up4
        if chosen is None:
            for item in second_items:
                self._place_second_upscale(item, item['crop'])
            return
        crops = [item['crop'] for item in second_items]
        outs = self._upscale_images_batch(chosen, crops, reporter)
        if len(outs) != len(second_items):
            raise RuntimeError(f'upscaler batch: attese {len(second_items)} immagini, '
                               f'ricevute {len(outs)}')
        for item, up_out in zip(second_items, outs):
            self._place_second_upscale(item, up_out)

    def _place_second_upscale(self, item, upscaled_crop):
        tx0, ty0, tx1, ty1 = item['window']
        win_wh = (tx1 - tx0, ty1 - ty0)
        item['rd']['out_target'][ty0:ty1, tx0:tx1] = self._lanczos_resize_u8(upscaled_crop, win_wh)

    def _finish_region_target(self, rd, opts, base_seed, tone_mapper, cropper, is_float_work):
        region = rd['region']
        tw, th = rd['target']
        target_max = rd['target_max']
        eff_feather = rd['eff_feather']
        rctx = region['ctx']
        out_u8 = rd.get('out_target')
        if out_u8 is None:
            out_u8 = rd.get('out_stage')
        if out_u8 is None:
            raise RuntimeError('finish_local_inpainting: output regione mancante')
        if out_u8.shape[1] != tw or out_u8.shape[0] != th:
            out_u8 = self._lanczos_resize_u8(out_u8, (tw, th))
        crop_mask_bool = self._resize_bool_mask(rd['crop_mask_raw'], (tw, th))
        infer_mask_bool = self._resize_bool_mask(rd['infer_mask_raw'], (tw, th))
        cover_px = min(int(eff_feather), HD_FEATHER_COVER_MAX) if eff_feather > 0 else 0
        if cover_px > 0:
            feather_mask_bool = _distance_transform_outward(crop_mask_bool) <= float(cover_px)
        else:
            feather_mask_bool = crop_mask_bool
        full_active_mask = feather_mask_bool | infer_mask_bool

        src_u8 = region.get('src_u8')
        src_t = rd.get('src_target')
        if src_t is None and src_u8 is not None:
            src_t = self._lanczos_resize_u8(src_u8, (tw, th))
        elif src_t is not None and (src_t.shape[1] != tw or src_t.shape[0] != th):
            src_t = self._lanczos_resize_u8(src_t, (tw, th))
        rd['src_target'] = src_t

        if src_t is not None and opts.get('edge_color_blend', True):
            edge_band_px = int(opts.get('edge_band_px', 64) or 64)
            band_radius = eff_feather if eff_feather > 0 else edge_band_px
            band_mask = full_active_mask if rd['hd_active'] else infer_mask_bool
            out_u8, edge_stats = _apply_edge_band(
                out_u8, src_t, band_mask, radius=band_radius, clamp=32.0,
                luma_tol=45.0, tint_tol=25.0, est_blur=16, agg_blur=9)
            print(f'[edge_band] radius={band_radius} offset_absmax={edge_stats["offset_absmax_levels"]} '
                  f'gate_frac={edge_stats["gate_frac_boundary"]}',
                  file=sys.stderr, flush=True)
        if src_t is not None and opts.get('grain_match', True) and target_max > 1024:
            grain_seed = ((base_seed + 20011) % 2147483647) or 20011
            out_u8, grain_stats = _match_grain(
                out_u8, src_t, crop_mask_bool, seed=grain_seed,
                max_levels=float(opts.get('grain_match_max_levels', 8.0)),
                feather_px=eff_feather, exclude_mask=full_active_mask)
            print(f'[grain_match] std_in={grain_stats["std_in"]} std_out={grain_stats["std_out"]} '
                  f'applied_std={grain_stats["applied_std"]}', file=sys.stderr, flush=True)
        if src_t is not None and opts.get('force_outside_src', True):
            out_u8 = out_u8.copy()
            if eff_feather > 0:
                dist_out = _distance_transform_outward(crop_mask_bool)
                far = dist_out > float(eff_feather)
                out_u8[far] = src_t[far]
            else:
                out_u8[~crop_mask_bool] = src_t[~crop_mask_bool]

        restored = tone_mapper.inverse(out_u8, rctx)
        if rctx.is_hdr:
            hdr_cap = min(rctx.hdr_max, 100.0) if rctx.hdr_max > 0.0 else 100.0
            restored = np.clip(restored, 0.0, hdr_cap).astype(np.float32)

        patch_rgba = cropper.build_patch_rgba(
            restored, region['crop_mask'], is_float=is_float_work,
            feather_px=eff_feather)

        frame = region.get('tangent_frame')
        if frame is not None:
            eq_patch, eq_placement = SphericalImageNormalizer().inverse(patch_rgba, frame)
            rctx.crop_coords = tuple(int(v) for v in eq_placement['crop_coords'])
            region['eq_shift_x'] = int(eq_placement['shift_x'])
            patch_rgba = eq_patch
        return patch_rgba

    def _compose_canvas(self, work_img, regions, patches, shift_x):
        """Compone la tela RGBA finale nello spazio equirettangolare originale.

        Ogni regione viene piazzata direttamente con il proprio shift orizzontale
        (`eq_shift_x` per regioni sferiche, `shift_x` globale per regioni classiche),
        garantendo coerenza anche in job misti (sferico + fallback classico). Le fette della
        stessa componente (`group_id`) arrivano in ordine longitudinale e vengono fuse in
        overlap con rampa coseno invece della sovrascrittura secca.
        """
        h, w = work_img.shape[:2]
        out_dtype = np.float32 if work_img.dtype == np.float32 else np.uint8
        result = np.zeros((h, w, 4), dtype=out_dtype)
        for region, patch in zip(regions, patches):
            x0, y0, x1, y1 = region['ctx'].crop_coords
            eq_shift = region.get('eq_shift_x')
            patch = self._slice_ramped_patch(patch, region, w)
            if eq_shift is not None:
                self._alpha_over_place(result, patch, y0, y1, x0, x1, int(eq_shift), w, wrap=True)
            else:
                self._alpha_over_place(result, patch, y0, y1, x0, x1, int(shift_x), w, wrap=bool(shift_x))
        return result

    @staticmethod
    def _slice_ramped_patch(patch, region, width):
        """Rampa coseno sul bordo di ingresso della fetta (fusione pesata in overlap).

        Le fette della stessa componente (group_id) sono composte in ordine lungo la longitudine:
        la rampa porta il peso della fetta da ~0 a 1 nella fascia di overlap iniziale, così
        l'alpha-over con la fetta precedente diventa una fusione pesata continua (niente gradini);
        fuori dalla fascia di overlap il peso resta 1 (comportamento invariato per l'alpha-over).
        """
        overlap = int(region.get('slice_overlap_px') or 0)
        if overlap <= 0 or region.get('group_id') is None:
            return patch
        x0, y0, x1, y1 = region['ctx'].crop_coords
        eq_shift = int(region.get('eq_shift_x', 0) or 0)
        dst_x0 = (int(x0) - eq_shift) % int(width)
        pw = int(x1) - int(x0)
        x_start = float(region.get('slice_x_start', 0.0))
        # Coordinate longitudinali continue delle colonne della pezza (stessa convenzione del tiling).
        k = int(np.floor((x_start - dst_x0) / float(width)))
        xs = dst_x0 + k * int(width) + np.arange(pw, dtype=np.float64)
        t = np.clip((xs - x_start) / float(overlap), 0.0, 1.0)
        if bool((t >= 1.0).all()):
            return patch
        ramp = 0.5 * (1.0 - np.cos(np.pi * t))
        patch = np.array(patch, copy=True)
        if patch.dtype == np.float32:
            patch[..., 3] = patch[..., 3] * ramp[None, :].astype(np.float32)
        else:
            patch[..., 3] = np.clip(np.rint(patch[..., 3].astype(np.float32) * ramp[None, :]),
                                    0.0, 255.0).astype(patch.dtype)
        return patch

    @staticmethod
    def _compact_cropped_canvas(canvas, wrap_x=False):
        """Ritaglia il canvas composto sul bbox minimo dei pixel con alpha > 0.

        Con `wrap_x=True`, se il bbox dei pixel attraversa il bordo 0/360 la tela viene ruotata
        di w // 2 e il placement restituisce shift_x = w // 2 (stessa convenzione di
        `_alpha_over_place`). Con `wrap_x=False` (proiezione flat) non c'è mai roll circolare:
        shift_x resta 0 e il bbox va dalla prima all'ultima colonna attiva.
        """
        canvas = np.asarray(canvas)
        h, w = canvas.shape[:2]
        alpha = canvas[..., 3]
        rows = np.flatnonzero((alpha > 0).any(axis=1))
        if rows.size == 0:
            return (canvas, {'crop_coords': (0, 0, w, h), 'shift_x': 0, 'full_shape': (h, w)})
        y0 = int(rows[0])
        y1 = int(rows[-1]) + 1
        cols = np.flatnonzero((alpha[y0:y1] > 0).any(axis=0))
        shift = 0
        work = canvas
        if wrap_x and cols.size > 1:
            gaps = np.diff(cols)
            wrap_gap = int(cols[0]) + w - int(cols[-1])
            if int(gaps.max()) > wrap_gap:
                shift = w // 2
                work = np.roll(canvas, shift, axis=1)
                cols = np.flatnonzero((work[y0:y1, :, 3] > 0).any(axis=0))
        x0 = int(cols[0])
        x1 = int(cols[-1]) + 1
        patch = np.ascontiguousarray(work[y0:y1, x0:x1])
        placement = {'crop_coords': (x0, y0, x1, y1), 'shift_x': int(shift),
                     'full_shape': (int(h), int(w))}
        return (patch, placement)

    @staticmethod
    def _alpha_over_place(result, patch, y0, y1, x0, x1, shift_x, width, wrap):
        """Piazza una pezza RGBA nella tela con wrap orizzontale opzionale e fusione alpha-over."""
        patch = np.asarray(patch)
        pw = x1 - x0
        dst_x0 = (x0 - shift_x) % width if wrap else x0
        if dst_x0 + pw <= width:
            ImageAIOrchestrator._blend_into(result[y0:y1, dst_x0:dst_x0 + pw], patch)
        else:
            first = width - dst_x0
            ImageAIOrchestrator._blend_into(result[y0:y1, dst_x0:width], patch[:, :first])
            ImageAIOrchestrator._blend_into(result[y0:y1, 0:pw - first], patch[:, first:])

    @staticmethod
    def _blend_into(dst, src):
        """Fusione Porter-Duff source-over per straight alpha: preserva la copia esatta
        su destinazione vuota e pesa correttamente le sfumature parzialmente trasparenti."""
        src = np.asarray(src)
        if src.shape != dst.shape:
            return
        is_float = dst.dtype == np.float32
        if is_float:
            a_src = src[..., 3].astype(np.float32)
            a_dst = dst[..., 3].astype(np.float32)
            rgb_src = src[..., :3].astype(np.float32)
            rgb_dst = dst[..., :3].astype(np.float32)
        else:
            a_src = src[..., 3].astype(np.float32) / 255.0
            a_dst = dst[..., 3].astype(np.float32) / 255.0
            rgb_src = src[..., :3].astype(np.float32)
            rgb_dst = dst[..., :3].astype(np.float32)

        empty = a_dst <= 0.0
        keep_dst = (~empty) & (a_src <= 0.0)
        blend = (~empty) & (a_src > 0.0)

        out_rgb = rgb_src.copy()
        out_rgb[keep_dst] = rgb_dst[keep_dst]
        out_a = a_dst.copy()
        out_a[empty] = a_src[empty]

        if np.any(blend):
            a_s = a_src[blend]
            a_d = a_dst[blend]
            w_d = a_d * (1.0 - a_s)
            a_o = a_s + w_d
            safe_a = np.maximum(a_o, 1e-6)
            out_rgb[blend] = (rgb_src[blend] * a_s[..., None] + rgb_dst[blend] * w_d[..., None]) / safe_a[..., None]
            out_a[blend] = a_o

        if is_float:
            dst[..., :3] = out_rgb.astype(np.float32)
            dst[..., 3] = out_a.astype(np.float32)
        else:
            dst[..., :3] = np.clip(np.rint(out_rgb), 0, 255).astype(np.uint8)
            dst[..., 3] = np.clip(np.rint(out_a * 255.0), 0, 255).astype(np.uint8)
