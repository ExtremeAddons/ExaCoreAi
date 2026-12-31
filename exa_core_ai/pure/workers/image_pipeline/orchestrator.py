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

import cv2
import numpy as np
from PIL import Image

from .context import PipelineContext
from .tone_mapper import ToneMapper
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


def _hardware_policy():
    """ExecutionPolicy dal profilo hardware (delega a ort_session.resolve_hardware_policy)."""
    try:
        from ort_session import resolve_hardware_policy
    except ImportError:
        from ..ort_session import resolve_hardware_policy
    _profile, policy = resolve_hardware_policy()
    return policy


class ImageAIOrchestrator:
    """Orchestrazione completa: HDR, crop & stitch, downscale/upscale e inference del modello."""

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
        try:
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
        finally:
            self._close_stage_worker()

    def _close_stage_worker(self):
        """Termina il processo figlio persistente dell'engine (se presente e chiamabile)."""
        closer = getattr(self.engine, 'close_stage_worker', None)
        if callable(closer):
            try:
                closer()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Flusso B — Inpainting / generazione locale (con maschera), in 3 fasi:
    #   prepare -> infer -> finish
    # Lo stato intermedio vive nel dict `state` (sull'istanza worker tra le chiamate);
    # le 3 fasi sono chiamabili una alla volta (client async) o in sequenza via run().
    # ------------------------------------------------------------------
    def _run_local_inpainting(self, image_arr, mask_arr, prompt, target_size, wrap_x, feather_px,
                              engine_options=None, projection=None, **kwargs):
        try:
            state = self.prepare_local_inpainting(image_arr, mask_arr, wrap_x=wrap_x, feather_px=feather_px,
                                                  engine_options=engine_options, projection=projection)
            self.infer_local_inpainting(state, prompt=prompt, engine_options=engine_options, **kwargs)
            return self.finish_local_inpainting(state, target_size=target_size, feather_px=feather_px,
                                                engine_options=engine_options)
        finally:
            self._close_stage_worker()

    def prepare_local_inpainting(self, image_arr, mask_arr, wrap_x=False, feather_px=16, engine_options=None,
                                 projection=None):
        """Fase 1: raggruppa le maschere, crop/tone map/downscale per ciascuna componente.

        La maschera viene divisa in componenti connesse 4 (`split_mask_components`, puro) e poi
        raggruppata da `merge_nearby_components` (Opzione C: isole vicine assorbite nella stessa
        componente, con wrap su X quando `wrap_x` è attivo). Ogni componente ottiene il PROPRIO
        crop: frame tangente singolo se entra in un frustum, altrimenti un unico crop
        equirettangolare centrato con letterbox 1:1 (`_wide_equirect_spec`); il crop classico
        resta il fallback quando la proiezione sferica non è attiva (o con `spherical_normalize=False`).
        Il wrap-around 360 è deciso una volta per job sull'intera maschera.

        Args:
            feather_px (int): raggio esterno della sfumatura; usato per il pad minimo del crop.
            projection (str | None): proiezione esplicita ('flat' | 'equirectangular'); quando
                None viene letta da `engine_options` oppure dedotta dal legacy `wrap_x`.
                'flat' forza wrap_x=False e spegne normalizzazione/tiling sferici.

        Returns:
            dict: stato del job con 'regions' (una voce per componente) + chiavi legacy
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
            'work_shape': (int(image_arr.shape[0]), int(image_arr.shape[1])),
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

        # Nessuna copia dell'immagine sorgente: i crop sono estratti per regione
        # direttamente da image_arr (contigui e indipendenti, mai viste sulla SharedMemory).
        work_mask = np.ascontiguousarray(mask_arr)
        h, w = int(image_arr.shape[0]), int(image_arr.shape[1])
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

        cropper = RegionCropper()
        allow_rectangular = bool(getattr(self.engine, 'supports_rectangular', False))
        if opts.get('square_crop'):
            allow_rectangular = False
        resolve_fn = getattr(self.engine, 'resolve_infer_size', None)
        tone_mapper = ToneMapper()
        use_spherical = bool(wrap_x) and bool(opts.get('spherical_normalize', True))
        max_tangent_size = self._adaptive_max_tangent_size(opts, h)
        cfg = {
            'image_arr': image_arr, 'h': h, 'w': w, 'shift': shift,
            'full_mask': full_mask,
            'extra_pad': extra_pad, 'cropper': cropper,
            'normalizer': SphericalImageNormalizer(),
            'allow_rectangular': allow_rectangular,
            'use_spherical': use_spherical,
            'explicit_tangent_size': opts.get('tangent_size'),
            'max_tangent_size': max_tangent_size,
            'min_tangent_size': min(1024, max(256, int(round(h / 64.0)) * 64)),
            'scratch': {'mask': None},
        }

        for comp in components:
            specs = self._component_region_specs(comp, cfg)

            for spec in specs:
                crop_mask = spec['crop_mask']
                rctx = PipelineContext()
                rctx.original_shape = image_arr.shape
                rctx.crop_coords = tuple(spec['crop_coords'])
                rctx.crop_size = tuple(spec['crop_size'])

                # Maschera di inference: con dilate_px esplicito (anche 0) vale il valore
                # richiesto; senza override e con feather_px <= 0 resta la maschera utente
                # esatta (isolamento binario). Con feather_px > 0 si applica una micro
                # dilatazione anti frangia proporzionale al crop, che copre il bordino scuro
                # delle selezioni strette (es. SAM 2) senza invadere oggetti adiacenti.
                # Sul frame tangente l'inference usa la maschera completa proiettata
                # (spec.get('infer_mask')): nessun oggetto mascherato nel padding viene
                # trattato come sfondo valido.
                infer_base = spec.get('infer_mask')
                if infer_base is None:
                    infer_base = crop_mask
                if 'dilate_px' in opts:
                    infer_pad = int(opts.get('dilate_px') or 0)
                elif int(feather_px or 0) > 0:
                    crop_scale = max(1.0, max(spec['crop_size']) / 1024.0)
                    eff_feather_est = int(round(int(feather_px) * crop_scale))
                    infer_pad = min(max(2, int(round(2.5 * crop_scale))),
                                    max(2, eff_feather_est // 3), 10)
                else:
                    infer_pad = 0
                if infer_pad > 0:
                    infer_crop_mask = _dilate_mask_u8(infer_base, infer_pad)
                else:
                    infer_crop_mask = (np.asarray(infer_base) > 127).astype(np.uint8) * 255

                in_img = tone_mapper.forward(spec['crop_img'], rctx, mask_arr=infer_crop_mask)
                # Sorgente tone-mappata alla risoluzione del crop: serve a fine pipeline per la
                # correzione colore di bordo e per la copia forzata fuori-maschera (T27).
                src_u8 = in_img
                in_mask = infer_crop_mask
                if in_mask.ndim == 3:
                    in_mask = in_mask[..., 0]
                in_mask = np.ascontiguousarray(in_mask)

                # Downscale/letterbox alla risoluzione di inference del modello:
                # img Lanczos, maschera BOX + binarizzazione (>0) così le maschere lunghe e sottili
                # non vengono erose o spezzate prima della risoluzione del modello. Eguaglianza
                # esatta delle proporzioni = resize diretto; crop rettangolari = letterbox 1:1.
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
                letterbox_box = None
                if target_wh and (in_img.shape[1], in_img.shape[0]) != (int(target_wh[0]), int(target_wh[1])):
                    tw, th = int(target_wh[0]), int(target_wh[1])
                    in_img, in_mask, letterbox_box = self._letterbox_to_target(
                        in_img, in_mask, (tw, th))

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
                if letterbox_box is not None:
                    region['letterbox_box'] = tuple(int(v) for v in letterbox_box)
                if spec.get('eq_shift_x') is not None:
                    region['eq_shift_x'] = int(spec['eq_shift_x'])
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
        """Tetto max_tangent_size: esplicito se passato, altrimenti quello della policy hardware."""
        explicit = (engine_options or {}).get('max_tangent_size')
        if explicit:
            return int(explicit)
        return int(_hardware_policy().max_tangent_size)

    def _component_region_specs(self, comp, cfg):
        """Specifiche di lavorazione (crop/maschera/frame) per UNA componente.

        Ritorna una lista di dict con 'crop_img', 'crop_mask', 'crop_coords', 'crop_size',
        'frame' (TangentFrame | None) ed eventuale 'eq_shift_x'. Sempre UNA sola voce:
        frame tangente singolo (maschera entro il frustum), crop equirettangolare unico
        con letterbox 1:1 (maschera troppo ampia, mai a fette) oppure crop classico.
        """
        w, h = cfg['w'], cfg['h']
        specs = []
        if cfg['use_spherical']:
            xs_orig, ys_orig = self._component_pixels(comp, w, cfg['shift'])
            probe_frame = EquirectangularProjection.fit_tangent_frame(
                xs_orig, ys_orig, w, h, out_size=cfg['min_tangent_size'])
            if not probe_frame.clipped:
                specs = [self._single_tangent_spec(xs_orig, ys_orig, probe_frame, cfg)]
            else:
                specs = [self._wide_equirect_spec(xs_orig, ys_orig, cfg)]
        if not specs:
            y0, y1, x0, x1 = cfg['cropper'].component_window(
                comp, h, w, extra_pad=cfg['extra_pad'],
                allow_rectangular=cfg['allow_rectangular'])
            shift = int(cfg.get('shift') or 0)
            if shift:
                cols = (np.arange(x0, x1, dtype=np.int64) - shift) % w
                crop_img = np.ascontiguousarray(cfg['image_arr'][y0:y1][:, cols])
            else:
                crop_img = np.array(cfg['image_arr'][y0:y1, x0:x1], copy=True, order='C')
            specs = [{
                # Maschera della sola componente (esclude eventuali pixel estranei nel pad)
                'crop_mask': component_crop_mask(comp, y0, y1, x0, x1),
                'crop_img': crop_img,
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
        full_mask = cfg.get('full_mask')
        if full_mask is not None:
            flat_img, flat_mask, flat_infer_mask = cfg['normalizer'].forward(
                cfg['image_arr'], buf, frame, extra_mask=full_mask)
        else:
            flat_img, flat_mask = cfg['normalizer'].forward(cfg['image_arr'], buf, frame)
            flat_infer_mask = flat_mask
        if xs_orig.size:
            buf[ys_orig, xs_orig] = 0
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

    def _wide_equirect_spec(self, xs_orig, ys_orig, cfg):
        """Maschera equirettangolare troppo ampia per un piano tangente: UNA regione con letterbox 1:1.

        Ruota la maschera al centro della tela (shift circolare eq_shift_x), estrae un crop che
        copre l'altezza reale disponibile e delega a `_letterbox_to_target` il riquadro 1:1
        verso il target del modello: nessun taglio a fette, nessuna deformazione di proporzioni.
        """
        w, h = cfg['w'], cfg['h']
        start, end = self._circular_longitude_span(xs_orig, w)
        center_x = 0.5 * (start + end)
        eq_shift = int(round(0.5 * float(w) - center_x)) % w
        sx = (xs_orig + eq_shift) % w
        sx_min = int(sx.min())
        sx_max = int(sx.max())
        mask_w = sx_max - sx_min + 1
        y_min = int(ys_orig.min())
        y_max = int(ys_orig.max())
        mask_h = y_max - y_min + 1
        extra_pad = int(cfg['extra_pad'])
        pad_x = max(int(round(mask_w * 0.20)), extra_pad + 32)
        pad_y = max(int(round(mask_h * 0.35)), extra_pad + 32)
        crop_w = int(min(w, max(1024, mask_w + 2 * pad_x)))
        crop_h = int(min(h, max(1024, mask_h + 2 * pad_y, crop_w)))

        center_x_px = (sx_min + sx_max) // 2
        lo_x = max(0, sx_max + 1 - crop_w)
        hi_x = max(lo_x, min(sx_min, w - crop_w))
        x0 = min(max(center_x_px - crop_w // 2, lo_x), hi_x)
        x1 = x0 + crop_w

        center_y_px = (y_min + y_max) // 2
        lo_y = max(0, y_max + 1 - crop_h)
        hi_y = max(lo_y, min(y_min, h - crop_h))
        y0 = min(max(center_y_px - crop_h // 2, lo_y), hi_y)
        y1 = y0 + crop_h

        cols = (np.arange(x0, x1, dtype=np.int64) - eq_shift) % w
        crop_img = np.ascontiguousarray(cfg['image_arr'][y0:y1][:, cols])
        crop_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        crop_mask[ys_orig - y0, sx - x0] = 255
        full_mask = cfg.get('full_mask')
        if full_mask is not None:
            infer_mask = np.ascontiguousarray(full_mask[y0:y1][:, cols])
        else:
            infer_mask = crop_mask
        return {
            'crop_img': crop_img, 'crop_mask': crop_mask, 'infer_mask': infer_mask,
            'crop_coords': (x0, y0, x1, y1), 'crop_size': (x1 - x0, y1 - y0),
            'frame': None, 'eq_shift_x': int(eq_shift),
        }

    @staticmethod
    def _letterbox_to_target(in_img, in_mask, target_wh):
        """Porta immagine e maschera a target_wh preservando esattamente le proporzioni.

        Proporzioni già coerenti -> resize diretto (letterbox_box=None). Proporzioni diverse ->
        scala proporzionale con padding centrato (immagine reflect/edge, maschera constant 0)
        e restituisce il box attivo (pad_x0, pad_y0, pad_x0 + fit_w, pad_y0 + fit_h).
        """
        tw, th = int(target_wh[0]), int(target_wh[1])
        cw, ch = int(in_img.shape[1]), int(in_img.shape[0])
        if abs(cw / float(ch) - tw / float(th)) <= 1e-3:
            img = np.array(Image.fromarray(in_img).resize((tw, th), Image.LANCZOS))
            mask = np.array(Image.fromarray(in_mask).resize((tw, th), Image.BOX))
            mask = (mask > 0).astype(np.uint8) * 255
            return img, mask, None

        scale = min(tw / float(cw), th / float(ch))
        fit_w = max(1, min(tw, int(round(cw * scale))))
        fit_h = max(1, min(th, int(round(ch * scale))))
        img = np.array(Image.fromarray(in_img).resize((fit_w, fit_h), Image.LANCZOS))
        mask = np.array(Image.fromarray(in_mask).resize((fit_w, fit_h), Image.BOX))
        mask = (mask > 0).astype(np.uint8) * 255
        pad_x0 = (tw - fit_w) // 2
        pad_x1 = tw - fit_w - pad_x0
        pad_y0 = (th - fit_h) // 2
        pad_y1 = th - fit_h - pad_y0
        img_pads = ((pad_y0, pad_y1), (pad_x0, pad_x1), (0, 0))
        if (pad_y0 < fit_h - 1 and pad_y1 < fit_h - 1
                and pad_x0 < fit_w - 1 and pad_x1 < fit_w - 1):
            img_mode = 'reflect'
        else:
            img_mode = 'edge'
        padded_img = np.pad(img, img_pads, mode=img_mode)
        padded_mask = np.pad(mask, ((pad_y0, pad_y1), (pad_x0, pad_x1)),
                             mode='constant', constant_values=0)
        return padded_img, padded_mask, (pad_x0, pad_y0, pad_x0 + fit_w, pad_y0 + fit_h)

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
                region['out_u8'] = self._crop_letterbox_output(region, out)
            used_seed = int(getattr(self.engine, 'last_used_seed', 0) or 0)
            state['used_seed'] = used_seed if used_seed > 0 else int(seed_base)
        else:
            for i, region in enumerate(regions):
                if reporter is not None and n > 1:
                    reporter.update(phase='inference', stage='infer',
                                   label=f'Inpainting region {i + 1}/{n}...', detail=f'regione {i + 1} di {n}')
                out = self.engine.infer(image_u8=region['in_img'], mask_u8=region['in_mask'], prompt=prompt,
                                         engine_options=opts, reporter=reporter, **kwargs)
                region['out_u8'] = self._crop_letterbox_output(region, out)

            # Seed realmente usato dall'engine: viene propagato nel job state e dalla
            # pipeline_worker nel risultato, così il chiamante può rigenerare lo stesso
            # inpainting (es. rebuild a risoluzione diversa) con lo stesso seed.
            state['used_seed'] = int(getattr(self.engine, 'last_used_seed', 0) or 0)

        self.engine.release_models()
        return state

    @staticmethod
    def _crop_letterbox_output(region, out):
        """Rimuove le fasce di letterbox dall'output del modello prima di upscale e hd_detail."""
        box = region.get('letterbox_box')
        if box is None:
            return out
        lx0, ly0, lx1, ly1 = box
        return np.ascontiguousarray(out[ly0:ly1, lx0:lx1])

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

        Quattro fasi accorpate su tutte le regioni: (A) primo upscale raggruppato per upscaler
        (sulle regioni HD l'ONNX lavora solo sul ritaglio del bbox attivo della maschera),
        (B) HD detail unico su tutte le regioni HD: risoluzione nativa 1:1 se la maschera attiva
        sta entro hd_detail_max_mask_span (default 1920, max 2x2 tasselli), altrimenti scalata
        per rientrare nel limite, (C) secondo upscale x2plus sul solo
        riquadro attivo, (D) rifinitura finale per regione a risoluzione target. Il risultato
        finale è UNA immagine; a fine loop le sessioni degli upscaler vengono rilasciate (schema
        memoria sequenziale: il picco dell'upscale non si sovrappone a quello del modello di
        inpainting, già rilasciato a fine infer).

        Args:
            reporter (ProgressReporter | None): pubblicato sull'upscale (stage/label/timings).
            return_cropped (bool): se True restituisce la sola pezza RGBA croppata
                come tupla `(patch_rgba, placement)` invece della tela piena; il
                posizionamento (crop_coords/shift_x/full_shape) è in `placement`.
                Con più regioni la pezza è la tela composta ritagliata sul bbox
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
        work_img = state.get('work_img')
        work_shape = state.get('work_shape')
        if work_shape is not None:
            h, w = int(work_shape[0]), int(work_shape[1])
            work_dtype = state.get('src_dtype', np.uint8)
        elif work_img is not None:
            h, w = work_img.shape[:2]
            work_dtype = work_img.dtype
        else:
            h, w = ctx.original_shape[:2]
            work_dtype = state.get('src_dtype', np.uint8)
        regions = state['regions']
        shift_x = int(state.get('shift_x', 0))
        is_float_work = work_dtype == np.float32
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
            hd_active = bool(opts.get('hd_detail', True) and target_max > 1024
                             and has_infer_tiles and bool(crop_mask_bool.any()))
            crop_scale = max(1.0, target_max / 1024.0)
            if feather_px and int(feather_px) > 0:
                eff_feather = int(round(int(feather_px) * crop_scale))
            else:
                eff_feather = 0
            if hd_active:
                detail_wh = self._hd_detail_size(crop_mask_bool, (tw, th), eff_feather, opts)
                detail_wh = (max(1, min(tw, int(detail_wh[0]))),
                             max(1, min(th, int(detail_wh[1]))))
                detail_masks = self._stage_detail_masks(
                    crop_mask_bool, infer_mask_bool, detail_wh, eff_feather, target_max)
            else:
                detail_wh = (tw, th)
                detail_masks = None
            rdatas.append({
                'region': region,
                'target': (tw, th),
                'target_max': target_max,
                'hd_active': hd_active,
                'detail_wh': (int(detail_wh[0]), int(detail_wh[1])),
                'crop_mask_raw': crop_mask_bool,
                'infer_mask_raw': infer_mask_bool,
                'eff_feather': eff_feather,
                'detail_masks': detail_masks,
                'full_active_mask_stage': (None if detail_masks is None
                                           else detail_masks['full_active_mask']),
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
            self._finish_phase_a_upscale(rdatas, reporter, skip_upscaler, standard_upscaler, opts)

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
                    dm = rd.get('detail_masks')
                    if dm is None or dm['crop_mask'].shape != (dh, dw):
                        dm = self._stage_detail_masks(
                            rd['crop_mask_raw'], rd['infer_mask_raw'], (dw, dh),
                            rd['eff_feather'], rd['target_max'])
                        rd['detail_masks'] = dm
                    crop_mask_detail = dm['crop_mask']
                    infer_mask_detail = dm['infer_mask']
                    eff_feather_detail = dm['eff_feather']
                    src_u8 = rd['region'].get('src_u8')
                    src_detail = self._lanczos_resize_u8(src_u8, (dw, dh)) if src_u8 is not None else None
                    rd['full_active_mask_detail'] = dm['full_active_mask']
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
                        'strength': float(opts.get('hd_detail_strength', 0.35)),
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
            # Multi-regione: pezza unica = tela composta ritagliata sul bbox minimo dei
            # pixel con alpha > 0 (con shift_x = w // 2 solo se la proiezione prevede il wrap 0/360).
            canvas = self._compose_canvas(work_img, regions, patches, shift_x,
                                          work_shape=(h, w), src_dtype=work_dtype)
            return self._compact_cropped_canvas(canvas, wrap_x=bool(state.get('wrap_x', False)))

        return self._compose_canvas(work_img, regions, patches, shift_x,
                                    work_shape=(h, w), src_dtype=work_dtype)

    @staticmethod
    def _lanczos_resize_u8(arr, target_wh):
        """Ridimensiona un array uint8 a target_wh (width, height) con Lanczos/Area OpenCV."""
        if arr is None:
            return None
        tw, th = int(target_wh[0]), int(target_wh[1])
        arr = np.asarray(arr)
        if arr.shape[1] == tw and arr.shape[0] == th:
            return arr
        if tw < arr.shape[1] and th < arr.shape[0]:
            interpolation = cv2.INTER_AREA
        else:
            interpolation = cv2.INTER_LANCZOS4
        return cv2.resize(arr, (tw, th), interpolation=interpolation)

    @staticmethod
    def _resize_bool_mask(mask_bool, target_wh):
        tw, th = int(target_wh[0]), int(target_wh[1])
        arr = np.asarray(mask_bool, dtype=bool)
        if arr.shape == (th, tw):
            return arr
        interpolation = getattr(cv2, 'INTER_NEAREST_EXACT', cv2.INTER_NEAREST)
        resized = cv2.resize(arr.astype(np.uint8) * 255, (tw, th), interpolation=interpolation)
        return resized > 127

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
    def _mask_span(mask_bool):
        """Estensione (altezza, larghezza) del bounding box dei pixel attivi della maschera."""
        arr = np.asarray(mask_bool, dtype=bool)
        rows = np.flatnonzero(arr.any(axis=1))
        cols = np.flatnonzero(arr.any(axis=0))
        if rows.size == 0 or cols.size == 0:
            return 0, 0
        return int(rows[-1]) - int(rows[0]) + 1, int(cols[-1]) - int(cols[0]) + 1

    @classmethod
    def _target_write_mask(cls, crop_mask_raw, target_wh, eff_feather):
        """Maschera di scrittura a risoluzione target: maschera componente + copertura feather."""
        tw, th = int(target_wh[0]), int(target_wh[1])
        crop_mask_target = cls._resize_bool_mask(crop_mask_raw, (tw, th))
        cover_px = min(int(eff_feather), HD_FEATHER_COVER_MAX) if eff_feather > 0 else 0
        if cover_px > 0:
            write_mask = _distance_transform_outward(crop_mask_target) <= float(cover_px)
        else:
            write_mask = crop_mask_target
        return crop_mask_target, write_mask

    @classmethod
    def _hd_detail_size(cls, crop_mask_raw, target_wh, eff_feather, opts):
        """Dimensione del buffer HD detail adattiva sulla maschera attiva a risoluzione target.

        Maschere compatte (span <= hd_detail_max_mask_span, default 1920) restano alla
        risoluzione nativa target 1:1 (al massimo 2x2 tasselli SDXL); le maschere enormi
        vengono scalate affinche' lo span rientri nel limite (max 4 tasselli), lasciando
        l'upscale finale x2plus al solo riquadro attivo in Fase C.
        """
        tw, th = int(target_wh[0]), int(target_wh[1])
        explicit_max = opts.get('hd_detail_max_size')
        if explicit_max is not None:
            detail_wh = cls._detail_size_for_target((tw, th), explicit_max)
            return (max(1, min(tw, int(detail_wh[0]))), max(1, min(th, int(detail_wh[1]))))
        max_mask_span = int(opts.get('hd_detail_max_mask_span', 1920) or 1920)
        _, write_mask_target = cls._target_write_mask(crop_mask_raw, (tw, th), eff_feather)
        mask_h, mask_w = cls._mask_span(write_mask_target)
        mask_span = max(mask_h, mask_w)
        if mask_span <= max_mask_span:
            return (tw, th)
        scale = float(max_mask_span) / float(max(mask_span, 1))
        return (max(1, int(round(tw * scale))), max(1, int(round(th * scale))))

    @classmethod
    def _stage_detail_masks(cls, crop_mask_raw, infer_mask_raw, size_wh, eff_feather, target_max):
        """Maschere HD (crop, infer, full active) alla risoluzione stage/detail."""
        dw, dh = int(size_wh[0]), int(size_wh[1])
        detail_max = max(dw, dh)
        if eff_feather > 0 and target_max > 0:
            eff_feather_detail = int(round(eff_feather * (detail_max / float(target_max))))
        else:
            eff_feather_detail = 0
        crop_mask_detail = cls._resize_bool_mask(crop_mask_raw, (dw, dh))
        infer_mask_detail = cls._resize_bool_mask(infer_mask_raw, (dw, dh))
        cover_detail = (min(int(eff_feather_detail), HD_FEATHER_COVER_MAX)
                        if eff_feather_detail > 0 else 0)
        if cover_detail > 0:
            feather_mask_detail = _distance_transform_outward(crop_mask_detail) <= float(cover_detail)
        else:
            feather_mask_detail = crop_mask_detail
        return {
            'crop_mask': crop_mask_detail,
            'infer_mask': infer_mask_detail,
            'eff_feather': eff_feather_detail,
            'full_active_mask': feather_mask_detail | infer_mask_detail,
        }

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

    def _phase_a_hd_active_crop(self, rd):
        """Ritaglio del bounding box attivo (maschera proiettata in coordinate out_u8) per HD."""
        img = rd['region']['out_u8']
        cur_w, cur_h = int(img.shape[1]), int(img.shape[0])
        mask_stage = rd.get('full_active_mask_stage')
        if mask_stage is None:
            return img, None
        mask_out = self._resize_bool_mask(mask_stage, (cur_w, cur_h))
        bbox = self._detail_active_bbox(mask_out, margin=32, align=8)
        if bbox is None:
            return img, None
        y0, y1, x0, x1 = bbox
        return np.ascontiguousarray(img[y0:y1, x0:x1]), bbox

    def _place_phase_a_hd_crop(self, rd, up_out, bbox, opts):
        """Inserisce il ritaglio attivo upscalato nel buffer stage_wh (base sorgente o Lanczos)."""
        img = rd['region']['out_u8']
        cur_w, cur_h = int(img.shape[1]), int(img.shape[0])
        sw, sh = rd['stage_wh']
        src_u8 = rd['region'].get('src_u8')
        if src_u8 is not None and bool(opts.get('force_outside_src', True)):
            base = np.array(self._lanczos_resize_u8(src_u8, (sw, sh)), copy=True)
        else:
            base = np.array(self._lanczos_resize_u8(img, (sw, sh)), copy=True)
        y0, y1, x0, x1 = bbox
        sx = float(sw) / float(cur_w)
        sy = float(sh) / float(cur_h)
        tx0 = max(0, min(sw - 1, int(np.floor(x0 * sx))))
        ty0 = max(0, min(sh - 1, int(np.floor(y0 * sy))))
        tx1 = max(tx0 + 1, min(sw, int(np.ceil(x1 * sx))))
        ty1 = max(ty0 + 1, min(sh, int(np.ceil(y1 * sy))))
        base[ty0:ty1, tx0:tx1] = self._lanczos_resize_u8(up_out, (tx1 - tx0, ty1 - ty0))
        return base

    def _finish_phase_a_upscale(self, rdatas, reporter, skip_upscaler, standard_upscaler, opts=None):
        opts = opts or {}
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
            # Regioni HD: l'upscaler ONNX lavora solo sul ritaglio del bbox attivo della
            # maschera (in coordinate out_u8); il resto dello stage viene composto dopo.
            crop_img = img
            bbox = None
            if rd['hd_active']:
                crop_img, bbox = self._phase_a_hd_active_crop(rd)
            group = None
            for entry in groups:
                if entry[0] is chosen:
                    group = entry
                    break
            if group is None:
                group = (chosen, [])
                groups.append(group)
            group[1].append({'rd': rd, 'image': crop_img, 'bbox': bbox})
        groups.sort(key=lambda entry: getattr(entry[0], 'scale', 0) or 0)
        for chosen, items in groups:
            images = [item['image'] for item in items]
            outs = self._upscale_images_batch(chosen, images, reporter)
            if len(outs) != len(items):
                raise RuntimeError(f'upscaler batch: attese {len(items)} immagini, ricevute {len(outs)}')
            for item, up_out in zip(items, outs):
                rd = item['rd']
                if item['bbox'] is not None:
                    rd['out_stage'] = self._place_phase_a_hd_crop(rd, up_out, item['bbox'], opts)
                else:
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
        dist_out = None
        if cover_px > 0:
            dist_out = _distance_transform_outward(crop_mask_bool)
            feather_mask_bool = dist_out <= float(cover_px)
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
            if dist_out is None:
                dist_out = _distance_transform_outward(crop_mask_bool)
            out_u8, grain_stats = _match_grain(
                out_u8, src_t, crop_mask_bool, seed=grain_seed,
                max_levels=float(opts.get('grain_match_max_levels', 8.0)),
                feather_px=eff_feather, exclude_mask=full_active_mask,
                precomputed_dist_out=dist_out)
            print(f'[grain_match] std_in={grain_stats["std_in"]} std_out={grain_stats["std_out"]} '
                  f'applied_std={grain_stats["applied_std"]}', file=sys.stderr, flush=True)
        if src_t is not None and opts.get('force_outside_src', True):
            out_u8 = out_u8.copy()
            if eff_feather > 0:
                if dist_out is None:
                    dist_out = _distance_transform_outward(crop_mask_bool)
                far = dist_out > float(eff_feather)
                out_u8[far] = src_t[far]
            else:
                out_u8[~crop_mask_bool] = src_t[~crop_mask_bool]

        restored = tone_mapper.inverse(out_u8, rctx)
        if rctx.is_hdr:
            hdr_cap = min(rctx.hdr_max, 100.0) if rctx.hdr_max > 0.0 else 100.0
            restored = np.clip(restored, 0.0, hdr_cap).astype(np.float32)

        precomputed_dist = None
        if (dist_out is not None
                and tuple(np.asarray(region['crop_mask']).shape[:2]) == crop_mask_bool.shape[:2]):
            precomputed_dist = dist_out
        patch_rgba = cropper.build_patch_rgba(
            restored, region['crop_mask'], is_float=is_float_work,
            feather_px=eff_feather, precomputed_dist_out=precomputed_dist)

        frame = region.get('tangent_frame')
        if frame is not None:
            eq_patch, eq_placement = SphericalImageNormalizer().inverse(patch_rgba, frame)
            rctx.crop_coords = tuple(int(v) for v in eq_placement['crop_coords'])
            region['eq_shift_x'] = int(eq_placement['shift_x'])
            patch_rgba = eq_patch
        return patch_rgba

    def _compose_canvas(self, work_img, regions, patches, shift_x, work_shape=None, src_dtype=None):
        """Compone la tela RGBA finale nello spazio equirettangolare originale.

        Ogni regione viene piazzata direttamente con il proprio shift orizzontale
        (`eq_shift_x` per regioni sferiche, `shift_x` globale per regioni classiche),
        garantendo coerenza anche in job misti (sferico + fallback classico).
        """
        if work_shape is not None:
            h, w = int(work_shape[0]), int(work_shape[1])
        else:
            h, w = work_img.shape[:2]
        dtype_hint = src_dtype if src_dtype is not None else (
            work_img.dtype if work_img is not None else np.uint8)
        out_dtype = np.float32 if dtype_hint == np.float32 else np.uint8
        result = np.zeros((h, w, 4), dtype=out_dtype)
        for region, patch in zip(regions, patches):
            x0, y0, x1, y1 = region['ctx'].crop_coords
            eq_shift = region.get('eq_shift_x')
            if eq_shift is not None:
                self._alpha_over_place(result, patch, y0, y1, x0, x1, int(eq_shift), w, wrap=True)
            else:
                self._alpha_over_place(result, patch, y0, y1, x0, x1, int(shift_x), w, wrap=bool(shift_x))
        return result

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
