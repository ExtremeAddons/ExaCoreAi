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
#    Copyright 2019-2026(C) Andrea Donati

_TREE_DESC = ('Sam2Worker: segmentazione interattiva SAM 2.1 ONNX nel runtime isolato (encoder FP16 '
              'in cache GPU, decoder precaricato, fallback OOM CPU sticky, cucitura 360 gradi lazy, '
              'crop tight-first 320/640/1280 px + refine bbox del ramo globale, multipunto '
              'positivo/negativo). Zero bpy: solo numpy + onnxruntime.')

import gc
import math
import os
import time

import numpy as np

from ort_session import create_ort_session, resolve_hardware_policy, resolve_ort_cache_dir, run_oom_safe
from projection import resolve_projection
from shm_utils import read_shm_array
from sam2_geometry import (
    LOGIT_THRESHOLD,
    prepare_sam2_rgb_u8,
    preprocess_encoder_input,
    extract_clicked_components,
    trace_outer_contour,
    trace_subpixel_contour,
    simplify_closed_polygon,
    mask_px_to_uv_polygon,
)

_ORT_TYPE_TO_NP = {
    'tensor(float16)': np.float16,
    'tensor(float)': np.float32,
    'tensor(double)': np.float64,
    'tensor(int64)': np.int64,
    'tensor(int32)': np.int32,
}


def _cast_to_ort_input(arr, ort_input):
    """Adatta dtype e continuità dell'array al contratto ONNX dichiarato dall'input."""
    target_dtype = _ORT_TYPE_TO_NP.get(ort_input.type, np.float32)
    return np.ascontiguousarray(np.asarray(arr).astype(target_dtype))


class Sam2Worker:
    """Segmentazione interattiva SAM 2.1: encode immagine una volta, decode per click.

    Contratto ONNX verificato (Step 1):
      encoder  pixel_values [1,3,1024,1024] float -> image_embeddings.0/1/2
      decoder  input_points [1,1,n,2] float, input_labels [1,1,n] int64,
               input_boxes [1,0,4] float (vuoto per click singolo),
               image_embeddings.0/1/2 -> iou_scores, pred_masks [1,1,3,H,W], object_score_logits
    """

    GRID = 256          # griglia di output del decoder
    MIN_AREA_PX = 16    # maschera degenere sotto questa area
    MAX_AREA_FRAC = 0.85  # maschera degenere sopra questa frazione della griglia (se esistono alternative)
    DEDUP_IOU = 0.95    # scala quasi identiche da deduplicare

    def __init__(self, model_dir, provider=None):
        self.model_dir = model_dir if os.path.isdir(model_dir) else os.path.dirname(model_dir)
        encoder_pref = os.path.join(self.model_dir, 'vision_encoder_fp16.onnx')
        encoder_fallback = os.path.join(self.model_dir, 'vision_encoder.onnx')
        self._encoder_path = encoder_pref if os.path.isfile(encoder_pref) else encoder_fallback
        self._decoder_path = os.path.join(self.model_dir, 'prompt_encoder_mask_decoder.onnx')
        if not os.path.isfile(self._encoder_path):
            raise FileNotFoundError(f'Modello encoder SAM 2.1 assente: {self._encoder_path}')
        if not os.path.isfile(self._decoder_path):
            raise FileNotFoundError(f'Modello decoder SAM 2.1 assente: {self._decoder_path}')

        self._provider = provider
        self._hardware_profile, self._execution_policy = resolve_hardware_policy()
        self._cache_dir = resolve_ort_cache_dir(self.model_dir)
        # Nessuna sessione nel costruttore: caricamento dentro encode_image.
        self._encoder_sess = None
        self._is_cpu_fallback = False
        self._view_cache = None
        self._rgb_u8 = None
        self._embeddings = None
        self._embeddings_rolled = None
        self._decoder_sess = None
        self._wrap_x = False
        self._projection = 'flat'

    def _create_session(self, model_path, info_out):
        """Apre una sessione ORT con la policy hardware corrente (cache dir SAM)."""
        policy = self._execution_policy
        return create_ort_session(
            model_path,
            provider=self._provider,
            preferred=list(policy.preferred_providers),
            cache_dir=self._cache_dir,
            info_out=info_out,
            disable_mem_pattern=bool(policy.disable_mem_pattern),
            arena_shrinkage=bool(policy.arena_shrinkage),
            device_id=int(policy.device_id),
            coreml_compute_units=policy.coreml_compute_units,
        )

    # ------------------------------------------------------------------ encode

    def encode_image(self, image_shm=None, image_bytes=b'', shape=None, image_dtype='uint8', wrap_x=False,
                     projection=None):
        """Carica l'immagine (SHM o byte), la prepara per l'encoder e salva gli embedding.

        La sessione encoder resta in cache su GPU (riusata dai crop di vista e dalla
        cucitura 360 gradi) ed è rilasciata subito solo in fallback CPU; il decoder
        viene precaricato così il primo click è istantaneo.
        projection: proiezione esplicita ('flat' | 'equirectangular'); quando None viene
        dedotta dal legacy wrap_x. 'flat' disattiva sempre la cucitura 360 gradi.
        """
        projection, wrap_x = resolve_projection(projection, wrap_x=wrap_x)
        t0 = time.monotonic()
        if image_shm:
            image_arr = read_shm_array(image_shm)
        else:
            buf = np.frombuffer(bytes(image_bytes), dtype=np.dtype(image_dtype))
            image_arr = buf.reshape(tuple(shape)) if shape else buf

        self._rgb_u8 = prepare_sam2_rgb_u8(image_arr)
        # Copia compatta 1024x1024 (~3 MB) per l'eventuale cucitura 360 gradi.
        from PIL import Image
        compact = np.asarray(
            Image.fromarray(self._rgb_u8, 'RGB').resize((1024, 1024), Image.BILINEAR),
            dtype=np.uint8,
        )
        del image_arr
        gc.collect()

        enc_info = {}
        enc_sess = self._create_session(self._encoder_path, enc_info)
        feeds = {'pixel_values': preprocess_encoder_input(compact)}
        del compact
        outs, sess_used, fell_back = run_oom_safe(self._encoder_path, enc_sess, feeds)
        self._is_cpu_fallback = bool(enc_info.get('is_cpu_fallback')) or bool(fell_back)
        if fell_back:
            self._provider = 'CPUExecutionProvider'  # sticky per tutta la sessione
            self._encoder_sess = None  # libera l'eventuale sessione GPU in cache da un encode precedente
            del sess_used  # rilasciato subito in fallback CPU
        else:
            self._encoder_sess = sess_used  # resta in cache (GPU) per i crop di vista

        # Il decoder è FP32 mentre l'encoder è FP16: conversione esplicita.
        self._embeddings = [np.ascontiguousarray(o.astype(np.float32)) for o in outs]
        del outs
        gc.collect()

        dec_info = {}
        self._decoder_sess = self._create_session(self._decoder_path, dec_info)

        self._wrap_x = bool(wrap_x)
        self._projection = projection
        self._embeddings_rolled = None
        self._view_cache = None
        return {
            'ready': True,
            'provider': enc_info.get('active_provider', ''),
            'encode_ms': round((time.monotonic() - t0) * 1000.0, 1),
            'is_cpu_fallback': self._is_cpu_fallback,
        }

    # ------------------------------------------------------------- cucitura 360

    def _ensure_rolled_embeddings(self):
        """Cucitura 360 gradi lazy: rolla l'immagine di mezza larghezza e la ri-encoda.

        Invocata solo se wrap_x è attivo e una maschera tocca il bordo sinistro o destro.
        Riutilizza la sessione encoder in cache (GPU) se disponibile.
        """
        if self._embeddings_rolled is not None or not self._wrap_x:
            return
        half_w = self._rgb_u8.shape[1] // 2
        rolled = np.ascontiguousarray(np.roll(self._rgb_u8, half_w, axis=1))
        enc_info = {}
        if self._encoder_sess is None:
            enc_sess = self._create_session(self._encoder_path, enc_info)
        else:
            enc_sess = self._encoder_sess
        feeds = {'pixel_values': preprocess_encoder_input(rolled)}
        del rolled
        outs, sess_used, fell_back = run_oom_safe(self._encoder_path, enc_sess, feeds)
        if fell_back:
            self._provider = 'CPUExecutionProvider'  # sticky per tutta la sessione
            self._is_cpu_fallback = True
            self._encoder_sess = None
            del sess_used
        else:
            self._encoder_sess = sess_used
        self._embeddings_rolled = [np.ascontiguousarray(o.astype(np.float32)) for o in outs]
        del outs
        gc.collect()

    # ------------------------------------------------------------------ decode

    def _decode_with_embeddings(self, embeddings, points_uv_local, labels):
        """Decodifica N punti etichettati (UV locali 0..1) e restituisce
        (masks_bool, masks_logits, iou_scores, object_scores)."""
        sess = self._decoder_sess
        n = len(points_uv_local)
        # Il decoder si aspetta punti in pixel 1024x1024 top down.
        pts = np.zeros((1, 1, n, 2), dtype=np.float32)
        labs = np.zeros((1, 1, n), dtype=np.int64)
        for i, ((u_l, v_l), lab) in enumerate(zip(points_uv_local, labels)):
            pts[0, 0, i, 0] = float(u_l) * 1024.0
            pts[0, 0, i, 1] = (1.0 - float(v_l)) * 1024.0
            labs[0, 0, i] = int(lab)
        feeds = {
            'input_points': pts,
            'input_labels': labs,
            'input_boxes': np.zeros((1, 0, 4), dtype=np.float32),
        }
        for idx, emb in enumerate(embeddings):
            feeds[f'image_embeddings.{idx}'] = emb
        outs, sess_used, fell_back = run_oom_safe(self._decoder_path, sess, feeds)
        if fell_back:
            self._decoder_sess = sess_used  # adotta la sessione CPU restituita
            self._provider = 'CPUExecutionProvider'  # sticky

        iou = outs[0][0, 0]                       # [3]
        masks_logits = outs[1][0, 0]              # [3, H, W] logit grezzi
        obj_scores = outs[2][0, 0]                # [3]
        # Soglia leggermente inclusiva (prob ~0.41): bordi morbidi e ombre restano
        # dentro la maschera invece di essere tagliati via a probabilita' 0.50.
        mask_bools = [m > LOGIT_THRESHOLD for m in masks_logits]
        return (
            mask_bools,
            np.ascontiguousarray(masks_logits),
            np.asarray(iou, dtype=np.float32),
            np.asarray(obj_scores, dtype=np.float32),
        )

    def _mask_to_candidate(self, mask_bool, mask_logits, points_uv_local, labels, u_shift,
                           dilate_px=0, min_verts=4, target_max_verts=18, hard_max_verts=64):
        """Componente cliccata -> contorno -> poligono semplificato -> poligono UV (o None).

        `points_uv_local` sono coordinate 0..1 sulla griglia della maschera: il centro
        pixel è `(u_l * grid_w - 0.5, (1.0 - v_l) * grid_h - 0.5)`. Per l'estrazione
        della componente servono solo i punti positivi (label 1); con `dilate_px == 0`
        il contorno si traccia subpixel dai logit grezzi. Annota temporaneamente
        `area_frac` e `border_touches` (0..4 lati toccati), rimossi prima del return finale.
        """
        grid_w, grid_h = mask_bool.shape[1], mask_bool.shape[0]
        pos_px = [
            (float(u_l) * grid_w - 0.5, (1.0 - float(v_l)) * grid_h - 0.5)
            for (u_l, v_l), lab in zip(points_uv_local, labels) if int(lab) == 1
        ]
        comp = extract_clicked_components(mask_bool, pos_px, dilate_px=dilate_px)
        area = int(comp.sum())
        if area < self.MIN_AREA_PX:
            return None
        if dilate_px == 0 and mask_logits is not None:
            contour = trace_subpixel_contour(mask_logits, comp)
        else:
            contour = trace_outer_contour((comp * 255).astype(np.uint8))
        if len(contour) < 3:
            return None
        poly_px = simplify_closed_polygon(
            contour, min_verts=min_verts, target_max_verts=target_max_verts, hard_max_verts=hard_max_verts
        )
        if len(poly_px) < 3:
            return None
        cand = {
            'polygon_uv': mask_px_to_uv_polygon(poly_px, grid_w, grid_h, u_shift=u_shift),
            'area_px': area,
            '_mask': comp,  # maschera booleana per la deduplicazione IoU
        }
        # Annotazioni temporanee per _pick_default_index (rimosse prima del return finale).
        cand['area_frac'] = area / float(grid_w * grid_h)
        top_t = bool(comp[0, :].any())
        bot_t = bool(comp[-1, :].any())
        left_t = bool(comp[:, 0].any())
        right_t = bool(comp[:, -1].any())
        cand['border_touches'] = int(top_t + bot_t + left_t + right_t)
        cand['_border_sides'] = (top_t, bot_t, left_t, right_t)
        return cand

    def _candidate_with_score(self, mask_bool, mask_logits, score, points_uv_local, labels, u_shift,
                              dilate_px, min_verts, target_max_verts, hard_max_verts):
        cand = self._mask_to_candidate(
            mask_bool, mask_logits, points_uv_local, labels, u_shift,
            dilate_px, min_verts, target_max_verts, hard_max_verts,
        )
        if cand is not None:
            cand['score'] = float(score)
        return cand

    def _dedup_candidates(self, candidates):
        """Scarta le scale quasi identiche (IoU > 0.95 sulle maschere booleane) e ordina per area crescente."""
        kept = []
        for cand in candidates:
            mask_a = cand['_mask']
            duplicate = False
            for other in kept:
                mask_b = other['_mask']
                inter = int(np.logical_and(mask_a, mask_b).sum())
                union = int(np.logical_or(mask_a, mask_b).sum())
                if union > 0 and inter / float(union) > self.DEDUP_IOU:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)
        kept.sort(key=lambda c: c['area_px'])
        for cand in kept:
            del cand['_mask']
        return kept

    @staticmethod
    def _pick_default_index(candidates, scores):
        """Seleziona il candidato predefinito tra quelli "oggetto" (area <= 45%, < 3 lati toccati).

        Tra i candidati oggetto sceglie l'area_px maggiore tra quelli con
        score >= max_s - 0.08 e score >= 0.65; se nessuno li soddisfa, il massimo
        score tra loro. Senza candidati oggetto (cielo o murales esteso) sceglie
        il candidato con score massimo.
        """
        if not candidates:
            return 0
        n = len(candidates)
        obj_idx = [
            i for i in range(n)
            if float(candidates[i].get('area_frac', 1.0)) <= 0.45
            and int(candidates[i].get('border_touches', 4)) < 3
        ]
        if not obj_idx:
            return max(range(n), key=lambda i: float(scores[i]))
        max_s = max(float(scores[i]) for i in obj_idx)
        pool = [i for i in obj_idx if float(scores[i]) >= max_s - 0.08 and float(scores[i]) >= 0.65]
        if not pool:
            return max(obj_idx, key=lambda i: float(scores[i]))
        return max(pool, key=lambda i: int(candidates[i]['area_px']))

    # ----------------------------------------------------------------- predict

    def predict_point(self, u, v, view_uv=None, dilate_px=1, min_verts=4, target_max_verts=18, hard_max_verts=64):
        """Segmenta il punto (u, v) normalizzato e restituisce i candidati ordinati per area.

        `dilate_px` default 1: margine di sicurezza esterno di ~1 px che compensa
        il taglio verso l'interno delle corde rette tra pochi vertici sulle curve
        convesse (testa, spalle) e include i bordi morbidi come le ombre.

        Returns:
            dict: {'candidates': [...], 'scores': [...], 'default_index': int, 'decode_ms': float}
        """
        return self.predict_points(
            [(u, v)], [1], view_uv=view_uv, dilate_px=dilate_px,
            min_verts=min_verts, target_max_verts=target_max_verts, hard_max_verts=hard_max_verts,
        )

    def predict_points(self, points_uv, labels, view_uv=None, dilate_px=1, min_verts=4,
                       target_max_verts=18, hard_max_verts=64):
        """Segmenta N punti etichettati (label 1 = aggiungi, 0 = escludi) e restituisce i candidati.

        `dilate_px` default 1: margine di sicurezza esterno di ~1 px (vedi predict_point).

        Con GPU disponibile prova i crop tight-first 320 -> 640 -> 1280 px attorno ai
        punti (accetta il crop se l'oggetto non tocca i bordi interni); se l'oggetto è
        più grande ricade sul ramo globale con cucitura 360 gradi se necessaria e poi
        raffina con un crop 1:1 sul bounding box dell'oggetto (`_refine_global_with_bbox_crop`).
        `view_uv` è mantenuto solo per retrocompatibilità (non guida più il crop).
        """
        if self._embeddings is None or self._decoder_sess is None:
            raise RuntimeError('encode_image() non ancora eseguito')
        t0 = time.monotonic()
        if not points_uv or len(points_uv) != len(labels):
            raise ValueError('points_uv e labels devono avere la stessa lunghezza (>= 1)')
        # Con wrap_x attivo il poligono viene restituito nello stesso tile del primo click
        # (u fuori da [0, 1] se l'utente ha pannato sulla ripetizione laterale).
        tile_shift = float(math.floor(float(points_uv[0][0]))) if self._wrap_x else 0.0
        pts = [(float(u) % 1.0, min(max(float(v), 0.0), 1.0)) for u, v in points_uv]
        labs = [int(l) for l in labels]
        h_src, w_src = self._rgb_u8.shape[:2]

        # Srotola le coordinate u rispetto al primo punto u0 se wrap_x è attivo:
        # tutti i punti finiscono in [u0 - 0.5, u0 + 0.5).
        if self._wrap_x:
            u0 = pts[0][0]
            pts_unwrapped = []
            for u, v in pts:
                d = (u - u0) % 1.0
                if d > 0.5:
                    d -= 1.0
                pts_unwrapped.append((u0 + d, v))
            # La vista segue lo stesso tile dei punti, così il crop 1:1 resta allineato.
            if view_uv is not None and tile_shift != 0.0:
                try:
                    u_min, v_min, u_max, v_max = (float(x) for x in view_uv)
                    view_uv = (u_min - tile_shift, v_min, u_max - tile_shift, v_max)
                except (TypeError, ValueError):
                    pass
        else:
            pts_unwrapped = list(pts)

        outcome = self._predict_points_tight_first(
            pts_unwrapped, labs, h_src, w_src,
            dilate_px, min_verts, target_max_verts, hard_max_verts,
        )
        if outcome is None:
            outcome = self._predict_points_global(
                pts_unwrapped, labs, dilate_px, min_verts, target_max_verts, hard_max_verts
            )
            refined = self._refine_global_with_bbox_crop(
                outcome['candidates'], pts_unwrapped, labs, h_src, w_src,
                dilate_px, min_verts, target_max_verts, hard_max_verts,
            )
            if refined is not None:
                outcome = refined

        candidates = outcome['candidates']
        grid_area = float(outcome['grid_w'] * outcome['grid_h'])
        # Scarta le maschere degenerate troppo grandi se esistono alternative valide.
        valid = [c for c in candidates if c['area_px'] <= self.MAX_AREA_FRAC * grid_area]
        if valid:
            candidates = valid

        candidates = self._dedup_candidates(candidates)
        # Le score viaggiano col candidato: restano allineate dopo dedup e ordinamento.
        scores = [c['score'] for c in candidates]
        default_index = self._pick_default_index(candidates, scores)
        # Annotazioni temporanee di selezione: non fanno parte del contratto pubblico.
        for cand in candidates:
            if tile_shift != 0.0:
                cand['polygon_uv'] = [(u + tile_shift, v) for u, v in cand['polygon_uv']]
            cand.pop('area_frac', None)
            cand.pop('border_touches', None)
            cand.pop('_border_sides', None)

        return {
            'candidates': candidates,
            'scores': [round(float(s), 4) for s in scores],
            'default_index': default_index,
            'decode_ms': round((time.monotonic() - t0) * 1000.0, 1),
        }

    # ------------------------------------------------------------- ramo vista 1:1

    @staticmethod
    def _points_fit_crop(pts_unwrapped, ox, oy, side, w_src, h_src, margin=0.02, wrap_x=False):
        """True se tutti i punti cadono dentro il crop con almeno `margin` di margine relativo."""
        pad = float(margin) * side
        top_pad = 0.0 if oy <= 0.0 else pad
        bot_pad = 0.0 if (oy + side) >= h_src else pad
        left_pad = pad if wrap_x else (0.0 if ox <= 0.0 else pad)
        right_pad = pad if wrap_x else (0.0 if (ox + side) >= w_src else pad)
        for u, v in pts_unwrapped:
            px = float(u) * w_src
            py = (1.0 - float(v)) * h_src
            if wrap_x:
                rel_x = (px - ox) % float(w_src)
                if not (left_pad <= rel_x <= side - right_pad):
                    return False
            else:
                if not (ox + left_pad <= px <= ox + side - right_pad):
                    return False
            if not (oy + top_pad <= py <= oy + side - bot_pad):
                return False
        return True

    def _extract_view_crop(self, cx0, cy0, side, w_src, h_src):
        """Estrae un crop quadrato `side` px da self._rgb_u8; restituisce (crop, ox, oy).

        Con wrap_x attivo le coordinate x sono srotolate e la finestra è presa con
        avvolgimento circolare (l'origine restituita resta srotolata per la rimappatura
        UV); y è dentro l'immagine (clamp qui).
        """
        rgb = self._rgb_u8
        x0 = int(math.floor(cx0))
        y0 = min(max(int(math.floor(cy0)), 0), h_src - side)
        band = rgb[y0:y0 + side]
        if self._wrap_x:
            x_mod = x0 % w_src
            # Colonne esplicite con avvolgimento circolare: la colonna j del crop
            # corrisponde sempre a (x0 + j) % w_src, senza doppi shift.
            cols = (np.arange(side, dtype=np.int64) + x_mod) % w_src
            crop = band[:, cols]
            ox = float(x0)  # origine srotolata (non ridotta modulo w) per la rimappatura UV
        else:
            x0 = min(max(x0, 0), w_src - side)
            crop = band[:, x0:x0 + side]
            ox = float(x0)
        return (np.ascontiguousarray(crop), ox, float(y0))

    @staticmethod
    def _remap_crop_uv(poly_uv, ox, oy, side, w_src, h_src):
        """Da UV locali del crop a UV globali (x srotolato se il crop avvolge la cucitura)."""
        out = []
        for (u_l, v_l) in poly_uv:
            px = float(u_l) * side + ox
            py = (1.0 - float(v_l)) * side + oy
            out.append((px / float(w_src), 1.0 - py / float(h_src)))
        return out

    @staticmethod
    def _touches_internal_border(cand, ox, oy, side, w_src, h_src, wrap_x):
        """True se la maschera tocca un bordo del crop che NON coincide col bordo fisico dell'immagine."""
        top_t, bot_t, left_t, right_t = cand.get('_border_sides', (False, False, False, False))
        if top_t and oy > 0.0:
            return True
        if bot_t and (oy + side) < h_src:
            return True
        if left_t and (wrap_x or ox > 0.0):
            return True
        if right_t and (wrap_x or (ox + side) < w_src):
            return True
        return False

    def _decode_crop_window(self, cx0, cy0, side, pts_unwrapped, labs, h_src, w_src,
                            dilate_px, min_verts, target_max_verts, hard_max_verts):
        """Encode+decode su un crop quadrato 1:1 di lato `side` con origine richiesta (cx0, cy0).

        Riutilizza gli embedding dell'ultimo crop se il punto ci sta dentro; altrimenti
        estrae il crop, lo ricodifica con l'encoder e decodifica. Restituisce
        {'candidates', 'grid_w', 'grid_h', 'ox', 'oy', 'side'} oppure None.
        """
        cache = self._view_cache
        cache_margin = 0.15 if len(pts_unwrapped) == 1 else 0.02
        if (cache is not None
                and 0.85 * cache['side'] <= side <= 1.15 * cache['side']
                and self._points_fit_crop(
                    pts_unwrapped, cache['ox'], cache['oy'], cache['side'],
                    w_src, h_src, margin=cache_margin, wrap_x=self._wrap_x
                )):
            embeddings = cache['embeddings']
            ox, oy, side = cache['ox'], cache['oy'], cache['side']
        else:
            crop, ox, oy = self._extract_view_crop(cx0, cy0, side, w_src, h_src)
            from PIL import Image
            compact = np.asarray(
                Image.fromarray(crop, 'RGB').resize((1024, 1024), Image.BILINEAR),
                dtype=np.uint8,
            )
            del crop
            enc_info = {}
            if self._encoder_sess is None:
                enc_sess = self._create_session(self._encoder_path, enc_info)
            else:
                enc_sess = self._encoder_sess
            feeds = {'pixel_values': preprocess_encoder_input(compact)}
            del compact
            outs, sess_used, fell_back = run_oom_safe(self._encoder_path, enc_sess, feeds)
            if fell_back:
                self._provider = 'CPUExecutionProvider'  # sticky per tutta la sessione
                self._is_cpu_fallback = True
                self._encoder_sess = None
                del sess_used
                return None
            else:
                self._encoder_sess = sess_used
            embeddings = [np.ascontiguousarray(o.astype(np.float32)) for o in outs]
            del outs
            gc.collect()
            self._view_cache = {'side': side, 'ox': ox, 'oy': oy, 'embeddings': embeddings}

        pts_local = []
        for (u, v) in pts_unwrapped:
            px = float(u) * w_src
            py = (1.0 - float(v)) * h_src
            rel_x = ((px - ox) % float(w_src)) if self._wrap_x else (px - ox)
            pts_local.append((rel_x / float(side), 1.0 - (py - oy) / float(side)))

        mask_bools, mask_logits, iou_scores, _obj = self._decode_with_embeddings(
            embeddings, pts_local, labs
        )
        grid_w = int(mask_bools[0].shape[1])
        grid_h = int(mask_bools[0].shape[0])

        candidates = []
        for idx, m in enumerate(mask_bools):
            cand = self._candidate_with_score(
                m, mask_logits[idx], iou_scores[idx], pts_local, labs, 0.0,
                dilate_px, min_verts, target_max_verts, hard_max_verts,
            )
            if cand is not None:
                cand['polygon_uv'] = self._remap_crop_uv(cand['polygon_uv'], ox, oy, side, w_src, h_src)
                candidates.append(cand)

        if not candidates:
            return None
        return {
            'candidates': candidates,
            'grid_w': grid_w,
            'grid_h': grid_h,
            'ox': ox,
            'oy': oy,
            'side': side,
        }

    def _predict_crop_square(self, pts_unwrapped, labs, side, h_src, w_src,
                             dilate_px, min_verts, target_max_verts, hard_max_verts):
        """Esegue encode+decode su un crop quadrato 1:1 di lato `side` centrato sui punti."""
        pxs = [float(u) * w_src for (u, _) in pts_unwrapped]
        pys = [(1.0 - float(v)) * h_src for (_, v) in pts_unwrapped]
        cx = (min(pxs) + max(pxs)) * 0.5
        cy = (min(pys) + max(pys)) * 0.5

        cx0 = cx - side * 0.5
        if not self._wrap_x:
            cx0 = min(max(cx0, 0.0), float(w_src - side))
        cy0 = min(max(cy - side * 0.5, 0.0), float(h_src - side))

        if not self._points_fit_crop(pts_unwrapped, cx0, cy0, side, w_src, h_src, wrap_x=self._wrap_x):
            return None

        return self._decode_crop_window(
            cx0, cy0, side, pts_unwrapped, labs, h_src, w_src,
            dilate_px, min_verts, target_max_verts, hard_max_verts,
        )

    def _refine_global_with_bbox_crop(self, candidates, pts_unwrapped, labs, h_src, w_src,
                                      dilate_px, min_verts, target_max_verts, hard_max_verts):
        """Raffina la maschera del ramo globale con un crop 1:1 sul bounding box dell'oggetto.

        Il ramo globale decodifica sulla griglia 256x256 che copre l'immagine intera
        (per una equirettangolare 2:1: ~8x4 px sorgente per cella) e l'encoder
        comprime l'immagine a 1024x1024 distorcendo l'aspetto: i dettagli sottili
        (dita, punte, curve marcate) vengono tagliati dagli edge del poligono.
        Qui si ri-encoda un crop quadrato centrato sul bounding box della maschera
        migliore (fino al lato corto dell'immagine, senza distorsione di aspetto),
        con una seconda passata se il bbox si contrae molto (oggetto più piccolo
        del crop). Ritorna lo stesso contratto di un outcome ('candidates',
        'grid_w', 'grid_h') oppure None se il raffinamento non è possibile/utile.
        """
        if self._is_cpu_fallback or not candidates or h_src <= 0 or w_src <= 0:
            return None
        short_side = min(h_src, w_src)
        # Punti normalizzati nel tile [0,1): il crop si costruisce solo senza cucitura.
        pts_tile = [(float(u) % 1.0, float(v)) for (u, v) in pts_unwrapped]
        if max(u for u, _ in pts_tile) - min(u for u, _ in pts_tile) > 0.5:
            return None
        result = None
        cands = list(candidates)
        scores = [float(c.get('score', 0.0)) for c in cands]
        for _ in range(2):
            if not cands:
                break
            best = cands[self._pick_default_index(cands, scores)]
            us = [float(u) for (u, _v) in best['polygon_uv']]
            vs = [float(v) for (_u, v) in best['polygon_uv']]
            if not us or not vs:
                break
            # Poligono fuori dal tile [0,1] (cucitura/tile srotolato): niente refine.
            if min(us) < 0.0 or max(us) > 1.0 or min(vs) < 0.0 or max(vs) > 1.0:
                break
            x0 = min(us) * w_src
            x1 = max(us) * w_src
            y0 = (1.0 - max(vs)) * h_src
            y1 = (1.0 - min(vs)) * h_src
            bw = max(1.0, x1 - x0)
            bh = max(1.0, y1 - y0)
            need = max(bw, bh) * 1.15 + 8.0
            if need > float(short_side):
                break  # l'oggetto non entra in un crop quadrato: il crop lo taglierebbe
            side = int(min(max(math.ceil(need), 48), short_side))
            if side >= int(0.98 * short_side) and w_src == h_src:
                break  # immagine quadrata: nessun guadagno rispetto al globale
            cx = (x0 + x1) * 0.5
            cy = (y0 + y1) * 0.5
            cx0 = min(max(cx - side * 0.5, 0.0), float(w_src - side))
            cy0 = min(max(cy - side * 0.5, 0.0), float(h_src - side))
            if not self._points_fit_crop(pts_tile, cx0, cy0, side, w_src, h_src, margin=0.02):
                break
            res = self._decode_crop_window(
                cx0, cy0, side, pts_tile, labs, h_src, w_src,
                dilate_px, min_verts, target_max_verts, hard_max_verts,
            )
            if res is None or not res['candidates']:
                break
            result = {
                'candidates': res['candidates'],
                'grid_w': res['grid_w'],
                'grid_h': res['grid_h'],
            }
            # Seconda passata solo se la maschera raffinata è molto più piccola del crop.
            cands = res['candidates']
            scores = [float(c.get('score', 0.0)) for c in cands]
            new_best = cands[self._pick_default_index(cands, scores)]
            nus = [float(u) for (u, _v) in new_best['polygon_uv']]
            nvs = [float(v) for (_u, v) in new_best['polygon_uv']]
            if not nus or not nvs:
                break
            nx_span = (max(nus) - min(nus)) * w_src
            ny_span = (max(nvs) - min(nvs)) * h_src
            if max(nx_span, ny_span) >= 0.75 * side:
                break
        return result

    def _predict_points_tight_first(self, pts_unwrapped, labs, h_src, w_src,
                                    dilate_px, min_verts, target_max_verts, hard_max_verts):
        """Zoom massimo virtuale indipendente da view_uv: prova 320 -> 640 -> 1280 px (poi globale)."""
        if self._is_cpu_fallback or h_src <= 0 or w_src <= 0:
            return None
        short_side = min(h_src, w_src)
        long_side = max(h_src, w_src)
        if short_side < 320:
            return None

        # Minimo lato per contenere tutti i punti se multipunto.
        pxs = [float(u) * w_src for (u, _) in pts_unwrapped]
        pys = [(1.0 - float(v)) * h_src for (_, v) in pts_unwrapped]
        min_span = int(math.ceil(max(max(pxs) - min(pxs), max(pys) - min(pys)) / 0.85))

        # Livelli progressivi 1:1: 320px (zoom massimo) -> 640px -> 1280px (oggetti grandi,
        # su equirettangolari 2:1 si ferma al lato corto: 1024px = 4 px/cella invece di 8x4
        # del ramo globale, senza distorsione di aspetto).
        sides = []
        for target in (320, 640, 1280):
            s = min(max(target, min_span), short_side)
            if s < int(0.85 * long_side) and s not in sides:
                sides.append(s)

        for side in sides:
            res = self._predict_crop_square(
                pts_unwrapped, labs, side, h_src, w_src,
                dilate_px, min_verts, target_max_verts, hard_max_verts,
            )
            if res is None:
                if self._is_cpu_fallback:
                    return None
                continue
            cands = res['candidates']
            scores = [c['score'] for c in cands]
            best = cands[self._pick_default_index(cands, scores)]
            # Se l'oggetto sta interamente nel crop senza essere tagliato dai bordi interni: perfetto!
            if not self._touches_internal_border(
                best, res['ox'], res['oy'], res['side'], w_src, h_src, self._wrap_x
            ):
                return {'candidates': cands, 'grid_w': res['grid_w'], 'grid_h': res['grid_h']}

        # Oggetto più grande di 640px (es. cielo, terreno, edificio): ricade sul globale.
        return None

    # -------------------------------------------------------------- ramo globale

    def _predict_points_global(self, pts_unwrapped, labs, dilate_px, min_verts,
                               target_max_verts, hard_max_verts):
        """Ramo globale: decode sugli embedding dell'immagine intera con cucitura 360 gradi."""
        pts_norm = [(u % 1.0, v) for (u, v) in pts_unwrapped]
        mask_bools, mask_logits, iou_scores, _obj = self._decode_with_embeddings(
            self._embeddings, pts_norm, labs
        )
        grid_w = int(mask_bools[0].shape[1])
        grid_h = int(mask_bools[0].shape[0])

        # Cucitura 360 gradi: attiva sia quando la componente migliore tocca esattamente
        # un solo bordo verticale, sia quando i punti srotolati attraversano un confine di tile.
        need_wrap = False
        if self._wrap_x and any(l == 1 for l in labs):
            span_u = max(u for (u, _) in pts_unwrapped) - min(u for (u, _) in pts_unwrapped)
            if span_u > 0.5:
                need_wrap = True
            else:
                best_idx = int(np.argmax(iou_scores))
                pos_px = [
                    (float(u) * grid_w - 0.5, (1.0 - float(v)) * grid_h - 0.5)
                    for (u, v), l in zip(pts_unwrapped, labs) if l == 1
                ]
                clicked_comp = extract_clicked_components(
                    mask_bools[best_idx], pos_px, dilate_px=dilate_px
                )
                touches_left = bool(clicked_comp[:, 0].any())
                touches_right = bool(clicked_comp[:, -1].any())
                need_wrap = (touches_left or touches_right) and not (touches_left and touches_right)

        if need_wrap:
            self._ensure_rolled_embeddings()
            pts_local = [((u + 0.5) % 1.0, v) for (u, v) in pts_norm]
            mask_bools, mask_logits, iou_scores, _obj = self._decode_with_embeddings(
                self._embeddings_rolled, pts_local, labs
            )
            # Shift inverso in UV allineato vicino al primo punto: il poligono resta
            # continuo attraverso la cucitura 0.0/1.0 (wrapping modulo 1).
            u_shift = float(math.floor(pts_unwrapped[0][0] + 0.5)) - 0.5
        else:
            pts_local = pts_norm
            u_shift = 0.0

        candidates = []
        for idx, m in enumerate(mask_bools):
            cand = self._candidate_with_score(
                m, mask_logits[idx], iou_scores[idx], pts_local, labs, u_shift,
                dilate_px, min_verts, target_max_verts, hard_max_verts,
            )
            if cand is not None:
                candidates.append(cand)

        return {'candidates': candidates, 'grid_w': grid_w, 'grid_h': grid_h}

    # ------------------------------------------------------------------ cleanup

    def release(self):
        """Libera sessioni e buffer: VRAM/RAM a zero."""
        self._encoder_sess = None
        self._decoder_sess = None
        self._embeddings = None
        self._embeddings_rolled = None
        self._view_cache = None
        self._rgb_u8 = None
        gc.collect()
