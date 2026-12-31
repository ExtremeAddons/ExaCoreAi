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

_TREE_DESC = "hd_detail: griglia compatta tasselli SDXL 1024 (overlap 128), job/apply riusabili per batch multi-regione e grain match adattivo."

"""Rifinitura dettagli HD a tasselli 1024x1024 e adattamento della grana finale.

La rifinitura lavora su un buffer di lavoro che parte dall'output upscalato e ripristina
la sorgente nitida fuori dalla maschera SDXL (riferimento di grana/dettaglio per i tasselli
di bordo); la griglia e' compatta, centrata sul bounding box di write_mask, e solo i tasselli
attivi (che intersecano write_mask) sono passati a `engine.infer_tiles` e ricomposti con
accumulo pesato a rampa coseno nelle fasce di overlap, sostituendo i pixel solo dentro
write_mask. La maschera SDXL copre l'intera fascia di feather esterna (fino a
HD_FEATHER_COVER_MAX) cosi' il bordo della maschera cade dove l'alpha del compositing
arriva a 0.0, senza linea netta lungo il lazo.

Il grain match misura la componente ad alta frequenza della luminanza tra interno maschera
(output) e corona esterna (sorgente) e aggiunge, solo se manca grana, un rumore
monocromatico passa-alto deterministico con clamp prudente (max 8 livelli sRGB), pesato
dalla sfumatura esterna quando feather_px > 0.
"""

import numpy as np

TILE = 1024
OVERLAP = 128
HD_FEATHER_COVER_MAX = 96
GRAIN_BLUR_RADIUS = 2
GRAIN_CORONA_PX = 64
GRAIN_MAX_LEVELS = 8.0


def compact_tile_starts(length, bbox_start, bbox_end, tile=TILE, overlap=OVERLAP):
    """Starts compatti lungo un asse, centrati sul bbox [bbox_start, bbox_end) della maschera.

    Regole:
      - asse piu' corto del tassello -> [0];
      - bbox piu' corto del tassello -> un solo tassello centrato sul bbox (clampato);
      - bbox piu' lungo -> numero minimo di tasselli con passo tile-overlap: se la griglia
        coperta entra nell'immagine viene centrata sul bbox, altrimenti i tasselli sono
        distribuiti equidistanti da 0 a (length - tile).
    """
    length = int(length)
    tile = int(tile)
    overlap = int(overlap)
    if length <= tile:
        return [0]
    b0 = max(0, min(int(bbox_start), length))
    b1 = max(b0, min(int(bbox_end), length))
    span = b1 - b0
    if span <= tile:
        start = int(round(0.5 * (b0 + b1) - 0.5 * tile))
        return [max(0, min(start, length - tile))]
    step = max(1, tile - overlap)
    n = max(2, int(np.ceil((span - tile) / float(step))) + 1)
    covered = tile + (n - 1) * step
    if covered <= length:
        start = int(round(0.5 * (b0 + b1) - 0.5 * covered))
        start = max(0, min(start, length - covered))
        return [start + i * step for i in range(n)]
    last = length - tile
    return [int(round(last * i / float(n - 1))) for i in range(n)]


def _mask_axis_bounds(mask_bool):
    rows = np.flatnonzero(mask_bool.any(axis=1))
    cols = np.flatnonzero(mask_bool.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return 0, 0, 0, 0
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def _compact_axis_starts(mask_bool, tile=TILE, overlap=OVERLAP):
    height, width = mask_bool.shape[:2]
    y0, y1, x0, x1 = _mask_axis_bounds(mask_bool)
    ys = compact_tile_starts(height, y0, y1, tile=tile, overlap=overlap)
    xs = compact_tile_starts(width, x0, x1, tile=tile, overlap=overlap)
    return ys, xs


def compact_tile_grid(mask_bool, tile=TILE, overlap=OVERLAP):
    """Griglia compatta di riquadri (y0, y1, x0, x1) centrata sul bbox di mask_bool."""
    mask_bool = np.asarray(mask_bool, dtype=bool)
    height, width = mask_bool.shape[:2]
    if not bool(mask_bool.any()):
        return []
    ys, xs = _compact_axis_starts(mask_bool, tile, overlap)
    return [(y, min(y + tile, height), x, min(x + tile, width)) for y in ys for x in xs]


def active_tile_boxes(mask_bool, tile=TILE, overlap=OVERLAP):
    """Solo i riquadri della griglia compatta che intersecano la maschera."""
    mask_bool = np.asarray(mask_bool, dtype=bool)
    boxes = []
    for y0, y1, x0, x1 in compact_tile_grid(mask_bool, tile, overlap):
        if bool(mask_bool[y0:y1, x0:x1].any()):
            boxes.append((y0, y1, x0, x1))
    return boxes


def _pad_tile(arr, tile=TILE, mode='edge'):
    """Porta un ritaglio piu' piccolo del tassello a tile x tile (pad ai bordi)."""
    th, tw = arr.shape[:2]
    if th == tile and tw == tile:
        return np.ascontiguousarray(arr)
    ph, pw = max(0, tile - th), max(0, tile - tw)
    pad_width = [(0, ph), (0, pw)] + ([(0, 0)] if arr.ndim == 3 else [])
    if mode == 'edge' and arr.size:
        return np.ascontiguousarray(np.pad(arr, pad_width, mode='edge'))
    return np.ascontiguousarray(np.pad(arr, pad_width, mode='constant'))


def _cosine_ramp(n):
    """Rampa coseno crescente con estremi in (0, 1): due rampe specchiate sommano a 1."""
    t = np.arange(1, n + 1, dtype=np.float32) / np.float32(n + 1)
    return (0.5 * (1.0 - np.cos(np.pi * t))).astype(np.float32)


def _axis_neighbor_overlaps(starts, tile, length):
    """Sovrapposizione effettiva (prev, next) di ogni tassello con i vicini sull'asse."""
    overlaps = []
    for i, start in enumerate(starts):
        end = min(start + tile, length)
        prev_overlap = 0
        if i > 0:
            prev_end = min(starts[i - 1] + tile, length)
            prev_overlap = max(0, prev_end - start)
        next_overlap = 0
        if i + 1 < len(starts):
            next_overlap = max(0, end - starts[i + 1])
        overlaps.append((prev_overlap, next_overlap))
    return overlaps


def _tile_weight_map(y0, y1, x0, x1, top_overlap=0, bottom_overlap=0, left_overlap=0,
                     right_overlap=0, tile=TILE):
    """Pesi coseno solo sui lati interni con un tassello adiacente nella griglia compatta."""
    th = y1 - y0
    tw = x1 - x0
    w_map = np.ones((th, tw), dtype=np.float32)
    limit = max(0, min(int(tile) // 2, 256))
    if limit <= 0:
        return w_map
    n_top = min(int(top_overlap), limit, th)
    if n_top > 0:
        w_map[:n_top, :] *= _cosine_ramp(n_top)[:, None]
    n_bottom = min(int(bottom_overlap), limit, th)
    if n_bottom > 0:
        w_map[-n_bottom:, :] *= np.flip(_cosine_ramp(n_bottom))[:, None]
    n_left = min(int(left_overlap), limit, tw)
    if n_left > 0:
        w_map[:, :n_left] *= _cosine_ramp(n_left)[None, :]
    n_right = min(int(right_overlap), limit, tw)
    if n_right > 0:
        w_map[:, -n_right:] *= np.flip(_cosine_ramp(n_right))[None, :]
    return w_map


def prepare_region_detail_job(out_u8, src_t, mask_bool, tile=TILE, overlap=OVERLAP,
                              feather_px=0, extra_infer_mask=None):
    """Prepara buffer di lavoro, write_mask/sdxl_mask e tasselli attivi di una regione HD.

    Non invoca l'engine: restituisce un job riusabile per concatenare piu' regioni in un'unica
    chiamata a infer_tiles e ricomporle poi con apply_region_detail_tiles.
    """
    from .mask_ops import distance_transform_outward

    out = np.array(out_u8, copy=True)
    if out.dtype != np.uint8:
        out = np.clip(np.rint(out.astype(np.float32)), 0, 255).astype(np.uint8)
    mask_bool = np.asarray(mask_bool, dtype=bool)
    h, w = out.shape[:2]
    feather_req = int(feather_px or 0)
    cover_px = min(feather_req, HD_FEATHER_COVER_MAX) if feather_req > 0 else 0
    dist_out = distance_transform_outward(mask_bool)
    write_mask = mask_bool if cover_px == 0 else (dist_out <= float(cover_px))
    sdxl_mask = write_mask
    if extra_infer_mask is not None:
        extra = np.asarray(extra_infer_mask, dtype=bool)
        if extra.shape == write_mask.shape:
            sdxl_mask = write_mask | extra

    ys, xs = _compact_axis_starts(write_mask, tile, overlap)
    all_boxes = [(y, min(y + tile, h), x, min(x + tile, w)) for y in ys for x in xs]
    boxes = [b for b in all_boxes if bool(write_mask[b[0]:b[1], b[2]:b[3]].any())]
    stats = {'tiles_total': len(all_boxes), 'tiles_active': len(boxes), 'mask_mean_delta': 0.0}

    src_arr = None
    if src_t is not None:
        candidate = np.asarray(src_t)
        if candidate.shape[:2] == (h, w):
            src_arr = candidate

    tiles = []
    masks = []
    if boxes:
        work = out.copy()
        if src_arr is not None:
            work[~sdxl_mask] = src_arr[~sdxl_mask].astype(out.dtype, copy=False)
        for y0, y1, x0, x1 in boxes:
            tiles.append(_pad_tile(work[y0:y1, x0:x1], tile, mode='edge'))
            tile_mask = np.zeros((tile, tile), dtype=np.uint8)
            tile_mask[:y1 - y0, :x1 - x0] = sdxl_mask[y0:y1, x0:x1].astype(np.uint8) * 255
            masks.append(tile_mask)

    return {
        'out': out, 'src_arr': src_arr, 'h': h, 'w': w,
        'tile': int(tile), 'overlap': int(overlap),
        'feather_req': feather_req, 'cover_px': cover_px,
        'dist_out': dist_out, 'write_mask': write_mask,
        'ys': ys, 'xs': xs, 'boxes': boxes, 'stats': stats,
        'tiles': tiles, 'masks': masks,
    }


def apply_region_detail_tiles(job, results):
    """Ricompona i tasselli restituiti da infer_tiles sulla regione preparata dal job."""
    boxes = job['boxes']
    stats = job['stats']
    out = job['out']
    if not boxes:
        return out, stats
    if results is None or len(results) != len(boxes):
        raise RuntimeError(f'infer_tiles: attesi {len(boxes)} tasselli, ricevuti '
                           f'{0 if results is None else len(results)}')

    h, w = job['h'], job['w']
    tile = job['tile']
    ys, xs = job['ys'], job['xs']
    y_overlaps = dict(zip(ys, _axis_neighbor_overlaps(ys, tile, h)))
    x_overlaps = dict(zip(xs, _axis_neighbor_overlaps(xs, tile, w)))
    acc = np.zeros((h, w, 3), dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)
    for (y0, y1, x0, x1), tile_out in zip(boxes, results):
        th = y1 - y0
        tw = x1 - x0
        arr = np.asarray(tile_out)
        if arr.shape[0] < th or arr.shape[1] < tw:
            arr = np.pad(arr, ((0, max(0, th - arr.shape[0])), (0, max(0, tw - arr.shape[1])), (0, 0)),
                         mode='edge')
        arr = arr[:th, :tw, :3].astype(np.float32, copy=True)
        top_ov, bottom_ov = y_overlaps.get(y0, (0, 0))
        left_ov, right_ov = x_overlaps.get(x0, (0, 0))
        w_map = _tile_weight_map(y0, y1, x0, x1, top_overlap=top_ov, bottom_overlap=bottom_ov,
                                 left_overlap=left_ov, right_overlap=right_ov, tile=tile)
        arr *= w_map[..., None]
        acc[y0:y1, x0:x1] += arr
        wsum[y0:y1, x0:x1] += w_map

    write_mask = job['write_mask']
    refined = write_mask & (wsum > 0.0)
    if bool(refined.any()):
        vals = acc[refined] / np.maximum(wsum[refined], np.float32(0.00000001))[:, None]
        vals_u8 = np.clip(np.rint(vals), 0, 255).astype(np.uint8)
        before = out[refined].astype(np.int16)
        out[refined] = vals_u8
        stats['mask_mean_delta'] = round(float(np.abs(vals_u8.astype(np.int16) - before).mean()), 3)

    src_arr = job['src_arr']
    feather_req = job['feather_req']
    cover_px = job['cover_px']
    dist_out = job['dist_out']
    if src_arr is not None and feather_req > cover_px:
        if cover_px > 0:
            lo = 0.65 * float(cover_px)
            hi = float(cover_px)
            ramp_sel = refined & (dist_out > lo)
            if bool(ramp_sel.any()):
                t = np.clip((dist_out[ramp_sel] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
                alpha = (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)
                dst_vals = out[ramp_sel].astype(np.float32)
                src_vals = src_arr[ramp_sel].astype(np.float32)
                blended = dst_vals * alpha[:, None] + src_vals * (1.0 - alpha[:, None])
                out[ramp_sel] = np.clip(np.rint(blended), 0, 255).astype(out.dtype)
        far = dist_out > float(cover_px)
        if bool(far.any()):
            out[far] = src_arr[far].astype(out.dtype, copy=False)
    return out, stats


def refine_tiles_with_engine(out_u8, src_t, mask_bool, engine, prompt='', strength=0.35, steps=16,
                             guidance=None, seed=0, reporter=None, tile=TILE, overlap=OVERLAP,
                             label='Refining HD details...', feather_px=0, extra_infer_mask=None):
    """Rifinisce i dettagli dentro mask_bool con tasselli 1024 dall'engine (una sessione per gruppo).

    Args:
        out_u8: output upscalato (H, W, 3) uint8.
        src_t: sorgente tone-mappata alla stessa dimensione (o None).
        mask_bool: maschera locale della componente (H, W) bool.
        feather_px: raggio di sfumatura esterna (px) del compositing; write_mask copre fino a
            min(feather_px, HD_FEATHER_COVER_MAX) oltre mask_bool.
        extra_infer_mask: maschera aggiuntiva (es. altri oggetti mascherati nel frame) usata solo
            come maschera SDXL dei tasselli; non genera tasselli extra fuori da write_mask.

    Returns:
        tuple[np.ndarray, dict]: output aggiornato (fuori write_mask intatto) e statistiche.
    """
    job = prepare_region_detail_job(out_u8, src_t, mask_bool, tile=tile, overlap=overlap,
                                    feather_px=feather_px, extra_infer_mask=extra_infer_mask)
    if not job['boxes']:
        return job['out'], job['stats']

    if reporter is not None:
        try:
            reporter.update(phase='finishing', stage='hd_detail', label=label)
        except Exception:
            pass

    detail_opts = {'steps': int(steps), 'strength': float(strength), 'seed': int(seed)}
    if guidance is not None:
        detail_opts['guidance'] = guidance
    results = engine.infer_tiles(job['tiles'], job['masks'], prompt=prompt or '',
                                 engine_options=detail_opts, reporter=reporter)
    return apply_region_detail_tiles(job, results)


def _luma_levels(rgb):
    """Luminanza Rec.709 in livelli 0..255 (float32) senza promuovere l'immagine a 3 canali."""
    arr = np.asarray(rgb)
    lum = arr[..., 0].astype(np.float32) * np.float32(0.2126)
    lum += arr[..., 1].astype(np.float32) * np.float32(0.7152)
    lum += arr[..., 2].astype(np.float32) * np.float32(0.0722)
    return lum


def match_grain(out_u8, src_t, mask_bool, seed=0, radius=GRAIN_BLUR_RADIUS, corona_px=GRAIN_CORONA_PX,
                max_levels=GRAIN_MAX_LEVELS, feather_px=0, exclude_mask=None, precomputed_dist_out=None):
    """Adatta la grana interna alla grana esterna della sorgente (rumore passa-alto deterministico).

    Estrae l'alta frequenza della luminanza (luminanza - box blur) dentro la maschera in
    out_u8 e in una corona esterna alla maschera in src_t (escludendo exclude_mask); se la
    deviazione standard interna e' inferiore, somma un rumore monocromatico passa-alto
    deterministico scalato sulla differenza residua, con clamp a `max_levels` livelli sRGB.
    Con feather_px > 0 il delta e' pesato dalla sfumatura esterna (build_outward_alpha);
    con feather_px == 0 resta binario dentro mask_bool.

    Returns:
        tuple[np.ndarray, dict]: immagine aggiornata e statistiche.
    """
    from .edge_band import box_blur
    from .mask_ops import build_outward_alpha, distance_transform_outward

    out = np.asarray(out_u8)
    stats = {'std_in': 0.0, 'std_out': 0.0, 'applied_std': 0.0}
    if src_t is None:
        return out, stats
    mask_bool = np.asarray(mask_bool, dtype=bool)
    src_arr = np.asarray(src_t)
    if src_arr.shape[:2] != out.shape[:2] or not bool(mask_bool.any()) or bool(mask_bool.all()):
        return out, stats
    dist_out = None
    if precomputed_dist_out is not None:
        cand = np.asarray(precomputed_dist_out)
        if cand.ndim == 2 and cand.shape == mask_bool.shape:
            dist_out = cand
    if dist_out is None:
        dist_out = distance_transform_outward(mask_bool)
    corona = (~mask_bool) & (dist_out > 0.0) & (dist_out <= float(corona_px))
    if exclude_mask is not None:
        exclude_arr = np.asarray(exclude_mask, dtype=bool)
        if exclude_arr.shape == mask_bool.shape:
            corona &= ~exclude_arr
    if not bool(corona.any()):
        return out, stats

    lum_out = _luma_levels(out)
    hp_out = lum_out - box_blur(lum_out, radius)
    del lum_out
    std_in = float(np.std(hp_out[mask_bool]))
    del hp_out
    lum_src = _luma_levels(src_arr)
    hp_src = lum_src - box_blur(lum_src, radius)
    del lum_src
    std_out = float(np.std(hp_src[corona]))
    del hp_src
    stats['std_in'] = round(std_in, 4)
    stats['std_out'] = round(std_out, 4)
    if not np.isfinite(std_in) or not np.isfinite(std_out) or std_out <= std_in + 1e-6:
        return out, stats

    deficit = float(np.sqrt(max(std_out * std_out - std_in * std_in, 0.0)))
    grain_alpha = build_outward_alpha(mask_bool.astype(np.uint8) * 255, int(feather_px or 0),
                                      precomputed_dist_out=dist_out)
    active = grain_alpha > 0.0
    if not bool(active.any()):
        return out, stats
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    noise = rng.standard_normal(mask_bool.shape).astype(np.float32)
    hp_noise = noise - box_blur(noise, radius)
    del noise
    vals = hp_noise[active]
    del hp_noise
    n_std = float(np.std(vals))
    if not np.isfinite(n_std) or n_std <= 1e-8:
        return out, stats
    delta = np.clip((vals - float(np.mean(vals))) / n_std * deficit,
                    -float(max_levels), float(max_levels)) * grain_alpha[active]
    out_copy = np.array(out, copy=True)
    cur = out_copy[active].astype(np.float32)
    out_copy[active] = np.clip(np.rint(cur + delta[:, None]), 0, 255).astype(out_copy.dtype)
    stats['applied_std'] = round(deficit, 4)
    return out_copy, stats
