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

_TREE_DESC = 'mask_ops: distance transform (cv2), dilatazione e alpha feather esterna; componenti connesse in puro NumPy.'
import cv2
import numpy as np


def distance_transform_outward(mask_bool: np.ndarray) -> np.ndarray:
    """Calcola la distanza euclidea (L2, cv2) verso l'esterno della maschera.

    Restituisce un array float32 con 0.0 dentro mask_bool e distanza in pixel fuori.
    cv2 è una dipendenza dichiarata del runtime isolato ExaCoreAi (service_config.json).
    """
    mask_bool = np.asarray(mask_bool, dtype=bool)
    if mask_bool.ndim == 3:
        mask_bool = mask_bool[..., 0]
    if not np.any(mask_bool):
        return np.full(mask_bool.shape, np.inf, dtype=np.float32)
    if np.all(mask_bool):
        return np.zeros(mask_bool.shape, dtype=np.float32)

    return cv2.distanceTransform((~mask_bool).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)




def dilate_mask_u8(mask_u8: np.ndarray, radius_px: int) -> np.ndarray:
    """Dilata una maschera binaria uint8 di radius_px pixel usando la distance transform."""
    arr = np.asarray(mask_u8)
    if arr.ndim == 3:
        arr = arr[..., 0]
    mask_bool = arr > 127
    if radius_px <= 0 or not np.any(mask_bool):
        return mask_bool.astype(np.uint8) * 255
    dist = distance_transform_outward(mask_bool)
    return (dist <= float(radius_px)).astype(np.uint8) * 255


def build_outward_alpha(mask_u8: np.ndarray, feather_px: int, precomputed_dist_out=None) -> np.ndarray:
    """Costruisce una mappa alpha float32 [0, 1]: 1.0 dentro la maschera, sfumatura coseno solo fuori.

    Con feather_px > 0: alpha = 1.0 dentro mask_bool (>127); fuori rampa coseno
    0.5*(1+cos(pi*min(dist/feather_px, 1))) con 0.0 oltre feather_px. Con feather_px <= 0:
    bordo binario 0/1. `precomputed_dist_out` (stessa forma 2D della maschera) riusa la
    distance transform gia' calcolata dal chiamante senza ricalcolarla.
    """
    arr = np.asarray(mask_u8)
    if arr.ndim == 3:
        arr = arr[..., 0]
    mask_bool = arr > 127
    if not feather_px or feather_px <= 0:
        return mask_bool.astype(np.float32)
    dist_out = None
    if precomputed_dist_out is not None:
        cand = np.asarray(precomputed_dist_out)
        if cand.ndim == 2 and cand.shape == mask_bool.shape:
            dist_out = cand
    if dist_out is None:
        dist_out = distance_transform_outward(mask_bool)   # 0 dentro, >0 fuori
    t_out = np.clip(dist_out / float(feather_px), 0.0, 1.0)
    alpha_out = (0.5 * (1.0 + np.cos(np.pi * t_out))).astype(np.float32)
    alpha = np.where(mask_bool, np.float32(1.0), alpha_out).astype(np.float32)
    alpha[~mask_bool & (dist_out >= float(feather_px))] = 0.0
    return alpha


def split_mask_components(mask_u8):
    """Etichetta le componenti connesse 4 di una maschera (RLE per riga + union-find).

    Puro NumPy/Python (nessuna dipendenza cv2/scipy): opera su run-length per riga, non
    su singoli pixel — veloce anche su maschere 8K. La connessità è 4 (orthogonale):
    due blob che si toccano solo in diagonale restano componenti distinte.

    Split puro: nessuna fusione per vicinanza e nessun tetto al numero di componenti.
    Tracci N lassi -> ottieni N componenti, ognuna con il proprio crop.

    Args:
        mask_u8: maschera HxW (o HxWx1); foreground = pixel > 0.

    Returns:
        list di dict {'bbox': (y0, y1, x0, x1) end-exclusive, 'runs': ((y, x0, x1), ...)}
        con runs ordinati per (y, x0); le componenti sono ordinate per area decrescente
        (tie-break top-left): ordering deterministico a parità di input.
    """
    arr = np.asarray(mask_u8)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2 or arr.size == 0:
        return []
    mask = arr > 0
    if not bool(mask.any()):
        return []
    h, w = mask.shape

    # Run-length per riga + union-find sui run verticalmente adiacenti
    parent = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    row_runs = []  # per riga: lista di (run_id, x0, x1) con x1 end-exclusive
    for y in range(h):
        idx = np.flatnonzero(mask[y])
        runs = []
        if idx.size:
            breaks = np.flatnonzero(np.diff(idx) > 1)
            starts = np.concatenate(([0], breaks + 1))
            ends = np.concatenate((breaks + 1, [idx.size]))
            for s, e in zip(starts, ends):
                runs.append((len(parent), int(idx[s]), int(idx[e - 1]) + 1))
                parent.append(len(parent))
        row_runs.append(runs)

    # Unione dei run verticalmente adiacenti (two-pointer su due righe consecutive)
    for y in range(h - 1):
        upper, lower = row_runs[y], row_runs[y + 1]
        i = j = 0
        while i < len(upper) and j < len(lower):
            _, au0, au1 = upper[i]
            _, bu0, bu1 = lower[j]
            if au1 <= bu0:
                i += 1
            elif bu1 <= au0:
                j += 1
            else:
                union(upper[i][0], lower[j][0])
                if au1 <= bu1:
                    i += 1
                else:
                    j += 1

    # Raggruppa i run per radice -> componenti
    groups = {}
    for y in range(h):
        for run_id, x0, x1 in row_runs[y]:
            groups.setdefault(find(run_id), []).append((y, x0, x1))

    components = []
    for runs in groups.values():
        runs = tuple(sorted(runs))
        ys = [r[0] for r in runs]
        bbox = (min(ys), max(ys) + 1,
                min(r[1] for r in runs), max(r[2] for r in runs))
        components.append({'bbox': bbox, 'runs': runs})

    # Ordine deterministico: area decrescente, tie-break top-left
    components.sort(key=lambda c: (-(c['bbox'][1] - c['bbox'][0]) * (c['bbox'][3] - c['bbox'][2]),
                                   c['bbox'][0], c['bbox'][2]))
    return components


def component_crop_mask(component, y0, y1, x0, x1):
    """Riempie la finestra (y0, y1, x0, x1) con SOLO i run della componente (uint8 0/255).

    Garantisce che ogni crop contenga la sola componente che lo genera: eventuali pixel
    di altre componenti dentro la finestra (pad oversized) sono esclusi.
    """
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    for ry, rx0, rx1 in component['runs']:
        if ry < y0 or ry >= y1:
            continue
        cx0 = max(rx0, x0) - x0
        cx1 = min(rx1, x1) - x0
        if cx1 > cx0:
            out[ry - y0, cx0:cx1] = 255
    return out


def _component_sort_key(component):
    y0, y1, x0, x1 = component['bbox']
    return (-(y1 - y0) * (x1 - x0), y0, x0)


def _bbox_gap(bbox_a, bbox_b, width, wrap_x):
    """Distanza euclidea fra due bbox (y0, y1, x0, x1); con wrap_x il gap X e' circolare."""
    ay0, ay1, ax0, ax1 = bbox_a
    by0, by1, bx0, bx1 = bbox_b
    dy = max(0, max(ay0, by0) - min(ay1, by1))
    if wrap_x:
        dx = min(max(0, max(ax0, bx0 + shift) - min(ax1, bx1 + shift))
                 for shift in (-width, 0, width))
    else:
        dx = max(0, max(ax0, bx0) - min(ax1, bx1))
    return float(np.hypot(dx, dy))


def _bbox_contains(outer, inner, width, wrap_x, margin):
    """True se `inner` sta dentro `outer` espanso di `margin` (su X circolare con wrap_x)."""
    oy0, oy1, ox0, ox1 = outer
    iy0, iy1, ix0, ix1 = inner
    if iy0 < oy0 - margin or iy1 > oy1 + margin:
        return False
    shifts = (-width, 0, width) if wrap_x else (0,)
    for shift in shifts:
        if ix0 + shift >= ox0 - margin and ix1 + shift <= ox1 + margin:
            return True
    return False


def _merge_two_components(comp_a, comp_b):
    """Unione di due componenti: bbox contenitore e run ordinati (stessi pixel, nessuna perdita)."""
    ay0, ay1, ax0, ax1 = comp_a['bbox']
    by0, by1, bx0, bx1 = comp_b['bbox']
    runs = tuple(sorted(tuple(r) for r in tuple(comp_a['runs']) + tuple(comp_b['runs'])))
    return {'bbox': (min(ay0, by0), max(ay1, by1), min(ax0, bx0), max(ax1, bx1)),
            'runs': runs}


def merge_nearby_components(components, width, wrap_x=False, threshold=0):
    """Raggruppa componenti vicine (Opzione C): distanza fra bbox <= threshold + isole assorbite.

    Funzione separata da `split_mask_components` (che resta lo split puro 4-connesso):
    l'orchestratore la chiama solo dentro `prepare_local_inpainting`. Il raggruppamento evita
    che maschere di fatto contigue (nastro + isole sui pali) diventino N regioni separate,
    ciascuna con un proprio crop/inferenza.

    Args:
        components (list): output di `split_mask_components` (dict con 'bbox' e 'runs').
        width (int): larghezza immagine (per la distanza circolare su X quando wrap_x).
        wrap_x (bool): True = la distanza/containment su X considera la giunzione 0/360.
        threshold (int): soglia in pixel (gap massimo fra bbox per fondere; margine di
            espansione della bbox per assorbire le piccole isole).

    Returns:
        list: componenti raggruppate (stesso formato di `split_mask_components`, ordinate
        per area decrescente, tie-break top-left).
    """
    if not components:
        return []
    margin = float(max(0, int(threshold or 0)))
    comps = [{'bbox': tuple(c['bbox']), 'runs': tuple(tuple(r) for r in c['runs'])}
             for c in components]
    comps.sort(key=_component_sort_key)

    # 1) fusione per distanza fra bbox (single linkage con bbox in crescita)
    merged = True
    while merged and len(comps) > 1:
        merged = False
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                if _bbox_gap(comps[i]['bbox'], comps[j]['bbox'], width, wrap_x) <= margin:
                    comps[i] = _merge_two_components(comps[i], comps[j])
                    del comps[j]
                    comps.sort(key=_component_sort_key)
                    merged = True
                    break
            if merged:
                break

    # 2) assorbimento delle piccole isole contenute nella bbox espansa di una componente maggiore
    absorbed = True
    while absorbed and len(comps) > 1:
        absorbed = False
        for i in range(1, len(comps)):
            for j in range(i):
                if _bbox_contains(comps[j]['bbox'], comps[i]['bbox'], width, wrap_x, margin):
                    comps[j] = _merge_two_components(comps[j], comps[i])
                    del comps[i]
                    comps.sort(key=_component_sort_key)
                    absorbed = True
                    break
            if absorbed:
                break
    comps.sort(key=_component_sort_key)
    return comps
