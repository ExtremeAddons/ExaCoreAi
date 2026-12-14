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

_TREE_DESC = 'mask_ops: distance transform, dilatazione e alpha feather esterna in puro NumPy (zero dipendenze cv2/scipy).'
import numpy as np


def distance_transform_outward(mask_bool: np.ndarray) -> np.ndarray:
    """Calcola la distanza euclidea approssimata (Chamfer 1 / sqrt(2)) verso l'esterno della maschera.

    Restituisce un array float32 con 0.0 dentro mask_bool e distanza in pixel fuori.
    Usa cv2 o scipy se disponibili, altrimenti fallback Chamfer vettorizzato in puro NumPy
    (continuo e privo di scalini).
    """
    mask_bool = np.asarray(mask_bool, dtype=bool)
    if mask_bool.ndim == 3:
        mask_bool = mask_bool[..., 0]
    if not np.any(mask_bool):
        return np.full(mask_bool.shape, np.inf, dtype=np.float32)
    if np.all(mask_bool):
        return np.zeros(mask_bool.shape, dtype=np.float32)

    try:
        import cv2
        return cv2.distanceTransform((~mask_bool).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    except ImportError:
        pass
    try:
        import scipy.ndimage as ndi
        return ndi.distance_transform_edt(~mask_bool).astype(np.float32)
    except ImportError:
        pass

    h, w = mask_bool.shape
    inf_val = float(h + w)
    dist = np.where(mask_bool, 0.0, inf_val).astype(np.float32)
    diag = np.float32(1.41421356)
    one = np.float32(1.0)

    # Passata 1: alto -> basso (verticale + diagonali)
    for y in range(1, h):
        prev = dist[y - 1]
        cur = dist[y]
        np.minimum(cur, prev + one, out=cur)
        if w > 1:
            np.minimum(cur[1:], prev[:-1] + diag, out=cur[1:])
            np.minimum(cur[:-1], prev[1:] + diag, out=cur[:-1])

    # Passata 2: basso -> alto (verticale + diagonali)
    for y in range(h - 2, -1, -1):
        nxt = dist[y + 1]
        cur = dist[y]
        np.minimum(cur, nxt + one, out=cur)
        if w > 1:
            np.minimum(cur[1:], nxt[:-1] + diag, out=cur[1:])
            np.minimum(cur[:-1], nxt[1:] + diag, out=cur[:-1])

    # Passata 3 & 4: sinistra -> destra e destra -> sinistra su vista trasposta contigua
    dist_t = np.ascontiguousarray(dist.T)
    for x in range(1, w):
        prev = dist_t[x - 1]
        cur = dist_t[x]
        np.minimum(cur, prev + one, out=cur)
        if h > 1:
            np.minimum(cur[1:], prev[:-1] + diag, out=cur[1:])
            np.minimum(cur[:-1], prev[1:] + diag, out=cur[:-1])
    for x in range(w - 2, -1, -1):
        nxt = dist_t[x + 1]
        cur = dist_t[x]
        np.minimum(cur, nxt + one, out=cur)
        if h > 1:
            np.minimum(cur[1:], nxt[:-1] + diag, out=cur[1:])
            np.minimum(cur[:-1], nxt[1:] + diag, out=cur[:-1])

    return np.ascontiguousarray(dist_t.T)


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


def build_outward_alpha(mask_u8: np.ndarray, feather_px: int) -> np.ndarray:
    """Costruisce una mappa alpha float32 [0, 1]: 1.0 dentro la maschera, sfumatura coseno continua fuori."""
    arr = np.asarray(mask_u8)
    if arr.ndim == 3:
        arr = arr[..., 0]
    mask_bool = arr > 127
    if not feather_px or feather_px <= 0:
        return mask_bool.astype(np.float32)
    dist = distance_transform_outward(mask_bool)
    t = np.clip(dist / float(feather_px), 0.0, 1.0)
    alpha = (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)
    alpha[mask_bool] = 1.0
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
