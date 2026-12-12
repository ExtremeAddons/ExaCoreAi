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
