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

_TREE_DESC = "edge_band: correzione colore perimetrale con interpolazione armonica dell'errore (gate luma/tinta, clamp 32, decadimento continuo su tutta la maschera)."

"""Correzione colore di bordo con interpolazione armonica (Laplace) dell'errore.

Opera in spazio sRGB uint8 sul crop di lavoro PRIMA di ToneMapper.inverse:
- target = low-freq della sorgente calcolato SOLO fuori maschera (known = ~mask);
- low_out = low-freq dell'output calcolato SOLO dentro maschera (mask_f = mask);
- anello interno di bordo (dove entrambi i lati sono affidabili) -> errore delta_b;
- gate morbido luma/tinta solo per bloccare mismatch semantici estremi;
- l'errore clampato viene fissato come Dirichlet sull'anello e interpolato su una griglia
  ridotta (<=192 px, piramide 48->96->192) risolvendo l'equazione di Laplace, con zero
  Dirichlet oltre la fascia esterna (radius). Il campo risultante e' continuo su tutta la
  maschera (nessun taglio a 16 px) e sfuma dolcemente nella fascia di feather.
"""

import cv2
import numpy as np

from .mask_ops import distance_transform_outward


def luma(rgb):
    """Luminanza Rec.709 su array (..., 3)."""
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def box_blur(arr, radius):
    """Box blur separabile con bordi in replica (equivalente a t14_run_8k.box_blur, via cv2)."""
    out = np.ascontiguousarray(arr, dtype=np.float32)
    k = 2 * int(radius) + 1
    return cv2.blur(out, (k, k), borderType=cv2.BORDER_REPLICATE).astype(np.float32)


def _resize(arr, size_wh, interp):
    return cv2.resize(arr, size_wh, interpolation=interp)


def _solve_harmonic(err_b_ring, ring_f, mask_f, outside_band_f, max_side=192, levels=(48, 96, 192),
                    iters=60, omega=1.5):
    """Risolve Laplace su griglia ridotta con Dirichlet su ring (err_b) e zero oltre la fascia."""
    h, w = ring_f.shape
    maxdim = max(h, w)
    field = None
    for level in levels:
        side = int(min(level, max_side))
        if side > maxdim:
            side = maxdim
        gh = max(1, int(round(h * side / float(maxdim))))
        gw = max(1, int(round(w * side / float(maxdim))))
        size_wh = (gw, gh)
        mask_d = _resize(mask_f, size_wh, cv2.INTER_AREA) > 0.5
        ring_cov = _resize(ring_f, size_wh, cv2.INTER_AREA)
        ring_d = ring_cov > 0.05
        band_d = _resize(outside_band_f, size_wh, cv2.INTER_AREA) > 0.02
        domain_d = mask_d | band_d
        unknown_d = domain_d & ~ring_d
        err_sum = _resize(err_b_ring, size_wh, cv2.INTER_AREA)
        fixed_vals = err_sum / np.maximum(ring_cov, 1e-4)[..., None]
        if field is None:
            cur = np.zeros((gh, gw, err_b_ring.shape[2]), dtype=np.float32)
        else:
            cur = _resize(field, size_wh, cv2.INTER_LINEAR).astype(np.float32)
        cur[~domain_d] = 0.0
        cur[ring_d] = fixed_vals[ring_d]
        yy, xx = np.meshgrid(np.arange(gh), np.arange(gw), indexing='ij')
        parity = ((yy + xx) % 2).astype(np.uint8)
        ch = err_b_ring.shape[2]
        par_w = [((unknown_d & (parity == k)).astype(np.float32))[..., None]
                 for k in (0, 1)]
        ring_w = ring_d.astype(np.float32)[..., None]
        domain_w = domain_d.astype(np.float32)[..., None]
        fixed_masked = fixed_vals * ring_w
        buf = np.zeros((gh + 2, gw + 2, ch), dtype=np.float32)
        inner = buf[1:-1, 1:-1]
        for _ in range(iters):
            inner[:] = cur
            buf[0, 1:-1] = cur[0]
            buf[-1, 1:-1] = cur[-1]
            buf[1:-1, 0] = cur[:, 0]
            buf[1:-1, -1] = cur[:, -1]
            for aw in par_w:
                avg = 0.25 * (buf[:-2, 1:-1] + buf[2:, 1:-1] +
                              buf[1:-1, :-2] + buf[1:-1, 2:])
                cur[:] = cur + aw * (omega * (avg - cur))
                inner[:] = cur
                buf[0, 1:-1] = cur[0]
                buf[-1, 1:-1] = cur[-1]
                buf[1:-1, 0] = cur[:, 0]
                buf[1:-1, -1] = cur[:, -1]
            cur[:] = cur * (1.0 - ring_w) + fixed_masked
            cur *= domain_w
        field = cur
    if field is None:
        return np.zeros((h, w, err_b_ring.shape[2]), dtype=np.float32)
    return _resize(field, (w, h), cv2.INTER_LINEAR).astype(np.float32)


def apply_edge_band(out_t_u8, src_u8, mask, radius=64, clamp=32.0, luma_tol=45.0, tint_tol=25.0,
                    est_blur=16, agg_blur=9):
    """Correzione colore perimetrale con errore interpolato armonicamente su tutta la maschera.

    Args:
        out_t_u8: output di modello al target (H, W, 3) uint8.
        src_u8: sorgente tone-mappata allo stesso target (H, W, 3) uint8.
        mask: maschera booleana (H, W), True = area rigenerata.
        radius: estensione della fascia esterna (px) dove il campo armonico decade a zero.
        clamp: tetto massimo dell'errore sul bordo per canale in livelli sRGB (default 32).
        luma_tol: tolleranza luminanza (default 45; gate a zero a 2*luma_tol).
        tint_tol: tolleranza cromaticita' normalizzata in livelli 0..255 (default 25; zero a 2*tint_tol).
        est_blur: raggio box base per target/low_out (scalato con la risoluzione del crop).
        agg_blur: mantenuto per compatibilita' della firma.

    Returns:
        tuple[np.ndarray, dict]: immagine corretta uint8 e statistiche diagnostiche.
    """
    out_f = np.asarray(out_t_u8).astype(np.float32)
    src_f = np.asarray(src_u8).astype(np.float32)
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim == 3:
        mask = mask[..., 0]
    h, w = mask.shape
    stats_empty = {
        'radius': radius, 'clamp': clamp, 'luma_tol': luma_tol, 'tint_tol': tint_tol,
        'offset_absmax_levels': 0.0, 'gate_frac_boundary': 0.0,
    }
    if not bool(mask.any()) or bool(mask.all()):
        return np.clip(np.rint(out_f), 0, 255).astype(np.uint8), stats_empty

    res_scale = max(1.0, max(h, w) / 1024.0)
    r_est = max(8, int(round(est_blur * res_scale)))
    mask_f = mask.astype(np.float32)
    known = (~mask).astype(np.float32)
    num = box_blur(src_f * known[..., None], r_est)
    den = box_blur(known, r_est)
    num2 = box_blur(out_f * mask_f[..., None], r_est)
    den2 = box_blur(mask_f, r_est)

    dist_in = distance_transform_outward(~mask)
    ring_width = max(4.0, 4.0 * res_scale)
    ring = mask & (dist_in <= ring_width)
    if not bool(ring.any()):
        return np.clip(np.rint(out_f), 0, 255).astype(np.uint8), stats_empty

    target_r = num[ring] / np.maximum(den[ring][:, None], 1e-4)
    low_r = num2[ring] / np.maximum(den2[ring][:, None], 1e-4)
    del num, den, num2, den2
    delta_b = target_r - low_r
    lt = luma(np.clip(target_r, 0, 255) / 255.0) * 255.0
    lo = luma(np.clip(low_r, 0, 255) / 255.0) * 255.0
    w_l = np.clip(1.0 - (np.abs(lt - lo) - luma_tol) / max(1.0, luma_tol), 0.0, 1.0)
    ts = np.maximum(np.clip(target_r, 0, 255).sum(axis=1, keepdims=True), 1.0)
    os_ = np.maximum(np.clip(low_r, 0, 255).sum(axis=1, keepdims=True), 1.0)
    ct = np.clip(target_r, 0, 255) / ts
    co = np.clip(low_r, 0, 255) / os_
    dt = np.abs(ct - co).max(axis=1) * 255.0
    w_t = np.clip(1.0 - (dt - tint_tol) / max(1.0, tint_tol), 0.0, 1.0)
    w_b = (w_l * w_t).astype(np.float32)
    err_b_ring = np.zeros((h, w, 3), dtype=np.float32)
    err_b_ring[ring] = np.clip(delta_b, -clamp, clamp) * w_b[:, None]
    ring_f = ring.astype(np.float32)

    dist_out = distance_transform_outward(mask)
    band_radius = max(1.0, float(radius))
    outside_band = (~mask) & (dist_out <= band_radius)
    outside_band_f = outside_band.astype(np.float32)

    err_field = _solve_harmonic(err_b_ring, ring_f, mask_f, outside_band_f)
    apply_mask = mask | outside_band
    err_field = np.where(apply_mask[..., None], err_field, 0.0).astype(np.float32)
    corr = out_f + err_field
    stats = {
        'radius': radius, 'clamp': clamp, 'luma_tol': luma_tol, 'tint_tol': tint_tol,
        'offset_absmax_levels': round(float(np.abs(err_field).max()), 2),
        'gate_frac_boundary': round(float(w_b.mean()), 3),
    }
    return np.clip(np.rint(corr), 0, 255).astype(np.uint8), stats
