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

_TREE_DESC = ('sam2_geometry: preprocessing HDR->sRGB e vettorizzazione pulita delle maschere SAM 2.1 '
              '(tone map logaritmico, marching squares subpixel, RDP adattivo su anello chiuso). '
              'Zero bpy, zero cv2/scipy: solo numpy, math e PIL.')

import math

import numpy as np

# Funzioni di maschera condivise (zero duplicazione del flood fill):
from image_pipeline.mask_ops import dilate_mask_u8, split_mask_components

# Soglia logit leggermente inclusiva (probabilita' ~0.41 invece di 0.50) per
# catturare bordi morbidi e ombre: il contorno avvolge l'oggetto senza tagliarlo dentro.
LOGIT_THRESHOLD = -0.35
PROB_LEVEL = 1.0 / (1.0 + math.exp(-LOGIT_THRESHOLD))


def prepare_sam2_rgb_u8(image_arr):
    """Converte un'immagine LDR/HDR in RGB uint8 pronto per l'encoder SAM.

    * uint8: restituisce l'array RGB contiguo invariato.
    * float32 LDR (picco <= 1.0): conversione lineare verso sRGB standard.
    * float32 HDR (picco > 1.0): sanitizza NaN/Inf, taglia i negativi a 0.0,
      calcola la luminanza Rec.709 e la sua mediana sui pixel positivi,
      applica il tone mapping Reinhard con esposizione automatica
      (exposure = clip(0.22 / med, 0.1, 16.0)) e converte con la curva
      lineare standard verso sRGB prima dello scaling a uint8.
    """
    arr = np.asarray(image_arr)
    if arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[..., :3]
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr, dtype=np.uint8)

    f = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(f, 0.0, None, out=f)
    if f.size == 0:
        return np.zeros(f.shape, dtype=np.uint8)
    peak = float(f.max())
    if peak <= 1.0:
        # Conversione lineare -> sRGB prima dello scaling a 8 bit.
        srgb = np.where(f < 0.0031308, f * 12.92, 1.055 * np.power(f, 1.0 / 2.4) - 0.055)
        return (np.clip(srgb * 255.0, 0.0, 255.0)).astype(np.uint8)

    # --- Percorso HDR: Reinhard + sRGB pulito ---
    r = f[..., 0]
    g = f[..., 1]
    b = f[..., 2]
    Y = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)
    pos = Y > 1e-4
    if not bool(pos.any()):
        return np.zeros(f.shape, dtype=np.uint8)

    med = float(np.median(Y[pos]))
    exposure = min(max(0.22 / max(med, 1e-4), 0.1), 16.0)
    scaled = f * exposure
    mapped = scaled / (1.0 + scaled)

    srgb = np.where(mapped < 0.0031308, 12.92 * mapped,
                    1.055 * np.power(np.maximum(mapped, 0.0), 1.0 / 2.4) - 0.055)
    return (np.clip(srgb * 255.0, 0.0, 255.0)).astype(np.uint8)


def preprocess_encoder_input(rgb_u8, target_size=1024):
    """Ridimensiona a target_size x target_size (bilineare PIL), normalizza ImageNet, NCHW."""
    from PIL import Image

    rgb = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    img = Image.fromarray(rgb, 'RGB').resize((target_size, target_size), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...])


def _rebuild_component_mask(component, h, w):
    """Ricostruisce la maschera binaria uint8 (0/255) della sola componente data."""
    out = np.zeros((h, w), dtype=np.uint8)
    for (ry, x0, x1) in component['runs']:
        if 0 <= ry < h:
            cx0 = max(int(x0), 0)
            cx1 = min(int(x1), w)
            if cx1 > cx0:
                out[ry, cx0:cx1] = 255
    return out


def _close_micro_holes(mask_u8, max_hole_frac=0.002):
    """Chiude le cavità interne che non toccano il bordo con area < max_hole_frac della griglia."""
    h, w = mask_u8.shape
    inv = (mask_u8 == 0)
    if not bool(inv.any()):
        return mask_u8
    total = float(h * w)
    for hole in split_mask_components((inv.astype(np.uint8)) * 255):
        by0, by1, bx0, bx1 = hole['bbox']
        touches_border = (by0 == 0) or (bx0 == 0) or (by1 >= h) or (bx1 >= w)
        if touches_border:
            continue
        area = float(sum(x1 - x0 for (_, x0, x1) in hole['runs']))
        if area < max_hole_frac * total:
            for (ry, x0, x1) in hole['runs']:
                mask_u8[ry, int(x0):int(x1)] = 255
    return mask_u8


def extract_clicked_components(mask_bool, points_xy, dilate_px=0):
    """Unisce le componenti connesse 4-adiacenti toccate dai punti positivi.

    * `points_xy`: lista di `(x, y)` in pixel; i punti negativi (fuori dalla
      maschera) servono solo per escludere la componente che li contiene e come
      centro del fallback.
    * Se un punto positivo cade su un pixel positivo: unione delle componenti
      che contengono tutti i punti positivi.
    * Se il punto è di poco fuori (entro raggio 5 px): componente del pixel
      positivo più vicino.
    * Altrimenti: componente più vicina al primo punto (distanza punto-bbox).
    Chiude i micro fori interni (< 0.2% della griglia); dilata solo se
    `dilate_px > 0`.
    """
    mask = np.asarray(mask_bool, dtype=bool)
    if mask.ndim == 3:
        mask = mask[..., 0]
    h, w = mask.shape
    components = split_mask_components(mask.astype(np.uint8) * 255)
    if not components:
        return np.zeros((h, w), dtype=bool)

    pts = [(int(round(float(x))), int(round(float(y)))) for (x, y) in points_xy]
    if not pts:
        return np.zeros((h, w), dtype=bool)

    def contains(comp, x, y):
        # I run sono end-exclusive (x0 <= px < x1).
        for (ry, x0, x1) in comp['runs']:
            if ry == y and int(x0) <= x < int(x1):
                return True
        return False

    def point_bbox_dist(comp, cx, cy):
        by0, by1, bx0, bx1 = comp['bbox']
        dx = max(bx0 - cx, 0.0, cx - bx1)
        dy = max(by0 - cy, 0.0, cy - by1)
        return math.hypot(dx, dy)

    chosen = None
    touched = [comp for comp in components if any(contains(comp, x, y) for (x, y) in pts)]
    if len(touched) > 1:
        # Unione di tutte le componenti toccate dai punti positivi.
        merged = np.zeros((h, w), dtype=np.uint8)
        for comp in touched:
            merged |= _rebuild_component_mask(comp, h, w)
        merged = _close_micro_holes(merged, max_hole_frac=0.002)
        if dilate_px and int(dilate_px) > 0:
            merged = dilate_mask_u8(merged, int(dilate_px))
        return merged > 0
    elif touched:
        chosen = touched[0]
    else:
        # Fallback 1: pixel positivo più vicino entro raggio 5 px dal primo punto.
        cx, cy = pts[0]
        radius_sq = 25.0
        ys, xs = np.nonzero(mask)
        if xs.size:
            d2 = (xs.astype(np.float64) - cx) ** 2 + (ys.astype(np.float64) - cy) ** 2
            order = np.argsort(d2, kind='stable')
            for k in order[:128]:
                if d2[k] > radius_sq:
                    break
                x, y = int(xs[k]), int(ys[k])
                for comp in components:
                    if contains(comp, x, y):
                        chosen = comp
                        break
                if chosen is not None:
                    break
        # Fallback 2: componente più vicina al primo punto (distanza bbox,
        # poi distanza dal centroide per tie-break deterministico).
        if chosen is None:
            def centroid_dist(comp):
                total = sum(x1 - x0 for (_, x0, x1) in comp['runs'])
                if total <= 0:
                    return float('inf')
                mx = sum(0.5 * (x0 + x1) * (x1 - x0) for (_, x0, x1) in comp['runs']) / total
                my = sum((ry + 0.5) * (x1 - x0) for (ry, x0, x1) in comp['runs']) / total
                return math.hypot(mx - cx, my - cy)
            chosen = min(components, key=lambda comp: (point_bbox_dist(comp, cx, cy), centroid_dist(comp)))

    out = _rebuild_component_mask(chosen, h, w)
    out = _close_micro_holes(out, max_hole_frac=0.002)
    if dilate_px and int(dilate_px) > 0:
        out = dilate_mask_u8(out, int(dilate_px))
    return out > 0


def extract_clicked_component(mask_bool, click_x, click_y, dilate_px=2):
    """Isola la componente connessa cliccata (wrapper per un singolo punto).

    Chiude i micro fori interni (< 0.2% della griglia) e applica un margine bonus
    di sicurezza (dilate_mask_u8, raggio default 2 px su griglia 256 x 256).
    """
    return extract_clicked_components(mask_bool, [(click_x, click_y)], dilate_px=dilate_px)


def _marching_squares_loops(field, level=0.5):
    """Marching Squares su griglia scalare: restituisce liste di polilinee chiuse (subpixel).

    Le celle sella (casi 5 e 10) sono risolte con il valore centrale (media dei 4 angoli).
    Le intersezioni con gli spigoli sono interpolate linearmente sul campo, quindi le
    coordinate sono subpixel senza scalettature. `level` e' la soglia del campo
    (default 0.5; un livello piu' basso allarga il contorno verso l'esterno).
    """
    threshold = float(level)
    rows, cols = field.shape
    segs = []

    def edge_point(ax1, ay1, f1, ax2, ay2, f2):
        df = f2 - f1
        if abs(df) < 1e-9:
            t = 0.5
        else:
            t = (threshold - f1) / df
        t = min(max(t, 0.0), 1.0)
        return (ax1 + (ax2 - ax1) * t, ay1 + (ay2 - ay1) * t)

    for i in range(rows - 1):
        for j in range(cols - 1):
            tl = field[i, j]
            tr = field[i, j + 1]
            br = field[i + 1, j + 1]
            bl = field[i + 1, j]
            case = 0
            if tl >= threshold:
                case |= 1
            if tr >= threshold:
                case |= 2
            if br >= threshold:
                case |= 4
            if bl >= threshold:
                case |= 8
            if case == 0 or case == 15:
                continue
            top = (lambda: edge_point(j, i, tl, j + 1, i, tr))
            right = (lambda: edge_point(j + 1, i, tr, j + 1, i + 1, br))
            bottom = (lambda: edge_point(j, i + 1, bl, j + 1, i + 1, br))
            left = (lambda: edge_point(j, i, tl, j, i + 1, bl))
            if case in (1, 14):
                segs.append((left(), top()))
            elif case in (2, 13):
                segs.append((top(), right()))
            elif case in (3, 12):
                segs.append((left(), right()))
            elif case in (4, 11):
                segs.append((right(), bottom()))
            elif case == 6:
                segs.append((top(), bottom()))
            elif case in (7, 8):
                segs.append((left(), bottom()))
            elif case == 9:
                segs.append((top(), bottom()))
            elif case in (5, 10):
                # Cellula sella: risoluzione col valore centrale.
                center = 0.25 * (tl + tr + br + bl)
                if center >= threshold:
                    segs.append((left(), top()))
                    segs.append((right(), bottom()))
                else:
                    segs.append((left(), bottom()))
                    segs.append((top(), right()))

    # Catena i segmenti in loop chiusi (endpoint condivisi, matching esatto).
    by_point = {}
    for idx, (p1, p2) in enumerate(segs):
        by_point.setdefault(p1, []).append((idx, p2))
        by_point.setdefault(p2, []).append((idx, p1))
    used = [False] * len(segs)
    loops = []
    for idx in range(len(segs)):
        if used[idx]:
            continue
        used[idx] = True
        p1, p2 = segs[idx]
        loop = [p1]
        # Estendi avanti.
        cur = p2
        while True:
            nxt = None
            for (j, other) in by_point.get(cur, ()):
                if not used[j]:
                    nxt = other
                    used[j] = True
                    break
            if nxt is None:
                break
            loop.append(nxt)
            cur = nxt
        # Estendi indietro.
        cur = p1
        while True:
            prev = None
            for (j, other) in by_point.get(cur, ()):
                if not used[j]:
                    prev = other
                    used[j] = True
                    break
            if prev is None:
                break
            loop.insert(0, prev)
            cur = prev
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def _signed_area2(pts):
    s = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return s


def trace_outer_contour(mask_u8):
    """Traccia il contorno esterno di una maschera 2D (es. 256 x 256) come polilinea chiusa subpixel.

    Aggiunge un bordo di 1 px di zeri attorno alla maschera per chiudere sempre i
    contorni anche quando l'oggetto tocca il margine, esegue marching squares con
    interpolazione subpixel (celle sella risolte col valore centrale), sceglie il
    loop esterno più lungo e sottrae 1.0 di offset del padding. Restituisce una
    lista di tuple (x, y) in coordinate pixel della griglia originale (o [] se vuota).
    """
    mask = np.asarray(mask_u8, dtype=bool)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if not bool(mask.any()):
        return []

    padded = np.pad(mask.astype(np.float32), 1, mode='constant', constant_values=0.0)
    # Campo scalare frazionario sul bordo (media 3x3) per interpolazione subpixel;
    # interno solido = 1.0, esterno solido = 0.0.
    kernel = np.ones((3, 3), dtype=np.float32) / 9.0
    field = _box_convolve(padded, kernel)

    loops = _marching_squares_loops(field)
    if not loops:
        return []
    # Loop esterno più lungo (massima area in valore assoluto).
    best = max(loops, key=lambda lp: abs(_signed_area2(lp)))
    # Rimuovi vertici consecutivi identici (spigoli di lunghezza zero che
    # falserebbero il test di intersezione dei segmenti).
    deduped = []
    for (x, y) in best:
        if not deduped or (x != deduped[-1][0] or y != deduped[-1][1]):
            deduped.append((x, y))
    if len(deduped) >= 2 and (deduped[0][0] == deduped[-1][0] and deduped[0][1] == deduped[-1][1]):
        deduped = deduped[:-1]
    return [(float(x) - 1.0, float(y) - 1.0) for (x, y) in deduped]


def trace_subpixel_contour(logits, comp_mask):
    """Traccia il contorno subpixel di una componente a partire dai logit grezzi.

    Applica la sigmoid, isola la componente `comp_mask` (booleana) azzerando i
    pixel fuori-componente e alzando quelli interni sotto soglia a 0.75, sposta i
    valori degeneri entro 1e-5 da 0.5 (0.5001 dentro / 0.4999 fuori), esegue
    marching squares al livello inclusivo `PROB_LEVEL` (= sigmoid(LOGIT_THRESHOLD),
    ~0.41: bordi morbidi e ombre restano dentro il contorno) su un padding di
    1 px di zeri (senza convoluzione) e restituisce il loop di area massima
    deduplicato in coordinate pixel della griglia originale (o [] se vuoto).
    """
    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim == 3:
        logits = logits[..., 0]
    comp_mask = np.asarray(comp_mask, dtype=bool)
    if comp_mask.shape != logits.shape or not bool(comp_mask.any()):
        return []

    prob = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float32), -20.0, 20.0)))
    # Isola la componente: fuori-componente a zero, interno sotto-soglia solidificato.
    prob[(~comp_mask) & (prob >= 0.5)] = 0.0
    prob[comp_mask & (prob < 0.5)] = 0.75
    # Evita degenerazioni topologiche: valori entro 1e-5 da 0.5 vengono spostati
    # a favore della componente dentro, contro fuori.
    near = np.abs(prob - 0.5) < 1e-5
    prob[near & comp_mask] = 0.5001
    prob[near & ~comp_mask] = 0.4999

    padded = np.pad(prob, 1, mode='constant', constant_values=0.0)
    loops = _marching_squares_loops(padded, level=PROB_LEVEL)
    if not loops:
        return []
    best = max(loops, key=lambda lp: abs(_signed_area2(lp)))
    # Deduplica i punti consecutivi identici (spigoli di lunghezza zero).
    deduped = []
    for (x, y) in best:
        if not deduped or (x != deduped[-1][0] or y != deduped[-1][1]):
            deduped.append((x, y))
    if len(deduped) >= 2 and (deduped[0][0] == deduped[-1][0] and deduped[0][1] == deduped[-1][1]):
        deduped = deduped[:-1]
    return [(float(x) - 1.0, float(y) - 1.0) for (x, y) in deduped]


def _box_convolve(a, kernel):
    """Convoluzione separabile con kernel a coefficienti unitari (3x3). Puro NumPy."""
    k = kernel.astype(np.float32) / float(kernel.sum())
    # Passata righe poi colonne (separabile: k = v * v^T con v uniformi).
    v = np.full(3, 1.0 / 3.0, dtype=np.float32)

    def conv_axis(arr, axis):
        pad_width = [(0, 0)] * arr.ndim
        pad_width[axis] = (1, 1)
        padded = np.pad(arr, pad_width, mode='edge')
        out = np.zeros_like(arr, dtype=np.float32)
        for t in range(3):
            sl = [slice(None)] * arr.ndim
            if axis == 0:
                sl[0] = slice(t, t + arr.shape[0])
            else:
                sl[1] = slice(t, t + arr.shape[1])
            out += v[t] * padded[tuple(sl)]
        return out

    return conv_axis(conv_axis(a, 1), 0)


def _segments_intersect(p1, p2, p3, p4):
    """True se i segmenti [p1,p2] e [p3,p4] si intersecano in un punto di attraversamento.

    I due segmenti quasi collineari (soprapposti o adiacenti lungo la stessa
    retta — artefatto normale del marching squares sugli archi piatti) NON sono
    considerati incroci: contano solo le vere intersezioni trasversali.
    """
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    d1 = cross(p3, p4, p1)
    d2 = cross(p3, p4, p2)
    d3 = cross(p1, p2, p3)
    d4 = cross(p1, p2, p4)
    # Tolleranza relativa alla lunghezza dei segmenti: sotto la soglia i due
    # segmenti sono considerati collineari (nessun attraversamento).
    tol = 1e-6 * max(math.hypot(p2[0] - p1[0], p2[1] - p1[1]),
                     math.hypot(p4[0] - p3[0], p4[1] - p3[1]), 1.0)
    if ((d1 > tol and d2 < -tol) or (d1 < -tol and d2 > tol)) and \
       ((d3 > tol and d4 < -tol) or (d3 < -tol and d4 > tol)):
        return True
    return False


def _is_simple_local(pts):
    """True se il poligono chiuso è semplice (>= 3 vertici, area non nulla, nessun incrocio).

    Implementazione locale O(n^2) necessaria perché il worker gira nel runtime isolato
    dove `common.pure.geometry_2d` non è importabile (stessa semantica di is_simple_polygon).
    """
    n = len(pts)
    if n < 3:
        return False
    if abs(_signed_area2(pts)) <= 1e-9:
        return False
    for i in range(n):
        a1, a2 = pts[i], pts[(i + 1) % n]
        for j in range(i + 2, n):
            if j == (i + 1) % n or (i == 0 and j == n - 1):
                continue
            if _segments_intersect(a1, a2, pts[j], pts[(j + 1) % n]):
                return False
    return True


def _dedupe_collinear(pts, eps=1e-6):
    """Rimuove punti duplicati e vertici collineari consecutivi di un anello chiuso."""
    out = []
    n = len(pts)
    for i in range(n):
        p = pts[i]
        if out and math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) < 1e-6:
            continue
        out.append(p)
    # Duplicato wrap-around (ultimo == primo): lo rimuove prima del test collineare,
    # altrimenti l'angolo in testa verrebbe scambiato per vertice collineare.
    if len(out) >= 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) < 1e-6:
        out = out[:-1]
    if len(out) < 3:
        return out
    cleaned = []
    m = len(out)
    for i in range(m):
        a = out[(i - 1) % m]
        b = out[i]
        c = out[(i + 1) % m]
        cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(cross) > eps:
            cleaned.append(b)
    return cleaned


def _rdp_open_arc(pts, eps):
    """Ramer-Douglas-Peucker su arco aperto (estremi inclusi)."""
    if len(pts) < 3 or eps <= 0.0:
        return list(pts)

    def perp_dist(p, a, b):
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 1e-9:
            return math.hypot(p[0] - a[0], p[1] - a[1])
        return abs(dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]) / length

    stack = [(0, len(pts) - 1)]
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    while stack:
        s, e = stack.pop()
        if e <= s + 1:
            continue
        best_k = -1
        best_d = -1.0
        for k in range(s + 1, e):
            d = perp_dist(pts[k], pts[s], pts[e])
            if d > best_d:
                best_d = d
                best_k = k
        if best_d > eps:
            keep[best_k] = True
            stack.append((s, best_k))
            stack.append((best_k, e))
    return [p for (p, k) in zip(pts, keep) if k]


def _farthest_pair(pts):
    """Indici (i0, i1) della coppia di vertici più distante (estremi del diametro).

    Ricerca lineare in 3 passaggi: hull convesso monotone-chain + rotating calipers
    sui soli vertici dell'hull (la coppia più distante è sempre sull'hull), con
    ordine garantito i0 < i1.
    """
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    n = len(pts)
    order = sorted(range(n), key=lambda i: (pts[i][0], pts[i][1]))
    lower = []
    for i in order:
        while len(lower) >= 2 and cross(pts[lower[-2]], pts[lower[-1]], pts[i]) <= 0:
            lower.pop()
        lower.append(i)
    upper = []
    for i in reversed(order):
        while len(upper) >= 2 and cross(pts[upper[-2]], pts[upper[-1]], pts[i]) <= 0:
            upper.pop()
        upper.append(i)
    hull = lower[:-1] + upper[:-1]

    m = len(hull)
    best_d2 = -1.0
    bi, bj = order[0], order[1] if n > 1 else order[0]
    j = 0
    for i in range(m):
        a = pts[hull[i]]
        b = pts[hull[(i + 1) % m]]
        # Avanza il caliper finché la distanza dal vertice b non diminuisce.
        while True:
            d_cur = (a[0] - pts[hull[j]][0]) ** 2 + (a[1] - pts[hull[j]][1]) ** 2
            d_next = (a[0] - pts[hull[(j + 1) % m]][0]) ** 2 + (a[1] - pts[hull[(j + 1) % m]][1]) ** 2
            if d_next > d_cur:
                j = (j + 1) % m
            else:
                break
        # I due candidati più lontani da a: j e i+1 (estremo opposto dell'arco).
        for cand in (hull[j], hull[(i + 1) % m]):
            d2 = (a[0] - pts[cand][0]) ** 2 + (a[1] - pts[cand][1]) ** 2
            if d2 > best_d2:
                best_d2 = d2
                bi, bj = hull[i], cand
    if bi > bj:
        bi, bj = bj, bi
    return bi, bj


def simplify_closed_polygon(points_px, min_verts=4, target_max_verts=18, hard_max_verts=24):
    """Semplifica un anello chiuso con RDP adattivo dentro la fascia di vertici richiesta.

    * Rimuove punti duplicati e collineari consecutivi.
    * Divide il loop ai due vertici più distanti (estremi del diametro, ricerca
      lineare su hull + rotating calipers) e semplifica i due archi separatamente,
      ricomponendo l'anello senza duplicare gli estremi.
    * eps_base = max(0.35, 0.006 * diag): se `len(simplify_at(eps_base)) <= target_max_verts`
      lo si usa subito; altrimenti ricerca binaria in [eps_base, 6.0 * eps_base]
      dell'epsilon minimo con vertici <= target_max_verts. L'epsilon basso fa
      seguire le curve convesse (testa, spalle) usando i vertici disponibili nel
      budget invece di collassare a pentagoni.
    * Guardia hard_max_verts: eps *= 1.35 finché il conteggio non rientra.
    * Pulizia robusta stile Visvalingam-Whyatt degli spigoli corti
      < min_edge = max(2.2, 0.032 * diag): rimuove il vertice dei due vicini che
      contribuisce meno all'area della silhouette; se la semplicità fallisce prova
      la fusione al punto medio e, se fallisce anche quella, salta la coppia e
      prosegue sugli altri spigoli (zero nidi di vertici, mai break totale);
      mai sotto max(3, min_verts) vertici.
    """
    pts = [(float(x), float(y)) for (x, y) in points_px]
    if len(pts) < 3:
        return pts
    pts = _dedupe_collinear(pts)
    if len(pts) <= max(int(min_verts), 4):
        return pts

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    eps_base = max(0.35, 0.006 * diag)

    # Estremi del diametro (coppia più distante, ricerca lineare).
    n = len(pts)
    i0, i1 = _farthest_pair(pts)
    if i1 <= i0:
        i1 = min(i0 + 1, n - 1)

    arc_a = [pts[(i0 + k) % n] for k in range(abs(i1 - i0) + 1)]
    arc_b = [pts[(i1 + k) % n] for k in range(n - abs(i1 - i0) + 1)]

    def simplify_at(eps):
        a = _rdp_open_arc(arc_a, eps)
        b = _rdp_open_arc(arc_b, eps)
        # arc_a termina in i1 (estremo condiviso), arc_b termina in i0.
        # a[:-1] rimuove il duplicato di i1; b[:-1] rimuove il duplicato di i0
        # -> anello chiuso senza vertice ripetuto (primo != ultimo).
        return a[:-1] + b[:-1]

    def count_at(eps):
        return len(simplify_at(eps))

    best_eps = eps_base
    if count_at(eps_base) > target_max_verts:
        # Ricerca binaria dell'epsilon minimo con vertici <= target_max_verts.
        lo = eps_base
        hi = 6.0 * eps_base
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            if count_at(mid) <= target_max_verts:
                best_eps = mid
                hi = mid
            else:
                lo = mid

    result = simplify_at(best_eps)

    # Mai oltre hard_max_verts: alza eps finché non rientra (o il poligono collassa).
    guard = 0
    while len(result) > hard_max_verts and guard < 8:
        best_eps *= 1.35
        result = simplify_at(best_eps)
        guard += 1

    # Spigoli degeneri più corti di min_edge: pulizia robusta stile
    # Visvalingam-Whyatt. Rimuove il vertice dei due vicini che contribuisce meno
    # all'area della silhouette (mai fusione cieca al punto medio, che smussa gli
    # angoli veri); se la rimozione viola la semplicità prova la fusione al punto
    # medio e, se fallisce anche quella, marca la coppia come saltata e prosegue
    # sugli altri spigoli corti (mai break totale: tutti i nidi vanno puliti).
    # Gestisce il wrap ultimo/primo vertice; mai sotto max(3, min_verts) vertici.
    min_edge = max(2.2, 0.032 * diag)
    floor_verts = max(3, int(min_verts))
    skipped = set()

    def tri_area(p, q, r):
        return abs((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])) * 0.5

    guard = 0
    while len(result) > floor_verts and guard < 128:
        m = len(result)
        idx = None
        for i in range(m):
            a = result[i]
            b = result[(i + 1) % m]
            if math.hypot(b[0] - a[0], b[1] - a[1]) < min_edge and (a, b) not in skipped:
                idx = i
                break
        if idx is None:
            break
        a = result[idx]
        b = result[(idx + 1) % m]
        prev = result[(idx - 1) % m]
        nxt = result[(idx + 2) % m]
        # VW: il vertice con area triangolare minore contribuisce meno alla silhouette.
        remove_idx = idx if tri_area(prev, a, b) <= tri_area(a, b, nxt) else (idx + 1) % m
        before = list(result)
        candidate = [p for (k, p) in enumerate(result) if k != remove_idx]
        if not _is_simple_local(candidate):
            # Fallback: fusione al punto medio.
            mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
            candidate = [p for (k, p) in enumerate(result) if k not in (idx, (idx + 1) % m)]
            candidate.insert(min(idx, len(candidate)), mid)
        if not _is_simple_local(candidate):
            # Coppia non pulibile senza autointersezione: salta e procedi sugli altri.
            skipped.add((a, b))
            result = before
            continue
        result = candidate
        guard += 1

    # Verifica semplicità; in caso di autointersezione residua ritenta con eps inferiore.
    attempt = 0
    while len(result) >= 3 and not _is_simple_local(result) and attempt < 4:
        best_eps *= 0.85
        candidate = simplify_at(best_eps)
        if len(candidate) >= 3 and _is_simple_local(candidate):
            result = candidate
            break
        attempt += 1

    return result if len(result) >= 3 else pts


def mask_px_to_uv_polygon(points_px, grid_w, grid_h, u_shift=0.0):
    """Converte (x, y) in pixel di griglia in coordinate UV con correzione del centro pixel:
    u = (x + 0.5) / grid_w + u_shift, v = 1.0 - (y + 0.5) / grid_h.

    Senza u_shift (caso non-wrap) anche u viene clampato in [0.0, 1.0] perché il contorno
    può sporgere di subpixel oltre il bordo griglia; con u_shift (cucitura 360 gradi) u resta
    come calcolato: il flusso wrap gestisce i limiti via allowed_uv_bounds. v è sempre
    clampato in [0.0, 1.0]."""
    gw = float(grid_w)
    gh = float(grid_h)
    clamp_u = float(u_shift) == 0.0
    out = []
    for (x, y) in points_px:
        u = (float(x) + 0.5) / gw + float(u_shift)
        if clamp_u:
            u = min(max(u, 0.0), 1.0)
        v = 1.0 - (float(y) + 0.5) / gh
        v = min(max(v, 0.0), 1.0)
        out.append((u, v))
    return out
