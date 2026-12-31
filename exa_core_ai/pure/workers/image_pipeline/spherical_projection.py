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

_TREE_DESC = "spherical_projection: matematica pura sferica/tangente (punti, poligoni, raggi 3D) + normalizzatore immagini equirettangolari."


from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(eq=False)
class TangentFrame:
    """Tela prospettica quadrata tangente alla sfera, centrata sulla direzione media della maschera.

    Campi:
        forward (np.ndarray): vettore unitario 3D (3,) float64 verso il centro della maschera.
        right (np.ndarray): vettore unitario 3D (3,) tangente orizzontale.
        up (np.ndarray): vettore unitario 3D (3,) tangente verticale.
        tan_half_fov (float): tangente del semi-FOV della vista prospettica quadrata.
        orig_hw (tuple[int, int]): (height, width) dell'immagine equirettangolare sorgente.
        out_size (int): lato in pixel della vista prospettica normalizzata.
    """
    forward: np.ndarray
    right: np.ndarray
    up: np.ndarray
    tan_half_fov: float
    orig_hw: tuple
    out_size: int
    clipped: bool = False


class EquirectangularProjection:
    """Matematica pura sferica/tangente (zero bpy), riutilizzabile anche per poligoni e mesh 3D.

    Convenzioni:
      * `u` in [0, 1] = longitudine (0 -> 2*pi), `v` in [0, 1] = latitudine
        (v=0 polo sud, v=1 polo nord, convenzione Blender UV).
      * coordinate pixel immagine top-down: `y=0` polo nord, `y=height-1` polo sud,
        centro pixel `(x + 0.5, y + 0.5)`.
    """

    @staticmethod
    def uv_to_rays(u, v):
        """Coordinate UV normalizzate -> raggi unitari 3D (..., 3) float64."""
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        theta = u * (2.0 * np.pi)
        phi = (v - 0.5) * np.pi
        cos_phi = np.cos(phi)
        x = cos_phi * np.cos(theta)
        y = cos_phi * np.sin(theta)
        z = np.sin(phi)
        return np.stack([x, y, z], axis=-1)

    @staticmethod
    def rays_to_uv(rays):
        """Raggi (..., 3) -> (u, v) con u in [0, 1) e v in [0, 1]."""
        rays = np.asarray(rays, dtype=np.float64)
        x = rays[..., 0]
        y = rays[..., 1]
        z = rays[..., 2]
        norm = np.sqrt(x * x + y * y + z * z)
        norm = np.where(norm < 1e-12, 1.0, norm)
        x = x / norm
        y = y / norm
        z = z / norm
        theta = np.arctan2(y, x)
        u = np.mod(theta / (2.0 * np.pi), 1.0)
        v = np.arcsin(np.clip(z, -1.0, 1.0)) / np.pi + 0.5
        return u, v

    @staticmethod
    def px_to_rays(x, y, width, height):
        """Coordinate pixel top-down -> raggi unitari 3D (..., 3)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        u = (x + 0.5) / float(width)
        v = 1.0 - (y + 0.5) / float(height)
        return EquirectangularProjection.uv_to_rays(u, v)

    @staticmethod
    def rays_to_px(rays, width, height):
        """Raggi (..., 3) -> (x, y) coordinate pixel top-down (float)."""
        u, v = EquirectangularProjection.rays_to_uv(rays)
        x = u * float(width) - 0.5
        y = (1.0 - v) * float(height) - 0.5
        return x, y

    @staticmethod
    def fit_tangent_frame(xs, ys, width, height, out_size=1024, pad_factor=1.75,
                          min_half_fov=0.35, max_half_fov=1.18):
        """Stima una tela tangente centrata sulla direzione media dei pixel mascherati (xs, ys)."""
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)

        if xs.size == 0:
            forward = np.array([1.0, 0.0, 0.0])
            rays = np.empty((0, 3), dtype=np.float64)
        else:
            rays = EquirectangularProjection.px_to_rays(xs, ys, width, height)
            forward = rays.mean(axis=0)
            norm = float(np.linalg.norm(forward))
            if norm < 1e-8:
                forward = np.array([1.0, 0.0, 0.0])
            else:
                forward = forward / norm

        world_up = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(forward, world_up))) > 0.995:
            world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(world_up, forward)
        right_norm = float(np.linalg.norm(right))
        if right_norm < 1e-8:
            right = np.array([1.0, 0.0, 0.0])
        else:
            right = right / right_norm
        up = np.cross(forward, right)
        up_norm = float(np.linalg.norm(up))
        if up_norm < 1e-8:
            up = world_up
        else:
            up = up / up_norm

        theta = float(min_half_fov)
        clipped_by_pad = False
        if rays.size:
            cos_ang = np.clip(np.einsum('ij,j->i', rays, forward), -1.0, 1.0)
            max_angle = float(np.arccos(cos_ang).max())
            raw_theta = max_angle * float(pad_factor)
            if raw_theta > float(max_half_fov):
                clipped_by_pad = True
            theta = min(max(raw_theta, float(min_half_fov)), float(max_half_fov))

        frame = TangentFrame(
            forward=forward.astype(np.float64),
            right=right.astype(np.float64),
            up=up.astype(np.float64),
            tan_half_fov=float(np.tan(theta)),
            orig_hw=(int(height), int(width)),
            out_size=int(out_size),
            clipped=clipped_by_pad,
        )
        if clipped_by_pad and rays.size:
            # Verifica T28: si resta sulla tela tangente se almeno il 95% dei pixel della
            # maschera sta dentro il frustum (nessun margine extra al 90%). Altrimenti
            # fallback classico (nessun pixel può essere tagliato da eq_patch[~in_frustum] = 0).
            _u, _v, valid = EquirectangularProjection.project_rays_to_tangent(rays, frame)
            frame.clipped = float(valid.mean()) < 0.95
        return frame

    @staticmethod
    def project_rays_to_tangent(rays, frame):
        """Proiezione gnomonica diretta rays -> (u_tan, v_tan, valid_mask)."""
        rays = np.asarray(rays, dtype=np.float64)
        f = frame.forward
        r = frame.right
        u = frame.up
        dot = np.einsum('...i,i->...', rays, f)
        safe_dot = np.where(dot > 1e-8, dot, 1.0)
        u_tan = np.einsum('...i,i->...', rays, r) / safe_dot
        v_tan = np.einsum('...i,i->...', rays, u) / safe_dot
        valid = (dot > 0.05) & (np.abs(u_tan) <= frame.tan_half_fov) & (np.abs(v_tan) <= frame.tan_half_fov)
        return u_tan, v_tan, valid

    @staticmethod
    def unproject_tangent_to_rays(u_tan, v_tan, frame):
        """Proiezione gnomonica inversa (u_tan, v_tan) -> raggi unitari (..., 3)."""
        u_tan = np.asarray(u_tan, dtype=np.float64)
        v_tan = np.asarray(v_tan, dtype=np.float64)
        f = frame.forward
        r = frame.right
        u = frame.up
        p = f + u_tan[..., None] * r + v_tan[..., None] * u
        norm = np.linalg.norm(p, axis=-1, keepdims=True)
        norm = np.where(norm < 1e-12, 1.0, norm)
        return p / norm

    @staticmethod
    def project_polygon_uv_to_tangent(poly_uv, frame):
        """Vertici [(u, v), ...] -> coordinate 2D normalizzate sul piano tangente [-1, 1] x [-1, 1]."""
        poly = np.asarray(poly_uv, dtype=np.float64)
        rays = EquirectangularProjection.uv_to_rays(poly[:, 0], poly[:, 1])
        u_tan, v_tan, _ = EquirectangularProjection.project_rays_to_tangent(rays, frame)
        return np.stack([u_tan / frame.tan_half_fov, v_tan / frame.tan_half_fov], axis=-1)

    @staticmethod
    def unproject_polygon_tangent_to_rays(poly_tan, frame):
        """Vertici sul piano tangente [-1, 1] -> raggi 3D unitari."""
        poly = np.asarray(poly_tan, dtype=np.float64)
        u_tan = poly[:, 0] * frame.tan_half_fov
        v_tan = poly[:, 1] * frame.tan_half_fov
        return EquirectangularProjection.unproject_tangent_to_rays(u_tan, v_tan, frame)

    @staticmethod
    def unproject_polygon_tangent_to_uv(poly_tan, frame):
        """Vertici sul piano tangente [-1, 1] -> coordinate UV equirettangolari."""
        rays = EquirectangularProjection.unproject_polygon_tangent_to_rays(poly_tan, frame)
        u, v = EquirectangularProjection.rays_to_uv(rays)
        return np.stack([u, v], axis=-1)


def _bilinear_sample_numpy(img, xs, ys, wrap_x=True):
    """Campionatore bilineare puro NumPy (ripiego per immagini/target enormi e dtype non cv2)."""
    img = np.asarray(img)
    h, w = img.shape[:2]
    was_2d = img.ndim == 2
    if was_2d:
        img = img[..., None]
    src_dtype = img.dtype
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)

    if wrap_x:
        x0 = np.floor(xs).astype(np.int64)
        fx = (xs - x0).astype(np.float32)
        x0i = np.mod(x0, w)
        x1i = (x0 + 1) % w
    else:
        xs_c = np.clip(xs, 0.0, float(w - 1))
        x0 = np.floor(xs_c).astype(np.int64)
        fx = (xs_c - x0).astype(np.float32)
        x0i = x0
        x1i = np.minimum(x0 + 1, w - 1)

    ys_c = np.clip(ys, 0.0, float(h - 1))
    y0 = np.floor(ys_c).astype(np.int64)
    fy = (ys_c - y0).astype(np.float32)
    y0i = y0
    y1i = np.minimum(y0 + 1, h - 1)

    w00 = ((1.0 - fx) * (1.0 - fy))[..., None]
    w10 = (fx * (1.0 - fy))[..., None]
    w01 = ((1.0 - fx) * fy)[..., None]
    w11 = (fx * fy)[..., None]

    out = (img[y0i, x0i].astype(np.float32) * w00
           + img[y0i, x1i].astype(np.float32) * w10
           + img[y1i, x0i].astype(np.float32) * w01
           + img[y1i, x1i].astype(np.float32) * w11)

    if src_dtype == np.float32:
        out = out.astype(np.float32)
    else:
        out = np.clip(np.rint(out), 0, 255).astype(src_dtype)

    if was_2d:
        out = out[..., 0]
    return out


def _bilinear_sample(img, xs, ys, wrap_x=True):
    """Campionatore bilineare esatto accelerato con cv2.remap (gather C++ multithread).

    cv2.INTER_LINEAR di OpenCV quantizza le frazioni di coordinate a 1/32 di pixel (perdita
    di precisione su HDR e bordi): qui i 4 vicini interi vengono raccolti con cv2.remap
    INTER_NEAREST (multithread C++) e combinati con i pesi esatti in float32, ottenendo lo
    stesso risultato bit a bit del campionamento bilineare analitico. Ripiego NumPy puro
    per immagini/target enormi (>= 32767 px), dtype non supportati o map non 2D.

    Args:
        img (np.ndarray): immagine HxW (o HxWxC) uint8 o float32.
        xs, ys (np.ndarray): coordinate float di campionamento (stessa shape).
        wrap_x (bool): True = continuita perfetta sul meridiano 0/360 (wrap orizzontale);
            False = clip ai bordi (campionamento dalla patch tangente piatta).
    """
    img = np.asarray(img)
    h, w = img.shape[:2]
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    channels = 1 if img.ndim == 2 else int(img.shape[2])
    too_large = (max(h, w) >= 32767 or (xs.ndim == 2 and max(xs.shape) >= 32767))
    if (too_large or xs.ndim != 2 or img.dtype not in (np.uint8, np.float32)
            or channels > 4 or xs.size == 0):
        return _bilinear_sample_numpy(img, xs, ys, wrap_x=wrap_x)

    was_2d = img.ndim == 2
    squeeze_single = (img.ndim == 3 and img.shape[2] == 1)
    src = img[..., 0] if squeeze_single else img
    src_dtype = img.dtype

    xf = np.floor(xs)
    if wrap_x:
        fx = (xs - xf).astype(np.float32)
        x0i = np.mod(xf.astype(np.int32), np.int32(w))
        x1i = np.mod(x0i + np.int32(1), np.int32(w))
    else:
        xs_c = np.clip(xs, 0.0, float(w - 1))
        xf = np.floor(xs_c)
        fx = (xs_c - xf).astype(np.float32)
        x0i = xf.astype(np.int32)
        x1i = np.minimum(x0i + np.int32(1), np.int32(w - 1))

    ys_c = np.clip(ys, 0.0, float(h - 1))
    yf = np.floor(ys_c)
    fy = (ys_c - yf).astype(np.float32)
    y0i = yf.astype(np.int32)
    y1i = np.minimum(y0i + np.int32(1), np.int32(h - 1))

    y_lo = max(0, int(yf.min()))
    y_hi = min(h - 1, max(int(np.ceil(float(ys_c.max()))), int(y1i.max())))
    strip = src[y_lo:y_hi + 1]
    if not strip.flags['C_CONTIGUOUS']:
        strip = np.ascontiguousarray(strip)

    map_x0 = np.ascontiguousarray(x0i.astype(np.float32))
    map_y0 = np.ascontiguousarray((y0i - np.int32(y_lo)).astype(np.float32))
    map_x1 = np.ascontiguousarray(x1i.astype(np.float32))
    map_y1 = np.ascontiguousarray((y1i - np.int32(y_lo)).astype(np.float32))

    w00 = ((np.float32(1.0) - fx) * (np.float32(1.0) - fy))
    w10 = (fx * (np.float32(1.0) - fy))
    w01 = ((np.float32(1.0) - fx) * fy)
    w11 = (fx * fy)

    # Accumulatore float32 + un solo buffer temporaneo riutilizzato (stessa formula
    # e stesso ordine di somma: bit a bit identico al campionamento analitico).
    if src.ndim == 3:
        out = np.empty(fx.shape + (src.shape[2],), dtype=np.float32)
    else:
        out = np.empty(fx.shape, dtype=np.float32)
    tmp = np.empty_like(out)

    def _add_term(map_x, map_y, weight, target):
        remapped = cv2.remap(strip, map_x, map_y, cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_REPLICATE)
        w = weight[..., None] if remapped.ndim == 3 else weight
        np.multiply(remapped, w, out=target)

    _add_term(map_x0, map_y0, w00, out)
    _add_term(map_x1, map_y0, w10, tmp)
    out += tmp
    _add_term(map_x0, map_y1, w01, tmp)
    out += tmp
    _add_term(map_x1, map_y1, w11, tmp)
    out += tmp

    if src_dtype == np.float32:
        result = out.astype(np.float32)
    else:
        result = np.clip(np.rint(out), 0, 255).astype(src_dtype)
    if was_2d:
        return result
    if squeeze_single:
        return result[..., None]
    return result


class SphericalImageNormalizer:
    """Raster puro: proietta una regione equirettangolare su una vista prospettica quadrata e viceversa.

    La matematica (EquirectangularProjection / TangentFrame) e il campionamento raster sono
    disaccoppiati: la prima e riusabile per proiettare poligoni 2D/mesh 3D, il secondo serve
    solo al preprocessing dell'inpainting.
    """

    def forward(self, img_arr, mask_arr, frame, extra_mask=None):
        """img/mask equirettangolari -> vista prospettica quadrata (flat_img, flat_mask[, extra_flat_mask])."""
        h, w = frame.orig_hw
        out = frame.out_size
        t = frame.tan_half_fov
        lin = np.linspace(-t, t, out, dtype=np.float64)
        u_tan = lin[None, :]              # colonne: sinistra -> destra
        v_tan = lin[::-1][:, None]        # righe: alto -> basso (+up in alto)
        rays = EquirectangularProjection.unproject_tangent_to_rays(u_tan, v_tan, frame)
        eq_x, eq_y = EquirectangularProjection.rays_to_px(rays, w, h)
        flat_img = _bilinear_sample(img_arr, eq_x, eq_y, wrap_x=True)

        m = np.asarray(mask_arr)
        if m.ndim == 3:
            m = m[..., 0]
        nn_x = np.mod(np.rint(eq_x).astype(np.int64), w)
        nn_y = np.clip(np.rint(eq_y).astype(np.int64), 0, h - 1)
        flat_mask = (m[nn_y, nn_x] > 127).astype(np.uint8) * 255
        if extra_mask is None:
            return flat_img, flat_mask
        em = np.asarray(extra_mask)
        if em.ndim == 3:
            em = em[..., 0]
        extra_flat_mask = (em[nn_y, nn_x] > 127).astype(np.uint8) * 255
        return flat_img, flat_mask, extra_flat_mask

    def inverse(self, patch_rgba, frame):
        """Vista prospettica quadrata -> pezza equirettangolare + metadati di posizionamento."""
        h, w = frame.orig_hw
        out = frame.out_size
        t = frame.tan_half_fov
        patch = np.asarray(patch_rgba)
        if patch.ndim == 2:
            patch = patch[..., None]

        # 1) Campiona il perimetro del frustum (64 punti) per stimare sia y0..y1 sia l'arco X minimo.
        edge = np.linspace(-t, t, 16, dtype=np.float64)
        top = np.stack([edge, np.full_like(edge, t)], axis=-1)
        bot = np.stack([edge, np.full_like(edge, -t)], axis=-1)
        left = np.stack([np.full_like(edge, -t), edge], axis=-1)
        right = np.stack([np.full_like(edge, t), edge], axis=-1)
        pts = np.concatenate([top, bot, left, right], axis=0)

        cand_rays = EquirectangularProjection.unproject_tangent_to_rays(pts[:, 0], pts[:, 1], frame)
        cand_u, cand_v = EquirectangularProjection.rays_to_uv(cand_rays)
        v_min = float(cand_v.min())
        v_max = float(cand_v.max())

        touches_pole = False
        for pole_ray, pole_v in ((np.array([0.0, 0.0, 1.0]), 1.0), (np.array([0.0, 0.0, -1.0]), 0.0)):
            _uu, _vv, valid = EquirectangularProjection.project_rays_to_tangent(pole_ray[None, :], frame)
            if bool(valid[0]):
                touches_pole = True
                v_min = min(v_min, pole_v)
                v_max = max(v_max, pole_v)

        y_min_f = (1.0 - v_max) * float(h) - 0.5
        y_max_f = (1.0 - v_min) * float(h) - 0.5
        margin = 2
        y0 = int(np.clip(int(np.floor(y_min_f)) - margin, 0, h))
        y1 = int(np.clip(int(np.ceil(y_max_f)) + margin, 0, h))
        if y1 <= y0:
            y0, y1 = 0, h
        if y0 == 0 or y1 == h:
            touches_pole = True

        # 2) Determina le sole colonne X candidate (evita meshgrid su tutta la larghezza w).
        if touches_pole:
            cols_cand = np.arange(w, dtype=np.int64)
            crosses_hint = False
        else:
            u_sorted = np.sort(cand_u)
            gaps = np.diff(np.concatenate([u_sorted, [u_sorted[0] + 1.0]]))
            max_gap_idx = int(np.argmax(gaps))
            u_start = float(u_sorted[(max_gap_idx + 1) % len(u_sorted)])
            u_end = float(u_sorted[max_gap_idx])
            if u_end < u_start:
                u_end += 1.0
            span_u = u_end - u_start
            if span_u >= 0.48:
                cols_cand = np.arange(w, dtype=np.int64)
                crosses_hint = False
            else:
                cx0 = int(np.floor(u_start * w)) - margin
                cx1 = int(np.ceil(u_end * w)) + margin
                cols_cand = np.mod(np.arange(cx0, cx1 + 1, dtype=np.int64), w)
                crosses_hint = (cx0 < 0) or (cx1 >= w)

        # 3) Proiezione in float32 sulla sola finestra [y0:y1, cols_cand].
        # Trigonometria solo su due vettori 1D: rx/ry nascono per broadcasting, rz resta
        # vettoriale (nessuna matrice 2D rz allocata; stesso risultato float32).
        ys = np.arange(y0, y1, dtype=np.float32)
        xs = cols_cand.astype(np.float32)
        u_1d = (xs + np.float32(0.5)) / np.float32(w)
        v_1d = np.float32(1.0) - (ys + np.float32(0.5)) / np.float32(h)
        theta_1d = u_1d * np.float32(2.0 * np.pi)
        phi_1d = (v_1d - np.float32(0.5)) * np.float32(np.pi)
        cos_theta = np.cos(theta_1d)
        sin_theta = np.sin(theta_1d)
        cos_phi = np.cos(phi_1d)
        sin_phi = np.sin(phi_1d)

        rx = cos_phi[:, None] * cos_theta[None, :]
        ry = cos_phi[:, None] * sin_theta[None, :]
        rz = sin_phi[:, None]

        f = frame.forward.astype(np.float32)
        r = frame.right.astype(np.float32)
        u_vec = frame.up.astype(np.float32)
        dot = rx * f[0] + ry * f[1] + rz * f[2]
        safe_dot = np.where(dot > np.float32(1e-6), dot, np.float32(1.0))
        u_tan = (rx * r[0] + ry * r[1] + rz * r[2]) / safe_dot
        v_tan = (rx * u_vec[0] + ry * u_vec[1] + rz * u_vec[2]) / safe_dot
        t32 = np.float32(t)
        in_frustum = (dot > np.float32(0.05)) & (np.abs(u_tan) <= t32) & (np.abs(v_tan) <= t32)

        px = (u_tan / t32 + np.float32(1.0)) * np.float32(0.5 * (out - 1))
        py = (np.float32(1.0) - v_tan / t32) * np.float32(0.5 * (out - 1))

        # 4) Rifinitura del bounding box orizzontale sulle sole colonne valide.
        valid_cols_local = in_frustum.any(axis=0)
        local_idx = np.flatnonzero(valid_cols_local)

        if local_idx.size == 0:
            x0, x1, shift_x = 0, w, 0
            eq_patch = np.zeros((y1 - y0, w, patch.shape[2]), dtype=patch.dtype)
            return eq_patch, {'crop_coords': (x0, y0, x1, y1), 'shift_x': shift_x, 'full_shape': (h, w)}

        if touches_pole or local_idx.size > w * 0.5:
            x0, x1, shift_x = 0, w, 0
            sub_idx = np.arange(w, dtype=np.int64)
        else:
            valid_global = cols_cand[local_idx]
            crosses = crosses_hint and (not touches_pole) and (local_idx.size <= w * 0.5)
            if not crosses and local_idx.size <= w * 0.5:
                if (0 in valid_global) and ((w - 1) in valid_global):
                    crosses = True

            if crosses:
                shift_x = w // 2
                shifted_valid = (valid_global + shift_x) % w
                x0 = int(shifted_valid.min())
                x1 = int(shifted_valid.max()) + 1
                target_global = (np.arange(x0, x1, dtype=np.int64) - shift_x) % w
                lut = {int(g): i for i, g in enumerate(cols_cand)}
                sub_idx = np.array([lut[int(g)] for g in target_global], dtype=np.int64)
            else:
                shift_x = 0
                x0 = int(valid_global.min())
                x1 = int(valid_global.max()) + 1
                lut = {int(g): i for i, g in enumerate(cols_cand)}
                sub_idx = np.array([lut[int(g)] for g in range(x0, x1)], dtype=np.int64)

        # 5) Campionamento bilineare della pezza e azzeramento fuori frustum.
        eq_patch = _bilinear_sample(patch, px[:, sub_idx], py[:, sub_idx], wrap_x=False)
        eq_patch = eq_patch.copy()
        eq_patch[~in_frustum[:, sub_idx]] = 0

        placement = {
            'crop_coords': (x0, y0, x1, y1),
            'shift_x': shift_x,
            'full_shape': (h, w),
        }
        return eq_patch, placement
