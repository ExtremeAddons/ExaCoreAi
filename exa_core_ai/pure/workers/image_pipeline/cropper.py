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

_TREE_DESC = "RegionCropper: crop attorno alla maschera (wrap-around 360) e stitch feathered nel quadro originale."


import math

import numpy as np
from PIL import Image

from .mask_ops import build_outward_alpha as _build_outward_alpha


class RegionCropper:
    """Estrae la regione di lavoro attorno alla maschera e ricompone il risultato con alpha morbido."""

    @staticmethod
    def wrap_shift(mask_arr, width, extra_pad=0):
        """Wrap-around 360: se la maschera tocca il bordo 0/width-1 o è entro il margine
        min(larghezza//4, extra_pad + 16) px, la giunzione va centrata (shift = width//2).

        Decisione UNA volta per job su tutta la maschera: le componenti connesse vanno
        calcolate DOPO questa rotazione, così una pezza a cavallo della giunzione 360°
        risulta connessa e non viene spezzata in due crop.
        """
        border_margin = max(1, min(width // 4, int(extra_pad or 0) + 16))
        if np.any(mask_arr[:, :border_margin] > 0) or np.any(mask_arr[:, width - border_margin:] > 0):
            return int(width) // 2
        return 0

    def _crop_window(self, mask_h, mask_w, cy, cx, img_h, img_w,
                     extra_pad=0, allow_rectangular=False, min_side=1024, pad_ratio=0.65):
        """Finestra di lavoro attorno a una regione mascherata di dimensioni (mask_h, mask_w)
        centrata in (cy, cx): quadrata di default, rettangolare (ratio max 2:1) se richiesto.

        Margine adattivo: pad proporzionale pieno su maschere piccole, decrescente su quelle
        grandi; minimo assoluto extra_pad + 16 px così la sfumatura esterna non è mai tagliata.
        Restituisce (y0, y1, x0, x1) end-exclusive, clampata ai bordi dell'immagine.
        """
        min_pad = min(float(pad_ratio), 0.22)
        mask_max = max(mask_h, mask_w)
        if mask_max <= 512:
            effective_pad = float(pad_ratio)
        elif mask_max >= 1536:
            effective_pad = min_pad
        else:
            t = (float(mask_max) - 512.0) / (1536.0 - 512.0)
            effective_pad = float(pad_ratio) + t * (min_pad - float(pad_ratio))

        pad_y = max(1, int(mask_h * effective_pad), int(extra_pad or 0) + 16)
        pad_x = max(1, int(mask_w * effective_pad), int(extra_pad or 0) + 16)
        padded_h = mask_h + 2 * pad_y
        padded_w = mask_w + 2 * pad_x

        if not allow_rectangular:
            # Finestra quadrata centrata sulla regione, clampata ai bordi dell'immagine.
            side = int(min(max(min_side, max(padded_h, padded_w)), img_h, img_w))
            y0 = int(np.clip(cy - side // 2, 0, max(0, img_h - side)))
            x0 = int(np.clip(cx - side // 2, 0, max(0, img_w - side)))
            return y0, y0 + side, x0, x0 + side

        # Finestra rettangolare: segue l'aspetto reale della regione (ratio max 2:1)
        crop_w = max(512, padded_w)
        crop_h = max(512, padded_h)
        if max(crop_w, crop_h) < min_side:
            if crop_w >= crop_h:
                crop_w = int(min_side)
            else:
                crop_h = int(min_side)
        if crop_w > 2 * crop_h:
            crop_h = int(math.ceil(crop_w / 2.0))
        elif crop_h > 2 * crop_w:
            crop_w = int(math.ceil(crop_h / 2.0))
        crop_w = int(min(crop_w, img_w))
        crop_h = int(min(crop_h, img_h))
        y0 = int(np.clip(cy - crop_h // 2, 0, max(0, img_h - crop_h)))
        x0 = int(np.clip(cx - crop_w // 2, 0, max(0, img_w - crop_w)))
        return y0, y0 + crop_h, x0, x0 + crop_w

    def component_window(self, component, img_h, img_w, extra_pad=0, allow_rectangular=False,
                         min_side=1024, pad_ratio=0.65):
        """Finestra di lavoro (y0, y1, x0, x1) per UNA componente connessa della maschera.

        Applica la stessa logica di pad adattivo di `extract()`/`_crop_window()` ma per la
        sola bounding box della componente: ogni maschera separata traced dall'utente
        ottiene così il proprio crop a risoluzione piena.
        """
        y0b, y1b, x0b, x1b = component['bbox']
        mask_h = y1b - y0b
        mask_w = x1b - x0b
        cy = (y0b + y1b) // 2
        cx = (x0b + x1b) // 2
        return self._crop_window(mask_h, mask_w, cy, cx, img_h, img_w,
                                 extra_pad=extra_pad, allow_rectangular=allow_rectangular,
                                 min_side=min_side, pad_ratio=pad_ratio)

    def extract(self, img_arr, mask_arr, ctx, min_side=1024, pad_ratio=0.65, wrap_x=False, extra_pad=0, allow_rectangular=False):
        """Taglia una finestra attorno alla maschera (quadrata di default, rettangolare se `allow_rectangular`).

        Args:
            img_arr (np.ndarray): immagine sorgente HxWxC.
            mask_arr (np.ndarray): maschera HxW (o HxWx1), 255 = area da processare.
            ctx (PipelineContext): contesto da aggiornare con crop/shift.
            min_side (int): lato minimo della finestra di lavoro.
            pad_ratio (float): margine relativo (frazione della bbox) aggiunto su ogni lato;
                sulle maschere grandi (> 512px) il pad decresce gradualmente fino a min(pad_ratio, 0.22).
            wrap_x (bool): se la maschera tocca il bordo 0/larghezza-1 o è entro il margine
                min(larghezza//4, extra_pad + 16) px, centra la giunzione 360.
            extra_pad (int): margine minimo assoluto (px) aggiunto al pad proporzionale,
                così la sfumatura esterna non viene mai tagliata dal bordo del crop.
            allow_rectangular (bool): se True la finestra segue l'aspetto reale della maschera
                (ratio max 2:1), senza sprecare risoluzione su soffitto/pavimento sani.

        Returns:
            tuple: (crop_img, crop_mask, work_img); crop è None se la maschera è vuota.
        """
        if mask_arr.ndim == 3:
            mask_arr = mask_arr[..., 0]
        if mask_arr.max() == 0:
            return None, None, img_arr

        # Copia indipendente: stitch() non deve mai mutare l'array passato dal chiamante
        work_img = np.ascontiguousarray(img_arr).copy()
        work_mask = np.ascontiguousarray(mask_arr)
        h, w = work_img.shape[:2]

        # Wrap-around 360: maschera a cavallo della giunzione o entro il margine dal bordo
        # -> ruota l'asse X al centro (contesto continuo su entrambi i lati della cucitura).
        if wrap_x:
            shift = self.wrap_shift(work_mask, w, extra_pad)
            if shift:
                work_img = np.ascontiguousarray(np.roll(work_img, shift, axis=1))
                work_mask = np.ascontiguousarray(np.roll(work_mask, shift, axis=1))
                ctx.shift_x = shift

        ys, xs = np.where(work_mask > 0)
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())

        y0, y1, x0, x1 = self._crop_window(y_max - y_min + 1, x_max - x_min + 1,
                                            (y_min + y_max) // 2, (x_min + x_max) // 2,
                                            h, w, extra_pad=extra_pad,
                                            allow_rectangular=allow_rectangular,
                                            min_side=min_side, pad_ratio=pad_ratio)

        ctx.crop_coords = (x0, y0, x1, y1)
        # Dimensione reale della finestra (quadrata o rettangolare che sia).
        ctx.crop_size = (x1 - x0, y1 - y0)
        return work_img[y0:y1, x0:x1], work_mask[y0:y1, x0:x1], work_img

    def stitch(self, base_img, patch_img, crop_mask, ctx, feather_px=16):
        """Fonde il patch processato nell'immagine originale con alpha feathered.

        Args:
            base_img (np.ndarray): immagine originale completa HxWxC (mutata in-place e restituita).
            patch_img (np.ndarray): risultato della pipeline sulla regione cropped.
            crop_mask (np.ndarray): maschera della regione (stessa geometria di patch_img).
            ctx (PipelineContext): contesto con crop_coords/shift_x compilato da extract().
            feather_px (int): raggio del blur gaussiano per l'alpha morbido.

        Returns:
            np.ndarray: immagine completa con il patch fuso, dtype della base preservato (float32 se float32).
        """
        x0, y0, x1, y1 = ctx.crop_coords
        if crop_mask.ndim == 3:
            crop_mask = crop_mask[..., 0]

        # Alpha morbido [0..1]: interno opaco, sfumatura solo verso l'esterno
        alpha = _build_outward_alpha(crop_mask, feather_px)[..., None]

        is_float_base = (base_img.dtype == np.float32)
        orig_patch = base_img[y0:y1, x0:x1].astype(np.float32)
        patch = np.asarray(patch_img).astype(np.float32)
        if patch.shape[:2] != (y1 - y0, x1 - x0):
            # Resize di fallback: i dati float32 passano per PIL in modalità 'F'
            # per non troncare i picchi HDR (> 1.0) con un cast a uint8
            if patch.dtype == np.float32 or is_float_base:
                resized = np.empty((y1 - y0, x1 - x0, patch.shape[2]), dtype=np.float32)
                for c in range(patch.shape[2]):
                    resized[:, :, c] = Image.fromarray(patch[:, :, c], mode='F').resize((x1 - x0, y1 - y0), Image.BILINEAR)
                patch = resized
            else:
                patch = np.array(Image.fromarray(patch.astype(np.uint8)).resize((x1 - x0, y1 - y0), Image.LANCZOS)).astype(np.float32)
        blended = orig_patch * (1.0 - alpha) + patch * alpha

        if is_float_base:
            # Base float32: conserva i valori decimali lineari/HDR senza arrotondamento
            base_img[y0:y1, x0:x1] = blended.astype(np.float32)
        else:
            # Rounding (non troncamento) per non perdere 1 livello di grigio sui valori di confine
            base_img[y0:y1, x0:x1] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

        # Ripristino della rotazione wrap-around 360
        if ctx.shift_x != 0:
            base_img[:] = np.roll(base_img, -ctx.shift_x, axis=1)
        return base_img

    def build_patch_rgba(self, patch, crop_mask, is_float, feather_px=0, extra_alpha=None,
                         precomputed_dist_out=None):
        """Costruisce la sola pezza RGBA croppata (RGB = patch, A = alpha feathered).

        RGB = contenuto inpaintato (patch), A = maschera utente opaca con sfumatura
        solo verso l'esterno (`feather_px`). La pezza ha le dimensioni del crop,
        non della tela piena: il posizionamento è responsabilità del chiamante.

        Args:
            patch (np.ndarray): risultato della pipeline sulla regione cropped (HxWxC).
            crop_mask (np.ndarray): maschera della regione (stessa geometria di patch).
            is_float (bool): dtype di output; True = float32, False = uint8.
            feather_px (int): raggio esterno della sfumatura alpha; 0 = bordo netto.
            extra_alpha (np.ndarray | None): alpha aggiuntivo float32 [0..1] già alla
                dimensione del crop (es. mappa alpha predetta dal modello); combinato
                con l'alpha della maschera via np.maximum.
            precomputed_dist_out (np.ndarray | None): distance transform gia' calcolata
                (stessa forma 2D della maschera) da riusare per la sfumatura.

        Returns:
            np.ndarray: pezza RGBA C-contigua (float32 se is_float, altrimenti uint8).
        """
        channels = patch.shape[2]
        if crop_mask.ndim == 3:
            crop_mask = crop_mask[..., 0]

        # Alpha: interno opaco + sfumatura solo verso l'esterno (mai blur simmetrico).
        alpha = _build_outward_alpha(crop_mask, feather_px, precomputed_dist_out=precomputed_dist_out)
        if extra_alpha is not None:
            ea = np.asarray(extra_alpha, dtype=np.float32)
            if ea.ndim == 3:
                ea = ea[..., 0]
            if ea.shape[:2] == alpha.shape[:2]:
                alpha = np.maximum(alpha, np.clip(ea, 0.0, 1.0))

        out_dtype = np.float32 if is_float else np.uint8
        patch_rgba = np.empty((patch.shape[0], patch.shape[1], channels + 1), dtype=out_dtype)
        patch_rgba[:, :, :channels] = patch
        if is_float:
            patch_rgba[:, :, channels] = alpha.astype(np.float32)
        else:
            patch_rgba[:, :, channels] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(patch_rgba)

    def place_patch(self, full_img, patch, crop_mask, ctx, feather_px=0, extra_alpha=None):
        """Compone il risultato come pezza RGBA a dimensione piena.

        RGB = contenuto inpaintato (patch), A = maschera utente opaca con sfumatura
        solo verso l'esterno (`feather_px`). Fuori dalla regione di lavoro l'alpha è 0
        (trasparente): la pezza viene poi composta per trasparenza dal layer
        system sopra l'immagine originale.

        Args:
            full_img (np.ndarray): immagine completa (riferimento per dtype/dimensione).
            patch (np.ndarray): risultato della pipeline sulla regione cropped (HxWxC).
            crop_mask (np.ndarray): maschera della regione (stessa geometria di patch).
            ctx (PipelineContext): contesto con crop_coords/shift_x da extract().
            feather_px (int): raggio esterno della sfumatura alpha; 0 = bordo netto.
            extra_alpha (np.ndarray | None): alpha aggiuntivo float32 [0..1] già alla
                dimensione del crop (es. mappa alpha predetta dal modello); combinato
                con l'alpha della maschera via np.maximum.

        Returns:
            np.ndarray: immagine completa RGBA (float32 se la base è float32, altrimenti uint8).
        """
        h, w = full_img.shape[:2]
        is_float = (full_img.dtype == np.float32)
        patch_rgba = self.build_patch_rgba(patch, crop_mask, is_float, feather_px=feather_px, extra_alpha=extra_alpha)
        result = np.zeros((h, w, 4), dtype=np.float32 if is_float else np.uint8)
        x0, y0, x1, y1 = ctx.crop_coords
        result[y0:y1, x0:x1] = patch_rgba

        # Ripristino della rotazione wrap-around 360
        if ctx.shift_x != 0:
            result[:] = np.roll(result, -ctx.shift_x, axis=1)
        return result
