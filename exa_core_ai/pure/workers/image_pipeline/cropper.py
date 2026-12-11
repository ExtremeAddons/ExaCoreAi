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


import numpy as np
from PIL import Image, ImageFilter


class RegionCropper:
    """Estrae la regione di lavoro attorno alla maschera e ricompone il risultato con alpha morbido."""

    def extract(self, img_arr, mask_arr, ctx, min_side=1024, pad_ratio=0.35, wrap_x=False):
        """Taglia una finestra quadrata attorno alla maschera.

        Args:
            img_arr (np.ndarray): immagine sorgente HxWxC.
            mask_arr (np.ndarray): maschera HxW (o HxWx1), 255 = area da processare.
            ctx (PipelineContext): contesto da aggiornare con crop/shift.
            min_side (int): lato minimo della finestra di lavoro.
            pad_ratio (float): margine relativo (frazione della bbox) aggiunto su ogni lato.
            wrap_x (bool): se la maschera tocca il bordo 0/larghezza-1, centra la giunzione 360.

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

        # Wrap-around 360: maschera a cavallo della giunzione -> ruota l'asse X al centro
        if wrap_x and (np.any(work_mask[:, 0] > 0) or np.any(work_mask[:, w - 1] > 0)):
            shift = w // 2
            work_img = np.ascontiguousarray(np.roll(work_img, shift, axis=1))
            work_mask = np.ascontiguousarray(np.roll(work_mask, shift, axis=1))
            ctx.shift_x = shift

        ys, xs = np.where(work_mask > 0)
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())

        # Margine proporzionale alla bbox su ogni lato
        pad_y = max(1, int((y_max - y_min + 1) * pad_ratio))
        pad_x = max(1, int((x_max - x_min + 1) * pad_ratio))
        padded_h = (y_max - y_min + 1) + 2 * pad_y
        padded_w = (x_max - x_min + 1) + 2 * pad_x

        side = int(min(max(min_side, max(padded_h, padded_w)), h, w))
        cy = (y_min + y_max) // 2
        cx = (x_min + x_max) // 2

        # Finestra centrata sul centro della maschera, clampata ai bordi dell'immagine
        y0 = int(np.clip(cy - side // 2, 0, max(0, h - side)))
        x0 = int(np.clip(cx - side // 2, 0, max(0, w - side)))
        y1 = y0 + side
        x1 = x0 + side

        ctx.crop_coords = (x0, y0, x1, y1)
        ctx.crop_size = (side, side)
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

        # Alpha morbido [0..1] dal blur gaussiano della maschera
        mask_pil = Image.fromarray(crop_mask)
        alpha = np.array(mask_pil.filter(ImageFilter.GaussianBlur(radius=feather_px))).astype(np.float32) / 255.0
        alpha = alpha[..., None]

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

    def place_patch(self, full_img, patch, crop_mask, ctx, feather_px=0):
        """Compone il risultato come pezza RGBA a dimensione piena.

        RGB = contenuto inpaintato (patch), A = maschera utente (eventualmente
        sfumata di `feather_px`). Fuori dalla regione di lavoro l'alpha è 0
        (trasparente): la pezza viene poi composta per trasparenza dal layer
        system sopra l'immagine originale.

        Args:
            full_img (np.ndarray): immagine completa (riferimento per dtype/dimensione).
            patch (np.ndarray): risultato della pipeline sulla regione cropped (HxWxC).
            crop_mask (np.ndarray): maschera della regione (stessa geometria di patch).
            ctx (PipelineContext): contesto con crop_coords/shift_x da extract().
            feather_px (int): raggio del blur gaussiano per l'alpha; 0 = bordo netto.

        Returns:
            np.ndarray: immagine completa RGBA (float32 se la base è float32, altrimenti uint8).
        """
        h, w = full_img.shape[:2]
        channels = patch.shape[2]
        if crop_mask.ndim == 3:
            crop_mask = crop_mask[..., 0]

        # Alpha: maschera netta (feather 0) o sfumata con blur gaussiano.
        if feather_px and feather_px > 0:
            alpha_u8 = np.array(
                Image.fromarray(crop_mask).filter(ImageFilter.GaussianBlur(radius=feather_px))
            )
        else:
            alpha_u8 = np.ascontiguousarray(crop_mask)

        is_float = (full_img.dtype == np.float32)
        result = np.zeros((h, w, channels + 1), dtype=np.float32 if is_float else np.uint8)
        x0, y0, x1, y1 = ctx.crop_coords
        result[y0:y1, x0:x1, :channels] = patch
        if is_float:
            result[y0:y1, x0:x1, channels] = alpha_u8.astype(np.float32) / 255.0
        else:
            result[y0:y1, x0:x1, channels] = alpha_u8.astype(np.uint8)

        # Ripristino della rotazione wrap-around 360
        if ctx.shift_x != 0:
            result[:] = np.roll(result, -ctx.shift_x, axis=1)
        return result
