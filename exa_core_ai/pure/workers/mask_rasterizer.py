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

_TREE_DESC = "MaskRasterizer: rasterizza i poligoni del lazo in maschera grigia uint8 (PIL, wrap-around equirettangolare, fori sottrattivi)."

from PIL import Image, ImageDraw, ImageFilter


def _wrap_copies(polygon, width):
    """Copie shiftate ±width di un poligono a cavallo del seam equirettangolare.

    Restituisce la lista (vuota se il poligono non tocca i bordi verticali) delle
    traslazioni da aggiungere al raster quando `wrap_around` è attivo.
    """
    xs = [x for x, y in polygon]
    copies = []
    margin = max(1, int(width * 0.05))
    if min(xs) < margin:
        copies.append([(x + width, y) for x, y in polygon])
    if max(xs) > width - margin:
        copies.append([(x - width, y) for x, y in polygon])
    return copies


class MaskRasterizer:
    """Rasterizza poligoni (lazo/brush) in una maschera grigia uint8.

    Esegue nel Python isolato di exa_core_ai: qui PIL è disponibile,
    lato addon no. I punti in ingresso sono già in pixel (flip Y applicato
    dal chiamante) e possono essere FUORI da [0, W]x[0, H] quando il lazo
    attraversa il seam equirettangolare (coordinate RAW, senza modulo).
    """

    def rasterize(self, polygons, width, height, wrap_around=False, blur=0, expand=0, holes=None):
        """Disegna i poligoni su una maschera nera e restituisce i byte grezzi.

        Args:
            polygons (list): lista di poligoni; ogni poligono è una lista di
                tuple ``(x, y)`` in pixel (coordinate RAW, flip Y già fatto).
            width (int): larghezza della maschera in pixel.
            height (int): altezza della maschera in pixel.
            wrap_around (bool): se True e un poligono tocca un bordo verticale,
                disegna anche copie shiftate di ±width per il wrap-around
                equirettangolare (seam left/right).
            blur (int): raggio del GaussianBlur applicato dopo il fill;
                0 = nessun blur.
            expand (int): dilatazione (>0) o erosione (<0) della maschera in
                pixel; 0 = nessuna modifica.
            holes (list | None): contratto IPC (pickled) — lista PIATTA di
                poligoni-foro ``list[list[tuple[int, int]]] | None``, ognuno
                con almeno 3 vertici in coordinate pixel (flip Y già fatto).
                Ogni foro è disegnato con ``fill=0`` (sottrazione) sulla stessa
                maschera, con la stessa logica di wrap-around dei poligoni
                additivi; applicato PRIMA di ``expand``/``blur``.
                None (default) = nessun foro (retrocompatibilità).

        Returns:
            bytes: maschera grigia uint8 (W x H), 255 = area da inpaintare.
        """
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)

        all_polygons = []
        for polygon in polygons:
            if not polygon or len(polygon) < 3:
                continue

            all_polygons.append(polygon)

            # Shifted copies per il wrap-around equirettangolare:
            # se il poligono tocca un bordo verticale, disegna anche la copia
            # shiftata sull'altro lato (PIL clippa automaticamente fuori dai bordi)
            if wrap_around:
                all_polygons.extend(_wrap_copies(polygon, width))

        for polygon in all_polygons:
            draw.polygon(polygon, fill=255)

        # Fori interni (sottrazione): stessa logica di wrap-around dei poligoni
        # additivi, disegnati con fill=0 sulla stessa immagine.
        if holes:
            hole_fill = []
            for hole in holes:
                if not hole or len(hole) < 3:
                    continue
                hole_fill.append(hole)
                if wrap_around:
                    hole_fill.extend(_wrap_copies(hole, width))
            for hole in hole_fill:
                draw.polygon(hole, fill=0)

        # Dilatazione/erosione morfologica della maschera (MaxFilter = dilata,
        # MinFilter = erode). Kernel di lato 2*|expand|+1 ≈ spostamento di |expand| px.
        if expand:
            kernel = 2 * abs(int(expand)) + 1
            if expand > 0:
                mask = mask.filter(ImageFilter.MaxFilter(kernel))
            else:
                mask = mask.filter(ImageFilter.MinFilter(kernel))

        if blur and blur > 0:
            mask = mask.filter(ImageFilter.GaussianBlur(radius=blur))
            # Sogliatura per mantenere la maschera binaria dopo il blur
            mask = mask.point(lambda v: 255 if v > 127 else 0)

        return mask.tobytes()
