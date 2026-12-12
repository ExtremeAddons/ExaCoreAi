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

_TREE_DESC = "PipelineContext: stato dati di una singola esecuzione della pipeline (HDR, crop, shift, scale)."


from dataclasses import dataclass


@dataclass
class PipelineContext:
    """Stato condiviso dei passaggi di una singola esecuzione della pipeline."""
    is_float: bool = False  # True se la sorgente è float32 lineare (anche con picco <= 1.0)
    is_hdr: bool = False
    hdr_max: float = 0.0  # picco reale del crop compresso da forward(); limita l'espansione Reinhard in inverse()
    exposure_scale: float = 1.0
    original_shape: tuple = ()
    crop_coords: tuple | None = None  # (x0, y0, x1, y1)
    crop_size: tuple | None = None    # (w, h)
    shift_x: int = 0
    scale_ratio: float = 1.0
