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

_TREE_DESC = "BaseAIEngine: interfaccia astratta dei modelli AI (native_size + infer su buffer uint8 + auto-detect)."


from abc import ABC, abstractmethod


class BaseAIEngine(ABC):
    """Contratto comune a tutti i modelli AI usati dalla pipeline (zero bpy)."""

    supports_rectangular: bool = False
    dilate_mask_for_feather: bool = True

    @classmethod
    def can_handle(cls, model_path):
        """Restituisce True se questo engine e in grado di caricare model_path."""
        return False

    @property
    @abstractmethod
    def native_size(self):
        """Dimensione nativa del modello (width, height); None se dinamica."""
        raise NotImplementedError

    @abstractmethod
    def infer(self, image_u8=None, mask_u8=None, prompt="", **kwargs):
        """Esegue l'inferenza su buffer uint8 e restituisce un'immagine uint8 HxWxC.

        Args:
            image_u8 (np.ndarray | None): immagine sorgente uint8 HxWxC.
            mask_u8 (np.ndarray | None): maschera uint8 HxW, 255 = area da generare.
            prompt (str): prompt testuale (motore di generazione; ignorato dagli inpainter puri).
            **kwargs: parametri aggiuntivi specifici del modello.

        Returns:
            np.ndarray: immagine uint8 HxWxC.
        """
        raise NotImplementedError

    def release_models(self):
        """Rilascia i modelli/pesi in memoria (picco VRAM/RAM) al confine infer->finish.

        Default: no-op (motori senza sessione persistente fra le inference). L'orchestratore
        lo invoca dopo l'ultima inference del job, così il picco del modello di inpainting
        non si somma mai a quello dell'upscaler. I modelli che vogliono essere ricaricati
        alla domanda sovrascrivono questo metodo e renderizzano la sessione in lazy.
        """
        return None
