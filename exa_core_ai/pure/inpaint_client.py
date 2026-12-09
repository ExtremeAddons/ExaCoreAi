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

_TREE_DESC = "InpaintClient: client puro per elencare modelli ONNX ed eseguire LaMa via bridge (zero bpy)."


from .local_config_reader import LocalConfigReader
from .py_bridge import bridge


class InpaintClient:
    """Client puro (zero bpy) per l'inpainting: elenco modelli e inference LaMa via bridge."""

    def list_models(self) -> list:
        """Ritorna i modelli ONNX di inpainting installati ([] se la config non c'è)."""
        try:
            return LocalConfigReader().get_models(model_type='inpainting', model_format='onnx')
        except (FileNotFoundError, KeyError, RuntimeError):
            return []

    def inpaint(self, model_name: str, image_bytes: bytes, mask_bytes: bytes, shape: tuple) -> bytes:
        """Istanzia LamaInpainter nel worker, esegue l'inference e libera sempre l'istanza."""
        model_path = LocalConfigReader().get_asset(model_name)
        instance_id = bridge.instantiate(
            module='lama_handler',
            class_name='LamaInpainter',
            args=(model_path,)
        )
        try:
            return bridge.call_method(
                instance_id,
                'inpaint',
                args=(image_bytes, mask_bytes, shape)
            )
        finally:
            try:
                bridge.free_instance(instance_id)
            except Exception:
                pass
