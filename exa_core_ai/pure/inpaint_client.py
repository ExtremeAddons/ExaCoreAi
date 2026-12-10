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

_TREE_DESC = "InpaintClient: client puro per l'orchestratore image AI (modelli ONNX + cartella) via bridge (zero bpy)."


import os

from .local_config_reader import LocalConfigReader
from .py_bridge import bridge


class InpaintClient:
    """Client puro (zero bpy) per l'image AI: elenco modelli e inference orchestrata via bridge."""

    def list_models(self) -> list:
        """Ritorna i modelli di inpainting installati ([] se la config non c'è).

        Supporta modelli ONNX a file singolo (LaMa) e modelli a cartella
        (es. OSOR SDXL: cartella con unet.onnx, oppure asset `unet.onnx`).
        """
        try:
            models = LocalConfigReader().get_models(model_type='inpainting')
        except (FileNotFoundError, KeyError, RuntimeError):
            return []

        results = []
        seen = set()
        for m in models:
            name, path = m['name'], m['path']
            norm = path.replace('\\', '/')
            if os.path.isdir(path):
                # Asset registrato come cartella modello (OSOR SDXL)
                key = ('folder', os.path.dirname(norm))
                display = os.path.basename(os.path.dirname(norm)) or name
                target = path
            elif name.lower().endswith('unet.onnx'):
                # Asset `unet.onnx` dentro una cartella modello: espone la cartella
                folder = os.path.dirname(path)
                key = ('folder', os.path.dirname(norm))
                display = os.path.basename(folder)
                target = folder
            else:
                if not name.lower().endswith('.onnx'):
                    continue
                key = ('file', norm)
                display = name
                target = path
            if key in seen:
                continue
            seen.add(key)
            results.append({'name': display, 'path': target})
        return results

    def inpaint(self, model_name: str, image_bytes: bytes, mask_bytes: bytes, shape: tuple,
                dtype: str = "uint8", wrap_x: bool = False, prompt: str = "", feather_px: int = 16,
                target_size=None, model_path: str = None) -> tuple:
        """Istanzia ImagePipelineWorker nel worker, esegue la pipeline e libera sempre l'istanza.

        Args:
            model_name (str): nome del modello come registrato in list_models()/config.
            model_path (str | None): percorso esplicito del modello (prende il posto della lookup by name).

        Returns:
            tuple: (result_bytes, result_dtype_str, result_shape).
        """
        if model_path is None:
            model_path = LocalConfigReader().get_asset(model_name)
        instance_id = bridge.instantiate(
            module='pipeline_worker',
            class_name='ImagePipelineWorker',
            args=(model_path,)
        )
        try:
            return bridge.call_method(
                instance_id,
                'run',
                args=(image_bytes, mask_bytes),
                kwargs={
                    'image_dtype': dtype,
                    'shape': shape,
                    'prompt': prompt,
                    'target_size': target_size,
                    'wrap_x': wrap_x,
                    'feather_px': feather_px,
                }
            )
        finally:
            try:
                bridge.free_instance(instance_id)
            except Exception:
                pass
