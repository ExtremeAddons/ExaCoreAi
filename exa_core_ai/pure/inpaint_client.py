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

import json
import os

from .local_config_reader import LocalConfigReader
from .py_bridge import bridge


def _read_manifest_label(model_path, fallback):
    """Legge il campo 'label' dal model_manifest.json del modello (o <nome>.json per file singoli)."""
    manifest_path = os.path.join(model_path, 'model_manifest.json') if os.path.isdir(model_path) else '{}.json'.format(os.path.splitext(model_path)[0])
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, 'r', encoding='utf-8') as f:
                label = json.load(f).get('label')
                if label:
                    return str(label)
        except Exception:
            pass
    return fallback


class InpaintClient:
    """Client puro (zero bpy): elenco modelli e inference orchestrata via bridge, con caching dell'istanza nel daemon."""

    def __init__(self):
        self._cached_model_path = None
        self._cached_instance_id = None

    def release(self):
        """Libera l'istanza worker in cache (cambio modello o chiusura)."""
        if self._cached_instance_id is not None:
            try:
                bridge.free_instance(self._cached_instance_id)
            except Exception:
                pass
            self._cached_instance_id = None
            self._cached_model_path = None

    def list_models(self):
        """Ritorna i modelli di inpainting installati ([] se la config non c'è).

        Supporta modelli ONNX a file singolo (LaMa) e modelli a cartella
        (es. OSOR SDXL: cartella con unet.onnx, oppure asset `unet.onnx`);
        il nome in UI viene dal 'label' del manifest quando presente.
        """
        try:
            models = LocalConfigReader().get_models(model_type='inpainting')
        except (FileNotFoundError, KeyError, RuntimeError):
            return []

        results = []
        seen = set()
        for m in models:
            name, path = m['name'], m['path']
            norm = path.replace('\\', '/').rstrip('/')
            if os.path.isdir(path):
                key = ('folder', norm)
                fallback = os.path.basename(norm) or name
                display = _read_manifest_label(path, fallback)
                target = path
            elif name.lower().endswith('unet.onnx'):
                folder = os.path.dirname(path)
                key = ('folder', os.path.dirname(norm))
                fallback = os.path.basename(folder)
                display = _read_manifest_label(folder, fallback)
                target = folder
            else:
                if not name.lower().endswith('.onnx'):
                    continue
                key = ('file', norm)
                display = _read_manifest_label(path, name)
                target = path
            if key in seen:
                continue
            seen.add(key)
            results.append({'name': display, 'path': target})
        return results

    def _get_or_create_worker(self, model_path):
        """Istanzia (o riusa) l'ImagePipelineWorker nel daemon per model_path."""
        if self._cached_instance_id is not None and self._cached_model_path == model_path:
            return self._cached_instance_id
        self.release()
        instance_id = bridge.instantiate(
            module='pipeline_worker',
            class_name='ImagePipelineWorker',
            args=(model_path,),
        )
        self._cached_model_path = model_path
        self._cached_instance_id = instance_id
        return instance_id

    def inpaint(self, model_name, image_bytes, mask_bytes, shape,
                dtype="uint8", wrap_x=False, prompt="", feather_px=16,
                target_size=None, model_path=None):
        """Esegue la pipeline sul worker in cache (istanza riusata finché il modello non cambia).

        Args:
            model_name (str): nome del modello come registrato in list_models()/config.
            model_path (str | None): percorso esplicito del modello (prende il posto della lookup by name).

        Returns:
            tuple: (result_bytes, result_dtype_str, result_shape).
        """
        if model_path is None:
            model_path = LocalConfigReader().get_asset(model_name)
        instance_id = self._get_or_create_worker(model_path)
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
                },
            )
        except Exception:
            # Errore di inference: l'istanza è potenzialmente corrotta, si libera al prossimo tentativo
            self.release()
            raise
