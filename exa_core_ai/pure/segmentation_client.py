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

_TREE_DESC = ('SegmentationClient: client puro (zero bpy) per la segmentazione interattiva SAM 2.1 '
              'via bridge: discovery del modello, prepare asincrono e predict_point sincrono.')

import concurrent.futures
import os

from .local_config_reader import LocalConfigReader
from .paths import get_core_dir
from .py_bridge import bridge
from .workers.projection import resolve_projection

_SEG_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix='sam2_chain')


def shutdown_executors():
    """Spegne l'executor della segmentazione (e lo ricrea per una eventuale ri-registrazione)."""
    global _SEG_EXECUTOR
    try:
        _SEG_EXECUTOR.shutdown(wait=False)
    except Exception:
        pass
    _SEG_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix='sam2_chain')


def _is_valid_model_folder(path):
    """True se `path` è una cartella con encoder (fp16 o fp32) + decoder SAM 2.1."""
    if not path or not os.path.isdir(path):
        return False
    has_encoder = (os.path.isfile(os.path.join(path, 'vision_encoder_fp16.onnx'))
                   or os.path.isfile(os.path.join(path, 'vision_encoder.onnx')))
    has_decoder = os.path.isfile(os.path.join(path, 'prompt_encoder_mask_decoder.onnx'))
    return has_encoder and has_decoder


def discover_segmentation_model():
    """Trova la cartella del modello SAM 2.1 (encoder + decoder) oppure None.

    Prima la LocalConfigReader (asset registrati con model_type='segmentation'),
    poi una scansione a profondità 2 di <core_dir>/models/segmentation/.
    """
    try:
        reader = LocalConfigReader()
        if reader.is_available():
            models = reader.get_models(model_type='segmentation')
            for m in models:
                path = m['path']
                if _is_valid_model_folder(path):
                    return path
                # Un asset registrato può puntare a un file ONNX dentro la cartella modello.
                candidate = os.path.dirname(path)
                if _is_valid_model_folder(candidate):
                    return candidate
    except (FileNotFoundError, KeyError, RuntimeError):
        pass

    try:
        root = os.path.join(get_core_dir(), 'models', 'segmentation')
    except RuntimeError:
        return None
    if not os.path.isdir(root):
        return None
    # Profondità 2: <root>/<modello>/ oppure <root>/<sottocartella>/<modello>/.
    for dirpath, dirnames, _filenames in os.walk(root):
        if _is_valid_model_folder(dirpath):
            return dirpath
        rel = os.path.relpath(dirpath, root)
        depth = 0 if rel == '.' else rel.count(os.sep) + 1
        if depth >= 2:
            dirnames[:] = []
    return None


def _worker_prepare(client, model_dir, image_shm, shape, dtype, wrap_x, projection=None):
    """Sequenza sincrona nel thread dell'executor: istanzia (o riusa) il worker e codifica."""
    if (client._cached_instance_id is not None and client._cached_model_path == model_dir):
        instance_id = client._cached_instance_id
    else:
        if client._cached_instance_id is not None:
            try:
                bridge.call_method(client._cached_instance_id, 'release', sync=True)
                bridge.free_instance(client._cached_instance_id, sync=True)
            except Exception:
                pass
            client._cached_instance_id = None
        instance_id = bridge.instantiate(
            module='sam2_worker',
            class_name='Sam2Worker',
            args=(model_dir,),
            sync=True,
        )
        client._cached_instance_id = instance_id
        client._cached_model_path = model_dir
    return bridge.call_method(
        instance_id, 'encode_image',
        kwargs={
            'image_shm': image_shm,
            'shape': shape,
            'image_dtype': dtype,
            'wrap_x': bool(wrap_x),
            'projection': projection,
        },
        sync=True,
    )


class SegmentationClient:
    """Client puro (zero bpy) per la segmentazione SAM 2.1: prepare asincrono + predict sincrono."""

    def __init__(self):
        self._cached_model_path = None
        self._cached_instance_id = None
        self._prepare_future = None

    def is_available(self):
        """True se il modello SAM 2.1 è raggiungibile e il bridge è installato."""
        if discover_segmentation_model() is None:
            return False
        try:
            return bool(bridge)
        except Exception:
            return False

    def prepare_image_async(self, image_shm, shape, dtype='float32', wrap_x=False, projection=None):
        """Codifica l'immagine in background (encoder una volta sola). Restituisce un Future.

        image_shm: descrittore SharedMemory {'name','shape','dtype'} (trasporto primario in RAM);
        shape/dtype servono al worker per ricostruire l'array. Il modello viene risolto al volo.
        projection: proiezione esplicita ('flat' | 'equirectangular'); quando None viene
        dedotta dal legacy wrap_x.
        """
        projection, wrap_x = resolve_projection(projection, wrap_x=wrap_x)
        model_dir = discover_segmentation_model()
        if model_dir is None:
            raise RuntimeError('Modello SAM 2.1 non trovato (encoder + decoder assenti).')
        self._prepare_future = _SEG_EXECUTOR.submit(
            _worker_prepare, self, model_dir, image_shm, shape, dtype, wrap_x, projection
        )
        return self._prepare_future

    def predict_point(self, u, v, view_uv=None, dilate_px=1, min_verts=4,
                      target_max_verts=18, hard_max_verts=64):
        """Segmenta il punto (u, v) normalizzato sull'immagine già preparata (sincrono).

        `view_uv` ((u_min, v_min, u_max, v_max) dell'inquadratura utente) attiva il
        ramo crop 1:1 guidato dalla vista quando il worker ha la GPU disponibile.
        `dilate_px` default 1: margine di sicurezza esterno di ~1 px (allinea il
        worker e include bordi morbidi/ombre).
        """
        if self._cached_instance_id is None:
            raise RuntimeError('Nessuna immagine preparata: chiamare prima prepare_image_async().')
        return bridge.call_method(
            self._cached_instance_id, 'predict_point',
            args=(float(u), float(v)),
            kwargs={
                'view_uv': view_uv,
                'dilate_px': dilate_px,
                'min_verts': min_verts,
                'target_max_verts': target_max_verts,
                'hard_max_verts': hard_max_verts,
            },
            sync=True,
        )

    def predict_points(self, points_uv, labels, view_uv=None, dilate_px=1, min_verts=4,
                       target_max_verts=18, hard_max_verts=64):
        """Segmenta N punti etichettati (label 1 = aggiungi, 0 = escludi) sull'immagine preparata.

        Inoltra la chiamata sincrona `predict_points` al worker isolato; `view_uv`
        e `dilate_px` hanno lo stesso significato di `predict_point`.
        """
        if self._cached_instance_id is None:
            raise RuntimeError('Nessuna immagine preparata: chiamare prima prepare_image_async().')
        return bridge.call_method(
            self._cached_instance_id, 'predict_points',
            args=(list(points_uv), list(labels)),
            kwargs={
                'view_uv': view_uv,
                'dilate_px': dilate_px,
                'min_verts': min_verts,
                'target_max_verts': target_max_verts,
                'hard_max_verts': hard_max_verts,
            },
            sync=True,
        )

    def release(self):
        """Libera RAM/VRAM in modo sincrono (prima di avviare altri engine ONNX), senza uccidere il daemon.

        Se un prepare è ancora in volo lo attende brevemente; poi release + free_instance
        sincroni sul worker così le sessioni ONNX sono davvero chiuse al ritorno della chiamata.
        """
        pending = self._prepare_future
        self._prepare_future = None
        if pending is not None:
            try:
                pending.result(timeout=2.0)
            except Exception:
                pass

        instance_id = self._cached_instance_id
        self._cached_instance_id = None
        self._cached_model_path = None
        if instance_id is not None:
            try:
                bridge.call_method(instance_id, 'release', sync=True)
            except Exception:
                pass
            try:
                bridge.free_instance(instance_id, sync=True)
            except Exception:
                pass
