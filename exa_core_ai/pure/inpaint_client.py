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

import concurrent.futures
import json
import os
import tempfile
import time
import uuid

from .local_config_reader import LocalConfigReader
from .paths import get_bridge_log_path, get_default_runtime, make_progress_file_path
from .py_bridge import bridge, close_bridge, get_open_bridge
from .workers.projection import resolve_projection


_CHAIN_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='inpaint-chain')

# Unico motore di inpainting: SDXL 1.0 Inpainting 0.1 FP16 (T27), 4 moduli ONNX indipendenti.
SDXL_INPAINT_MODEL_NAME = 'SDXL 1.0 Inpainting 0.1 FP16'
_SDXL_MODULES = (
    ('unet', 'sdxl_inpaint_01_unet', ('unet.onnx', 'unet.bin')),
    ('vae', 'sdxl_vae_fp16', ('vae_encoder_fp16.onnx', 'vae_decoder_fp16.onnx')),
    ('prompts', 'sdxl_inpaint_01_prompts', ('sdxl_inpaint_prompts.safetensors',)),
    ('text_encoders', 'sdxl_text_encoders_fp16', (
        'text_encoder_1_fp16.onnx', 'text_encoder_2_fp16.onnx', 'text_encoder_2_fp16_w01.bin',
        os.path.join('tokenizer', 'vocab.json'), os.path.join('tokenizer', 'merges.txt'),
        os.path.join('tokenizer_2', 'vocab.json'), os.path.join('tokenizer_2', 'merges.txt'))),
)


def shutdown_executors():
    """Spegne l'executor della catena (e lo ricrea per una eventuale ri-registrazione)."""
    global _CHAIN_EXECUTOR
    try:
        _CHAIN_EXECUTOR.shutdown(wait=False)
    except Exception:
        pass
    _CHAIN_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='inpaint-chain')

# Unico motore di inpainting: SDXL 1.0 Inpainting 0.1 FP16 (T27), 4 moduli ONNX indipendenti.
SDXL_INPAINT_MODEL_NAME = 'SDXL 1.0 Inpainting 0.1 FP16'
_SDXL_MODULES = (
    ('unet', 'sdxl_inpaint_01_unet', ('unet.onnx', 'unet.bin')),
    ('vae', 'sdxl_vae_fp16', ('vae_encoder_fp16.onnx', 'vae_decoder_fp16.onnx')),
    ('prompts', 'sdxl_inpaint_01_prompts', ('sdxl_inpaint_prompts.safetensors',)),
    ('text_encoders', 'sdxl_text_encoders_fp16', (
        'text_encoder_1_fp16.onnx', 'text_encoder_2_fp16.onnx', 'text_encoder_2_fp16_w01.bin',
        os.path.join('tokenizer', 'vocab.json'), os.path.join('tokenizer', 'merges.txt'),
        os.path.join('tokenizer_2', 'vocab.json'), os.path.join('tokenizer_2', 'merges.txt'))),
)


def _chained(fut, fn):
    """Ritorna un Future che si risolve con il risultato (eventualmente incatenato) di fn(fut.result()).

    `fn` riceve il valore del future e restituisce il prossimo Future o un valore finale;
    la catena viene risolta in un thread dedicato, senza mai bloccare chi chiama.
    """
    def _run(f):
        value = fn(f.result())
        while isinstance(value, concurrent.futures.Future):
            value = value.result()
        return value

    return _CHAIN_EXECUTOR.submit(_run, fut)


def _resolve_progress_paths():
    """Risolvi (progress_file, log_path) con fallback su tempfile.gettempdir()."""
    try:
        progress_path = make_progress_file_path()
        log_path = get_bridge_log_path()
    except Exception:
        logs_dir = os.path.join(tempfile.gettempdir(), 'ExaCoreAi', 'logs')
        os.makedirs(os.path.join(logs_dir, 'progress'), exist_ok=True)
        progress_path = os.path.join(
            logs_dir, 'progress', f'inpaint_progress_{os.getpid()}_{uuid.uuid4().hex}.json'
        )
        log_path = os.path.join(logs_dir, 'bridge_stderr.log')
    return (progress_path, log_path)


def _safe_remove_file(path):
    """Rimuove un file temporaneo senza sollevare eccezioni (path locale, mai stato condiviso)."""
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def _safe_free_instance(instance_id):
    """Free a worker instance in the daemon from a background thread (never the main thread).

    bridge.free_instance triggers the daemon gc that destroys the ONNX session
    (unloading the model, freeing GB of VRAM): a slow operation that must not
    block Blender's main thread (freeze UI / native crash). Usa solo il bridge
    già aperto: dopo un teardown che lo ha chiuso non deve resuscitare un daemon.
    """
    try:
        instance = get_open_bridge()
        if instance is None:
            return
        instance.free_instance(instance_id)
    except Exception:
        pass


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


def _model_display_fallback(path, asset_name):
    """Nome leggibile di fallback: cartella modello (mai la versione o estensione archivio)."""
    norm = path.replace('\\', '/').rstrip('/')
    base = os.path.basename(norm)
    parent = os.path.basename(os.path.dirname(norm))
    candidate = parent if base and all(part.isdigit() for part in base.split('.')) else base
    if not candidate:
        candidate = asset_name or ''
    for suffix in ('.tar.gz', '.tar.xz', '.tar', '.zip', '.tgz'):
        if candidate.lower().endswith(suffix):
            candidate = candidate[:-len(suffix)]
            break
    return candidate


class InpaintClient:
    """Client puro (zero bpy): elenco modelli e inference orchestrata via bridge, con caching dell'istanza nel daemon."""

    def __init__(self):
        self._cached_model_path = None
        self._cached_instance_id = None
        self._pending_future = None
        self._daemon_alive = False  # False dopo cancel(): evita di ri-avviare un daemon per free_instance
        self._progress_path = None
        self._log_path = ''

    def release(self):
        """Libera l'istanza worker in cache (cambio modello o chiusura).

        La cache è azzerata SUBITO (atomicità): un nuovo job non può riusare l'istanza
        in fase di liberazione. Il free reale è deferito a un thread in background perché
        `bridge.free_instance` fa eseguire al daemon il gc che distrugge la sessione ONNX
        (unload del modello, free di GB di VRAM): un'operazione lenta che NON deve bloccare
        il main thread di Blender (freeze UI / crash nativo).
        """
        instance_id = self._cached_instance_id
        alive = self._daemon_alive
        progress_path = self._progress_path
        self._cached_instance_id = None
        self._cached_model_path = None
        self._daemon_alive = False
        self._pending_future = None
        self._progress_path = None
        if instance_id is not None and alive:
            _CHAIN_EXECUTOR.submit(_safe_free_instance, instance_id)
        if progress_path:
            # Variabile locale: non puo cancellare il progress file di un job successivo.
            _CHAIN_EXECUTOR.submit(_safe_remove_file, progress_path)
        # Chiude il bridge subprocess del daemon: restituisce subito al sistema operativo
        # la VRAM del contesto CUDA/cuDNN di ONNX Runtime e la RAM dell'heap glibc.
        _CHAIN_EXECUTOR.submit(close_bridge, get_default_runtime())

    @staticmethod
    def _installed_sdxl_bundle():
        """Bundle dei 4 moduli SDXL installati (dict path per modulo) oppure None se incompleto."""
        try:
            models = LocalConfigReader().get_models(model_type='inpainting')
        except (FileNotFoundError, KeyError, RuntimeError):
            return None
        paths = {m['name']: m.get('path') for m in models if m.get('path')}
        bundle = {}
        for key, module_name, required in _SDXL_MODULES:
            folder = paths.get(module_name)
            if not folder or not os.path.isdir(folder):
                return None
            if not all(os.path.isfile(os.path.join(folder, name)) for name in required):
                return None
            bundle[key] = folder
        return bundle

    def list_models(self):
        """Ritorna l'unico motore di inpainting disponibile: SDXL 1.0 Inpainting 0.1 FP16.

        Il 'path' è il bundle dei 4 moduli ONNX (unet, vae, prompts, text_encoders);
        lista vuota se il pacchetto non è installato/incompleto.
        """
        bundle = self._installed_sdxl_bundle()
        if bundle is None:
            return []
        return [{'name': SDXL_INPAINT_MODEL_NAME, 'path': bundle}]

    def _resolve_model_path(self, model_name, model_path):
        """Risolve il modello: path esplicito, bundle SDXL installato (unico motore), altrimenti lookup legacy."""
        if model_path:
            return model_path
        bundle = self._installed_sdxl_bundle()
        if bundle is not None:
            return bundle
        return LocalConfigReader().get_asset(model_name)

    @staticmethod
    def _resolve_upscaler_paths():
        """Percorsi espliciti dei modelli di upscaling dichiarati (local_config + service_config)."""
        try:
            models = LocalConfigReader().get_models(model_type='upscaling')
        except (FileNotFoundError, KeyError, RuntimeError):
            return None
        paths = []
        for model in models:
            path = model.get('path')
            if path and os.path.exists(path):
                paths.append(path)
        return paths or None

    def _get_or_create_worker(self, model_path):
        """Istanzia (o riusa) l'ImagePipelineWorker nel daemon per model_path."""
        if self._cached_instance_id is not None and self._cached_model_path == model_path:
            return self._cached_instance_id
        self.release()
        instance_id = bridge.instantiate(
            module='pipeline_worker',
            class_name='ImagePipelineWorker',
            args=(model_path, None, '', self._resolve_upscaler_paths()),
        )
        self._cached_model_path = model_path
        self._cached_instance_id = instance_id
        self._daemon_alive = True
        return instance_id

    def inpaint(self, model_name, image_bytes, mask_bytes, shape,
                dtype="uint8", wrap_x=False, prompt="", feather_px=16,
                target_size=None, model_path=None, release_after: bool = True,
                engine_options=None, projection=None):
        """Esegue la pipeline sul worker in cache (istanza riusata finché il modello non cambia).

        Args:
            model_name (str): nome del modello come registrato in list_models()/config.
            model_path (str | None): percorso esplicito del modello (prende il posto della lookup by name).
            release_after (bool): se True, libera l'istanza al termine dell'inferenza
                restituingendo subito RAM/VRAM a Blender (default True).
            projection (str | None): proiezione esplicita ('flat' | 'equirectangular');
                quando None viene letta da engine_options oppure dedotta da wrap_x.

        Returns:
            tuple: (result_bytes, result_dtype_str, result_shape).
        """
        if projection is None and engine_options is not None:
            projection = engine_options.get('projection')
        projection, wrap_x = resolve_projection(projection, wrap_x=wrap_x)
        model_path = self._resolve_model_path(model_name, model_path)
        instance_id = self._get_or_create_worker(model_path)
        kwargs = {
            'image_dtype': dtype,
            'shape': shape,
            'prompt': prompt,
            'target_size': target_size,
            'wrap_x': wrap_x,
            'projection': projection,
            'feather_px': feather_px,
        }
        if engine_options is not None:
            kwargs['engine_options'] = engine_options
        try:
            return bridge.call_method(instance_id, 'run', args=(image_bytes, mask_bytes), kwargs=kwargs)
        except Exception:
            # Errore di inference: l'istanza è potenzialmente corrotta, si libera al prossimo tentativo
            self.release()
            raise
        finally:
            if release_after:
                self.release()

    # ------------------------------------------------------------------
    # API async a 3 passi (prepare -> infer -> finish): ogni chiamata restituisce
    # un concurrent.futures.Future (worker nel processo isolato, main thread libero).
    # L'istanza worker resta viva tra i 3 passi; release() solo al termine.
    # ------------------------------------------------------------------
    def _require_instance(self):
        if self._cached_instance_id is None or not self._daemon_alive:
            raise RuntimeError('Nessun job in corso: chiamare prima inpaint_prepare().')
        return self._cached_instance_id

    def inpaint_prepare(self, model_name, image_bytes, mask_bytes, shape,
                        dtype='uint8', wrap_x=False, feather_px=0, model_path=None,
                        engine_options=None, image_shm=None, mask_shm=None, projection=None):
        """Fase 1 (preprocess) in background. Restituisce un Future.

        feather_px: raggio esterno della sfumatura inoltrato a prepare_step
        (pad minimo del crop + dilatazione della maschera di inference).
        projection: proiezione esplicita ('flat' | 'equirectangular'); quando None
        viene letta da engine_options oppure dedotta da wrap_x.

        image_shm/mask_shm (dict {name, shape, dtype}) sono il trasporto primario in RAM;
        image_bytes/mask_bytes restano il trasporto di fallback (byte grezzi).

        Se l'istanza worker non è già calda, l'instantiation (caricamento modello)
        resta asincrona e la catena si risolve con il risultato di prepare_step.
        """
        if projection is None and engine_options is not None:
            projection = engine_options.get('projection')
        projection, wrap_x = resolve_projection(projection, wrap_x=wrap_x)
        model_path = self._resolve_model_path(model_name, model_path)
        kwargs = {'image_dtype': dtype, 'shape': shape, 'wrap_x': wrap_x,
                  'projection': projection, 'feather_px': feather_px}
        if engine_options is not None:
            kwargs['engine_options'] = engine_options
        if image_shm is not None:
            kwargs['image_shm'] = image_shm
        if mask_shm is not None:
            kwargs['mask_shm'] = mask_shm

        progress_path, log_path = _resolve_progress_paths()
        self._progress_path = progress_path
        self._log_path = log_path
        initial_state = {
            'phase': 'init',
            'stage': 'init',
            'label': 'Starting AI worker...',
            'step': 0,
            'total_steps': 0,
            'percent': 0,
            'stage_started_at': time.time(),
            'log_path': log_path,
        }

        def _prepare(instance_id):
            return bridge.call_method(instance_id, 'prepare_step',
                                      args=(image_bytes, mask_bytes), kwargs=kwargs, sync=False)

        if self._cached_instance_id is not None and self._cached_model_path == model_path and self._daemon_alive:
            # Istanza calda: aggiorna i path del reporter e pubblica lo stato iniziale prima del lavoro.
            try:
                with open(progress_path, 'w', encoding='utf-8') as fp:
                    json.dump(initial_state, fp)
            except OSError:
                pass
            kwargs['progress_file'] = progress_path
            kwargs['log_path'] = log_path
            self._pending_future = _prepare(self._cached_instance_id)
            return self._pending_future

        # Nuova istanza worker: instantiation + prepare in catena (mai il main thread).
        # Libera l'eventuale istanza precedente SOLO se esiste: un release() a vuoto
        # deferisce close_bridge in background che, correndo dopo l'instantiate,
        # spegnerebbe il daemon appena creato e farebbe perdere l'istanza nel worker
        # (KeyError su active_instances).
        if self._cached_instance_id is not None:
            self.release()
        self._pending_future = None
        try:
            os.makedirs(os.path.dirname(progress_path), exist_ok=True)
            with open(progress_path, 'w', encoding='utf-8') as fp:
                json.dump(initial_state, fp)
        except OSError:
            pass
        instantiate_fut = bridge.instantiate(
            module='pipeline_worker',
            class_name='ImagePipelineWorker',
            args=(model_path, progress_path, log_path, self._resolve_upscaler_paths()),
            sync=False,
        )

        def _on_instantiated(data):
            instance_id = data['instance_id'] if isinstance(data, dict) else data
            self._cached_model_path = model_path
            self._cached_instance_id = instance_id
            self._daemon_alive = True
            return _prepare(instance_id)

        self._pending_future = _chained(instantiate_fut, _on_instantiated)
        return self._pending_future

    def inpaint_infer(self, prompt='', engine_options=None):
        """Fase 2 (inference GPU) in background. Restituisce un Future."""
        instance_id = self._require_instance()
        kwargs = {'prompt': prompt}
        if engine_options is not None:
            kwargs['engine_options'] = engine_options
        return bridge.call_method(instance_id, 'infer_step', kwargs=kwargs, sync=False)

    def inpaint_finish(self, feather_px=16, target_size=None, return_cropped=False, engine_options=None):
        """Fase 3 (postprocess) in background.

        Restituisce un Future che si risolve con (result_bytes, result_dtype_str, result_shape);
        con return_cropped=True si risolve con il dict del worker:
        {'patch_shm': {name, shape, dtype} | None, 'dtype': str, 'shape': tuple,
         'placement': dict | None, 'uv_bounds': (u0, v0, u_span, v_span) | None}.
        """
        instance_id = self._require_instance()
        kwargs = {'target_size': target_size, 'feather_px': feather_px, 'return_cropped': return_cropped}
        if engine_options is not None:
            kwargs['engine_options'] = engine_options
        return bridge.call_method(instance_id, 'finish_step', kwargs=kwargs, sync=False)

    def get_progress(self):
        """Legge e restituisce il dict dello stato live del job dal progress_file (None se assente/invalido)."""
        if not self._progress_path:
            return None
        try:
            with open(self._progress_path, 'r', encoding='utf-8') as fp:
                data = json.load(fp)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def cancel(self):
        """Annulla il job in corso: chiude il bridge del runtime (processo worker incluso) e azzera la cache.

        Usa close_bridge() (mai bridge.close(): lascerebbe l'istanza con ThreadPoolExecutor
        spento nei registri, rompendo il run successivo). Idempotente, non solleva eccezioni.
        """
        try:
            close_bridge(get_default_runtime())
        except Exception:
            pass

        pending = getattr(self, '_pending_future', None)
        self._pending_future = None
        if pending is not None:
            # Drena il future in volo (il processo è appena stato chiuso: si risolve subito con errore)
            try:
                pending.result(timeout=2.0)
            except Exception:
                pass

        self._cached_instance_id = None
        self._cached_model_path = None
        self._daemon_alive = False
