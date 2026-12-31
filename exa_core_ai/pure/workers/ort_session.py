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

_TREE_DESC = 'create_ort_session: factory unica ONNX Runtime con preload DLL CUDA/cuDNN, opzioni per backend e fallback CPU.'
import gc
import hashlib
import os
import sys
import tempfile
import time
import onnxruntime as ort


_LARGE_MODEL_BYTES = 200 * 1024 * 1024


def resolve_hardware_policy():
    """Restituisce (HardwareProfile, ExecutionPolicy) usando la cache di processo dello scanner."""
    try:
        from exa_core_ai.pure.installer import graphic_scanner
    except Exception:
        pure_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if os.path.basename(pure_dir) == 'workers':
            pure_dir = os.path.dirname(pure_dir)
        if pure_dir not in sys.path:
            sys.path.insert(0, pure_dir)
        from installer import graphic_scanner
    profile = graphic_scanner.ProGraphicScanner.get_system_profile()
    return profile, graphic_scanner.resolve_execution_policy(profile)


def resolve_ort_cache_dir(model_path):
    """Cartella cache ORT/CoreML isolata per profilo runtime (EXA_ORT_CACHE_DIR) e per modello.

    Crea <EXA_ORT_CACHE_DIR>/<model_hash12>/ (hash del percorso modello); se la variabile
    non e impostata (test standalone) usa il tempdir di sistema.
    """
    base = os.environ.get('EXA_ORT_CACHE_DIR', '').strip()
    if not base:
        base = os.path.join(tempfile.gettempdir(), 'ExaCoreAi', 'ort_cache')
    key = ''
    if model_path:
        try:
            norm = os.path.abspath(str(model_path))
            key = hashlib.sha256(norm.encode('utf-8', 'surrogatepass')).hexdigest()[:12]
        except Exception:
            key = ''
    cache_dir = os.path.join(base, key) if key else base
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except OSError:
        pass
    return cache_dir


def _is_large_model(model_path):
    """True per file ONNX molto grandi (oltre 200 MB) o con external data nella stessa cartella."""
    try:
        if os.path.isfile(model_path) and os.path.getsize(model_path) > _LARGE_MODEL_BYTES:
            return True
    except OSError:
        pass
    folder = os.path.dirname(os.path.abspath(model_path))
    basename = os.path.basename(model_path)
    stem = os.path.splitext(basename)[0]
    try:
        for entry in os.listdir(folder):
            if (entry == f'{basename}.data'
                    or entry == f'{stem}.onnx_data'
                    or (entry.startswith(stem) and (entry.endswith('.onnx_data') or entry.endswith('.data')
                                                    or entry.endswith('.bin')))):
                return True
    except OSError:
        pass
    return False

PREFERRED_PROVIDERS = [
    'CUDAExecutionProvider',
    'DmlExecutionProvider',
    'ROCMExecutionProvider',
    'OpenVINOExecutionProvider',
    'CoreMLExecutionProvider',
    'CPUExecutionProvider',
]

_DLLS_PRELOADED = False


def ensure_gpu_dlls():
    global _DLLS_PRELOADED
    if _DLLS_PRELOADED:
        return
    if hasattr(ort, 'preload_dlls'):
        msvc = os.name == 'nt'
        try:
            ort.preload_dlls(cuda=True, cudnn=True, msvc=msvc, directory="")
        except TypeError:
            ort.preload_dlls(cuda=True, cudnn=True, msvc=msvc)
        except Exception as err:
            print(f'[ExaCoreAi] preload_dlls warning: {err}', file=sys.stderr, flush=True)
    _DLLS_PRELOADED = True


def platform_preferred_providers():
    """Provider order per piattaforma (Windows CUDA/DirectML, Linux CUDA/ROCm/OpenVINO, macOS CoreML, CPU)."""
    if sys.platform.startswith('win'):
        order = ['CUDAExecutionProvider', 'DmlExecutionProvider']
    elif sys.platform == 'darwin':
        order = ['CoreMLExecutionProvider']
    else:
        order = ['CUDAExecutionProvider', 'ROCMExecutionProvider', 'OpenVINOExecutionProvider']
    order.append('CPUExecutionProvider')
    return order


def _build_provider_entry(provider_name, cache_dir=None, cudnn_conv_algo='HEURISTIC',
                          device_id=0, coreml_compute_units='CPUAndGPU'):
    device_id = int(device_id or 0)
    if provider_name == 'CUDAExecutionProvider':
        return (
            'CUDAExecutionProvider',
            {
                'arena_extend_strategy': 'kSameAsRequested',
                'cudnn_conv_algo_search': cudnn_conv_algo,
                'device_id': device_id,
            },
        )
    if provider_name == 'DmlExecutionProvider':
        return ('DmlExecutionProvider', {'device_id': device_id})
    if provider_name == 'ROCMExecutionProvider':
        return ('ROCMExecutionProvider', {'device_id': device_id})
    if provider_name == 'OpenVINOExecutionProvider':
        return ('OpenVINOExecutionProvider', {'device_type': 'GPU'})
    if provider_name == 'CoreMLExecutionProvider':
        opts = {
            'ModelFormat': 'MLProgram',
            'MLComputeUnits': coreml_compute_units or 'CPUAndGPU',
        }
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            opts['ModelCacheDirectory'] = cache_dir
        return ('CoreMLExecutionProvider', opts)
    return provider_name


def _build_session_options(opt_level, chosen, disable_mem_pattern=False, arena_shrinkage=False,
                           device_id=0):
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = opt_level
    if disable_mem_pattern or 'DmlExecutionProvider' in chosen:
        sess_options.enable_mem_pattern = False
    primary = chosen[0] if chosen else ''
    if arena_shrinkage and primary in ('CUDAExecutionProvider', 'ROCMExecutionProvider'):
        try:
            sess_options.add_session_config_entry(
                'memory.enable_memory_arena_shrinkage', f'gpu:{int(device_id or 0)}'
            )
        except Exception as err:
            print(f'[ExaCoreAi] enable_memory_arena_shrinkage non supportato: {err}', file=sys.stderr, flush=True)
    if 'DmlExecutionProvider' in chosen:
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return sess_options


def create_ort_session(model_path, provider=None, preferred=None, cache_dir=None, info_out=None,
                       platform_preferred=False, disable_mem_pattern=False,
                       cudnn_conv_algo='HEURISTIC', arena_shrinkage=False,
                       device_id=0, coreml_compute_units='CPUAndGPU'):
    """Crea la InferenceSession con il miglior provider disponibile e fallback CPU.

    Se info_out è un dict, viene popolato con ort_version, available_providers,
    requested_providers, active_providers, active_provider, is_cpu_fallback,
    fallback_reason, load_seconds e opt_level.

    I parametri opzionali platform_preferred/disable_mem_pattern/cudnn_conv_algo/
    arena_shrinkage servono agli stadi SDXL (VRAM e provider multipiattaforma); i
    default mantengono invariato il comportamento degli altri modelli (SAM, upscaler).
    """
    ensure_gpu_dlls()
    available = ort.get_available_providers()
    if provider is not None:
        chosen = [provider]
    else:
        order = preferred or (platform_preferred_providers() if platform_preferred else PREFERRED_PROVIDERS)
        chosen = [p for p in order if p in available] or ['CPUExecutionProvider']

    # Modelli molto grandi su GPU: ORT_ENABLE_EXTENDED abilita le fusioni GPU (Attention,
    # GroupNorm, Gelu) con ripiego a ORT_ENABLE_BASIC sullo stesso provider in caso di errore.
    # Su CPU restano ORT_ENABLE_BASIC (grandi) e ORT_ENABLE_ALL (piccoli).
    large = _is_large_model(model_path)
    gpu_provider = bool(chosen) and chosen[0] != 'CPUExecutionProvider'
    if large and gpu_provider:
        opt_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        opt_label = 'EXTENDED'
    elif large:
        opt_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opt_label = 'BASIC'
    else:
        opt_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opt_label = 'ALL'
    cpu_opt_level = (ort.GraphOptimizationLevel.ORT_ENABLE_BASIC if large
                     else ort.GraphOptimizationLevel.ORT_ENABLE_ALL)

    sess_options = _build_session_options(opt_level, chosen, disable_mem_pattern, arena_shrinkage,
                                          device_id=device_id)

    providers = [
        _build_provider_entry(p, cache_dir=cache_dir, cudnn_conv_algo=cudnn_conv_algo,
                              device_id=device_id, coreml_compute_units=coreml_compute_units)
        for p in chosen
    ]

    print(f'[ExaCoreAi] ORT {ort.__version__} | available={available} | chosen={chosen}', file=sys.stderr, flush=True)

    is_cpu_fallback = False
    fallback_reason = ''
    load_start = time.monotonic()
    try:
        session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=providers,
        )
    except Exception as err:
        session = None
        if large and gpu_provider and opt_level == ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED:
            print(
                f'[ExaCoreAi] ORT_ENABLE_EXTENDED fallito su GPU per {os.path.basename(model_path)} ({err}). '
                f'Riprovo con ORT_ENABLE_BASIC.',
                file=sys.stderr,
                flush=True,
            )
            basic_opts = _build_session_options(
                ort.GraphOptimizationLevel.ORT_ENABLE_BASIC, chosen, disable_mem_pattern, arena_shrinkage,
                device_id=device_id)
            try:
                session = ort.InferenceSession(
                    model_path,
                    sess_options=basic_opts,
                    providers=providers,
                )
                opt_label = 'BASIC'
            except Exception as err_basic:
                err = err_basic
        if session is None:
            is_cpu_fallback = True
            fallback_reason = f'GPU provider exception: {err}'
            opt_label = 'BASIC' if large else 'ALL'
            print(
                f'[ExaCoreAi] GPU provider fallito per {os.path.basename(model_path)} ({err}). Fallback CPU.',
                file=sys.stderr,
                flush=True,
            )
            cpu_opts = ort.SessionOptions()
            cpu_opts.graph_optimization_level = cpu_opt_level
            session = ort.InferenceSession(
                model_path,
                sess_options=cpu_opts,
                providers=['CPUExecutionProvider'],
            )
    load_seconds = round(time.monotonic() - load_start, 3)

    active_providers = list(session.get_providers())
    # Fallback silenzioso di ORT: provider GPU richiesto ma la sessione gira su CPU
    if not is_cpu_fallback and chosen and chosen[0] != 'CPUExecutionProvider' \
            and active_providers and active_providers[0] == 'CPUExecutionProvider':
        is_cpu_fallback = True
        if not hasattr(ort, 'preload_dlls') or str(ort.__version__).startswith('1.19.'):
            fallback_reason = ('ORT obsoleto o librerie CUDA/cuDNN mancanti: reinstalla Exa AI Core (vedi bridge_stderr.log)')
        else:
            fallback_reason = 'ORT fell back silently to CPU (check bridge_stderr.log)'

    if isinstance(info_out, dict):
        info_out.update({
            'ort_version': ort.__version__,
            'available_providers': list(available),
            'requested_providers': list(chosen),
            'active_providers': active_providers,
            'active_provider': active_providers[0] if active_providers else '',
            'is_cpu_fallback': is_cpu_fallback,
            'fallback_reason': fallback_reason,
            'load_seconds': load_seconds,
            'opt_level': opt_label,
        })

    warning = f' WARNING: {fallback_reason}' if is_cpu_fallback else ''
    print(
        f'[ExaCoreAi] {os.path.basename(model_path)} attivo su: {active_providers} '
        f'(load {load_seconds}s, opt={opt_label}){warning}',
        file=sys.stderr,
        flush=True,
    )
    return session


_OOM_MARKERS = (
    'failed to allocate memory', 'allocation failed', 'bad allocation', 'bad_alloc', 'out of memory',
    'e_outofmemory', '8007000e', 'dxgi_error', 'device removed', 'device_hung', '887a0005', '887a0006',
    'kioreturnnomemory', 'mpsgraph', 'command buffer', 'mlprogram', 'coreml',
)


def is_oom_error(err):
    """True if the ORT exception signals memory exhaustion (typical: full VRAM at runtime).

    GPU session creation can succeed even with VRAM full (weights are mmapped and the
    initial arena is small): the OOM only explodes on the first run that allocates the
    intermediate buffers (e.g. bfc_arena for CUDA/DML). create_ort_session only covers
    creation-time errors; this marker identifies runtime OOMs, to be retried on CPU.
    """
    msg = str(err).lower()
    return any(marker in msg for marker in _OOM_MARKERS)


def run_oom_safe(model_path, session, feeds, output_names=None):
    """Run session.run(output_names, feeds) with a single CPU retry on OOM.

    Returns (outputs, session_used, fell_back): when fell_back is True the old GPU
    session has been released and the caller MUST adopt session_used and pin the
    provider to 'CPUExecutionProvider' for the whole job (sticky).
    """
    try:
        return session.run(output_names, feeds), session, False
    except Exception as err:
        if not is_oom_error(err):
            raise
        oom_msg = str(err)
    print(
        f'[ExaCoreAi] OOM a runtime su {os.path.basename(model_path)} ({oom_msg}). Fallback CPU per il resto del job.',
        file=sys.stderr,
        flush=True,
    )
    del session
    gc.collect()
    cpu_opts = ort.SessionOptions()
    cpu_opts.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_BASIC if _is_large_model(model_path)
        else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    cpu_sess = ort.InferenceSession(model_path, sess_options=cpu_opts, providers=['CPUExecutionProvider'])
    return cpu_sess.run(output_names, feeds), cpu_sess, True
