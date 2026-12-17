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
import os
import sys
import time
import onnxruntime as ort


_LARGE_MODEL_BYTES = 200 * 1024 * 1024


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
                    or (entry.startswith(stem) and (entry.endswith('.onnx_data') or entry.endswith('.data')))):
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


def _build_provider_entry(provider_name, cache_dir=None):
    if provider_name == 'CUDAExecutionProvider':
        return (
            'CUDAExecutionProvider',
            {
                'arena_extend_strategy': 'kSameAsRequested',
                'cudnn_conv_algo_search': 'HEURISTIC',
            },
        )
    if provider_name == 'CoreMLExecutionProvider':
        opts = {
            'ModelFormat': 'MLProgram',
            'MLComputeUnits': 'ALL',
        }
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            opts['ModelCacheDirectory'] = cache_dir
        return ('CoreMLExecutionProvider', opts)
    return provider_name


def create_ort_session(model_path, provider=None, preferred=None, cache_dir=None, info_out=None):
    """Crea la InferenceSession con il miglior provider disponibile e fallback CPU.

    Se info_out è un dict, viene popolato con ort_version, available_providers,
    requested_providers, active_providers, active_provider, is_cpu_fallback,
    fallback_reason, load_seconds e opt_level.
    """
    ensure_gpu_dlls()
    available = ort.get_available_providers()
    if provider is not None:
        chosen = [provider]
    else:
        order = preferred or PREFERRED_PROVIDERS
        chosen = [p for p in order if p in available] or ['CPUExecutionProvider']

    # Modelli molto grandi: ORT_ENABLE_BASIC evita la lunga ottimizzazione del grafo su CPU
    # ad ogni caricamento; i modelli piccoli mantengono ORT_ENABLE_ALL.
    large = _is_large_model(model_path)
    opt_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC if large else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opt_label = 'BASIC' if large else 'ALL'

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = opt_level

    if 'DmlExecutionProvider' in chosen:
        sess_options.enable_mem_pattern = False
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    providers = [_build_provider_entry(p, cache_dir=cache_dir) for p in chosen]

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
        is_cpu_fallback = True
        fallback_reason = f'GPU provider exception: {err}'
        print(
            f'[ExaCoreAi] GPU provider fallito per {os.path.basename(model_path)} ({err}). Fallback CPU.',
            file=sys.stderr,
            flush=True,
        )
        cpu_opts = ort.SessionOptions()
        cpu_opts.graph_optimization_level = opt_level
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


_OOM_MARKERS = ('failed to allocate memory', 'allocation failed', 'bad allocation', 'bad_alloc', 'out of memory')


def is_oom_error(err):
    """True se l'eccezione ORT indica esaurimento memoria (tipico: VRAM piena a runtime).

    La creazione della sessione GPU puo riuscire anche con VRAM piena (pesoni mmappati,
    arena iniziale piccola): l'OOM esplode solo al primo run che alloca i buffer intermedi
    (es. bfc_arena per CUDA/DML). create_ort_session copre solo gli errori di creazione;
    questo marker identifica gli OOM a runtime, da ritentare su CPU.
    """
    msg = str(err).lower()
    return any(marker in msg for marker in _OOM_MARKERS)


def run_oom_safe(model_path, session, feeds, output_names=None):
    """Esegue session.run(output_names, feeds) con retry-una-tanta su CPU in caso di OOM.

    Restituisce (outputs, session_used, fell_back): se fell_back e True la vecchia
    sessione GPU e stata rilasciata e il chiamante DEVE adottare session_used e
    fissare il provider a 'CPUExecutionProvider' per tutto il job (sticky).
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
    return cpu_sess.run(None, feeds), cpu_sess, True
