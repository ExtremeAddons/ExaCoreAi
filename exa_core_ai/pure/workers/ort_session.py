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
import os
import sys
import onnxruntime as ort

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
        try:
            ort.preload_dlls(cuda=True, cudnn=True, msvc=True, directory="")
        except TypeError:
            ort.preload_dlls(cuda=True, cudnn=True, msvc=True)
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


def create_ort_session(model_path, provider=None, preferred=None, cache_dir=None):
    ensure_gpu_dlls()
    available = ort.get_available_providers()
    if provider is not None:
        chosen = [provider]
    else:
        order = preferred or PREFERRED_PROVIDERS
        chosen = [p for p in order if p in available] or ['CPUExecutionProvider']

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if 'DmlExecutionProvider' in chosen:
        sess_options.enable_mem_pattern = False
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    providers = [_build_provider_entry(p, cache_dir=cache_dir) for p in chosen]

    print(f'[ExaCoreAi] ORT {ort.__version__} | available={available} | chosen={chosen}', file=sys.stderr, flush=True)

    try:
        session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=providers,
        )
    except Exception as err:
        print(
            f'[ExaCoreAi] GPU provider fallito per {os.path.basename(model_path)} ({err}). Fallback CPU.',
            file=sys.stderr,
            flush=True,
        )
        cpu_opts = ort.SessionOptions()
        session = ort.InferenceSession(
            model_path,
            sess_options=cpu_opts,
            providers=['CPUExecutionProvider'],
        )

    print(
        f'[ExaCoreAi] {os.path.basename(model_path)} attivo su: {session.get_providers()}',
        file=sys.stderr,
        flush=True,
    )
    return session
