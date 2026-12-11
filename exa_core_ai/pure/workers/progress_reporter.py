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

_TREE_DESC = 'ProgressReporter: stato live del job inpainting in un JSON atomico (.tmp + os.replace) leggibile dal client Blender.'

import json
import os
import time


_DEVICE_LABELS = {
    'CUDAExecutionProvider': 'GPU (CUDA)',
    'DmlExecutionProvider': 'GPU (DirectML)',
    'ROCMExecutionProvider': 'GPU (ROCm)',
    'CoreMLExecutionProvider': 'GPU (CoreML)',
    'OpenVINOExecutionProvider': 'GPU/NPU (OpenVINO)',
    'CPUExecutionProvider': 'CPU',
}


def format_device_label(provider_name):
    """Converte il nome ONNX Runtime provider in un'etichetta leggibile per la UI."""
    if not provider_name:
        return 'Unknown'
    return _DEVICE_LABELS.get(str(provider_name), str(provider_name))


def _sanitize(value):
    """Rende un valore serializzabile JSON (numeri numpy -> scalari, liste/array -> liste)."""
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if hasattr(value, 'item'):
        try:
            return value.item()
        except Exception:
            return str(value)
    if hasattr(value, 'tolist'):
        try:
            return _sanitize(value.tolist())
        except Exception:
            return str(value)
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


class ProgressReporter:
    """Scrive in modo atomico il dizionario JSON con lo stato live del job di inpainting.

    Attributi:
        progress_file (str | None): percorso del JSON di stato; None = solo in memoria.
        log_path (str): percorso del log stderr del bridge (pubblicato per la UI).
        state (dict): ultimo stato noto (utilizzabile anche senza file su disco).
    """

    def __init__(self, progress_file=None, log_path=''):
        self.progress_file = progress_file
        self.log_path = str(log_path or '')
        self.state = {
            'phase': 'init',
            'stage': 'init',
            'label': '',
            'step': 0,
            'total_steps': 0,
            'percent': 0,
            'device': '',
            'active_provider': '',
            'requested_providers': [],
            'available_providers': [],
            'ort_version': '',
            'is_cpu_fallback': False,
            'fallback_reason': '',
            'input_info': '',
            'crop_info': '',
            'stage_started_at': time.time(),
            'timings': {},
            'detail': '',
            'log_path': self.log_path,
        }

    def update(self, **fields):
        """Aggiorna solo i campi passati, aggiorna stage_started_at al cambio stage/label e scrive su disco.

        Se step e total_steps sono entrambi presenti (total > 0) e percent non è esplicito,
        percent = round(100 * step / total). Gli errori di scrittura (OSError) sono ignorati:
        il reporter non deve mai far fallire il job.
        """
        for key, value in fields.items():
            self.state[key] = value

        step = self.state.get('step')
        total = self.state.get('total_steps')
        if 'percent' not in fields:
            try:
                if step is not None and total and int(total) > 0:
                    self.state['percent'] = max(0, min(100, round(100.0 * float(step) / float(total))))
            except (TypeError, ValueError):
                pass

        if ('stage' in fields or 'label' in fields) and 'stage_started_at' not in fields:
            self.state['stage_started_at'] = time.time()

        self._write()

    def reset(self, keep_ort=False):
        """Azzera lo stato del job per un nuovo run.

        Se keep_ort=True conserva i dati ORT (device/provider/fallback) del modello gia' caricato,
        altrimenti azzera anche is_cpu_fallback e fallback_reason.
        """
        self.state.update({
            'timings': {},
            'crop_info': '',
            'detail': '',
            'step': 0,
            'total_steps': 0,
            'percent': 0,
            'stage_started_at': time.time(),
        })
        if not keep_ort:
            self.state['is_cpu_fallback'] = False
            self.state['fallback_reason'] = ''
        self._write()

    def record_timing(self, key, seconds):
        """Accumula il tempo (secondi) di una sottofase completata."""
        try:
            seconds = float(seconds)
        except (TypeError, ValueError):
            seconds = 0.0
        timings = self.state.setdefault('timings', {})
        timings[str(key)] = round(timings.get(str(key), 0.0) + seconds, 3)
        self._write()

    def publish_ort_info(self, info):
        """Pubblica nel reporter i dati ORT (device/provider/fallback/timing load) di un dict info_out."""
        if not isinstance(info, dict) or not info:
            return
        active = info.get('active_provider') or ''
        fields = {
            'ort_version': str(info.get('ort_version') or ''),
            'active_provider': active,
            'requested_providers': list(info.get('requested_providers') or []),
            'available_providers': list(info.get('available_providers') or []),
            'is_cpu_fallback': bool(info.get('is_cpu_fallback')),
            'fallback_reason': str(info.get('fallback_reason') or ''),
        }
        fields['device'] = format_device_label(active)
        self.update(**fields)

    def _write(self):
        if not self.progress_file:
            return
        payload = json.dumps(_sanitize(self.state), ensure_ascii=False, default=str)
        try:
            directory = os.path.dirname(os.path.abspath(self.progress_file))
            os.makedirs(directory, exist_ok=True)
            tmp_path = self.progress_file + '.tmp'
            with open(tmp_path, 'w', encoding='utf-8') as fp:
                fp.write(payload)
            os.replace(tmp_path, self.progress_file)
        except OSError:
            pass
