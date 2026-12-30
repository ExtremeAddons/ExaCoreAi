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

_TREE_DESC = "sdxl_stage_runner: esegue uno stadio pesante SDXL in processo figlio isolato (npy + json, attesa, cleanup, VRAM al driver)."

"""Runner di stadio in processo figlio per la pipeline SDXL (T27).

Ogni chiamata a StageRunner.run() avvia `python sdxl_stage_worker.py <request.json>`,
attende la fine (il figlio termina subito dopo lo stadio: la VRAM torna al driver),
carica gli output .npy e pulisce la cartella temporanea. Su errore/deposito segnala il
messaggio del figlio e non lascia processi o file orfani.
"""

import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid

import numpy as np

_ACTIVE_CHILDREN = set()


def _terminate_child(proc):
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
    except Exception:
        pass


def _cleanup_active_children():
    for proc in list(_ACTIVE_CHILDREN):
        _terminate_child(proc)
        _ACTIVE_CHILDREN.discard(proc)


atexit.register(_cleanup_active_children)


def _pdeathsig_preexec():
    """Su Linux imposta PR_SET_PDEATHSIG=SIGKILL: il figlio muore se il padre viene terminato."""
    if not sys.platform.startswith('linux') or threading.active_count() > 1:
        return None

    def _set():
        try:
            import ctypes
            import signal
            libc = ctypes.CDLL('libc.so.6', use_errno=True)
            libc.prctl(1, int(signal.SIGKILL))
        except Exception:
            pass
    return _set


class StageRunner:
    """Esegue stadi SDXL pesanti in processi figli isolati (uno stadio = un processo)."""

    def __init__(self, python_executable=None, worker_script=None, timeout=1800):
        self.python_executable = python_executable or sys.executable
        self.worker_script = worker_script or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'sdxl_stage_worker.py')
        self.timeout = float(timeout)

    def _temp_root(self):
        base = os.path.join(tempfile.gettempdir(), 'ExaCoreAi', 'sdxl_stage')
        os.makedirs(base, exist_ok=True)
        return base

    def run(self, stage, inputs=None, params=None):
        """Esegue `stage` in un processo figlio; ritorna {'outputs': {name: ndarray}, 'ort_info': dict}."""
        work_dir = os.path.join(self._temp_root(), f'{os.getpid()}_{uuid.uuid4().hex[:10]}')
        os.makedirs(work_dir, exist_ok=True)
        request_path = os.path.join(work_dir, 'request.json')
        result_path = os.path.join(work_dir, 'result.json')
        out_dir = os.path.join(work_dir, 'out')
        os.makedirs(out_dir, exist_ok=True)
        try:
            input_paths = {}
            for name, arr in (inputs or {}).items():
                path = os.path.join(work_dir, f'in_{name}.npy')
                np.save(path, np.ascontiguousarray(arr))
                input_paths[name] = path
            request = {
                'stage': stage,
                'inputs': input_paths,
                'params': dict(params or {}),
                'out_dir': out_dir,
                'result_path': result_path,
            }
            with open(request_path, 'w', encoding='utf-8') as fp:
                json.dump(request, fp)

            env = dict(os.environ)
            env.pop('PYTHONPATH', None)
            cmd = [self.python_executable, self.worker_script, request_path]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=os.path.dirname(self.worker_script),
                env=env,
                preexec_fn=_pdeathsig_preexec(),
            )
            _ACTIVE_CHILDREN.add(proc)
            try:
                stdout, stderr = proc.communicate(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                _terminate_child(proc)
                raise RuntimeError(f'Stadio SDXL "{stage}" in timeout dopo {self.timeout:.0f}s.')
            finally:
                _ACTIVE_CHILDREN.discard(proc)

            if stderr:
                try:
                    print(stderr.rstrip('\n'), file=sys.stderr, flush=True)
                except Exception:
                    pass

            result = {}
            if os.path.isfile(result_path):
                try:
                    with open(result_path, 'r', encoding='utf-8') as fp:
                        result = json.load(fp)
                except (OSError, ValueError):
                    result = {}
            if proc.returncode != 0 or not result.get('ok'):
                err = result.get('error') or (stderr or stdout or '').strip()[-800:] or f'exit code {proc.returncode}'
                trace = result.get('trace') or ''
                raise RuntimeError(f'Stadio SDXL "{stage}" fallito: {err}\n{trace}'.strip())

            outputs = {}
            for name, meta in (result.get('outputs') or {}).items():
                outputs[name] = np.load(meta['path'])
            return {'outputs': outputs, 'ort_info': result.get('ort_info') or {}}
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
