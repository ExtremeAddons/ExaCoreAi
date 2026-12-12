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


import glob
import hashlib
import os
import subprocess
import sys
import threading
import atexit

DAEMON_CODE = '''import sys
import gc
import pickle
import struct
import traceback
import importlib

active_instances = {}

_CHUNK_SIZE = 16 * 1024 * 1024

def read_exact(stream, n):
    buf = bytearray(n)
    view = memoryview(buf)
    offset = 0
    while offset < n:
        end = min(offset + _CHUNK_SIZE, n)
        got = stream.readinto(view[offset:end])
        if not got:
            return b""
        offset += got
    return buf

def write_all(stream, data):
    view = memoryview(data)
    total = len(view)
    offset = 0
    while offset < total:
        end = min(offset + _CHUNK_SIZE, total)
        written = stream.write(view[offset:end])
        if not written:
            raise OSError("Short write on IPC pipe")
        offset += written

def resolve_target(module_name, target_path):
    mod = importlib.import_module(module_name)
    target = mod
    for attr in target_path.split("."):
        target = getattr(target, attr)
    return target

def main():
    # Protezione del protocollo binario: stdout resta riservato alle risposte,
    # qualunque print() nei worker finisce su stderr (file di log).
    ipc_out = sys.stdout.buffer
    sys.stdout = sys.stderr

    while True:
        try:
            raw_len = read_exact(sys.stdin.buffer, 8)
            if not raw_len:
                break
            length = struct.unpack(">Q", raw_len)[0]
            payload_data = read_exact(sys.stdin.buffer, length)
            if not payload_data:
                break

            payload = pickle.loads(payload_data)
            sys_paths = list(payload.get("sys_paths") or [])
            legacy_sys_path = payload.get("sys_path")
            if legacy_sys_path and legacy_sys_path not in sys_paths:
                sys_paths.append(legacy_sys_path)

            for addon_path in sys_paths:
                if addon_path and addon_path not in sys.path:
                    sys.path.insert(0, addon_path)

            action = payload.get("action", "run_function")
            
            if action == "run_function":
                target = resolve_target(payload["module"], payload["function"])
                result = target(*payload.get("args", ()), **payload.get("kwargs", {}))
                
            elif action == "instantiate":
                target = resolve_target(payload["module"], payload["class_name"])
                instance = target(*payload.get("args", ()), **payload.get("kwargs", {}))
                instance_id = str(id(instance))
                active_instances[instance_id] = instance
                result = instance_id
                
            elif action == "call_method":
                instance_id = payload["instance_id"]
                instance = active_instances[instance_id]
                method = getattr(instance, payload["method"])
                result = method(*payload.get("args", ()), **payload.get("kwargs", {}))

            elif action == "free_instance":
                instance_id = payload["instance_id"]
                active_instances.pop(instance_id, None)
                gc.collect()
                result = True
                
            response = {"success": True, "result": result}
        except Exception as e:
            response = {"success": False, "error": str(e), "trace": traceback.format_exc()}
        
        resp_data = pickle.dumps(response)
        write_all(ipc_out, struct.pack(">Q", len(resp_data)))
        write_all(ipc_out, resp_data)
        ipc_out.flush()

if __name__ == "__main__":
    main()
'''

class CoreProcess:
    def __init__(self, python_executable, install_path):
        self.python_executable = python_executable
        self.install_path = install_path
        self.daemon_script_path = install_path
        self.process = None
        self._stderr_file = None
        self.lock = threading.Lock()
        atexit.register(self.close)

    def _ensure_daemon_script(self):
        """Riscrive lo script del daemon se assente o cambiato rispetto a DAEMON_CODE."""
        parent = os.path.dirname(self.daemon_script_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        expected_hash = hashlib.sha256(DAEMON_CODE.encode("utf8")).hexdigest()
        try:
            with open(self.daemon_script_path, "r", encoding="utf8") as f:
                existing_hash = hashlib.sha256(f.read().encode("utf8")).hexdigest()
            if existing_hash == expected_hash:
                return
        except (OSError, UnicodeDecodeError):
            pass

        with open(self.daemon_script_path, "w", encoding="utf8") as f:
            f.write(DAEMON_CODE)

    def _build_bridge_env(self):
        bridge_env = os.environ.copy()
        bridge_env.pop('PYTHONPATH', None)
        # PYTHONUNBUFFERED rende stdout non bufferizzato: write() su pipe di
        # payload >= 2 GiB verrebbe troncato dal kernel (limite 0x7ffff000).
        bridge_env.pop('PYTHONUNBUFFERED', None)
        runtime_root = os.path.dirname(os.path.dirname(os.path.abspath(self.python_executable)))

        if sys.platform.startswith('linux'):
            # Le librerie nvidia possono vivere sia nel runtime (parent^2)
            # che nella cartella del python_executable (parent)
            roots = [runtime_root, os.path.dirname(os.path.abspath(self.python_executable))]
            patterns = []
            for root in roots:
                patterns.extend([
                    os.path.join(root, 'lib', 'python*', 'site-packages', 'nvidia', '*', 'lib'),
                    os.path.join(root, 'lib', 'python*', 'site-packages', 'nvidia', '*', 'lib64'),
                    os.path.join(root, 'lib64', 'python*', 'site-packages', 'nvidia', '*', 'lib'),
                    os.path.join(root, 'lib64', 'python*', 'site-packages', 'nvidia', '*', 'lib64'),
                    os.path.join(root, 'site-packages', 'nvidia', '*', 'lib'),
                    os.path.join(root, 'site-packages', 'nvidia', '*', 'lib64'),
                ])
            dirs = []
            for pattern in patterns:
                for path in glob.glob(pattern):
                    if os.path.isdir(path) and path not in dirs:
                        dirs.append(path)
            if dirs:
                existing = bridge_env.get('LD_LIBRARY_PATH', '')
                bridge_env['LD_LIBRARY_PATH'] = os.pathsep.join(dirs + ([existing] if existing else []))
        if os.name == 'nt':
            patterns = [
                os.path.join(runtime_root, 'Lib', 'site-packages', 'nvidia', '*', 'bin'),
                os.path.join(runtime_root, 'site-packages', 'nvidia', '*', 'bin'),
            ]
            dirs = []
            for pattern in patterns:
                for path in glob.glob(pattern):
                    if os.path.isdir(path) and path not in dirs:
                        dirs.append(path)
            if dirs:
                existing = bridge_env.get('PATH', '')
                bridge_env['PATH'] = os.pathsep.join(dirs + ([existing] if existing else []))

        return bridge_env

    def start(self):
        with self.lock:
            if self.process is not None:
                if self.process.poll() is None:
                    return self.process

            self._ensure_daemon_script()

            # stderr su file di log: con PIPE nessuno lo drena e il processo
            # va in deadlock appena il buffer (64KB) si riempie.
            logs_dir = os.path.join(os.path.dirname(self.daemon_script_path), "logs")
            os.makedirs(logs_dir, exist_ok=True)
            if self._stderr_file is None:
                self._stderr_file = open(
                    os.path.join(logs_dir, "bridge_stderr.log"), "a", encoding="utf8"
                )

            bridge_env = self._build_bridge_env()

            self.process = subprocess.Popen(
                [
                    self.python_executable,
                    self.daemon_script_path
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_file,
                env=bridge_env,
                cwd=os.path.dirname(self.daemon_script_path) or os.getcwd()
            )
            return self.process

    def close(self):
        with self.lock:
            if self.process is not None:
                if self.process.poll() is None:
                    self.process.terminate()
                    self.process.wait()
                self.process = None
            if self._stderr_file is not None:
                try:
                    self._stderr_file.close()
                except OSError:
                    pass
                self._stderr_file = None