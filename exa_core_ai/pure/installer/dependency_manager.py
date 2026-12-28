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


# import os
# import re
# import stat
# import subprocess
# import threading
#
# from .graphic_scanner import ProGraphicScanner
# from .dependency_registry import DependencyRegistry
#
#
# class DependencyManager:
#     """
#     Manages dependency installation for each runtime in the plan,
#     monitoring cancellation and executing commands universally.
#     Resolves hardware-specific dependencies via DependencyRegistry.
#     """
#
#     def __init__(self, plan, cancel_event=None):
#         self.plan = plan
#         self.cancel_event = cancel_event
#         # Detect hardware profile once for all dependency resolutions
#         self.hardware_profile = ProGraphicScanner.get_system_profile()
#
#     def _check_cancel(self):
#         if self.cancel_event and self.cancel_event.is_set():
#             raise RuntimeError("Operation cancelled.")
#
#     def _resolve_dependencies(self, dependencies):
#         """
#         Resolve each dependency string against the DependencyRegistry.
#         If the base dependency name matches a registry entry, replace it with
#         the hardware-specific variant and collect any extra_args (e.g. --index-url).
#         Otherwise, keep the original dependency string unchanged.
#
#         Args:
#             dependencies: List of dependency strings from the installation plan.
#
#         Returns:
#             Tuple of (resolved_dependencies list, extra_args list).
#         """
#         resolved_dependencies = []
#         extra_args = []
#
#         for dep in dependencies:
#             # Extract base name by stripping version specifiers (==, >=, <=, ~=, !=)
#             base_name = re.split(r'[=<>!~]', dep)[0].strip().lower()
#
#             instructions = DependencyRegistry.get_install_instructions(
#                 self.hardware_profile, base_name
#             )
#
#             if instructions:
#                 resolved_dependencies.append(instructions["pkg"])
#                 extra_args.extend(instructions.get("extra_args", []))
#             else:
#                 # No registry match, keep original dependency as-is
#                 resolved_dependencies.append(dep)
#
#         return resolved_dependencies, extra_args
# ...existing code...
#             # Resolve hardware-specific dependencies and collect extra args
# ...existing code...

from collections import deque
import os
import re
import stat
import subprocess

from .graphic_scanner import ProGraphicScanner
from .dependency_registry import DependencyRegistry
from .installation_validator import ServiceValidator


def _no_window_kwargs():
    if os.name == 'nt':
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        if creationflags:
            return {'creationflags': creationflags}
    return {}


class DependencyManager:
    """
    Manages dependency installation for each runtime in the plan,
    monitoring cancellation and reporting live progress to the UI queue.
    """

    def __init__(self, plan, cancel_event=None, message_queue=None):
        self.plan = plan
        self.cancel_event = cancel_event
        self.message_queue = message_queue
        self.hardware_profile = ProGraphicScanner.get_system_profile()

    def _emit(self, message, progress=0.0):
        # Progresso = dipendenze completate su totale: monotono crescente, mai indietro
        if self.message_queue:
            self.message_queue.put(("RUNNING", message, progress))

    def _check_cancel(self, process=None):
        if self.cancel_event and self.cancel_event.is_set():
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    try:
                        process.wait(timeout=5)
                    except Exception:
                        pass
                except Exception:
                    pass
            raise RuntimeError("Operation cancelled.")

    def _resolve_single_dependency(self, dep):
        clean_dep = dep.strip()
        base_name = re.split('[=<>!~]', clean_dep)[0].strip().lower()
        version_spec = clean_dep[len(base_name):].strip()
        instructions = DependencyRegistry.get_install_instructions(self.hardware_profile, base_name)
        if instructions:
            packages = instructions['pkg'].split()
            # Le varianti GPU gestite dal registry hanno gia vincoli di versione propri:
            # non appendere mai il pin obsoleto di service_config.json (es. onnxruntime==1.19.2)
            pkg_base = packages[0].lower().split('[')[0] if packages else ''
            is_gpu_variant = base_name == 'onnxruntime' and pkg_base != 'onnxruntime'
            if version_spec and len(packages) == 1 and not re.search('[=<>!~]', packages[0]) and not is_gpu_variant:
                packages = [f'{packages[0]}{version_spec}']
            extra_args = list(instructions.get('extra_args', []))
            return (packages, extra_args)
        return ([clean_dep], [])

    def _uninstall_onnxruntime_variants(self, executable_path, env):
        try:
            subprocess.run(
                [executable_path, '-m', 'pip', 'uninstall', '-y',
                 'onnxruntime', 'onnxruntime-gpu', 'onnxruntime-directml',
                 'onnxruntime-rocm', 'onnxruntime-openvino'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                cwd=os.path.expanduser('~'),
                **_no_window_kwargs()
            )
        except Exception:
            pass

    def _format_pip_line(self, dep_label, line, current_idx, total_deps):
        prefix = f"[{current_idx}/{total_deps}] {dep_label}"
        if line.startswith("Collecting "):
            pkg = line.replace("Collecting ", "").split()[0]
            return f"{prefix}: collecting {pkg}..."
        if line.startswith("Downloading "):
            pkg = line.replace("Downloading ", "").split()[0]
            return f"{prefix}: downloading {pkg}..."
        if line.startswith("Installing collected dependencies:"):
            return f"{prefix}: installing dependencies..."
        return None

    def _run_pip_install(self, executable_path, args, extra_args, packages, env, dep_label, current_step, total_deps, step_progress):
        cmd = [executable_path] + args + extra_args + packages

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            cwd=os.path.expanduser("~"),
            **_no_window_kwargs()
        )

        recent_logs = deque(maxlen=25)
        for raw_line in iter(process.stdout.readline, ""):
            self._check_cancel(process)
            clean_line = raw_line.strip()
            if not clean_line:
                continue

            recent_logs.append(clean_line)
            status_msg = self._format_pip_line(dep_label, clean_line, current_step, total_deps)
            if status_msg:
                self._emit(status_msg, step_progress)

        process.stdout.close()
        process.wait()
        return process.returncode, recent_logs

    def execute_installations(self):
        jobs = self.plan.get("jobs", [])
        runtime_jobs = []
        for job in jobs:
            if job.get("type") != "runtime" or not job.get("executable"):
                continue
            if job.get("skip_dependencies"):
                continue
            if not job.get("dependencies_to_install", job.get("dependencies", [])):
                continue
            runtime_jobs.append(job)

        total_deps = sum(
            len(job.get("dependencies_to_install", job.get("dependencies", [])))
            for job in runtime_jobs
        )
        if total_deps == 0:
            return

        completed_deps = 0

        # Dictionary to store resolved dependency names per runtime,
        # so LocalConfigWriter can record what was actually installed.
        resolved_dependencies_map = self.plan.setdefault("resolved_dependencies", {})
        installed_packages_map = self.plan.setdefault("installed_packages", {})

        for job in runtime_jobs:
            self._check_cancel()

            target_path = job.get("target_path")
            executable = job.get("executable")
            args = job.get("args", [])
            dependencies = job.get("dependencies_to_install", job.get("dependencies", []))
            runtime_name = job.get("name", "default")

            executable_path = os.path.join(target_path, executable)
            if not os.path.exists(executable_path):
                raise FileNotFoundError(f"Eseguibile non trovato in {executable_path}")

            if os.name != "nt":
                try:
                    current_mode = os.stat(executable_path).st_mode
                    os.chmod(
                        executable_path,
                        current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
                    )
                except Exception:
                    pass

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            # Il subprocess pip eredita il cwd di Blender: se il working
            # directory (o una voce di PYTHONPATH) contiene un package
            # dell'addon che shadowa un modulo stdlib (es. `socket`),
            # `python -m pip` importa quello e crasha con AttributeError.
            env.pop("PYTHONPATH", None)

            # Collect all resolved dependency names for this runtime
            installed_dependencies = []

            for dep in dependencies:
                self._check_cancel()

                current_step = completed_deps + 1
                step_progress = completed_deps / total_deps
                self._emit(f"[{current_step}/{total_deps}] Preparing {dep}...", step_progress)

                resolved_deps, extra_args = self._resolve_single_dependency(dep)

                if dep.strip().lower().startswith('onnxruntime'):
                    self._uninstall_onnxruntime_variants(executable_path, env)

                returncode, recent_logs = self._run_pip_install(
                    executable_path, args, extra_args, resolved_deps, env, dep,
                    current_step, total_deps, step_progress
                )

                if returncode != 0:
                    is_gpu_onnxruntime = (
                        resolved_deps != ['onnxruntime']
                        and dep.strip().lower().startswith('onnxruntime')
                    )
                    if self.hardware_profile.compute_backend != 'cpu' and is_gpu_onnxruntime:
                        # Fallback automatico: riprova con onnxruntime CPU senza extra_args
                        self._emit(
                            f"[{current_step}/{total_deps}] Install GPU fallita, fallback onnxruntime CPU...",
                            step_progress
                        )
                        self._uninstall_onnxruntime_variants(executable_path, env)
                        fb_code, fb_logs = self._run_pip_install(
                            executable_path, args, [], ['onnxruntime'], env, dep,
                            current_step, total_deps, step_progress
                        )
                        if fb_code != 0:
                            error_tail = "\n".join(fb_logs)
                            raise RuntimeError(
                                f"Errore durante l'installazione di '{dep}' (anche il fallback CPU è fallito):\n{error_tail}"
                            )
                        installed_dependencies.extend(['onnxruntime'])
                    else:
                        error_tail = "\n".join(recent_logs)
                        raise RuntimeError(
                            f"Errore durante l'installazione di '{dep}':\n{error_tail}"
                        )
                else:
                    # Record the actually installed dependency names
                    installed_dependencies.extend(resolved_deps)

                completed_deps += 1
                self._emit(f"[{completed_deps}/{total_deps}] Installed {dep}", completed_deps / total_deps)

            # Store resolved dependencies for this runtime in the plan
            resolved_dependencies_map[runtime_name] = installed_dependencies
            installed_packages_map[runtime_name] = ServiceValidator.probe_installed_packages(
                executable_path, job.get("dependencies", [])
            )
