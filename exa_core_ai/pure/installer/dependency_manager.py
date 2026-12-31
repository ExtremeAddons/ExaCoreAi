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
import queue
import re
import stat
import subprocess
import threading
import time

from .graphic_scanner import ProGraphicScanner
from .dependency_registry import DependencyRegistry
from .http_client import NetworkTimeoutError, OperationCancelled
from .installation_validator import ServiceValidator

PIP_NETWORK_ARGS = [
    "--timeout", "15",
    "--retries", "5",
    "--no-input",
    "--disable-pip-version-check",
    "--progress-bar", "off",
]
PIP_STALL_TIMEOUT = 120.0


def _no_window_kwargs():
    """Return platform-specific subprocess kwargs to avoid console windows."""
    if os.name == 'nt':
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        if creationflags:
            return {'creationflags': creationflags}
    return {}


class DependencyManager:
    """Manages pip dependency installation with cancellation, heartbeat and logging."""

    def __init__(self, plan, cancel_event=None, message_queue=None, log=None):
        self.plan = plan
        self.cancel_event = cancel_event
        self.message_queue = message_queue
        self.log = log
        self.hardware_profile = ProGraphicScanner.get_system_profile()

    def _log(self, message, level="INFO"):
        """Write a line to the shared installer log, if provided."""
        if self.log is not None:
            self.log.write("DependencyManager: {}".format(message), level)

    def _emit(self, message, progress=0.0):
        """Publish a progress message (monotonic dependency completion ratio)."""
        if self.message_queue:
            self.message_queue.put(("RUNNING", message, progress))

    @staticmethod
    def _terminate_process(process):
        """Terminate a subprocess gracefully, then forcefully after 5 seconds."""
        if process is None or process.poll() is not None:
            return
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

    def _check_cancel(self, process=None):
        """Terminate the subprocess (if any) and raise OperationCancelled."""
        if self.cancel_event and self.cancel_event.is_set():
            self._terminate_process(process)
            raise OperationCancelled("Operation cancelled.")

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
        """Remove every onnxruntime variant before installing the selected one."""
        try:
            subprocess.run(
                [executable_path, '-m', 'pip', 'uninstall', '-y',
                 'onnxruntime', 'onnxruntime-gpu', 'onnxruntime-directml',
                 'onnxruntime-rocm', 'onnxruntime-openvino'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                cwd=os.path.expanduser('~'),
                timeout=120,
                **_no_window_kwargs()
            )
        except subprocess.TimeoutExpired:
            self._log("Timeout durante la rimozione delle varianti onnxruntime preesistenti.", "WARNING")
        except Exception:
            pass

    def _format_pip_line(self, dep_label, line, current_idx, total_deps):
        """Map a pip output line to a short UI status message, or None."""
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
        """Run one pip install with flags, heartbeat watchdog, cancel and full logging."""
        cmd = [executable_path] + args + PIP_NETWORK_ARGS + extra_args + packages
        self._log("Running pip: {}".format(" ".join(str(part) for part in cmd)), "INFO")

        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                cwd=os.path.expanduser("~"),
                **_no_window_kwargs()
            )
        except OSError as error:
            raise RuntimeError("Could not start pip for '{}': {}".format(dep_label, error)) from error

        lines_queue = queue.Queue()

        def _read_output():
            try:
                for line in process.stdout:
                    lines_queue.put(line)
            except Exception:
                pass
            finally:
                lines_queue.put(None)

        threading.Thread(target=_read_output, daemon=True).start()

        recent_logs = deque(maxlen=40)
        current_status = "[{}/{}] {}: waiting for pip...".format(current_step, total_deps, dep_label)
        self._emit(current_status, step_progress)
        last_output = time.monotonic()
        last_heartbeat = 0.0
        try:
            while True:
                self._check_cancel(process)
                try:
                    raw_line = lines_queue.get(timeout=0.15)
                except queue.Empty:
                    now = time.monotonic()
                    if (now - last_output) > PIP_STALL_TIMEOUT:
                        self._terminate_process(process)
                        raise NetworkTimeoutError(
                            "Installing '{}' stalled for {}s: pip is not responding.".format(
                                dep_label, int(PIP_STALL_TIMEOUT)
                            )
                        )
                    if (now - last_heartbeat) >= 1.0:
                        last_heartbeat = now
                        waiting = int(now - last_output)
                        detail = "waiting {}s".format(waiting) if waiting >= 2 else ""
                        if self.message_queue:
                            self.message_queue.put((
                                "RUNNING", current_status, step_progress, detail
                            ))
                    continue

                if raw_line is None:
                    break
                last_output = time.monotonic()
                clean_line = raw_line.strip()
                if not clean_line:
                    continue
                recent_logs.append(clean_line)
                self._log("[{}] {}".format(dep_label, clean_line), "INFO")
                status_msg = self._format_pip_line(dep_label, clean_line, current_step, total_deps)
                if status_msg:
                    current_status = status_msg
                    self._emit(status_msg, step_progress)

            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired as error:
                self._terminate_process(process)
                raise NetworkTimeoutError(
                    "pip non termina dopo la chiusura dell'output: {}".format(dep_label)
                ) from error
            return process.returncode, recent_logs
        finally:
            if process.poll() is None:
                self._terminate_process(process)
            try:
                process.stdout.close()
            except Exception:
                pass

    def execute_installations(self):
        """Install missing pip dependencies for every runtime job in the plan."""
        profile_dict = None
        to_dict = getattr(self.hardware_profile, "to_dict", None)
        if callable(to_dict):
            profile_dict = to_dict()
        if not isinstance(profile_dict, dict):
            profile_dict = {
                key: getattr(self.hardware_profile, key, None)
                for key in ("os_type", "compute_backend", "arch", "is_rosetta",
                            "ram_total_mb", "vram_total_mb", "device_id",
                            "unified_memory", "primary_gpu_name")
            }
        self._log("Hardware profile: {}".format(profile_dict), "INFO")
        jobs = self.plan.get("jobs", [])
        runtime_jobs = []
        for job in jobs:
            if job.get("type") != "runtime":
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

            executable_path = os.path.join(target_path, executable) if executable else None
            if not executable_path or not os.path.exists(executable_path):
                # Offline manifest: the executable field may be missing, resolve it locally
                executable_path = ServiceValidator.resolve_runtime_executable(job)
            if not executable_path or not os.path.exists(executable_path):
                raise FileNotFoundError(
                    "Eseguibile non trovato in {}".format(executable_path or target_path)
                )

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
            env["PYTHONIOENCODING"] = "utf-8"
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
                        # Automatic fallback: retry with CPU onnxruntime without extra args
                        self._log(
                            "GPU onnxruntime install failed for {}; retrying with CPU variant.".format(dep),
                            "WARNING",
                        )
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
                            self._log(
                                "CPU fallback failed for {}: {}".format(dep, error_tail),
                                "ERROR",
                            )
                            raise RuntimeError(
                                f"Error installing '{dep}' (the CPU fallback also failed):\n{error_tail}"
                            )
                        installed_dependencies.extend(['onnxruntime'])
                    else:
                        error_tail = "\n".join(recent_logs)
                        self._log(
                            "pip install failed for {}: {}".format(dep, error_tail),
                            "ERROR",
                        )
                        raise RuntimeError(
                            f"Error installing '{dep}':\n{error_tail}"
                        )
                else:
                    # Record the actually installed dependency names
                    installed_dependencies.extend(resolved_deps)

                completed_deps += 1
                self._emit(f"[{completed_deps}/{total_deps}] Installed {dep}", completed_deps / total_deps)
                self._log("[{}/{}] Installed {}".format(completed_deps, total_deps, dep), "INFO")

            # Store resolved dependencies for this runtime in the plan
            resolved_dependencies_map[runtime_name] = installed_dependencies
            installed_packages_map[runtime_name] = ServiceValidator.probe_installed_packages(
                executable_path, job.get("dependencies", [])
            )
