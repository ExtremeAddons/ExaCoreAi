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


import platform
import ctypes
import subprocess
import os


class HardwareProfile:
    """
    Standardized representation of the user system.
    """

    def __init__(self, os_type, compute_backend):
        self.os_type = os_type
        self.compute_backend = compute_backend


class ProGraphicScanner:
    """
    Enterprise hardware scanner.
    Returns a standardized HardwareProfile instead of specific dependency names.
    """

    @staticmethod
    def _run_system_query(cmd_list):
        try:
            kwargs = {"capture_output": True, "text": True}
            if os.name == "nt":
                kwargs["creationflags"] = 0x08000000
            result = subprocess.run(cmd_list, **kwargs)
            return result.stdout.lower()
        except Exception:
            return ""

    @classmethod
    def _list_windows_gpus(cls):
        gpus = []
        try:
            class DISPLAY_DEVICEW(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("DeviceName", ctypes.c_wchar * 32),
                    ("DeviceString", ctypes.c_wchar * 128),
                    ("StateFlags", ctypes.c_uint32),
                    ("DeviceID", ctypes.c_wchar * 128),
                    ("DeviceKey", ctypes.c_wchar * 128),
                ]

            user32 = ctypes.windll.user32
            dev = DISPLAY_DEVICEW()
            dev.cb = ctypes.sizeof(dev)
            idx = 0
            while user32.EnumDisplayDevicesW(None, idx, ctypes.byref(dev), 0):
                name = (dev.DeviceString or "").strip().lower()
                if name:
                    gpus.append(name)
                idx += 1
        except Exception:
            pass
        return " ".join(gpus)

    @staticmethod
    def _get_cuda_driver_version(lib_names, use_windll=False):
        loader = ctypes.windll if use_windll else ctypes.cdll
        for lib_name in lib_names:
            try:
                lib = loader.LoadLibrary(lib_name)
            except OSError:
                continue
            fn = getattr(lib, 'cuDriverGetVersion', None)
            if fn is None:
                continue
            fn.argtypes = [ctypes.POINTER(ctypes.c_int)]
            fn.restype = ctypes.c_int
            ver = ctypes.c_int(0)
            res = fn(ctypes.byref(ver))
            if res == 0 and ver.value > 0:
                return int(ver.value)
        return 0

    @classmethod
    def _scan_windows(cls):
        has_amd = False
        has_intel = False
        cuda_ver = cls._get_cuda_driver_version(('nvcuda.dll',), use_windll=True)
        if cuda_ver >= 13000:
            return HardwareProfile('windows', 'cuda13')
        if cuda_ver >= 12000:
            return HardwareProfile('windows', 'cuda12')
        gpu_info = cls._list_windows_gpus()
        if not gpu_info:
            gpu_info = cls._run_system_query(['wmic', 'path', 'win32_VideoController', 'get', 'name'])
        if 'amd' in gpu_info or 'radeon' in gpu_info:
            has_amd = True
        if 'intel' in gpu_info:
            has_intel = True
        if 'nvidia' in gpu_info or has_amd or has_intel:
            return HardwareProfile('windows', 'directml')
        return HardwareProfile('windows', 'cpu')

    @classmethod
    def _has_linux_rocm(cls):
        if os.path.isdir('/opt/rocm'):
            return True
        for lib_name in ('libamdhip64.so', 'libamdhip64.so.6', 'libamdhip64.so.5'):
            try:
                ctypes.cdll.LoadLibrary(lib_name)
                return True
            except OSError:
                continue
        return False

    @classmethod
    def _scan_linux(cls):
        has_amd = False
        has_intel = False
        cuda_ver = cls._get_cuda_driver_version(('libcuda.so.1', 'libcuda.so'), use_windll=False)
        if cuda_ver >= 13000:
            return HardwareProfile('linux', 'cuda13')
        if cuda_ver >= 12000:
            return HardwareProfile('linux', 'cuda12')
        raw_lspci = cls._run_system_query(['lspci'])
        gpu_lines = [
            line for line in raw_lspci.splitlines()
            if ('vga' in line or '3d' in line or 'display' in line)
        ]
        gpu_info = "\n".join(gpu_lines)
        if 'amd' in gpu_info or 'radeon' in gpu_info or 'ati' in gpu_info:
            has_amd = True
        if 'intel' in gpu_info:
            has_intel = True
        if has_amd and cls._has_linux_rocm():
            return HardwareProfile('linux', 'rocm')
        if has_intel:
            return HardwareProfile('linux', 'openvino')
        return HardwareProfile('linux', 'cpu')

    @classmethod
    def _scan_macos(cls):
        machine = platform.machine().lower()
        if "arm64" in machine:
            return HardwareProfile("macos", "silicon")
        return HardwareProfile("macos", "cpu")

    @classmethod
    def get_system_profile(cls, force_preference=None):
        """
        Returns the hardware profile.
        Allowed force_preference values: 'cuda', 'rocm', 'directml', 'openvino', 'silicon', 'cpu'
        """
        sys_name = platform.system().lower()
        os_mapped = "macos" if sys_name == "darwin" else sys_name

        if force_preference:
            return HardwareProfile(os_mapped, force_preference.lower())

        if os_mapped == "windows":
            return cls._scan_windows()
        if os_mapped == "linux":
            return cls._scan_linux()
        if os_mapped == "macos":
            return cls._scan_macos()

        return HardwareProfile("unknown", "cpu")


