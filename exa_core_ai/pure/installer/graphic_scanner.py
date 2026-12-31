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


import ctypes
import glob
import json
import os
import platform
import re
import subprocess
from dataclasses import dataclass


_SOFTWARE_GPU_MARKERS = ('microsoft basic', 'microsoft remote', 'basic render')
_PROFILE_CACHE = {}


class HardwareProfile:
    """Standardized representation of the user system.

    `os_type` and `compute_backend` restano i primi due campi posizionali per
    retrocompatibilita'; gli altri campi sono opzionali con default neutri.
    """

    def __init__(self, os_type, compute_backend, arch='unknown', is_rosetta=False,
                 ram_total_mb=0, vram_total_mb=0, device_id=0, unified_memory=False,
                 primary_gpu_name=''):
        self.os_type = os_type
        self.compute_backend = compute_backend
        self.arch = arch
        self.is_rosetta = bool(is_rosetta)
        self.ram_total_mb = int(ram_total_mb or 0)
        self.vram_total_mb = int(vram_total_mb or 0)
        self.device_id = int(device_id or 0)
        self.unified_memory = bool(unified_memory)
        self.primary_gpu_name = str(primary_gpu_name or '')

    def to_dict(self):
        return {
            'os_type': self.os_type,
            'compute_backend': self.compute_backend,
            'arch': self.arch,
            'is_rosetta': self.is_rosetta,
            'ram_total_mb': self.ram_total_mb,
            'vram_total_mb': self.vram_total_mb,
            'device_id': self.device_id,
            'unified_memory': self.unified_memory,
            'primary_gpu_name': self.primary_gpu_name,
        }


@dataclass
class ExecutionPolicy:
    """Policy di esecuzione derivata dal profilo hardware (provider, worker, tile, VRAM)."""
    preferred_providers: list
    device_id: int
    persistent_stage_worker: bool
    coreml_compute_units: str
    disable_mem_pattern: bool
    arena_shrinkage: bool
    max_tangent_size: int
    upscaler_tile_2x: int
    upscaler_tile_4x: int


def resolve_execution_policy(profile):
    """Traduce HardwareProfile in ExecutionPolicy (CUDA/DirectML/CoreML/ROCm/OpenVINO/CPU)."""
    backend = str(getattr(profile, 'compute_backend', 'cpu') or 'cpu').lower()
    device_id = int(getattr(profile, 'device_id', 0) or 0)
    vram = int(getattr(profile, 'vram_total_mb', 0) or 0)
    ram = int(getattr(profile, 'ram_total_mb', 0) or 0)

    if backend in ('cuda', 'cuda12', 'cuda13'):
        high = vram == 0 or vram >= 10000
        return ExecutionPolicy(
            preferred_providers=['CUDAExecutionProvider', 'CPUExecutionProvider'],
            device_id=device_id,
            persistent_stage_worker=high,
            coreml_compute_units='CPUAndGPU',
            disable_mem_pattern=False,
            arena_shrinkage=not high,
            max_tangent_size=4096 if high else 2048,
            upscaler_tile_2x=384 if high else 256,
            upscaler_tile_4x=256 if high else 192,
        )
    if backend == 'directml':
        high = vram >= 10000
        return ExecutionPolicy(
            preferred_providers=['DmlExecutionProvider', 'CPUExecutionProvider'],
            device_id=device_id,
            persistent_stage_worker=False,
            coreml_compute_units='CPUAndGPU',
            disable_mem_pattern=True,
            arena_shrinkage=False,
            max_tangent_size=4096 if high else 2048,
            upscaler_tile_2x=256,
            upscaler_tile_4x=192,
        )
    if backend == 'silicon':
        high = ram >= 20000
        return ExecutionPolicy(
            preferred_providers=['CoreMLExecutionProvider', 'CPUExecutionProvider'],
            device_id=device_id,
            persistent_stage_worker=high,
            coreml_compute_units='CPUAndGPU',
            disable_mem_pattern=False,
            arena_shrinkage=False,
            max_tangent_size=4096 if high else 2048,
            upscaler_tile_2x=384 if high else 256,
            upscaler_tile_4x=256 if high else 192,
        )
    if backend == 'coreml':
        return ExecutionPolicy(
            preferred_providers=['CoreMLExecutionProvider', 'CPUExecutionProvider'],
            device_id=device_id,
            persistent_stage_worker=False,
            coreml_compute_units='CPUAndGPU',
            disable_mem_pattern=False,
            arena_shrinkage=False,
            max_tangent_size=2048,
            upscaler_tile_2x=256,
            upscaler_tile_4x=192,
        )
    if backend == 'rocm':
        high = vram >= 12000
        return ExecutionPolicy(
            preferred_providers=['ROCMExecutionProvider', 'CPUExecutionProvider'],
            device_id=device_id,
            persistent_stage_worker=high,
            coreml_compute_units='CPUAndGPU',
            disable_mem_pattern=False,
            arena_shrinkage=False,
            max_tangent_size=4096 if high else 2048,
            upscaler_tile_2x=256,
            upscaler_tile_4x=192,
        )
    if backend == 'openvino':
        return ExecutionPolicy(
            preferred_providers=['OpenVINOExecutionProvider', 'CPUExecutionProvider'],
            device_id=device_id,
            persistent_stage_worker=False,
            coreml_compute_units='CPUAndGPU',
            disable_mem_pattern=False,
            arena_shrinkage=False,
            max_tangent_size=2048,
            upscaler_tile_2x=256,
            upscaler_tile_4x=192,
        )
    return ExecutionPolicy(
        preferred_providers=['CPUExecutionProvider'],
        device_id=0,
        persistent_stage_worker=False,
        coreml_compute_units='CPUAndGPU',
        disable_mem_pattern=False,
        arena_shrinkage=False,
        max_tangent_size=2048,
        upscaler_tile_2x=256,
        upscaler_tile_4x=192,
    )


def clear_cache():
    """Svuota la cache del profilo hardware (per i test)."""
    ProGraphicScanner.clear_cache()


class ProGraphicScanner:
    """
    Enterprise hardware scanner.
    Returns a standardized HardwareProfile instead of specific dependency names.
    """

    @staticmethod
    def _run_system_query(cmd_list, timeout=4.0):
        try:
            kwargs = {"capture_output": True, "text": True, "timeout": timeout}
            if os.name == "nt":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            result = subprocess.run(cmd_list, **kwargs)
            return result.stdout or ""
        except Exception:
            return ""

    @staticmethod
    def _normalize_arch(machine):
        low = str(machine or "").lower()
        if any(token in low for token in ("arm64", "aarch64", "arm")):
            return "arm64"
        if any(token in low for token in ("x86_64", "amd64", "x64", "x86", "i386", "i686")):
            return "x86_64"
        return "unknown"

    @staticmethod
    def _detect_gpu_vendor(name):
        low = str(name or "").lower()
        if any(token in low for token in ("nvidia", "geforce", "quadro", "tesla", "rtx")):
            return "nvidia"
        if any(token in low for token in ("amd", "radeon")) or low.startswith("ati") or " ati " in low:
            return "amd"
        if "intel" in low:
            return "intel"
        if "apple" in low:
            return "apple"
        return "other"

    @classmethod
    def _select_primary_gpu(cls, gpus, prefer_nvidia=False):
        """Seleziona la GPU primaria (discreta su sistemi ibridi) e ne ritorna (entry, device_id)."""
        if not gpus:
            return None, 0
        if prefer_nvidia:
            for idx, gpu in enumerate(gpus):
                if cls._detect_gpu_vendor(gpu.get('name', '')) == 'nvidia':
                    return gpu, idx
        for idx, gpu in enumerate(gpus):
            if cls._detect_gpu_vendor(gpu.get('name', '')) not in ('intel', 'apple'):
                return gpu, idx
        return gpus[0], 0

    @staticmethod
    def _is_software_gpu(name):
        low = str(name or "").lower()
        return any(marker in low for marker in _SOFTWARE_GPU_MARKERS)

    # ------------------------------------------------------------------ Windows
    @staticmethod
    def _windows_ram_mb():
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong),
                    ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys // (1024 * 1024))
        except Exception:
            pass
        return 0

    @classmethod
    def _parse_windows_gpu_json(cls, raw):
        """Parsa il JSON di Get-CimInstance Win32_VideoController (Name + AdapterRAM)."""
        if not raw or not str(raw).strip():
            return []
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            return []
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            return []
        gpus = []
        for item in data:
            if not isinstance(item, dict):
                continue
            name = str(item.get('Name') or item.get('name') or '').strip()
            if not name or cls._is_software_gpu(name):
                continue
            raw_ram = item.get('AdapterRAM')
            if raw_ram is None:
                raw_ram = item.get('adapterRam', item.get('adapterram', 0))
            try:
                ram_bytes = int(raw_ram or 0)
            except (TypeError, ValueError):
                ram_bytes = 0
            ram_mb = int(max(0, ram_bytes) // (1024 * 1024)) if ram_bytes else 0
            gpus.append({'name': name, 'vram_mb': ram_mb})
        return gpus

    @classmethod
    def _list_windows_gpu_entries(cls):
        """Fallback tramite EnumDisplayDevicesW quando PowerShell non risponde."""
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
            seen = set()
            while user32.EnumDisplayDevicesW(None, idx, ctypes.byref(dev), 0):
                name = (dev.DeviceString or "").strip()
                key = name.lower()
                if name and key not in seen and not cls._is_software_gpu(name):
                    seen.add(key)
                    gpus.append({'name': name, 'vram_mb': 0})
                idx += 1
        except Exception:
            pass
        return gpus

    @classmethod
    def _list_windows_gpus(cls):
        return " ".join(gpu['name'].lower() for gpu in cls._query_windows_gpus())

    @classmethod
    def _windows_registry_vram_map(cls):
        """Mappa {nome scheda lower: VRAM MB} da finestra di registro Display Adapters.

        `Win32_VideoController.AdapterRAM` e' un uint32 e tronca le VRAM oltre 4 GiB:
        il registro espone `HardwareInformation.qwMemorySize` a 64 bit.
        """
        vram_map = {}
        try:
            import winreg
        except Exception:
            return vram_map
        try:
            class_path = r'SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
            root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_path, 0, winreg.KEY_READ)
            try:
                index = 0
                while True:
                    try:
                        sub_name = winreg.EnumKey(root, index)
                    except OSError:
                        break
                    index += 1
                    if not str(sub_name).isdigit():
                        continue
                    try:
                        sub_key = winreg.OpenKey(root, sub_name, 0, winreg.KEY_READ)
                    except OSError:
                        continue
                    try:
                        try:
                            desc, _ = winreg.QueryValueEx(sub_key, 'DriverDesc')
                        except OSError:
                            desc = ''
                        try:
                            raw_size, _ = winreg.QueryValueEx(
                                sub_key, 'HardwareInformation.qwMemorySize')
                        except OSError:
                            raw_size = None
                        if raw_size is None:
                            continue
                        if isinstance(raw_size, (bytes, bytearray)):
                            mem_bytes = int.from_bytes(raw_size, 'little')
                        else:
                            mem_bytes = int(raw_size)
                        if mem_bytes <= 0:
                            continue
                        name = str(desc or '').strip().lower()
                        if name:
                            vram_map[name] = int(mem_bytes // (1024 * 1024))
                    finally:
                        try:
                            winreg.CloseKey(sub_key)
                        except Exception:
                            pass
            finally:
                try:
                    winreg.CloseKey(root)
                except Exception:
                    pass
        except Exception:
            pass
        return vram_map

    @classmethod
    def _query_windows_gpus(cls):
        command = (
            'Get-CimInstance Win32_VideoController | '
            'Select-Object Name,AdapterRAM | ConvertTo-Json -Compress'
        )
        raw = cls._run_system_query(
            ['powershell', '-NoProfile', '-NonInteractive', '-Command', command], timeout=4.0
        )
        gpus = cls._parse_windows_gpu_json(raw)
        if not gpus:
            gpus = cls._list_windows_gpu_entries()
        try:
            reg_map = cls._windows_registry_vram_map() or {}
        except Exception:
            reg_map = {}
        if reg_map:
            for gpu in gpus:
                name = str(gpu.get('name', '')).strip().lower()
                if not name:
                    continue
                reg_vram = reg_map.get(name)
                if reg_vram is None:
                    for reg_name, reg_mb in reg_map.items():
                        if reg_name and (reg_name in name or name in reg_name):
                            reg_vram = reg_mb
                            break
                if reg_vram:
                    gpu['vram_mb'] = max(int(gpu.get('vram_mb', 0) or 0), int(reg_vram))
        return gpus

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
        arch = cls._normalize_arch(platform.machine())
        ram_mb = cls._windows_ram_mb()
        cuda_ver = cls._get_cuda_driver_version(('nvcuda.dll',), use_windll=True)
        gpus = cls._query_windows_gpus()
        if cuda_ver >= 13000:
            backend = 'cuda13'
        elif cuda_ver >= 12000:
            backend = 'cuda12'
        elif gpus:
            backend = 'directml'
        else:
            backend = 'cpu'
        if backend in ('cuda12', 'cuda13'):
            # CUDA enumera le sole GPU NVIDIA: device_id e' l'indice ordinale tra quelle.
            nvidia_gpus = [g for g in gpus
                           if g.get('vendor') == 'nvidia'
                           or cls._detect_gpu_vendor(g.get('name', '')) == 'nvidia']
            if nvidia_gpus:
                primary = max(nvidia_gpus, key=lambda g: int(g.get('vram_mb', 0) or 0))
                device_id = nvidia_gpus.index(primary)
            else:
                primary, device_id = None, 0
            gpu_name = primary.get('name', '') if primary else ''
            vram = int(primary.get('vram_mb', 0)) if primary else 0
            nvidia_vram = cls._query_nvidia_vram_mb()
            if nvidia_vram > 0:
                vram = nvidia_vram
        elif backend == 'directml':
            # DirectML/DXGI enumera tutti gli adattatori hardware: indice nella lista completa.
            primary, device_id = cls._select_primary_gpu(gpus, prefer_nvidia=False)
            gpu_name = primary.get('name', '') if primary else ''
            vram = int(primary.get('vram_mb', 0)) if primary else 0
        else:
            primary, device_id = None, 0
            gpu_name = ''
            vram = 0
        return HardwareProfile('windows', backend, arch=arch, ram_total_mb=ram_mb,
                               vram_total_mb=vram, device_id=device_id,
                               primary_gpu_name=gpu_name)

    # ------------------------------------------------------------------ macOS
    @staticmethod
    def _parse_size_mb(value):
        if value is None:
            return 0
        if isinstance(value, (int, float)):
            return int(value)
        text = str(value).strip().lower().replace(',', '')
        match = re.search(r'(\d+(?:\.\d+)?)\s*(gb|gib|mb|mib)', text)
        if match:
            number = float(match.group(1))
            return int(number * 1024) if match.group(2).startswith('g') else int(number)
        if text.isdigit():
            return int(text)
        return 0

    @classmethod
    def _parse_macos_gpus_json(cls, raw):
        if not raw or not str(raw).strip():
            return []
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            return []
        entries = data.get('SPDisplaysDataType') if isinstance(data, dict) else None
        if not isinstance(entries, list):
            return []
        gpus = []
        for item in entries:
            if not isinstance(item, dict):
                continue
            name = str(item.get('sppci_model') or item.get('_name') or '').strip()
            if not name and isinstance(item.get('_items'), list) and item['_items']:
                first = item['_items'][0]
                if isinstance(first, dict):
                    name = str(first.get('sppci_model') or first.get('_name') or '').strip()
            vendor = cls._detect_gpu_vendor(' '.join(
                str(item.get(key) or '') for key in ('sppci_model', 'sppci_vendor', '_name', 'spdisplays_vendor')
            ))
            if vendor == 'other' and 'apple' in name.lower():
                vendor = 'apple'
            vram = 0
            for key in ('spdisplays_vram', 'spdisplays_vram_total', 'spdisplays_vram_shared'):
                if item.get(key):
                    vram = max(vram, cls._parse_size_mb(item.get(key)))
            gpus.append({'name': name or 'GPU', 'vendor': vendor, 'vram_mb': vram})
        return gpus

    @classmethod
    def _macos_sysctl(cls, key, timeout=2.0):
        return cls._run_system_query(['sysctl', '-n', key], timeout=timeout).strip()

    @classmethod
    def _macos_is_rosetta(cls):
        return cls._macos_sysctl('sysctl.proc_translated') == '1'

    @classmethod
    def _macos_ram_mb(cls):
        raw = cls._macos_sysctl('hw.memsize')
        try:
            return int(raw) // (1024 * 1024)
        except (TypeError, ValueError):
            return 0

    @classmethod
    def _macos_gpus(cls):
        raw = cls._run_system_query(
            ['system_profiler', 'SPDisplaysDataType', '-json'], timeout=4.0
        )
        return cls._parse_macos_gpus_json(raw)

    @classmethod
    def _scan_macos(cls):
        arch = cls._normalize_arch(platform.machine())
        is_rosetta = cls._macos_is_rosetta()
        try:
            version = platform.mac_ver()[0] or ''
        except Exception:
            version = ''
        try:
            major = int(str(version).split('.')[0])
        except (TypeError, ValueError):
            major = 0
        ram_mb = cls._macos_ram_mb()
        gpus = cls._macos_gpus()
        primary, _ = cls._select_primary_gpu(gpus, prefer_nvidia=False)
        gpu_name = primary.get('name', '') if primary else ''
        has_apple = any(
            g.get('vendor') == 'apple' or cls._detect_gpu_vendor(g.get('name', '')) == 'apple'
            for g in gpus
        )
        if arch == 'arm64' or is_rosetta or has_apple:
            return HardwareProfile('macos', 'silicon', arch='arm64', is_rosetta=is_rosetta,
                                   ram_total_mb=ram_mb, vram_total_mb=int(ram_mb * 0.65),
                                   device_id=0, unified_memory=True, primary_gpu_name=gpu_name)
        amd_gpus = [g for g in gpus if g.get('vendor') == 'amd'
                    or cls._detect_gpu_vendor(g.get('name', '')) == 'amd']
        if arch == 'x86_64' and not is_rosetta and major >= 12 and amd_gpus:
            amd = amd_gpus[0]
            return HardwareProfile('macos', 'coreml', arch='x86_64', is_rosetta=False,
                                   ram_total_mb=ram_mb, vram_total_mb=int(amd.get('vram_mb', 0)),
                                   device_id=0, primary_gpu_name=amd.get('name', ''))
        return HardwareProfile('macos', 'cpu', arch=arch, is_rosetta=False,
                               ram_total_mb=ram_mb, device_id=0, primary_gpu_name=gpu_name)

    # ------------------------------------------------------------------ Linux
    @staticmethod
    def _linux_ram_mb():
        try:
            with open('/proc/meminfo', 'r', encoding='utf-8', errors='ignore') as handle:
                for line in handle:
                    if line.startswith('MemTotal:'):
                        parts = line.split()
                        if len(parts) >= 2:
                            return int(parts[1]) // 1024
        except (OSError, ValueError):
            pass
        return 0

    @staticmethod
    def _linux_sysfs_gpus():
        vendor_ids = {'0x1002': ('amd', 'AMD'), '0x8086': ('intel', 'Intel'), '0x10de': ('nvidia', 'Nvidia')}
        gpus = []
        for vendor_path in sorted(glob.glob('/sys/class/drm/card*/device/vendor')):
            device_dir = os.path.dirname(vendor_path)
            card_name = os.path.basename(os.path.dirname(device_dir))
            if not (card_name.startswith('card') and card_name[4:].isdigit()):
                continue
            try:
                with open(vendor_path, 'r', encoding='utf-8', errors='ignore') as handle:
                    vendor_id = handle.read().strip().lower()
            except OSError:
                continue
            if vendor_id not in vendor_ids:
                continue
            vendor, label = vendor_ids[vendor_id]
            vram_mb = 0
            try:
                with open(os.path.join(device_dir, 'mem_info_vram_total'), 'r', encoding='utf-8') as handle:
                    vram_mb = int(handle.read().strip()) // (1024 * 1024)
            except (OSError, ValueError):
                vram_mb = 0
            gpus.append({'name': label, 'vendor': vendor, 'vram_mb': vram_mb})
        return gpus

    @classmethod
    def _linux_lspci_gpus(cls):
        raw = cls._run_system_query(['lspci'], timeout=4.0)
        gpus = []
        for line in raw.splitlines():
            low = line.lower()
            if 'vga' not in low and '3d' not in low and 'display' not in low:
                continue
            vendor = cls._detect_gpu_vendor(line)
            if vendor in ('amd', 'intel', 'nvidia'):
                label = {'amd': 'AMD', 'intel': 'Intel', 'nvidia': 'Nvidia'}[vendor]
                gpus.append({'name': label, 'vendor': vendor, 'vram_mb': 0})
        return gpus

    @classmethod
    def _linux_gpus(cls):
        gpus = cls._linux_sysfs_gpus()
        if gpus:
            return gpus
        return cls._linux_lspci_gpus()

    @classmethod
    def _query_nvidia_vram_mb(cls):
        """VRAM totale NVIDIA (MB) via nvidia-smi; 0 se lo strumento non e' disponibile."""
        raw = cls._run_system_query(
            ['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'], timeout=2.0
        )
        values = []
        for line in raw.splitlines():
            token = line.strip().split(',')[0].strip()
            if token.isdigit():
                values.append(int(token))
        return max(values) if values else 0

    @classmethod
    def _linux_nvidia_vram_mb(cls):
        """Alias retrocompatibile di `_query_nvidia_vram_mb`."""
        return cls._query_nvidia_vram_mb()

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
        arch = cls._normalize_arch(platform.machine())
        ram_mb = cls._linux_ram_mb()
        cuda_ver = cls._get_cuda_driver_version(('libcuda.so.1', 'libcuda.so'), use_windll=False)
        gpus = cls._linux_gpus()
        if cuda_ver >= 13000 or cuda_ver >= 12000:
            backend = 'cuda13' if cuda_ver >= 13000 else 'cuda12'
            vram = cls._query_nvidia_vram_mb()
            nvidia_gpus = [g for g in gpus
                           if g.get('vendor') == 'nvidia'
                           or cls._detect_gpu_vendor(g.get('name', '')) == 'nvidia']
            if nvidia_gpus:
                primary = max(nvidia_gpus, key=lambda g: int(g.get('vram_mb', 0) or 0))
                device_id = nvidia_gpus.index(primary)
            else:
                primary, device_id = None, 0
            return HardwareProfile('linux', backend, arch=arch, ram_total_mb=ram_mb,
                                   vram_total_mb=vram, device_id=device_id,
                                   primary_gpu_name=(primary.get('name', '') if primary else ''))
        amd_gpus = [g for g in gpus if g.get('vendor') == 'amd'
                    or cls._detect_gpu_vendor(g.get('name', '')) == 'amd']
        if amd_gpus and cls._has_linux_rocm():
            amd = max(amd_gpus, key=lambda g: int(g.get('vram_mb', 0) or 0))
            return HardwareProfile('linux', 'rocm', arch=arch, ram_total_mb=ram_mb,
                                   vram_total_mb=int(amd.get('vram_mb', 0)),
                                   device_id=amd_gpus.index(amd), primary_gpu_name=amd.get('name', ''))
        intel_gpus = [g for g in gpus if g.get('vendor') == 'intel'
                      or cls._detect_gpu_vendor(g.get('name', '')) == 'intel']
        if intel_gpus:
            intel = intel_gpus[0]
            return HardwareProfile('linux', 'openvino', arch=arch, ram_total_mb=ram_mb,
                                   vram_total_mb=int(intel.get('vram_mb', 0)),
                                   device_id=0, primary_gpu_name=intel.get('name', ''))
        primary = gpus[0] if gpus else None
        return HardwareProfile('linux', 'cpu', arch=arch, ram_total_mb=ram_mb,
                               device_id=0, primary_gpu_name=(primary.get('name', '') if primary else ''))

    # ------------------------------------------------------------------ entry
    @classmethod
    def clear_cache(cls):
        _PROFILE_CACHE.clear()

    @classmethod
    def get_system_profile(cls, force_preference=None):
        """
        Returns the hardware profile.
        Allowed force_preference values: 'cuda', 'rocm', 'directml', 'openvino', 'silicon', 'coreml', 'cpu'
        """
        sys_name = platform.system().lower()
        os_mapped = "macos" if sys_name == "darwin" else sys_name
        arch = cls._normalize_arch(platform.machine())

        if force_preference:
            return HardwareProfile(os_mapped, force_preference.lower(), arch=arch)

        cached = _PROFILE_CACHE.get(os_mapped)
        if cached is not None:
            return cached

        if os_mapped == "windows":
            profile = cls._scan_windows()
        elif os_mapped == "linux":
            profile = cls._scan_linux()
        elif os_mapped == "macos":
            profile = cls._scan_macos()
        else:
            profile = HardwareProfile("unknown", "cpu", arch=arch)
        _PROFILE_CACHE[os_mapped] = profile
        return profile
