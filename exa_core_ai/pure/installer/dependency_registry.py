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
#   Copyright 2019 2026(C) Andrea Donati
#

import re


class DependencyRegistry:
    """
    Centralized registry to map hardware profiles to specific pip dependencies and URLs.
    This replaces hardcoded logic and scales to PyTorch, TensorFlow, xFormers etc.
    """

    # Nome del modulo importabile per ogni pacchetto pip dichiarato in service_config.json
    _IMPORT_NAMES = {
        "pillow": "PIL",
        "opencv-python": "cv2",
        "opencv-python-headless": "cv2",
        "onnxruntime": "onnxruntime",
        "safetensors": "safetensors",
        "openexr": "OpenEXR",
    }

    _DISTRIBUTION_NAMES = {
        "pillow": "Pillow",
        "opencv-python": "opencv-python",
        "opencv-python-headless": "opencv-python-headless",
        "onnxruntime": "onnxruntime",
        "safetensors": "safetensors",
        "openexr": "OpenEXR",
    }

    _ONNXRUNTIME_VARIANTS = (
        "onnxruntime",
        "onnxruntime-gpu",
        "onnxruntime-directml",
        "onnxruntime-rocm",
        "onnxruntime-openvino",
    )

    @staticmethod
    def _base_name(dependency):
        return re.split(r'[=<>!~\[]', str(dependency).strip())[0].strip().lower()

    @classmethod
    def get_import_name(cls, dependency):
        """Nome del modulo Python importabile per una dipendenza pip (es. 'Pillow==10.2.0' -> 'PIL')."""
        base_name = cls._base_name(dependency)
        if base_name in cls._IMPORT_NAMES:
            return cls._IMPORT_NAMES[base_name]
        if base_name.startswith("onnxruntime"):
            return "onnxruntime"
        return base_name.replace("-", "_")

    @classmethod
    def get_distribution_name(cls, dependency):
        """Nome della distribuzione pip interrogabile con importlib.metadata.version()."""
        base_name = cls._base_name(dependency)
        return cls._DISTRIBUTION_NAMES.get(base_name, base_name)

    @classmethod
    def get_distribution_candidates(cls, dependency):
        """Nomi distribuzione candidati (le varianti onnxruntime possono coesistere)."""
        base_name = cls._base_name(dependency)
        if base_name.startswith("onnxruntime"):
            return list(cls._ONNXRUNTIME_VARIANTS)
        return [cls.get_distribution_name(dependency)]

    @staticmethod
    def get_pinned_version(dependency):
        """Versione fissata con pin esatto '==' (None se assente)."""
        match = re.search(r'==\s*([^,;\s]+)', str(dependency).strip())
        return match.group(1) if match else None

    @classmethod
    def get_package_key(cls, dependency):
        """Chiave canonica per installed_packages (es. 'Pillow', 'onnxruntime')."""
        base_name = cls._base_name(dependency)
        if base_name.startswith("onnxruntime"):
            return "onnxruntime"
        return cls.get_distribution_name(dependency)

    @staticmethod
    def get_install_instructions(profile, dependency_base_name):
        registry = {
            "onnxruntime": {
                "windows": {
                    "cuda13": {"pkg": "onnxruntime-gpu[cuda,cudnn]>=1.24.4,<1.27", "extra_args": []},
                    "cuda12": {"pkg": "onnxruntime-gpu[cuda,cudnn]>=1.24.4,<1.27", "extra_args": []},
                    "cuda": {"pkg": "onnxruntime-gpu[cuda,cudnn]>=1.24.4,<1.27", "extra_args": []},
                    "directml": {"pkg": "onnxruntime-directml", "extra_args": []},
                    "cpu": {"pkg": "onnxruntime", "extra_args": []}
                },
                "linux": {
                    "cuda13": {"pkg": "onnxruntime-gpu[cuda,cudnn]>=1.24.4,<1.27", "extra_args": []},
                    "cuda12": {"pkg": "onnxruntime-gpu[cuda,cudnn]>=1.24.4,<1.27", "extra_args": []},
                    "cuda": {"pkg": "onnxruntime-gpu[cuda,cudnn]>=1.24.4,<1.27", "extra_args": []},
                    "rocm": {"pkg": "onnxruntime-rocm", "extra_args": []},
                    "openvino": {"pkg": "onnxruntime-openvino", "extra_args": []},
                    "cpu": {"pkg": "onnxruntime", "extra_args": []}
                },
                'macos': {
                    'silicon': {'pkg': 'onnxruntime', 'extra_args': []},
                    'coreml': {'pkg': 'onnxruntime', 'extra_args': []},
                    'cpu': {'pkg': 'onnxruntime', 'extra_args': []}
                }
            },
            "pytorch": {
                "windows": {
                    "cuda": {"pkg": "torch torchvision torchaudio",
                             "extra_args": ["--index-url", "https://download.pytorch.org/whl/cu121"]},
                    "directml": {"pkg": "torch torchvision torchaudio", "extra_args": []},
                    "cpu": {"pkg": "torch torchvision torchaudio", "extra_args": []}
                },
                "linux": {
                    "cuda": {"pkg": "torch torchvision torchaudio",
                             "extra_args": ["--index-url", "https://download.pytorch.org/whl/cu121"]},
                    "rocm": {"pkg": "torch torchvision torchaudio",
                             "extra_args": ["--index-url", "https://download.pytorch.org/whl/rocm60"]},
                    "openvino": {"pkg": "torch torchvision torchaudio", "extra_args": []},
                    "cpu": {"pkg": "torch torchvision torchaudio", "extra_args": []}
                },
                "macos": {
                    "silicon": {"pkg": "torch torchvision torchaudio", "extra_args": []},
                    "cpu": {"pkg": "torch torchvision torchaudio", "extra_args": []}
                }
            }
        }

        os_type = getattr(profile, 'os_type', '')
        backend = getattr(profile, 'compute_backend', 'cpu')
        arch = getattr(profile, 'arch', '')
        if not isinstance(arch, str):
            arch = ''
        is_rosetta = bool(getattr(profile, 'is_rosetta', False))

        # Windows ARM64: le ruote CUDA non esistono, si ricade sulla variante CPU.
        if dependency_base_name == 'onnxruntime' and os_type == 'windows' and arch == 'arm64':
            if backend not in ('directml', 'cpu'):
                backend = 'cpu'

        os_data = registry.get(dependency_base_name, {}).get(os_type, {})
        result = os_data.get(backend, os_data.get("cpu"))

        # macOS Intel (non Rosetta): ultima serie con wheel binarie macosx_x86_64 su PyPI.
        if (dependency_base_name == 'onnxruntime' and os_type == 'macos'
                and arch == 'x86_64' and not is_rosetta and result):
            result = {'pkg': 'onnxruntime<=1.19.2', 'extra_args': list(result.get('extra_args', []))}

        return result