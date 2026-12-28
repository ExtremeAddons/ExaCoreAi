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

    @classmethod
    def get_import_name(cls, dependency):
        """Nome del modulo Python importabile per una dipendenza pip (es. 'Pillow==10.2.0' -> 'PIL')."""
        base_name = re.split(r'[=<>!~\[]', str(dependency).strip())[0].strip().lower()
        if base_name in cls._IMPORT_NAMES:
            return cls._IMPORT_NAMES[base_name]
        if base_name.startswith("onnxruntime"):
            return "onnxruntime"
        return base_name.replace("-", "_")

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

        os_data = registry.get(dependency_base_name, {}).get(profile.os_type, {})
        result = os_data.get(profile.compute_backend, os_data.get("cpu"))

        return result