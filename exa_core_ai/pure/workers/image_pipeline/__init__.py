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

_TREE_DESC = "image_pipeline: orchestratore image AI (ToneMapper, RegionCropper, AdaptiveUpscaler, ImageAIOrchestrator)."


from .context import PipelineContext
from .tone_mapper import ToneMapper
from .cropper import RegionCropper
from .upscaler import BaseUpscaler, AdaptiveUpscaler
from .base_engine import BaseAIEngine
from .exr_codec import ExrCodec
from .orchestrator import ImageAIOrchestrator
from .spherical_projection import TangentFrame, EquirectangularProjection, SphericalImageNormalizer
