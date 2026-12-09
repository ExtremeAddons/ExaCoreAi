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
# Adattatore ExaCoreAi: `pure/` (zero bpy) + `blender/` (tutto il codice bpy).
# NIENTE import di bpy a livello top-level: solo export lazy PEP 562.

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import pure
    from . import blender
    from .blender import register_ai_exa_core, unregister_ai_exa_core


def __getattr__(name):
    if name == 'pure':
        from . import pure
        return pure
    if name == 'blender':
        from . import blender
        return blender
    if name == 'register_ai_exa_core':
        from .blender import register_ai_exa_core
        return register_ai_exa_core
    if name == 'unregister_ai_exa_core':
        from .blender import unregister_ai_exa_core
        return unregister_ai_exa_core
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")