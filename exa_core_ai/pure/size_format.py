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

_TREE_DESC = "size_format: formattatori puri per dimensioni byte e velocità di download (base 1024)."

"""
Formattatori puri per dimensioni e velocità di download.
Specchia la semantica di common/pure/file_utils.bytes_to_human (B/KiB/MiB/GiB/TiB, base 1024)
per mantenere il package exa_core_ai standalone, senza dipendenze dall'albero dell'addon.
"""


def bytes_to_human(size, dp=2):
    """Return the byte size in human-readable format, for example 1536 -> 1.50 KiB."""
    size = max(0, int(size or 0))
    for unit in ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB']:
        if size < 1024.0 or unit == 'PiB':
            break
        size /= 1024.0
    return f"{size:.{dp}f} {unit}"


def speed_to_human(bytes_per_second, dp=1):
    """Return a download speed in human-readable form, for example 13107200 -> 12.5 MiB/s."""
    if not bytes_per_second or bytes_per_second <= 0:
        return ""
    value = float(bytes_per_second)
    for unit in ['B', 'KiB', 'MiB', 'GiB', 'TiB']:
        if value < 1024.0 or unit == 'TiB':
            break
        value /= 1024.0
    return f"{value:.{dp}f} {unit}/s"
