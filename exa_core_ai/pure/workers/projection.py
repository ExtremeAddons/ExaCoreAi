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

_TREE_DESC = ("projection: contratto estensibile di proiezione ('flat' | 'equirectangular') "
              "condiviso da client e worker, con fallback retrocompatibile sul vecchio wrap_x.")

SUPPORTED_PROJECTIONS = ('flat', 'equirectangular')


def resolve_projection(projection=None, wrap_x=False):
    """Resolve the effective projection name and horizontal wrap flag.

    The projection is explicit: when omitted, it is derived from the legacy
    `wrap_x` flag for full backward compatibility with existing callers.

    Args:
        projection (str | None): requested projection ('flat' or 'equirectangular').
            None derives the projection from `wrap_x`.
        wrap_x (bool): legacy wrap-around flag, used only when `projection` is None.

    Returns:
        tuple[str, bool]: resolved `(projection, wrap_x)`. `'equirectangular'` always
            enables the horizontal wrap; `'flat'` always disables it.

    Raises:
        ValueError: if `projection` is not one of SUPPORTED_PROJECTIONS.
    """
    if projection is None:
        projection = 'equirectangular' if wrap_x else 'flat'
    if not isinstance(projection, str) or projection not in SUPPORTED_PROJECTIONS:
        supported = ', '.join(repr(name) for name in SUPPORTED_PROJECTIONS)
        raise ValueError(f"Unsupported projection {projection!r}; supported values: {supported}.")
    return projection, projection == 'equirectangular'


def resolve_spherical_options(projection, engine_options=None):
    """Return a normalized copy of engine_options aligned with the resolved projection.

    `'equirectangular'` keeps spherical normalization and tiling enabled unless
    explicitly disabled (`spherical_normalize=False` / `spherical_tiling=False`);
    `'flat'` forces both of them off.

    Args:
        projection (str): resolved projection name.
        engine_options (dict | None): caller engine options (never mutated).

    Returns:
        dict: normalized copy of the engine options.
    """
    opts = dict(engine_options or {})
    if projection == 'flat':
        opts['spherical_normalize'] = False
        opts['spherical_tiling'] = False
    else:
        opts['spherical_normalize'] = bool(opts.get('spherical_normalize', True))
        opts['spherical_tiling'] = bool(opts.get('spherical_tiling', True))
    return opts
