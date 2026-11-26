"""napari-aft: AFT (Alignment by Fourier Transform, Marcotti et al. 2021) in napari.

The widget lives in ``napari_aft._widget`` (napari and Qt). ``napari_aft.core`` does not
import napari.
"""

try:
    from ._version import version as __version__
except ImportError:  # pragma: no cover - not installed
    __version__ = "unknown"

__all__ = ["__version__"]
