"""floppy: FiLtering OPtimally using PYthon."""
from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("floppy-cmb")
except PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "0.8.1"

from .cambsims import CMB_Simulator
from .noise_sim import Noise_Simulator
from .blobtemp import BlobTemp_Gen
from .blobpol import BlobPolGen
from .utils import Utils
from .thermal_blob_filter import TempBlob_Detect
from .thermal_significance import TempBlob_Signifi
from .pol_blob_filter import PolBlob_Detect
from .adjacency_analysis import Adjacent_evals

__all__ = [
    "CMB_Simulator", "Noise_Simulator", "BlobTemp_Gen", "BlobPolGen", "Utils",
    "TempBlob_Detect", "TempBlob_Signifi", "PolBlob_Detect", "Adjacent_evals",
]
