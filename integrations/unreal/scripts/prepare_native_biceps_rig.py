"""Keep the accepted fixed-cap fixture while building a separate native bone rig."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_native_biceps

prepare_native_biceps.ROOT = "/Game/Generated/NativeBiceps_v2"
prepare_native_biceps.main(rigged=True)
