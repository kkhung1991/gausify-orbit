"""The fusion of SHARP onto a trained splat lives in host/sharp_fuse.py now,
where the training host runs it. This is the same thing under the name the
tests were run with:

    python docs/reports/figures/sharp_view.py predict|fuse|presets|sheet ...
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "host"))
from sharp_fuse import *  # noqa: E402,F401,F403
from sharp_fuse import main  # noqa: E402

if __name__ == "__main__":
    main()
