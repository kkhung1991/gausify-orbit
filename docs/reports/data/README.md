# Test videos

Videos the trainer was measured on, kept as the video and (when the app has
computed them) its cameras rather than as images, which would be ten times
the size. `../figures/video_dataset.py` makes the training dataset again
from a folder here.

| Folder | What it is |
|---|---|
| `2yd1dnx/` | A generated turntable video of a character's head: 1592×1300, 24 fps, 242 frames, one full turn on a plain grey background. The first video that isn't synthetic to go through the host and gsplat; its focal length is long (about 17° across), which leaves the cameras weakly constrained. `frames.json` and `sparse/0` are the app's own 220 frames and cameras for it (AKAZE estimator, 220/220 registered, 1.07 px), the same numbers as the run on the Space. |
