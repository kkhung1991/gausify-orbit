# Test videos

Videos the trainer was measured on, kept as the video and (when the app has
computed them) its cameras rather than as images, which would be ten times
the size. `../figures/video_dataset.py` makes the training dataset again
from a folder here.

| Folder | What it is |
|---|---|
| `2yd1dnx/` | A generated turntable video of a character's head: 1592×1300, 24 fps, 242 frames, one full turn on a plain grey background. The first video that isn't synthetic to go through the host and gsplat; its focal length is long (about 17° across), which leaves the cameras weakly constrained. `frames.json` and `sparse/0` are the app's own 220 frames and cameras for it (AKAZE estimator, 220/220 registered, 1.07 px), the same numbers as the run on the Space. |
| `2yd1dnp/` | A generated turntable video of a grey dragon-like head with large ears and fins, matt skin: 1292×1604 (upright), 24 fps, 242 frames, one full turn on a plain grey background. The video only: the host makes its frames, cutout and cameras (`video_dataset.py --frames 220`, `host/cutout.py`, `host/poses.py`). The second subject of the SHARP fusion tests. |
| `2j7gd7h/` | A generated turntable video of a brown dragon bust with spines down its neck and a glossy eye: 1292×1604 (upright), 24 fps, 242 frames, one full turn on a plain warm-grey background. The video only, as above. The third subject. |
| `281do1p/` | A generated turntable video of a blue long-haired character with a cap, goggles and a ringed tail, glossy skin and cloth: 1180×1756 (upright), 24 fps, 289 frames, one full turn on a near-black background. The video only, as above. The fourth subject, and the first on a dark backdrop. |
| `289x7b2/` | A generated turntable video of a fish-headed character in an orange jumper and grey dungarees, holding a drink: 1440×1440, 24 fps, 242 frames, one full turn on a plain pale background. The video only, as above. The fifth subject: scales, knitted cloth and thin fins. |
| `22nbml8/` | A generated turntable video of a green dragon-like creature in mid-leap, whole body, with large orange-lined ears, a leafy mane and a finned tail, matt skin: 1740×1192 (landscape), 24 fps, 242 frames, one full turn on a plain pale-grey background. The video only, as above. The sixth subject: a long body with thin legs, ears and tail fins. |
