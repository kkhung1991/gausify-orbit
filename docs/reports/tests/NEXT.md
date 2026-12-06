# Next: reminders

Things decided to come back to, so they are not forgotten. Newest first.

## Open

- **The patches of several frames.** On five more subjects (tests 27 to
  31) eight frames all round were worse than the trained splat alone: SHARP
  on 1 to 9% of the surface, in patches with ragged edges. `--around` (a
  strip top to bottom for each frame instead of a patch at the cameras'
  height) was run once, on the green creature (test 31): four times the
  coverage (3% for 0.8%), and what it added was ragged speckle, because the
  strips are SHARP's surface seen at a slant. It stays a setting, in no
  preset. More of SHARP is not the cure; the edges of what there is are the
  problem. "SHARP only where it measurably beats the trained splat"
  (`--winner`, test 32) was tried on the grey dragon and the blue
  character: by the plain difference to the video's other frames nearly
  none of SHARP wins (the fused splat is 2 to 5 times farther from them
  than the trained one), so the rule hands back the trained splat. It
  stays a setting, in no preset. Test 33 measured why, by angle: one
  frame's layer is right within about 10° of its frame (84% of the
  frame's fine contrast for the trained splat's 63%) and 5 to 7 times off
  beyond 20°; with eight frames every view shows the neighbours' pieces
  from that far off. A layer from one photo is right for that view only,
  and a splat file shows every Gaussian to every view: more frames or
  better blending cannot cure it.
- **The trained splat's own ceiling.** Test 34: trained on the video, a
  splat that starts with SHARP's Gaussians ends where the trained splat
  alone ends, and 4,000 more steps do not raise the trained splat either:
  it holds at about three quarters of the frames' fine contrast (0.77 to
  0.79 on held-out frames). Test 35 took two causes off the list: frames at
  twice the size (plain or Real-ESRGAN) and three times the Gaussians
  change nothing. Left: the cameras (held-out frames score 21.1 dB as
  posed, 24.9 fitted) and the video itself (generated frames that do not
  agree with one another at that scale). One run with the cameras fitted
  harder, and one on a video that is not generated.
- **Sharpened frames on a filmed video.** Tests 35, 37 and 39 were on
  generated videos, which are clean. A filmed one has noise and compression
  blocks, and sharpening raises those too. To do when there is a filmed
  orbit: off against Normal, and a look at flat areas. Until then the
  *Filmed video* preset has the sharpening off and no rating.
- **A calm finish for every training.** Test 47: 3,000 steps on from the
  trained splat with the classic strategy, nothing growing and none of
  MCMC's noise or regularisers, raised fine contrast by 0.03 to 0.04 and
  the held-out PSNR by 0 to 0.34 dB on three subjects, in under a
  minute. To do: close-ups, to tell detail from grain; which of the three
  differences does it; then the last steps of every MCMC training run
  that way, and the presets rated again.
- **A tidy-up finish in the app.** Tests 45 and 46: after the training
  and the mesh, 3,000 steps with the mesh as a limit from above and below
  take most of the haze off those views. To build: a host job for it, a
  switch in the export, a margin that suits a mesh that misses thin parts
  (0.015 cost the grey dragon 0.75 dB; 0.03 is not tried), and the other
  three subjects. The colours up there stay a guess: only frames from
  higher or lower would say.
- **The mesh's fine parts.** Tests 41 and 42: the new mesh holds on all
  five subjects, and no setting of the mesh brings finer shape than
  *Detailed* (calm 1): the pressed-flat splat's depth has none. Fur as
  strands and the thinnest frills would have to come from somewhere else:
  a splat trained flat from the start (2D Gaussians), or the frames'
  outlines themselves. Also not done: a photo texture on the host's mesh
  (it has colours per vertex only), and whether the host's mesh should
  ask for 200,000 triangles where the browser's asks for 50,000 (test 43:
  the same shape, facets from close).
- **SHARP for the view it was made for.** In the app's own viewer, a
  second layer that fades out beyond 10° to 15° from its frame (a
  standard splat file cannot do that). Small gain, one view.
  All round stays behind Front and Off in the app's ratings, as it is now.
- **When SHARP is worth it at all.** One frame helped where the trained
  splat was soft and the subject has fine texture (fur, cloth: 24.5 dB),
  not where it was sharp (25.7 dB and up), and not on a smooth glossy
  figure although its trained splat was the softest (the green creature,
  22.9 dB): softness alone does not predict it. From six subjects: to check
  with a score.
- **The mottling where SHARP thins out.** `--even` (test 26) sets the
  band's tone right (7% dark to 3% from straight behind) and leaves pale,
  mottled patches and flecks at the upper edge of SHARP's layer, where its
  Gaussians are few and faint and take large corrections. To try: smaller
  corrections where the layer is thin, or more rounds of the fit. About
  $0.20 on an L40S. Then `--even` into the presets and the app.
- **Shine with one frame.** The shell preset (the app's Front) has no shine:
  not tested. One fusion, about $0.15.
- **Above and below the belt.** The orbit is level; detail higher and lower
  needs frames from there or a looser rule there. Not started.
- **One frame an eye.** The far eye breaks where two frames share it (the
  iris sits under a clear dome). Give each eye to the one frame that looks at
  it straightest. Not started.
- **A video that is not generated**, with scores beside the pictures. Not
  started.

## Done

- 2026-12-06 · The mesh as a limit on five subjects, and a wider margin
  (test 47, the user's choice). A margin of 3% leaves most of the haze
  where it was (it lies within 3% of the outline) and costs nothing; 1.5%
  takes a third to three quarters off and costs 0.3 dB or so against a
  finish with nothing new in it (the blue character gained). Only the
  grey dragon has much haze to lose (14% from 60° above; the others 2 to
  3%). And a find beside it: the finish with nothing new in it raises
  fine contrast by 0.03 to 0.04 and the PSNR by 0 to 0.34 dB on all
  three subjects it was run on.
- 2026-12-06 · From above and below the orbit (tests 45 and 46, the
  user's choice). A measure (`off_orbit.py`: opacity outside the mesh's
  outline from 30°, 45° and 60° up and down) and three finishes of 3,000
  steps. Pressed flat: a third to a half of the haze off. The mesh shown
  to the trainer from above and below (`--hull`): nearly all of it off,
  for 0.6 to 2 dB at the orbit's height; as a limit only
  (`--hull-margin`): half to three quarters off for 0.1 to 0.75 dB. Not in
  the app yet.
- 2026-12-06 · Letting each frame give way by a small warp (test 44, the
  user's choice): no. Fine contrast 0.811 → 0.828, held-out PSNR 0.8 dB
  down, two to three times the time, the same close-ups. The frames differ
  by 1.4 pixels on average: not what blurs the splat. My first run let all
  frames drift together and wasted about $0.80.
- 2026-12-06 · Detailed as the host mesh's default (test 43, the user's
  choice after test 42): on the other four subjects calm 1 for 2 costs
  half a degree of roughness and brings back the blue character's face,
  braid and clothes, the fish's straps, cup and scales, the brown dragon's
  eye and brow; outlines as full as before. `host/mesh.py` takes calm 1
  when it pressed the splat flat, 2 when it meshes the splat as it is.
- 2026-12-06 · Finer fur and frills in the mesh (test 42, the user's
  choice): eight settings on the grey dragon. Less calming shows more
  (calm 1: crisper frills, neck ribs, the eye; 6.5° for 5.6°); a finer
  grid, a finer Poisson, a rim of one pixel and 400,000 triangles add
  nothing to that. The Export panel has **Surface** for the host's mesh:
  Smooth (the default), Detailed, As the splat.
- 2026-12-06 · The new mesh on the other four subjects (test 41, the
  user's choice): smoother and fuller on each (roughness 8.3° to 10.6°
  before, 4.4° to 5.7° now; covered 0.95 to 0.98). The green creature's
  mesh was a lump of its middle before (covered 0.36): the old carving
  had cut it apart.
- 2026-12-06 · SHARP wrapped on the new mesh (test 40, the user's
  question): no better. One frame: 0.0128 off the video for 0.0136 at its
  own frame, fine contrast 0.80 for 0.84, and farther off beyond 40°
  (0.1145 for 0.1064); eight frames: 0.0464 for 0.0446. The pictures are
  alike. As in test 36, the wrap takes only the large shape from the mesh,
  so a better mesh does not make a better SHARP layer; the presets keep
  the first mesh (`--wrap fused --wrap-splat` to try another).
- 2026-12-06 · The mesh's lumps and its trimmed side (test 38, the user's
  choice). Two causes, two cures, both in `host/mesh.py`. The lumps were
  the splat's own blobs: a fine-tune of 3,000 steps presses the Gaussians
  flat and turns them to the surface before the depth is rendered
  (`--flatten`; the frames go up to the host for it). The missing band
  along one side of every view, and ripples on the surface, were the
  carving: three cameras of 220 seeing backdrop were enough to cut a place
  away, and a generated video's frames do not agree to the pixel; now 15%
  of the cameras (`--carve 0.15`). Roughness 9.2° to 5.6°, the splat's
  outline covered 0.874 to 0.958, 2% more of the mesh outside it; the
  host's job takes 2 minutes for 21 seconds. Not the cause, though tried:
  the grid, the rim, Poisson's depth, the depth planes, and the cameras
  the trainer did not refine (my guess, built and taken back).
- 2026-12-06 · Quality presets with ratings, the default for generated
  turnaround videos (test 39, the user's request): six presets, each with
  what it is best for, a quality out of 5, the minutes of training and
  quality per minute, all measured on an L40S. *AI turnaround* is the
  default (15,000 steps, frames sharpened: 4.6 in 4.1 minutes); *Maximum*
  (30,000 steps) adds 0.08 dB and a little crispness for twice the time;
  *Quick look* (0.9 min), *Fast* (1.7 min) and *Light* (half the file) are
  the cheaper ones. A preset now sets the gsplat host's options too
  (MCMC, refined cameras, sharpening).
- 2026-12-06 · Sharpen the frames, in the trainer and the app (test 37,
  the user's choice): `--sharpen` on the trainer and **Sharpen the frames**
  under Train on (Off, Light 50%, Normal 100%, Strong 150%; off by
  default). Fine contrast rises with the strength on the grey dragon (0.79,
  0.81, 0.84, 0.87, and 0.90 at 200%) and from 0.78 to 0.94 on the fish
  character at 100%, PSNR within 0.3 dB, the same training time. No halo at
  the video's angles; thin streaks from above the orbit at 150% and 200%.
- 2026-12-06 · A smoother mesh that stays tight (test 36, the user's
  asking): the host's mesh is fused in a grid from the depth of what the
  splat shows and calmed within the band of the surface: half the
  roughness (9.2° for 17.8°), a closed solid inside the splat's outline,
  1.2 thousandths behind what the splat shows. SHARP wrapped on it: the
  same for one frame; with eight frames half as much SHARP again and no
  better, so SHARP's presets keep the first mesh (`--wrap fused` to try).
- 2026-12-06 · Training on sharpened and on upscaled frames (test 35, the
  user's idea): sharpening works (fine contrast 0.79 to 0.83, same
  likeness, same time); frames at twice the size, plain or Real-ESRGAN, and
  three times the Gaussians give the same splat for five times the
  training. Four and eight times were not run.
- 2026-12-06 · SHARP as a start, the video as the judge (test 34, the
  user's choice after test 33): negative. Training on the video mends
  what SHARP broke away from its frame and keeps none of its detail, even
  from its own frame and in a training that moves nothing by itself. The
  trainer goes on from a splat file (`--start`) and scores fine contrast.
  SHARP stays a layer for the view it was made for (the app's Front).
- 2026-12-06 · the error and the fine contrast by angle from SHARP's
  frame (test 33, grey dragon): one frame holds for about 10°; eight
  frames are off from every angle.
- 2026-12-06 · keep the winner (`--winner`, test 32) on the grey dragon
  and the blue character: negative as a filter, a measured gap of 2 to 5
  times as a result. A gallery of every test's pictures with their notes,
  by model, in the app's host and the private Space (`docs/host.md`).
- 2026-12-06 · the tests' recipe as the app's default preset (*Tested
  recipe*), with an overall score (4.1 of 5 for the trained splat alone;
  the SHARP panel and the PDF print one for each choice), the user's
  request. The private Space builds from it, with SHARP in the image.
- 2026-12-06 · a sixth subject, the green creature, and the first run of
  `--around` (test 31): a negative result for the setting.
- 2026-12-06 · four more subjects through the whole recipe (tests 27 to 30,
  the user's videos): a brown dragon bust, a grey dragon head, a blue
  character, a fish character. The grey dragon's smooth skin needed a second
  try in the host's pose step (a long lens held, COLMAP free to start
  again). The app's ratings follow what they showed.

- 2026-12-05 · what was left of the dark band (test 26, the user's choice
  after test 25): `--even 36`, the fused splat's tone matched to the
  trained one from 36 cameras round the subject. Better, not clean: see
  Open.

- 2026-12-05 · the dark band (tests 21 to 25, the user's choice after test
  20). Three cures that did not work (a cross-fade, a full middle, a second
  tone match), then the cause measured on the video's own frames: the
  leather is a third brighter from 45° round, and SHARP's Gaussians have one
  colour each. `--shine` gives them the trained splat's change with the
  view; it is in the presets `gradient` and `claim` and a switch in the app.
- 2026-12-05 · front-facing 0.9 in the presets `gradient` and `claim` (the
  app's All round and Front first), the user's choice after test 20. 0.7 is
  under Advanced → Front-facing only.
- 2026-12-05 · the sixteen-frame test (test 20, asked for and run the same
  day). The stricter rule helps, sixteen frames do not: see its notes.
- 2026-12-05 · SHARP's detail in the app: Export → Detail from SHARP, a job
  on the training host (`pnpm host:setup --sharp`), with the presets and the
  advanced settings in four groups. Run for real on an L40S in test 19
  through the host; the panel itself not yet clicked against a real host.
- 2026-12-05 · the research PDF, the models folder, presets and grouped
  settings for `fuse` (tests 4 to 18).
