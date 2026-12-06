#!/bin/bash
# A video of docs/reports/data through the whole recipe on a rented GPU, as
# the SHARP fusion tests ran it (docs/reports/tests): frames, cutout, camera
# poses, training, mesh, SHARP on eight frames, the fusions, and sheets of
# pictures. Everything worth keeping goes to /out/$RUN (a bucket mounted
# there), the log to /out/$RUN.log.
#
#     V=2yd1dnp F=00000 RUN=run27-grey bash docs/reports/figures/subject_run.sh
#
# V: the video's folder in docs/reports/data. F: the frame (of 220, 00000 to
# 00219) that shows the subject's front. REUSE=1: the poses, the training and
# SHARP's splats that an earlier run left in /out/$RUN, for more fusions of
# the same subject. VARIANTS: those fusions, "name=settings|name=settings"
# (the default: shine, shine-even, shell-one-frame). SHEETS: a folder name
# for the sheets other than "sheets". REFINE=N: the trained splat alone and
# each fusion are trained on for N steps on the video from where they are
# (host/train_gsplat.py --start), and all of them measured where SHARP shows
# (--measure, --also); REFINE_MORE: more such trainings, "name=fusion=settings"
# with | between; REFINE_KEEP=1: the ones an earlier run left in /out/$RUN are
# kept, for measuring them again. TRAININGS: instead of SHARP and the fusions,
# trainings from the start on other frames or settings (test 35),
# "name=frames=settings" with | between; frames: as-they-are, or steps of
# docs/reports/figures/upscale_frames.py with + between (lanczos2 and esrgan2:
# twice the size; sharpen; so esrgan2+sharpen, sharpen+esrgan2); each is
# scored against the video's own frames, and the sheets come at the frames'
# size and at twice it. TRAIN_STEPS: their length (15000); TRAIN_KEEP: a
# training whose splat is already in the run's folder is not made again. SCORE_WARP=8: each is also scored after a
# fitted warp of the held-out frames, of that many control points a side (psnr_warped; host/train_gsplat.py --warp-opt). MESHES: instead of
# all that, the mesh of the trained splat made several ways,
# "name=settings" with | between (docs/reports/figures/mesh_compare.py);
# MESH_TUNES: fine-tunes of the trained splat to mesh instead of it (see there; MESH_TUNE_START: of another splat). OFF_ORBIT, OFF_ORBIT_MESH: splats from above and below the orbit, held against a mesh (off_orbit.py). MESH_HOST=1: also the mesh as host/mesh.py makes it by itself. LOG: the log's name in /out other than $RUN. Wants git, ffmpeg and the libraries
# Open3D loads (libegl1 libgl1 libgomp1 libusb-1.0-0 libsm6 libice6 libx11-6 libxext6), a
# CUDA GPU and PyTorch 2.5.1. SHARP's model is licensed for research only.
: "${V:?the video's folder}" "${F:?the front frame}" "${RUN:?the run's name}"
LOG=${LOG:-$RUN}
mkdir -p /work /out/$RUN; (while sleep 30; do cp /work/run.log /out/$LOG.log 2>/dev/null; done) &
main() {
set -o pipefail
echo "job ${HF_JOB_ID:-unknown} on ${HF_JOB_FLAVOR:-?}: video $V, front frame $F"; date -u
cd "$(dirname "$0")/../../.." || return 1; git log --oneline -3
pip install -q uv 2>&1 | tail -1
[ -n "${TRAININGS:-}${MESHES:-}${OFF_ORBIT:-}" ] && echo "no SHARP in this run" > /work/setup-sharp.log
[ -z "${TRAININGS:-}${MESHES:-}${OFF_ORBIT:-}" ] && ( bash host/setup.sh --sharp > /work/setup-sharp.log 2>&1; echo "setup --sharp ended with $? at $(date -u)" >> /work/setup-sharp.log ) &
SHARP_SETUP=$!
pip install -q gsplat pillow numpy 'onnxruntime-gpu[cuda,cudnn]<1.27' pycolmap-cuda12 'torch==2.5.1' open3d 2>&1 | grep -v WARNING | tail -2
pip install -q --no-build-isolation 'git+https://github.com/rahul-goel/fused-ssim' 2>&1 | tail -1
(python host/train_gsplat.py --self-test 2>&1 | tail -1) &
SELF_TEST=$!
python docs/reports/figures/video_dataset.py docs/reports/data/$V /work/v --frames 220 || return 1
T0=$(date +%s); python host/cutout.py /work/v/images /work/v/masks 2>&1 | grep '"result"' | cut -c1-200
[ "$(ls /work/v/masks | wc -l)" = 220 ] || { echo CUTOUT FAILED; return 1; }
echo "=== cutout took $(( $(date +%s) - T0 )) s"
wait $SELF_TEST
if [ -n "$REUSE" ] && [ -f /out/$RUN/train/splat_15000.ply ] && [ -f /out/$RUN/sparse/0/images.bin ]; then
echo "=== poses and training: the ones in /out/$RUN"
mkdir -p /work/v/sparse /work/o; cp -r /out/$RUN/sparse/0 /work/v/sparse/0; cp /out/$RUN/train/splat_15000.ply /out/$RUN/train/cameras_refined.json /work/o/
else
T0=$(date +%s); timeout 1200 python host/poses.py /work/v --masks /work/v/masks --window 20 2>&1 | grep -v '"progress"' | tail -8 | cut -c1-400 | tee /work/poses.txt
echo "=== poses took $(( $(date +%s) - T0 )) s"
[ -f /work/v/sparse/0/images.bin ] || { echo POSES FAILED; return 1; }
# Training on a handful of placed frames is money for nothing.
python - <<PY || { echo "POSES PLACED TOO FEW IMAGES"; return 1; }
import json
result = [json.loads(l) for l in open('/work/poses.txt') if l.startswith('{"t": "result"')][-1]
raise SystemExit(0 if result['registered'] >= 0.8 * result['total'] else 1)
PY
mkdir -p /out/$RUN/sparse; cp -r /work/v/sparse/0 /out/$RUN/sparse/
python - <<PY
import sys
sys.path.insert(0, 'host')
import train_gsplat as tg
cams = tg.read_cameras('/work/v/sparse/0/cameras.bin'); images = tg.read_images('/work/v/sparse/0/images.bin')
c = next(iter(cams.values()))
import math
print('registered', len(images), 'of 220; focal', round(c['fx'], 1), 'px of', c['width'], 'x', c['height'], ':', round(2 * math.degrees(math.atan(c['width'] / 2 / c['fx'])), 1), 'degrees across')
PY
T0=$(date +%s); python host/cutout.py --alpha /work/v/images /work/v/masks /work/a/images --rename /work/v/sparse/0 /work/a/sparse/0 | tail -1 | cut -c1-200
echo "=== cut-out images took $(( $(date +%s) - T0 )) s"; T0=$(date +%s)
python host/train_gsplat.py --data /work/a --out /work/o --steps 15000 --sh-degree 2 --max-splats 3000000 --max-resolution 1920 --ssim-weight 0.2 --export-every 5000 --eval-split-every 16 --strategy mcmc --masked --pose-opt 2>&1 | grep --line-buffered '"eval"\|"done"\|"dataset"\|Traceback\|Error' | stdbuf -oL cut -c1-400
echo "=== training took $(( $(date +%s) - T0 )) s"
[ -f /work/o/splat_15000.ply ] || { echo TRAINING FAILED; return 1; }
mkdir -p /out/$RUN/train; cp /work/o/splat_15000.ply /work/o/cameras_refined.json /out/$RUN/train/
fi
TR=/work/o
P=/work/proj; mkdir -p $P/sparse /work/d/sparse; cp -r /work/v/images $P/images; cp -r /work/v/masks $P/masks
python docs/reports/figures/refined_model.py /work/v/sparse/0 $TR/cameras_refined.json $P/sparse/0 || return 1
cp $TR/splat_15000.ply $P/splat.ply; cp -r /work/v/sparse/0 /work/d/sparse/0
if [ -n "${MESHES:-}${OFF_ORBIT:-}" ]; then
# The mesh of the trained splat, made several ways (mesh_compare.py), and nothing else.
if [ -n "${MESH_TUNES:-}" ]; then
# Fine-tunes of the trained splat for the mesh first, "name=settings" with |
# between (host/train_gsplat.py --start; MESH_TUNE_STEPS, 3000): each is left
# as /out/$RUN/<name>.ply, for a mesh's "splat:" setting.
python host/cutout.py --alpha /work/v/images /work/v/masks /work/c/as-they-are/images --rename $P/sparse/0 /work/c/as-they-are/sparse/0 | tail -1 | cut -c1-200
IFS='|' read -ra TUNES <<< "$MESH_TUNES"
for entry in "${TUNES[@]}"; do name=${entry%%=*}; settings=${entry#*=}; T0=$(date +%s); N=${MESH_TUNE_STEPS:-3000}
echo "--- $name: $N steps on from the trained splat, $settings"
python host/train_gsplat.py --data /work/c/as-they-are --out /work/tune-$name --start ${MESH_TUNE_START:-$P/splat.ply} --steps $N --sh-degree 2 --max-splats 3000000 --max-resolution 1920 --ssim-weight 0.2 --export-every $N --eval-split-every 16 --strategy default --growth-stop-iter 1 --masked --eval-fit $settings 2>&1 | grep --line-buffered '"eval"\|"done"\|going on from\|left out\|strategy:\|Traceback\|Error' | stdbuf -oL cut -c1-400
cp /work/tune-$name/splat_$N.ply /out/$RUN/$name.ply && echo "    $name took $(( $(date +%s) - T0 )) s"; done; fi
if [ -n "${MESHES:-}" ]; then IFS='|' read -ra LIST <<< "$MESHES"
python docs/reports/figures/mesh_compare.py $P /out/$RUN/${SHEETS:-meshes} "${LIST[@]}" 2>&1 | grep -v -i 'warn' | cut -c1-600; fi
if [ -n "${OFF_ORBIT:-}" ]; then
# Splats from above and below the orbit, held against a mesh (off_orbit.py):
# OFF_ORBIT "name=splat.ply" with | between, OFF_ORBIT_MESH the mesh.
IFS='|' read -ra LIST <<< "$OFF_ORBIT"
python docs/reports/figures/off_orbit.py $P /out/$RUN/${SHEETS:-meshes} "$OFF_ORBIT_MESH" "${LIST[@]}" 2>&1 | grep -v -i 'warn' | cut -c1-700; fi
if [ -n "${MESH_HOST:-}" ]; then
# And the mesh as the host's own job makes it (host/mesh.py with the project's
# frames there: the splat pressed flat first), timed.
T0=$(date +%s); python host/mesh.py $P --out /out/$RUN/${SHEETS:-meshes}/host 2>&1 | grep -v '"progress"' | cut -c1-400; echo "    the host's mesh job took $(( $(date +%s) - T0 )) s"; fi
ls -la /out/$RUN/${SHEETS:-meshes} | cut -c1-120; echo '=== END'; date -u; return 0
fi
if [ -n "${TRAININGS:-}" ]; then
# Trainings from the start, on the cameras the first training refined; every
# splat is then scored the same way, against the video's own frames at their
# own size: the 14 held out, their cameras fitted afresh.
C=/work/c; STEPS=${TRAIN_STEPS:-15000}; pip install -q spandrel 2>&1 | tail -1
frames() { kind=$1; [ -d $C/$kind/images ] && return 0; T0=$(date +%s); from=/work/v/images
if [ $kind != as-they-are ]; then from=/work/up-$kind
  [ -f /work/RealESRGAN_x2plus.pth ] || [ "${kind/esrgan2/}" = "$kind" ] || curl -sL --retry 3 -o /work/RealESRGAN_x2plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth
  python docs/reports/figures/upscale_frames.py /work/v/images $from --how $kind --weights /work/RealESRGAN_x2plus.pth 2>&1 | grep -v -i warn | tail -2 || return 1
  mkdir -p /out/$RUN/frames-$kind; cp $from/$F.png /out/$RUN/frames-$kind/; fi
python host/cutout.py --alpha $from /work/v/masks $C/$kind/images --rename $P/sparse/0 $C/$kind/sparse/0 | tail -1 | cut -c1-200
echo "    the frames, $kind: $(( $(date +%s) - T0 )) s"; }
score() { python host/train_gsplat.py --data $C/as-they-are --out /work/score --start $2 --steps 1 --strategy default --growth-stop-iter 1 --sh-degree 2 --max-resolution 1920 --eval-split-every 16 --masked --eval-fit ${SCORE_WARP:+--eval-fit-warp $SCORE_WARP} 2>&1 | grep '"iter": 0\|Traceback\|Error' | cut -c1-360 | sed "s/^/    $1, against the video's own frames: /"; rm -rf /work/score; }
frames as-they-are || return 1
score trained $TR/splat_15000.ply
LABELS=("trained from the whole video=$TR")
IFS='|' read -ra LIST <<< "$TRAININGS"
for one in "${LIST[@]}"; do name=${one%%=*}; rest=${one#*=}; kind=${rest%%=*}; settings=${rest#*=}
echo "--- $name: $STEPS steps on the frames $kind $settings"; T0=$(date +%s)
[ -n "${TRAIN_KEEP:-}" ] && [ -f /out/$RUN/$name.ply ] && { echo "    $name: the one in /out/$RUN (TRAIN_KEEP)"; [ -n "${SCORE_WARP:-}" ] && score $name /out/$RUN/$name.ply; LABELS+=("${name//-/ }=/out/$RUN/$name.ply"); continue; }
frames $kind || { echo "the frames $kind failed: $name left out"; continue; }
python host/train_gsplat.py --data $C/$kind --out /work/t-$name --steps $STEPS --sh-degree 2 --max-splats 3000000 --max-resolution 3840 --ssim-weight 0.2 --export-every $STEPS --eval-split-every 16 --strategy mcmc --masked --eval-fit $settings 2>&1 | grep --line-buffered '"eval"\|"done"\|"dataset"\|strategy\|left out\|Traceback\|Error' | stdbuf -oL cut -c1-400
made=$(ls /work/t-$name/splat_*.ply 2>/dev/null | sort | tail -1)  # the settings may name other --steps
[ -n "$made" ] || { echo "TRAINING FAILED: $name"; continue; }
cp $made /out/$RUN/$name.ply; rm -rf /work/t-$name; echo "    $name took $(( $(date +%s) - T0 )) s"
score $name /out/$RUN/$name.ply; LABELS+=("${name//-/ }=/out/$RUN/$name.ply")
done
echo "=== trained"; date -u
# The sheets from the front frame: at its own size, and at twice it (the
# close-up is then the middle of the picture, twice as near).
f=$(printf %05d $(( 10#$F % 16 ? 10#$F : 10#$F + 1 ))); S0=/out/$RUN/pred/$f.ply
[ -f $S0 ] || S0=$(ls /out/$RUN/pred/*.ply | head -1)
mkdir -p /work/x2; python docs/reports/figures/upscale_frames.py /work/v/images /work/x2 --how lanczos2 --only $f | tail -1
python host/sharp_fuse.py sheet /work/v/images/$f.png $S0 /out/$RUN/${SHEETS:-sheets}-$f "${LABELS[@]}" --data /work/d 2>&1 | grep -v -i 'warn' | tail -2 | cut -c1-300
python host/sharp_fuse.py sheet /work/x2/$f.png $S0 /out/$RUN/${SHEETS:-sheets}-$f-x2 "${LABELS[@]}" --data /work/d 2>&1 | grep -v -i 'warn' | tail -2 | cut -c1-300
ls -la /out/$RUN/*.ply /out/$RUN/${SHEETS:-sheets}-* | cut -c1-120
echo '=== END'; date -u; return 0
fi
wait $SHARP_SETUP
tail -1 /work/setup-sharp.log; [ -x host/.sharp/venv/bin/python ] || { echo "SHARP SETUP FAILED"; tail -30 /work/setup-sharp.log; return 1; }
echo "=== set-up done"; date -u
run() { name=$1; shift; echo "--- $name: $*"; T0=$(date +%s); rm -f $P/sharp/fused.ply; python -u host/sharp_fuse.py stage $P --front-frame $F --sharp-python $PWD/host/.sharp/venv/bin/python "$@" 2>&1 | grep -v '"progress"' | grep -v -i 'warn' | grep 'evened out\|held against\|against the video\|winner\|fused.ply\|make way\|result\|rror\|SHARP isn\|mesh of\|triangles carry\|harmonics\|to match the trained\|Traceback\|line ' | cut -c1-1800 | tail -40; [ -f $P/sharp/fused.ply ] || { echo "STAGE FAILED: $name"; return 1; }; cp $P/sharp/fused.ply /out/$RUN/$name.ply; echo "    $name took $(( $(date +%s) - T0 )) s"; }
[ -n "$REUSE" ] && [ -d /out/$RUN/pred ] && { mkdir -p $P/sharp/pred; cp /out/$RUN/pred/* $P/sharp/pred/; echo "SHARP's splats: the ones in /out/$RUN/pred"; }
# VARIANTS: the fusions, "name=settings" with | between; the first one's
# frames are the ones in which-frame.ply.
VARIANTS=${VARIANTS:-shine=--preset gradient --frames 8|shine-even=--preset gradient --frames 8 --even 36|shell-one-frame=--preset shell --frames 1}
IFS='|' read -ra FUSIONS <<< "$VARIANTS"
FIRST=${FUSIONS[0]}
run ${FIRST%%=*} ${FIRST#*=} || return 1
cp $P/sharp/sharp_frames.ply /out/$RUN/which-frame.ply
mkdir -p /out/$RUN/pred; cp $P/sharp/pred/* /out/$RUN/pred/ 2>/dev/null
ls -la $P $P/sharp | cut -c1-120
for m in $P/mesh.ply $P/mesh.obj $P/mesh.jpg $P/sharp/mesh.ply; do [ -f $m ] && cp $m /out/$RUN/; done
for one in "${FUSIONS[@]:1}"; do run ${one%%=*} ${one#*=} || echo "the fusion ${one%%=*} failed: the sheets go on without it"; done
echo "=== fusions done"; date -u
if [ -n "${REFINE:-}" ]; then
# The training's images again, with the cameras the first training refined:
# what the trained splat and the fusions made from it are lined up with.
R=/work/r; T0=$(date +%s)
python host/cutout.py --alpha /work/v/images /work/v/masks $R/images --rename $P/sparse/0 $R/sparse/0 | tail -1 | cut -c1-200
echo "=== cut-out images beside the refined cameras took $(( $(date +%s) - T0 )) s"
refine() { name=$1; start=$2; shift 2; echo "--- $name: trained on from $(basename $start) for $REFINE steps $*"; T0=$(date +%s)
[ -n "${REFINE_KEEP:-}" ] && [ -f /out/$RUN/$name.ply ] && { echo "    $name: the one in /out/$RUN (REFINE_KEEP)"; return 0; }
python host/train_gsplat.py --data $R --out /work/refine-$name --start $start --steps $REFINE --sh-degree 2 --max-splats 3000000 --max-resolution 1920 --ssim-weight 0.2 --export-every $(( REFINE / 4 )) --eval-split-every 16 --strategy mcmc --masked --eval-fit "$@" 2>&1 | grep --line-buffered '"eval"\|"done"\|"dataset"\|going on from\|left out\|strategy:\|Traceback\|Error' | stdbuf -oL cut -c1-400
[ -f /work/refine-$name/splat_$REFINE.ply ] || { echo "REFINE FAILED: $name"; return 1; }
cp /work/refine-$name/splat_$REFINE.ply /out/$RUN/$name.ply; rm -rf /work/refine-$name; echo "    $name took $(( $(date +%s) - T0 )) s"; }
refine trained-longer $TR/splat_15000.ply || return 1
for one in "${FUSIONS[@]}"; do n=${one%%=*}; [ -f /out/$RUN/$n.ply ] && { refine $n-trained-on /out/$RUN/$n.ply || echo "the training from $n failed: the rest goes on"; }; done
IFS='|' read -ra MORE <<< "${REFINE_MORE:-}"
for one in "${MORE[@]}"; do rest=${one#*=}; refine ${one%%=*} /out/$RUN/${rest%%=*}.ply ${rest#*=} || echo "the training ${one%%=*} failed: the rest goes on"; done
echo "=== trained on"; date -u
for one in "${FUSIONS[@]}"; do n=${one%%=*}; [ -f /out/$RUN/$n-trained-on.ply ] || continue
ALSO="trained-longer=/out/$RUN/trained-longer.ply,$n-trained-on=/out/$RUN/$n-trained-on.ply"
for more in "${MORE[@]}"; do rest=${more#*=}; [ "${rest%%=*}" = "$n" ] && [ -f /out/$RUN/${more%%=*}.ply ] && ALSO="$ALSO,${more%%=*}=/out/$RUN/${more%%=*}.ply"; done
echo "--- measured where SHARP shows in $n"
python -u host/sharp_fuse.py stage $P --front-frame $F --sharp-python $PWD/host/.sharp/venv/bin/python ${one#*=} --measure 72 --also "$ALSO" 2>&1 | grep 'against the video\|in the same places\|--also\|--measure\|rror\|Traceback\|line ' | cut -c1-1800
done
echo "=== measured"; date -u
fi
FOCAL=$(python -c "import sys; sys.path.insert(0,'host'); import train_gsplat as tg; c=list(tg.read_cameras('$P/sparse/0/cameras.bin').values())[0]; print(c['fx'])"); echo "focal $FOCAL"
FRAMES=$(python - <<PY
import os
have = sorted(int(n[:-4]) for n in os.listdir('/out/$RUN/pred') if n.endswith('.ply'))
front = int('$F')
around = lambda a, b: min((a - b) % 220, (b - a) % 220)
back = max(have, key=lambda s: around(s, front))
after = lambda s: min((h for h in have if h != s), key=lambda h: (h - s) % 220)
mid = lambda s: (s + ((after(s) - s) % 220) // 2) % 220
# Every 16th frame is held out of the training (--eval-split-every 16) and
# has no camera of its own in it to draw a sheet from: the one after it.
trained = lambda s: s if s % 16 else (s + 1) % 220
print(' '.join(f'{trained(s):05d}' for s in (front, (back - 5) % 220, mid(back), mid(front))))
PY
)
echo "sheets from frames: $FRAMES (the front frame, 5 frames before the back one, and two half-way between frames SHARP was given)"
# SHEETS=none: numbers only, no pictures.
[ "${SHEETS:-}" = none ] && FRAMES=
for f in $FRAMES; do
  [ -f /work/v/images/$f.png ] || { echo "no frame $f"; continue; }
  S0=$P/sharp/pred/$f.ply
  [ -f $S0 ] || { S0=/work/extra-$f.ply; host/.sharp/venv/bin/python -u host/sharp_fuse.py predict /work/v/images/$f.png $FOCAL $S0 2>&1 | tail -1 | cut -c1-200; }
  [ -f $S0 ] || { echo "no SHARP splat of $f: no sheet"; continue; }
  LABELS=("trained from the whole video=$TR")
  for one in "${FUSIONS[@]}"; do n=${one%%=*}; [ -f /out/$RUN/$n.ply ] && LABELS+=("${n//-/ }=/out/$RUN/$n.ply")
    [ -n "${REFINE:-}" ] && [ -f /out/$RUN/$n-trained-on.ply ] && LABELS+=("${n//-/ }, trained on=/out/$RUN/$n-trained-on.ply")
    [ -n "${REFINE:-}" ] && for more in "${MORE[@]}"; do rest=${more#*=}; m=${more%%=*}; [ "${rest%%=*}" = "$n" ] && [ -f /out/$RUN/$m.ply ] && LABELS+=("${m//-/ }=/out/$RUN/$m.ply"); done
  done
  [ -n "${REFINE:-}" ] && [ -f /out/$RUN/trained-longer.ply ] && LABELS+=("trained longer, no SHARP=/out/$RUN/trained-longer.ply")
  LABELS+=("which frame gave which part=/out/$RUN/which-frame.ply")
  python host/sharp_fuse.py sheet /work/v/images/$f.png $S0 /out/$RUN/${SHEETS:-sheets}-$f "${LABELS[@]}" --data /work/d 2>&1 | grep -v -i 'warn' | tail -2 | cut -c1-300
done
ls -la /out/$RUN /out/$RUN/${SHEETS:-sheets}-* | cut -c1-120
echo '=== END'; date -u
}
main 2>&1 | tee /work/run.log
cp /work/run.log /out/$LOG.log; sync; sleep 15
