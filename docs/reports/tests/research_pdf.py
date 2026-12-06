"""The research on SHARP over a 360° splat as one PDF, from what is filed here.

    python docs/reports/tests/research_pdf.py [<out.pdf> <out-part-2.pdf>]

Reads every test's test.json and pictures, MODELS.md, and the presets and
settings of ../figures/sharp_view.py; writes a page of HTML beside smaller
copies of the pictures in a temporary folder and prints it with the Chromium
that Playwright brings (node must find `playwright`). The words that are not
a test's own (the summary, which one, what works, what next) are below.
"""

import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "figures"))
import sharp_view  # noqa: E402

OUT = os.path.join(HERE, "..", "gausify-orbit-rs2-sharp-fusion-research.pdf")
# GitHub takes no file over 100 MB, and the pictures stay at their full size:
# the tests after this one, with their pictures, go in a second file.
SPLIT = 28
OUT2 = os.path.join(HERE, "..", "gausify-orbit-rs2-sharp-fusion-research-part-2.pdf")

SUMMARY = [
    ("The question", "A splat trained from an orbit video is right from every side and a little soft. Apple's SHARP makes a splat from one photo that is crisp from that photo's angle and wrong from any other. Can SHARP's detail be put on the trained splat's shape, cleanly, from all round?"),
    ("The answer so far", "On the subject the recipe was tuned on, the fox: yes for one frame; nearly for eight. On five more subjects, one frame at most (see Other subjects). On the fox: One SHARP frame, cleaned and laid as a thin shell over the trained splat, is crisp at its own angle and holds to about 40° either way (test 11). Eight frames round the head work once three ideas are in: a shell, a gradient between frames instead of edges, and each frame keeping only what it looks at from the front (test 17). Two flaws are left with eight frames: pale patches on the back of the helmet, which are a frame's layer seen from 45° off its own angle (test 18), and an eye that two frames share. Test 20 tried the cure proposed for the first: a stricter front-facing rule (0.9) does clear the patches, and the flecks on the face, with eight frames as well as with sixteen; sixteen frames add nothing but joins. What the stricter rule left was SHARP in a belt at the camera's height only, and that belt a dark band on the helmet. Three cures for the band did not work (tests 21 and 23); then it was measured on the video itself (test 24): the leather is a third brighter from 45° round, and one of SHARP's Gaussians has one colour, its own frame's. With <b>shine</b> (test 25) SHARP's Gaussians take the trained splat's change with the view, and the band is nearly gone. What was left of it (7% dark from straight behind) is SHARP's layer under the trained splat's own glossy haze; <b>even</b> (test 26) matches the fused splat's tone to the trained one from 36 cameras round, which sets the tone right and leaves pale mottling where SHARP's layer thins out."),
    ("Other subjects", "The recipe was tuned on one subject, the fox. Five more went through all of it (tests 27 to 31): a brown dragon bust, a grey dragon head, a blue character, a fish character and a green creature. Everything up to the trained splat carried over; the grey dragon's smooth skin needed a fix in the host's pose step first. The fusion did not carry over. <b>Eight frames all round were worse than the trained splat alone on all five</b>: SHARP landed on 1 to 9% of the surface (16% on the fox), in patches with ragged edges, a torn ornament, torn rims of eyes. <b>One frame helped where the trained splat was soft</b> (the grey dragon, 24.5 dB; the blue character, 24.6 dB) <b>and not where it was sharp already</b> (the brown dragon, 27.6 dB; the fish character, 25.7 dB), <b>nor on a smooth figure</b> (the green creature: its trained splat was the softest, 22.9 dB, and there is little fine detail for SHARP to add). Even set the tone right each time and cured none of the patches. The cause of the patches is the front-facing rule, which measures from the middle of the subject's box: each frame is left a patch at the cameras' height. Measuring it round the turntable's axis only (<code>--around</code>, test 31) gave four times the coverage on the green creature and filled it with ragged speckle: more of SHARP is not the cure. <b>Keeping SHARP only where it is nearer the video than the trained splat</b> (<code>--winner</code>, test 32, on the grey dragon and the blue character) keeps next to none of it: held against the video's other frames, the fused splat is 2 to 5 times farther from them than the trained splat alone, wherever SHARP shows. That is a difference of brightness to frames the trained splat was trained on, which rewards a soft picture in the right place over a sharp one a pixel out of place; from its own side, one frame is still the sharpest picture of both. As a filter the rule is a negative result; as a number, it says how far SHARP is from the video once the view leaves its frame. <b>Test 33 measured that by angle</b> (grey dragon): from its own frame, one SHARP frame gives 84% of the video frame's fine contrast for the trained splat's 63%, at nearly the same error, and that holds for about 10°; from 20° to 40° round its error is 5 times the trained splat's, beyond 40° it is 7 times, and its fine contrast passes the frame's own, which is speckle. With eight frames the fused splat is 3 to 4 times off from every angle, a frame's own included, because every view shows the neighbouring frames' pieces from 20° and more off theirs. <b>A layer made from one photo is right for that photo's view only, and a splat file shows every Gaussian to every view</b>: more frames or better blending cannot cure that in a file. <b>Test 34 tried the way that left open: SHARP as a start, the video as the judge.</b> The fused splat was trained 4,000 more steps on the video (grey dragon; the trainer now goes on from a splat file). It ends where the trained splat alone ends, a little below (24.6 dB for 24.8; fine contrast 0.77 for 0.78 on held-out frames): the 3 dB SHARP costs away from its frame are mended within 1,000 steps, and SHARP's extra fine contrast is gone in the first 500, even from SHARP's own frame (0.84 back to 0.64, the trained splat's 0.63) and even in a training with no noise, relocation or regularisers. The video takes the detail away, not the training's housekeeping: detail from one photo is not tied to the next frame. And 4,000 more steps do not raise the trained splat either: about three quarters of the frames' fine contrast is what these frames and cameras support in one splat."),
    ("How sure", "Six subjects, all generated videos of 220 frames, on a rented L40S; nearly all the tuning was done on the first, and each of the others was run once. Nothing was scored: the pictures were looked at. The fusion began as a research script; since test 19 the app has it as Export → Detail from SHARP, on a training host, for research use only."),
]

WHICH = [
    ("Showing the piece from its front", "B1", "one SHARP frame, shell 0.4%", "preset shell, one frame", "The sharpest face and no joins. Holds to about 40° either way. The back is the plain 360° splat. The cleanest result so far, and the one to show today."),
    ("Walking all round it (Vision Pro)", "H1", "eight frames, gradient, front-facing 0.9, shine", "preset gradient", "The app's All round since test 25 (<code>run25/shine-facing-0.9.ply</code>). No pale patches, no flecks beside the eye, and SHARP's detail brightens and darkens with the view as the splat under it does, so the dark band of test 20 is nearly gone: a faint darker area from straight behind. SHARP's detail only in a belt round the head at the cameras' height. The far eye still breaks."),
    ("The same with more of the surface covered", "C1", "eight frames, gradient, front-facing 0.7", "preset gradient with --facing 0.7", "SHARP's detail all round the head, wide clean pieces, clean ears. Two known flaws: pale patches on the back of the helmet, and the far eye. The direction to keep working in. With front-facing 0.9 instead (test 20) the patches and the flecks on the face go; with shine at 0.7 (test 25, <code>run25/shine-facing-0.7.ply</code>) the dark mottling goes and pale scuffs stay."),
    ("One side matters most, the rest should still have detail", "C2", "eight frames, claim in turn, front-facing 0.7", "preset claim with --facing 0.7", "Very close to C1; the frame given first keeps everything it holds. A little rougher on the fur than the gradient."),
    ("Nothing may be wrong anywhere", "A1", "the 360° splat alone", "no SHARP", "Softer, and none of the fusion's flaws."),
]

WORKS = [
    ("Works", [
        "Wrapping SHARP onto a <b>mesh</b> of the trained splat, not onto its blurred depth (test 8).",
        "Throwing away what is not the visible surface: backdrop, SHARP's hidden second layer, surfaces seen from the side (tests 8, 11).",
        "The <b>shell</b>: SHARP a little off the surface, the trained splat kept underneath (test 9, the user's idea).",
        "One wide piece a frame, chosen by the line from the middle of the subject, not by which way each crease of the mesh faces (test 14).",
        "A <b>gradient</b> between frames and at SHARP's edge, by opacity (test 16, the user's idea).",
        "<b>Front-facing only</b>: a frame keeps what it looks at from the front; the rest is the trained splat's (test 17, the user's idea).",
        "<b>Shine</b>: SHARP's Gaussians take the trained splat's spherical harmonics, so their colour changes with the view as the surface's does; from their own frame's camera nothing changes (test 25).",
        "<b>Measuring before curing.</b> The same points of the subject in two frames of the video said in one run what three guessed cures had not (test 24).",
    ]),
    ("Doesn't", [
        "SHARP as it comes, scaled onto the splat: smears and streaks from any other angle (test 7).",
        "Several frames with each Gaussian, or each triangle by its own facing, choosing its frame: a patchwork (tests 12, 13).",
        "Hard edges between frames: flecks at every join (tests 14, 16).",
        "Letting frames fill small holes in each other's pieces: scraps seen from far to the side look worse than the trained splat underneath (test 16).",
        "<b>More frames.</b> Sixteen instead of eight: more joins and more flecks at front-facing 0.7; at 0.9 no gain on the helmet, and the near eye breaks too (test 20).",
        "For the dark band: a cross-fade of the trained splat under SHARP, a piece whole in its middle, a second tone match of what is kept (tests 21, 23). Each frame's piece was right from its own camera all along.",
        "A check that assumed one SHARP Gaussian a pixel: there is one every few pixels (test 15, a mistake in the code).",
    ]),
    ("Not solved", [
        "Pale patches on the back of the helmet with eight frames. Test 18 found the cause: a frame's SHARP layer seen from 45° off its own angle, which dark shiny leather does not forgive. The back frame alone is clean from the back; each neighbour alone is patchy from there. Test 20: a stricter front-facing rule (0.9) clears them and leaves SHARP only in a belt at the camera's height. With shine (test 25) that belt is no longer a dark band, but from straight behind it is still 7% darker than the trained splat (it was 12%), and at 0.7 pale scuffs stay. With even (test 26) it is 3% darker and the band's edge is gone; where SHARP's layer thins out into the trained splat there is pale mottling and a few flecks instead.",
        "An eye shared by two frames. The iris sits under a clear dome, so each frame sees it at a different place on the surface.",
        "On the face, one frame is still a little cleaner than eight.",
    ]),
]

STEPS = [
    ("Line the pictures up", "SHARP's picture of the frame is registered on the trained splat's picture from the same camera (a fraction of a pixel), and its colours are matched to the trained splat's."),
    ("Wrap it onto the shape", "Along each line of sight SHARP's depth is scaled to reach a mesh of the trained splat. Before, SHARP's shape is off by 3 to 5% of the distance; after, by about half a percent. Only the large shape is taken from the mesh: on a mesh half as rough (test 36) one frame's layer comes out the same."),
    ("Throw away what isn't the visible surface", "Outside the outline in this frame or any other, nearly transparent, too large, far from the surface, on a surface seen from the side, SHARP's hidden second layer, backdrop-coloured."),
    ("Lay it flat, as a shell", "The Gaussians lie flat on the mesh's faces, a little off the surface. The trained splat stays underneath, less what would reach through, so nothing is missing where SHARP has nothing."),
    ("Share the surface between frames", "Triangle by triangle of the mesh: a frame holds what it looks at from the front; where two hold the same triangle they share its opacity; at the edge of what a frame kept it fades into the trained splat."),
    ("Let it change with the view", "A frame's colours are right from its own camera only. SHARP's Gaussians take the trained splat's spherical harmonics where they lie, and their own colour is set so that from their frame nothing changes."),
    ("Even it out from all round (a setting, not in the presets yet)", "The fused splat is rendered from 36 of the video's cameras beside the trained one. What SHARP's Gaussians show too dark or too bright in the large from each camera goes into their colours and into how these change with the view; what is finer stays SHARP's."),
]

NEXT = [
    "<b>One frame an eye.</b> Give each eye to the one frame that looks at it straightest, so no two frames share an eye.",
    "<b>The mottling where SHARP thins out.</b> Even (test 26) sets the band's tone right and leaves pale, mottled patches at the edge of SHARP's layer. Smaller corrections where the layer is thin, or more rounds of the fit; then even goes into the presets and the app. And shine with one frame (the shell preset), not tested.",
    "<b>Above and below the belt.</b> The orbit is level, so only a belt at the camera's height is looked at from the front. Detail higher and lower needs frames from higher and lower, or a looser rule there.",
    "<b>The patches of several frames.</b> On every subject but the fox the front-facing rule left SHARP 1 to 9% of the surface, as patches (tests 27 to 31). <code>--around</code> (a strip top to bottom for each frame) gave four times the coverage on the green creature and filled it with ragged speckle (test 31): more of SHARP is not the cure, the edges of what there is are the problem. SHARP only where it measurably beats the trained splat against the video (<code>--winner</code>, test 32) keeps next to none of it. Test 33 measured why, by angle from SHARP's frame: one frame's layer is right within about 10° (84% of the frame's fine contrast for the trained splat's 63%) and 5 to 7 times off beyond 20°; with eight frames every view shows the neighbours' pieces from that far off. No blending cures it in a splat file.",
    "<b>The trained splat's own ceiling.</b> Trained on the video, a splat that starts with SHARP ends where the trained splat alone ends (test 34), and more steps do not raise either: about three quarters of the frames' fine contrast. Test 35 took two causes off the list: frames at twice the size, by plain resampling or by Real-ESRGAN, and three times the Gaussians give the same splat for five times the training. Left: the cameras (held-out frames score 21.1 dB as posed, 24.9 fitted) and the video itself (generated frames that do not agree with one another at that scale).",
    "<b>Sharpened frames on a filmed video.</b> Sharpening the frames before the training is in the trainer and the app (<code>--sharpen</code>; Train on → Sharpen the frames; at 100% in every quality preset but Filmed video since test 39) after tests 35 and 37: fine contrast up from 0.79 to 0.84 on the grey dragon and from 0.78 to 0.94 on the fish character at 100%, the likeness within 0.3 dB, the same time; thin streaks from above the orbit at 150% and more. Both videos were generated and clean: a filmed one has noise that sharpening raises too, and is still to be tried.",
    "<b>A calm finish for every training.</b> 3,000 steps on from the trained splat with the classic strategy, nothing growing and none of MCMC's noise or regularisers, raised fine contrast by 0.03 to 0.04 and the held-out PSNR by 0 to 0.34 dB on three subjects in under a minute (test 47). To do: close-ups, to tell detail from grain; which of the differences does it; then the presets rated again.",
    "<b>A tidy-up finish in the app.</b> After the training and the mesh, 3,000 steps with the mesh as a limit from above and below take most of the haze off those views (tests 45 and 46), for 0.1 to 0.75 dB at the orbit's height. To build: a host job, a switch in the export, a margin that suits a mesh that misses thin parts, and three more subjects. The colours up there stay a guess.",
    "<b>The mesh's fine parts.</b> The host's mesh is smooth and whole on all five subjects (tests 38 and 41), and no setting of it brings finer shape than Detailed (test 42): the pressed-flat splat's depth has none. Fur as strands and the thinnest frills would have to come from a splat trained flat from the start, or from the frames' outlines. Detailed is the default since test 43. Not done: a photo texture on the host's mesh, and 200,000 triangles as the host mesh's default where the browser's is 50,000.",
    "<b>SHARP for the view it was made for.</b> In the app's own viewer, a second layer that fades out beyond 10° to 15° from its frame (a standard splat file cannot do that). A small gain, for one view.",
    "<b>When SHARP is worth it at all.</b> One frame helped where the trained splat was soft and the subject has fine texture, not where it was sharp, and not on a smooth figure whose trained splat was the softest of all (test 31). To check with a score beside the pictures, and on a video that is not generated.",
]

APP = [
    ("Detail from SHARP", [("Off", "The 360° splat alone."), ("Front", "preset shell on the one frame named as the front (B1)."), ("All round", "preset gradient on frames spread round the subject (H1; G1 until test 25, C1 until test 20)."), ("Front first", "preset claim: the front frame keeps all it holds, the others what is left (C2).")]),
    ("Frames", [("4, 8, 12, 16", "How many frames SHARP is run on, for All round and Front first. Eight and sixteen were tested; sixteen was no better (test 20).")]),
    ("Shine with the view", [("on / off", "Under Advanced. On for All round and Front first: SHARP's detail changes with the viewing angle as the trained splat does (test 25).")]),
    ("Front frame", [("a number", "The frame that shows the subject's front, counted from 1. The host takes it first, then each time the frame farthest in angle from all taken so far.")]),
]


def inline(text):
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", text)


def verdict_class(verdict):
    word = verdict.split(" ")[0]
    return {"better": "good", "worse": "bad", "baseline": "base"}.get(word, "even")


def small(path, to):
    """The picture as it was filed, at its full size (up to 2560 across): the
    PDF is one to zoom into."""
    shutil.copyfile(path, to)
    return Image.open(to).size


def models():
    """MODELS.md's groups: [(heading, [[cells], ...])], without the "Which one" table."""
    groups, rows = [], None
    for line in open(os.path.join(HERE, "MODELS.md")):
        if line.startswith("## "):
            rows = []
            groups.append((line[3:].strip(), rows))
        elif line.startswith("|") and rows is not None and not set(line.strip()) <= set("|- "):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if any(cells) and cells[0] != "For" and "File" not in cells[:2]:
                rows.append(cells)
    return [(heading, rows) for heading, rows in groups if rows and heading != "Which one"]


def build(folder, second=False):
    """The page of the first file (everything, and the tests up to SPLIT) or of
    the second (the later tests)."""
    tests = []
    for name in sorted(os.listdir(HERE)):
        entry = os.path.join(HERE, name, "test.json")
        if os.path.isfile(entry):
            tests.append((name, json.load(open(entry))))
    part = []
    add = part.append

    # ---- cover
    best = next(name for name, test in tests if test["number"] == 17)
    sheet = Image.open(os.path.join(HERE, best, "T17-1_close-up.jpg"))
    tile = sheet.width // 5
    for i, (column, row) in enumerate([(0, 0), (2, 0), (3, 0), (1, 2)]):
        sheet.crop((column * tile, row * tile, (column + 1) * tile, (row + 1) * tile)).save(os.path.join(folder, f"cover{i}.jpg"), quality=88)
    add('<section class="cover"><p class="kicker">Gausify Orbit · RS2 · research notes</p><h1>SHARP on a 360° splat</h1>')
    add('<p class="lede">One photo makes a crisp splat from one angle. A whole orbit makes a soft splat from every angle. Tests on putting the first on the second, what worked, what did not, and which file to use.</p>')
    add('<div class="four">' + "".join(f'<figure><img src="cover{i}.jpg"><figcaption>{c}</figcaption></figure>' for i, c in enumerate(["The video's frame", "The 360° splat", "One SHARP frame on it (B1)", "Eight SHARP frames on it (C1)"])) + "</div>")
    add(f'<p class="meta">Tests {tests[0][1]["number"]} to {tests[-1][1]["number"]}, {tests[0][1]["when"][:10]} · six subjects (a fox figure, two dragon busts, three whole figures), generated videos of 220 frames · L40S on Hugging Face Jobs · SHARP\'s model is licensed for research use only, and so is everything made with it here.</p>')
    contents = ["In short", "Which one to use", "Ratings: a score in six categories, and what can go wrong", "What works, what doesn't", "What the fusion does", "Presets and settings", "The models folder", "The tests at a glance", f"Tests {tests[0][1]['number']} to {tests[-1][1]['number']}, each with its notes and pictures", "What next, and where everything is"]
    add('<div class="contents">' + "".join(f"<p><b>{i}</b>{c}</p>" for i, c in enumerate(contents, 1)) + "</div></section>")

    # ---- in short
    add('<section><h2>In short</h2>')
    for heading, text in SUMMARY:
        add(f"<h3>{heading}</h3><p>{text}</p>")
    add("</section>")

    # ---- which one
    add('<section><h2>Which one to use</h2><p>My reading of the pictures. The letters are the files of <a href="#models">the models folder</a>.</p><table class="which"><tr><th>For</th><th>File</th><th>Why</th></tr>')
    for use, file, what, preset, why in WHICH:
        add(f'<tr><td>{use}</td><td><b class="file">{file}</b><br>{what}<br><span class="dim">{preset}</span></td><td>{why}</td></tr>')
    add("</table><p>Not worth using, kept for comparison: B4, C4 to C7.</p></section>")

    # ---- ratings: the app's own (src/lib/sharp.ts), so the two cannot drift apart
    rated = json.loads(subprocess.run(["node", os.path.join(HERE, "ratings.mjs")], check=True, capture_output=True, text=True).stdout)
    dots = lambda n: '<span class="dots {}">{}</span>'.format("high" if n >= 4 else "mid" if n == 3 else "low", "●" * n + '<i>{}</i>'.format("●" * (5 - n))) if n else '<span class="dim">none</span>'
    add('<section class="newpage" id="ratings"><h2>Ratings</h2><p>A score from 1 to 5 in six categories for each choice the app offers, and for a few changed settings. They are <b>my reading of the tests</b> on six subjects (a fox figure, two dragon busts, three whole figures), not measurements, and they are worked out from the settings alone: the app shows the same scores and notes under <b>Export → Detail from SHARP → What to expect</b>, and they change as a preset, the frames or an advanced setting changes (<code>sharpRating</code> in <code>src/lib/sharp.ts</code>). <b>Overall</b> is one number for how the result looks: fine detail, clean edges and turned and tilted views count twice, tone once; coverage and speed describe the choice and stay out. The trained splat by itself is what the default preset of the app, <b>AI turnaround</b>, makes, short of its sharpened frames: the settings every test here was trained with (the quality presets and their own ratings, quality for the minutes of training, are test 39).</p>')
    add('<table class="ratings"><tr><th>Choice</th><th>Overall</th>' + "".join(f"<th>{c['label']}</th>" for c in rated["categories"]) + "</tr>")
    for row in rated["rows"]:
        add(f'<tr><td>{row["name"]}{"" if row["tested"] else " <span class=dim>(not run as such)</span>"}</td><td><b>{row["overall"]:.1f}</b></td>' + "".join(f"<td>{dots(row['scores'][c['key']])}</td>" for c in rated["categories"]) + "</tr>")
    add("</table>")
    add('<p class="dim">' + " · ".join(f"<b>{c['label']}</b>: {c['hint']}" for c in rated["categories"]) + ".</p>")
    add("<h3>What can go wrong</h3>")
    for row in rated["rows"]:
        if row["risks"]:
            add(f'<div class="together"><h4>{row["name"]}</h4><ul>' + "".join(f"<li>{html.escape(rated['risks'][r])}</li>" for r in row["risks"]) + "</ul></div>")
    add("</section>")

    # ---- works / doesn't
    add('<section class="newpage"><h2>What works, what doesn\'t</h2><div class="cols">')
    for heading, items in WORKS:
        add(f'<div class="{ {"Works": "good", "Doesn" + chr(39) + "t": "bad"}.get(heading, "even")}"><h3>{heading}</h3><ul>' + "".join(f"<li>{i}</li>" for i in items) + "</ul></div>")
    add("</div></section>")

    # ---- the method
    add('<section><h2>What the fusion does</h2><p>With each SHARP splat, in order (<code>host/sharp_fuse.py fuse</code>):</p><ol class="steps">')
    for heading, text in STEPS:
        add(f"<li><b>{heading}.</b> {text}</li>")
    add("</ol></section>")

    # ---- presets and settings
    add('<section class="newpage"><h2>Presets and settings</h2><p>In the script, <code>host/sharp_fuse.py</code>: <code>fuse --preset &lt;name&gt;</code>, and any setting given beside a preset wins. <code>sharp_fuse.py presets</code> prints this list.</p><h3>Presets</h3><table class="presets"><tr><th>Preset</th><th>What it is</th><th>Stands for</th></tr>')
    for name, (what, settings) in sharp_view.PRESETS.items():
        flags = " ".join(flag if kind is bool else f"{flag} {settings[arg]}" for group in sharp_view.SETTINGS.values() for flag, arg, kind, _ in group if arg in settings)
        add(f"<tr><td><b>{name}</b></td><td>{inline(what)}</td><td><code>{flags}</code></td></tr>")
    add("</table><h3>Advanced settings</h3>")
    for group, entries in sharp_view.SETTINGS.items():
        add(f'<h4>{inline(group)}</h4><table class="settings">')
        for flag, _, kind, what in entries:
            add(f"<tr><td><code>{flag}</code></td><td>{inline(what)}</td></tr>")
        add("</table>")
    add('<h3>In the app: Export → Detail from SHARP</h3><p>Built after test 18, and run as the app runs it in test 19. With a training host that has SHARP (<code>pnpm host:setup --sharp</code>), the Export panel offers it for the splat formats; the host picks the frames, runs SHARP on them, builds the mesh and fuses, and the fused splat comes back to be exported and looked at. Research use only, as the panel says.</p><table class="settings">')
    for heading, options in APP:
        for i, (option, what) in enumerate(options):
            add(f"<tr><td>{'<b>' + heading + '</b>' if i == 0 else ''}</td><td><b>{option}</b> · {what}</td></tr>")
    add("<tr><td><b>Advanced</b></td><td>The four groups above, closed by default, each setting starting at its preset's value: Surface · Clean-up · Between frames · Lining up.</td></tr></table></section>")

    # ---- models
    add('<section class="newpage" id="models"><h2>The models folder</h2><p><code>hf://buckets/kkshi91/gausify-orbit-runs/models/</code> · 1.9 GB · splats are <code>.ply</code>, the mesh is <code>.ply</code>, <code>.obj</code> and <code>.glb</code>. The letter is the kind, <code>T..</code> the test that made the file. B, C, E, F and G hold SHARP: research use only. F and G are in <code>run19/</code> and <code>run20/</code>, not in the folder.</p>')
    for heading, rows in models():
        add(f'<h4>{inline(heading)}</h4><table class="models">')
        for cells in rows:
            add("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells) + "</tr>")
        add("</table>")
    add("</section>")

    # ---- the tests at a glance
    glance = len(part)
    add('<section class="newpage"><h2>The tests at a glance</h2><table class="glance"><tr><th>Test</th><th>When (UTC)</th><th>What</th><th>Verdict</th><th>Cost</th></tr>')
    for name, test in tests:
        add(f'<tr><td><a href="#t{test["number"]}">T{test["number"]:02d}</a></td><td>{test["when"][11:]}</td><td>{inline(test["title"])}</td><td><span class="badge {verdict_class(test["verdict"])}">{inline(test["verdict"])}</span></td><td>{inline(test["cost"].split(" (")[0])}</td></tr>')
    add("</table><p class=\"dim\">The cost is GPU time at $1.80 an hour. Runs that returned no pictures are not listed.</p></section>")

    # ---- every test
    later = [test["number"] for _, test in tests if test["number"] > SPLIT]
    if later:
        add(f'<section><p class="dim">This file has the notes and pictures of tests {tests[0][1]["number"]} to {SPLIT}; those of tests {later[0]} to {later[-1]} are in <code>{os.path.basename(OUT if second else OUT2)}</code>{" (this file)" if second else ""}, next to it. The pictures are at their full size in both.</p></section>')
    for name, test in tests:
        if (test["number"] > SPLIT) != second:
            continue
        add(f'<section class="test newpage" id="t{test["number"]}"><p class="kicker">Test {test["number"]} · {test["when"]} UTC · code at <code>{test["commit"]}</code> · {inline(test["cost"])}</p><h2>{inline(test["title"][0].upper() + test["title"][1:])}</h2><p><span class="badge {verdict_class(test["verdict"])}">{inline(test["verdict"])}</span></p>')
        for heading in ("tested", "settings", "result"):
            if test.get(heading):
                add(f"<h4>{heading.capitalize()}</h4><p>{inline(test[heading])}</p>")
        add(f'<p class="dim">Folder: <code>docs/reports/tests/{name}/</code> · files: <code>{test.get("files", "")}</code></p>')
        for file, what, shows in test.get("pictures", []):
            width, height = small(os.path.join(HERE, name, file), os.path.join(folder, file))
            add(f'<figure class="{"tall" if height > 1.15 * width else ""}"><img src="{file}"><figcaption><b>{file}</b> · {inline(shows)}</figcaption></figure>')
        add("</section>")

    # ---- next
    add('<section class="newpage"><h2>What next</h2><ol class="steps">' + "".join(f"<li>{i}</li>" for i in NEXT) + "</ol>")
    add("<h3>Where everything is</h3><table class=\"settings\"><tr><td>Pictures and notes</td><td><code>docs/reports/tests/</code> in the repository, a folder a test</td></tr><tr><td>Models</td><td><code>hf://buckets/kkshi91/gausify-orbit-runs/models/</code>, listed in <code>docs/reports/tests/MODELS.md</code></td></tr><tr><td>Every file of a test</td><td><code>run&lt;number&gt;/</code> in the same bucket</td></tr><tr><td>The method, written up</td><td><code>docs/host.md</code>, “SHARP on the trained splat” and “Detail from SHARP on the host”</td></tr><tr><td>The code</td><td><code>host/sharp_fuse.py</code> (the fusion, and <code>stage</code>: all of it as the host's job), <code>host/mesh.py</code>, <code>host/sharp-client.mjs</code>, and in the app <code>src/lib/sharp.ts</code> and the Export panel</td></tr></table></section>")

    if second:
        part[:glance] = [f'<section class="cover" style="padding-top:60mm"><p class="kicker">Gausify Orbit · RS2 · research notes · part 2</p><h1>SHARP on a 360° splat</h1><p class="lede">The notes and pictures of tests {later[0]} to {later[-1]}. The summary, the ratings, the settings and the earlier tests are in <code>{os.path.basename(OUT)}</code>.</p></section>']
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>SHARP on a 360° splat</title><style>
@page {{ size: A4; margin: 16mm 15mm 18mm; }}
* {{ box-sizing: border-box; }}
body {{ font: 10pt/1.5 Inter, "DejaVu Sans", sans-serif; color: #1c1b1a; margin: 0; }}
h1 {{ font-size: 34pt; line-height: 1.1; margin: 0 0 6mm; letter-spacing: -0.02em; }}
h2 {{ font-size: 18pt; line-height: 1.2; margin: 0 0 3mm; letter-spacing: -0.01em; break-after: avoid; }}
h3 {{ font-size: 11.5pt; margin: 5mm 0 1mm; }}
h4 {{ font-size: 8.5pt; text-transform: uppercase; letter-spacing: 0.06em; color: #6b6660; margin: 4mm 0 1mm; }}
p {{ margin: 0 0 2.5mm; }}
a {{ color: inherit; }}
code {{ font: 8.5pt "DejaVu Sans Mono", monospace; background: #f1eee9; padding: 0 2px; border-radius: 2px; overflow-wrap: anywhere; }}
section {{ margin-bottom: 9mm; }}
.newpage {{ break-before: page; }}
.kicker {{ font-size: 8.5pt; text-transform: uppercase; letter-spacing: 0.08em; color: #8a5a2b; margin-bottom: 2mm; }}
.cover {{ break-after: page; padding-top: 30mm; }}
.lede {{ font-size: 13pt; line-height: 1.45; max-width: 150mm; }}
.meta, .dim {{ color: #6b6660; font-size: 8.5pt; }}
.four {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 3mm; margin: 12mm 0 8mm; }}
figure {{ margin: 4mm 0 0; break-inside: avoid; }}
figure img {{ display: block; max-width: 100%; max-height: 150mm; margin: 0 auto; }}
figure.tall img {{ max-height: 232mm; }}
.four figure {{ margin: 0; }} .four img {{ max-height: none; }}
.contents {{ columns: 2; column-gap: 10mm; margin-top: 14mm; border-top: 1px solid #1c1b1a; padding-top: 4mm; font-size: 9.5pt; }} .contents p {{ margin: 0 0 1.5mm; break-inside: avoid; }} .contents b {{ display: inline-block; width: 7mm; color: #8a5a2b; }}
figcaption {{ font-size: 8pt; color: #4d4944; margin-top: 1.5mm; }}
table {{ border-collapse: collapse; width: 100%; margin: 1mm 0 3mm; font-size: 9pt; }}
th {{ text-align: left; font-size: 8pt; text-transform: uppercase; letter-spacing: 0.05em; color: #6b6660; border-bottom: 1px solid #1c1b1a; padding: 1.5mm 2mm 1.5mm 0; }}
td {{ vertical-align: top; border-bottom: 1px solid #ddd8d0; padding: 1.8mm 3mm 1.8mm 0; }}
tr {{ break-inside: avoid; }}
.which td:first-child {{ width: 30%; font-weight: 600; }} .which td:nth-child(2) {{ width: 27%; }}
.file {{ font-size: 13pt; }}
.presets td:first-child {{ width: 13%; }} .presets td:nth-child(3) {{ width: 30%; }}
.settings td:first-child {{ width: 22%; white-space: nowrap; }}
.models td:first-child {{ width: 6%; font-weight: 600; }} .models td:nth-child(2) {{ width: 46%; }} .models td:nth-child(3) {{ width: 10%; white-space: nowrap; }}
.glance td:first-child {{ font-weight: 600; }}
.together {{ break-inside: avoid; }}
.ratings td:first-child {{ width: 31%; font-weight: 600; }} .ratings th, .ratings td {{ padding-right: 2mm; }}
.dots {{ letter-spacing: 0.5pt; white-space: nowrap; color: #2f7a33; }} .dots.mid {{ color: #b08900; }} .dots.low {{ color: #b03a22; }} .dots i {{ font-style: normal; color: #ddd8d0; }}
.badge {{ display: inline-block; font-size: 8pt; padding: 0.3mm 2mm; border-radius: 3mm; background: #e9e6e0; }}
.badge.good {{ background: #dcebd9; color: #1f5a22; }} .badge.bad {{ background: #f3dcd6; color: #8a2413; }} .badge.even {{ background: #f3e8c9; color: #6e5200; }}
.cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0 8mm; }}
.cols > div {{ border-top: 2px solid #1c1b1a; padding-top: 1mm; break-inside: avoid; }}
.cols > div.good {{ border-color: #2f7a33; }} .cols > div.bad {{ border-color: #b03a22; }} .cols > div.even {{ border-color: #b08900; grid-column: 1 / -1; margin-top: 3mm; }}
.cols h3 {{ margin-top: 1mm; }}
ul, ol {{ margin: 0 0 2mm; padding-left: 5mm; }} li {{ margin-bottom: 1.3mm; }}
.steps li {{ margin-bottom: 2mm; }}
.test h2 {{ margin-bottom: 1.5mm; }}
</style></head><body>{''.join(part)}</body></html>"""
    with open(os.path.join(folder, "research.html"), "w") as f:
        f.write(page)
    return os.path.join(folder, "research.html")


SCRIPT = """
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('file://' + process.argv[1]);
  await page.evaluate(() => document.fonts.ready);
  await page.pdf({ path: process.argv[2], format: 'A4', printBackground: true, displayHeaderFooter: true,
    headerTemplate: '<span></span>',
    footerTemplate: '<div style="width:100%;font:7pt sans-serif;color:#888;padding:0 15mm;display:flex;justify-content:space-between"><span>Gausify Orbit RS2 · SHARP on a 360° splat · research</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>' });
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def main(out, out2):
    for second, to in ((False, out), (True, out2)):
        with tempfile.TemporaryDirectory() as folder:
            page = build(folder, second)
            subprocess.run(["node", "-e", SCRIPT, page, os.path.abspath(to)], check=True)
        print(to, f"{os.path.getsize(to) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else OUT, sys.argv[2] if len(sys.argv) > 2 else OUT2)
