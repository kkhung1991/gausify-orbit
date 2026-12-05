# T06 · SHARP alone against the 360 splat

- **When:** 2026-12-05 02:40 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `bbedf05`
- **Cost:** about $1.09
- **Verdict:** baseline
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run6…`

## Tested

Apple's SHARP, one photo to a splat, against the splat trained from the whole video: close up at the photo's own angle, and tilted. SHARP's model is licensed for research use only.

## Result

At its own angle SHARP is crisper than the trained splat. Tilted, it falls apart: it knows one side only. That is the reason to try putting the two together.

## Pictures

**T06-1_close-up-frame-sharp-and-ours.jpg** · Top row the same angle, bottom row 15° higher.

![close-up, frame, SHARP and ours](T06-1_close-up-frame-sharp-and-ours.jpg)

**T06-2_front-tilts.jpg** · Top row raw SHARP, then the trained splat, then the trained splat with three times the Gaussians.

![front tilts](T06-2_front-tilts.jpg)

**T06-3_back-tilts.jpg** · The same from the back.

![back tilts](T06-3_back-tilts.jpg)
