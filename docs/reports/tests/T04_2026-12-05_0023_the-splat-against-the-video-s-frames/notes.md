# T04 · the splat against the video's frames

- **When:** 2026-12-05 00:23 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `b068b6a`
- **Cost:** about $0.41
- **Verdict:** baseline
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run4…`

## Tested

The splat trained from the whole video, looked at from the video's own cameras (frames the training never saw) and from above and below the orbit.

## Result

From the front it matches the frame closely (31.9 dB); from the side less (27.6 dB); the worst frame is at the back (21.0 dB). Off the orbit it holds its shape 15° up or down and starts to come apart at 30°.

## Pictures

**T04-1_front-frame-and-splat.jpg** · The video's frame on the left, the splat from the same camera on the right: 31.9 dB.

![front, frame and splat](T04-1_front-frame-and-splat.jpg)

**T04-2_side-frame-and-splat.jpg** · The same from the side: 27.6 dB.

![side, frame and splat](T04-2_side-frame-and-splat.jpg)

**T04-3_worst-frame-the-back.jpg** · The worst frame of the test set, at the back: 21.0 dB.

![worst frame, the back](T04-3_worst-frame-the-back.jpg)

**T04-4_off-the-orbit-up-and-down.jpg** · Four angles, a row each: the frame, then the splat from 30° and 15° lower, the same angle, and 15° and 30° higher.

![off the orbit, up and down](T04-4_off-the-orbit-up-and-down.jpg)
