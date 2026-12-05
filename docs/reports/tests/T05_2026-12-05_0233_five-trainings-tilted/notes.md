# T05 · five trainings, tilted

- **When:** 2026-12-05 02:33 UTC
- **Where:** L40S (48 GB), Hugging Face Jobs, $1.80 an hour
- **Code at:** `bd2b594`
- **Cost:** about $1.05
- **Verdict:** baseline
- **Files, full size:** `hf://buckets/kkshi91/gausify-orbit-runs/run5…`

## Tested

Five ways of training the same video (the trainer's options on the weak spots), each looked at tilted 30° down and up, front and back; and where the splat and the frames disagree.

## Result

The disagreement is at the ears. None of the five trainings fixes the tilted views by itself.

## Pictures

**T05-1_where-splat-and-frames-disagree.jpg** · Frame, splat, and in red where they differ: the ears.

![where splat and frames disagree](T05-1_where-splat-and-frames-disagree.jpg)

**T05-2_five-trainings-tilted-30-degrees.jpg** · A row for each training (named at the bottom left of the row), tilted 30° down and up, front and back.

![five trainings tilted 30 degrees](T05-2_five-trainings-tilted-30-degrees.jpg)
