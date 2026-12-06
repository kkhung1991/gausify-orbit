import assert from "node:assert/strict";
import { test } from "node:test";
import { DEFAULT_PRESET, LEGACY_PRESETS, PRESETS, matchPreset, presetById, presetHostMatches, presetQuality, presetValue } from "./presets.ts";
import { DEFAULT_TRAIN_HOST } from "./trainhost.ts";

test("presets: the default is the one for generated turnaround videos, and a new visitor's trainer options are its", () => {
  assert.equal(DEFAULT_PRESET, "turnaround");
  const preset = presetById(DEFAULT_PRESET);
  assert.equal(preset.host.gsplatSharpen, 100);
  assert.ok(presetHostMatches(preset, DEFAULT_TRAIN_HOST), "nobody starts on custom settings");
  assert.equal(matchPreset(preset.settings, { ...DEFAULT_TRAIN_HOST, backend: "gsplat" }), "turnaround");
});

test("presets: a preset is its settings and, with the gsplat trainer, the trainer's options", () => {
  const { settings, host } = presetById("turnaround");
  const gsplat = { ...DEFAULT_TRAIN_HOST, backend: "gsplat" as const, ...host };
  assert.equal(matchPreset(settings, gsplat), "turnaround");
  assert.equal(matchPreset(settings, { ...gsplat, gsplatSharpen: 0 }), "custom", "the same settings without the sharpening are no preset");
  assert.equal(matchPreset(settings, { ...gsplat, gsplatSharpen: 150 }), "custom");
  assert.equal(matchPreset(settings, { ...gsplat, gsplatRefineCameras: false }), "custom");
  assert.equal(matchPreset(settings, { ...gsplat, backend: "browser", gsplatSharpen: 150 }), "turnaround", "options of a trainer that is not used do not count");
  assert.equal(matchPreset({ ...settings, train: { ...settings.train, totalSteps: 12000 } }, gsplat), "custom");
  for (const p of PRESETS) assert.equal(matchPreset(p.settings, { ...gsplat, ...p.host }), p.id, p.id);
});

test("presets: older names lead to their successors", () => {
  assert.deepEqual(LEGACY_PRESETS, { tested: "turnaround", preview: "quick", quality: "max" });
  for (const id of Object.values(LEGACY_PRESETS)) assert.ok(presetById(id), id);
});

test("presets: quality and value come from what was measured", () => {
  const measured = PRESETS.filter((p) => p.measured);
  assert.ok(measured.length >= 3 && !presetById("filmed").measured, "the filmed preset was not measured, and says so");
  for (const p of measured) {
    const q = presetQuality(p.measured!);
    assert.ok(q > 0 && q <= 5, `${p.id}: ${q}`);
    assert.ok(Math.abs(presetValue(p.measured!) - q / p.measured!.minutes) < 1e-9);
  }
  assert.equal(presetQuality({ psnr: 99, fine: 1.2, minutes: 1 }), 5, "more fine contrast than the frames have is not more quality");
  const order = ["quick", "fast", "light", "turnaround", "max"] as const;
  const quality = order.map((id) => presetQuality(presetById(id).measured!));
  const value = order.map((id) => presetValue(presetById(id).measured!));
  assert.deepEqual([...quality].sort((x, y) => x - y), quality, "quick look, fast, light, AI turnaround, maximum: each the better splat");
  assert.deepEqual([...value].sort((x, y) => y - x), value, "and each step up costs more for what it adds");
  assert.ok(quality[3] > 4.5 && quality[4] - quality[3] < 0.5 && presetById("max").measured!.minutes > 2 * presetById("turnaround").measured!.minutes, "the default is within half a star of the maximum in under half its time");
});
