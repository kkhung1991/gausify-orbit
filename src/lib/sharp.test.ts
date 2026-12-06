import assert from "node:assert/strict";
import { test } from "node:test";
import { SHARP_OFF_OVERALL, SHARP_SETUPS, SHARP_SETUPS_FIRST, isSharpSetup, sharpChanged, sharpRating, sharpSettings, type SharpDetail } from "./sharp.ts";

test("the tested set-ups come best first, each one run as it stands, none above the trained splat alone", () => {
  assert.equal(SHARP_SETUPS.length, 14);
  assert.deepEqual(SHARP_SETUPS.slice(0, 4).map((s) => s.id), ["front", "frontThin", "frontThick", "roundEven"]);
  // What the panel's three choices stand for are among them.
  for (const id of ["front", "round", "frontFirst"]) assert.ok(SHARP_SETUPS.some((s) => s.id === id));
  // The few shown first are in the list, the best of all among them.
  assert.ok(SHARP_SETUPS_FIRST.every((id) => SHARP_SETUPS.some((s) => s.id === id)) && SHARP_SETUPS_FIRST[0] === SHARP_SETUPS[0].id);
  for (const [i, setup] of SHARP_SETUPS.entries()) {
    const detail: SharpDetail = { preset: setup.preset, frames: setup.frames, frontFrame: 1, settings: { ...setup.settings } };
    const rating = sharpRating(detail);
    assert.equal(rating.tested, true, setup.id);
    assert.equal(rating.overall, setup.overall);
    assert.ok(setup.overall < SHARP_OFF_OVERALL, `${setup.id} stays under the trained splat by itself`);
    if (i) assert.ok(setup.overall <= SHARP_SETUPS[i - 1].overall);
    // Each is itself and no other.
    assert.deepEqual(SHARP_SETUPS.filter((other) => isSharpSetup(detail, other)).map((other) => other.id), [setup.id]);
  }
});

test("a set-up with a setting changed is no longer that set-up, and evening the tone is a setting like the others", () => {
  const round: SharpDetail = { preset: "gradient", frames: 8, frontFrame: 3, settings: {} };
  const evened = SHARP_SETUPS.find((s) => s.id === "roundEven")!;
  assert.equal(sharpSettings(round).even, 0);
  assert.equal(isSharpSetup({ ...round, settings: { even: 36 } }, evened), true);
  assert.equal(isSharpSetup({ ...round, settings: { even: 24 } }, evened), false);
  assert.equal(isSharpSetup({ ...round, settings: { even: 36, facing: 0.7 } }, evened), false);
  assert.equal(isSharpSetup({ ...round, frames: 16 }, SHARP_SETUPS.find((s) => s.id === "round")!), false);
  // A value equal to the preset's own is not a change.
  assert.deepEqual(sharpChanged({ preset: "gradient", settings: { even: 0, facing: 0.9 } }), {});
  const rated = sharpRating({ ...round, settings: { even: 36 } });
  assert.equal(rated.scores.tone, 5);
  assert.ok(rated.risks.includes("mottled"));
  assert.equal(sharpRating({ ...round, settings: { even: 24 } }).tested, false);
  // Sixteen frames: no better and the face worse (test 20).
  assert.ok(sharpRating({ ...round, frames: 16 }).overall < sharpRating(round).overall);
});
