// The predicted ratings of the app's SHARP choices, as JSON: what
// research_pdf.py prints as its ratings table. The scores and risks are the
// app's own (src/lib/sharp.ts), the words its English ones.
//
//     node docs/reports/tests/ratings.mjs
import { register } from "node:module";
import { SHARP_CATEGORIES, SHARP_OFF, SHARP_OFF_OVERALL, SHARP_SETUPS, sharpRating } from "../../../src/lib/sharp.ts";

// The app's modules import each other without ".ts" (the bundler adds it); Node wants it spelled out.
register(`data:text/javascript,${encodeURIComponent('export async function resolve(s, c, n) { try { return await n(s, c); } catch (e) { if (s.startsWith(".")) return n(s + ".ts", c); throw e; } }')}`, import.meta.url);
const { enUS } = await import("../../../src/i18n/en-US.ts");
const te = Object.values(enUS).find((part) => part && part.sharpCategories);
const row = (name, detail) => ({ name, ...sharpRating({ frontFrame: 1, settings: {}, ...detail }) });
const rows = [
  { name: "The trained splat by itself (SHARP off): the default", scores: SHARP_OFF, overall: SHARP_OFF_OVERALL, risks: [], tested: true },
  // The set-ups the tests ran, as the app's Advanced section lists them, best first.
  ...SHARP_SETUPS.map((setup) => ({ ...row(`${te.sharpSetupNames[setup.id][0]} (${te.sharpSetupTests(setup.tests)})`, setup), what: te.sharpSetupNames[setup.id][1] })),
];
console.log(JSON.stringify({ categories: SHARP_CATEGORIES.map((key) => ({ key, label: te.sharpCategories[key][0], hint: te.sharpCategories[key][1] })), risks: te.sharpRiskNotes, hint: te.sharpRatingHint, rows }, null, 1));
