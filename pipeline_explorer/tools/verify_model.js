// Checks the browser port against PyTorch: same tokens and the same probabilities (to 1e-3).
// Run: node pipeline_explorer/tools/verify_model.js
const path = require("path");
const fs = require("fs");
const site = path.join(__dirname, "..");
globalThis.window = globalThis;
require(path.join(site, "assets/data/text_student.js"));
require(path.join(site, "assets/js/model.js"));
const ref = JSON.parse(fs.readFileSync(path.join(__dirname, "reference_cases.json"), "utf8"));
const model = TD.loadModel(window.TEXT_STUDENT);
const vocab = window.TEXT_STUDENT.vocab;
let worst = 0, ok = true;
for (const c of ref) {
  const toks = TD.tokenize(c.record).map((t) => t.token);
  const same = JSON.stringify(toks) === JSON.stringify(c.tokens);
  const ids = toks.map((t) => vocab.indexOf(t));
  const out = TD.forward(model, ids);
  const diff = Math.max(...out.probs.map((p, i) => Math.abs(p - c.probs[i])));
  const ser = TD.serialize(c.record) === c.serialized;
  const q = TD.qualityFeatures(c.record).every((v, i) => Math.abs(v - c.quality[i]) < 1e-9);
  worst = Math.max(worst, diff);
  if (!same || diff > 1e-3 || !ser || !q) ok = false;
  console.log(same ? "tokens ok " : "TOKENS DIFFER", ser ? "text ok" : "TEXT DIFFERS", q ? "quality ok" : "QUALITY DIFFERS",
              "max |p_js - p_torch| =", diff.toExponential(2), toks.join(" "));
}
console.log(ok ? `PASS (worst difference ${worst.toExponential(2)})` : "FAIL");
process.exit(ok ? 0 : 1);
