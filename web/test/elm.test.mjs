import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const MODEL = require('../model.js');
const ELM = require('../elm.js');

test('JS output matches Python test vectors', () => {
  assert.ok(MODEL.test_vectors.length >= 20);
  for (const v of MODEL.test_vectors) {
    const r = ELM.predict(MODEL, v.input);
    assert.ok(Math.abs(r.output - v.output) < 1e-9, `${r.output} vs ${v.output}`);
    assert.equal(r.label, v.class);
  }
});

test('Shapley: additivity, baseline and Python cross-check', () => {
  let checked = 0;
  for (const v of MODEL.test_vectors) {
    const r = ELM.shap(MODEL, v.input);
    const sum = r.phi.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(r.baseline - MODEL.baseline_output) < 1e-9);
    assert.ok(Math.abs(r.output - v.output) < 1e-9);
    assert.ok(Math.abs(sum - (v.output - r.baseline)) < 1e-9);
    if (v.shapley) {
      checked++;
      v.shapley.forEach((p, i) => assert.ok(Math.abs(p - r.phi[i]) < 1e-9, `phi[${i}]`));
    }
  }
  assert.equal(checked, 3);
});
