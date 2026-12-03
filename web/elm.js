/* Pure-JS ELM inference (no dependencies). Mirrors ml/src/mivca_elm/preprocess.py + elm.py. */
(function (root) {
  function encode(model, raw) {
    const p = model.preprocess, x = [];
    for (const c of p.continuous) x.push((Number(raw[c]) - p.mean[c]) / p.std[c]);
    for (const c of p.binary) x.push(Number(raw[c]));
    for (const c of Object.keys(p.categorical))
      for (const v of p.categorical[c]) x.push(Number(raw[c]) === v ? 1 : 0);
    return x;
  }
  function output(model, raw) {
    const x = encode(model, raw), J = model.n_hidden;
    let s = 0;
    for (let j = 0; j < J; j++) {
      let z = model.b[j];
      for (let i = 0; i < x.length; i++) z += x[i] * model.a[i][j];
      s += model.beta[j] * Math.tanh(z);
    }
    return s;
  }
  function predict(model, raw) {
    const out = output(model, raw);
    return { output: out, label: out > model.threshold ? 1 : 0 };
  }
  // Exact interventional Shapley values over the raw features (mirrors train.py::shapley).
  // v(S) = mean over background rows of f(x_S, bg_notS); sum(phi) = f(x) - baseline.
  function shap(model, raw) {
    const feats = model.features, n = feats.length, J = model.n_hidden, bg = model.background;
    // contribution of each raw feature to every hidden pre-activation: linear in encoded columns
    const p = model.preprocess, names = p.feature_names;
    function contrib(r) { // returns n arrays of length J
      const x = encode(model, r), out = feats.map(() => new Float64Array(J));
      const owner = names.map((nm) => feats.indexOf(nm.split('=')[0]));
      for (let i = 0; i < x.length; i++) {
        const f = owner[i], a = model.a[i], o = out[f];
        for (let j = 0; j < J; j++) o[j] += x[i] * a[j];
      }
      return out;
    }
    const cx = contrib(raw), cb = bg.map((row) => contrib(Object.fromEntries(feats.map((c, k) => [c, row[k]]))));
    const cache = new Map();
    function v(mask) {
      if (cache.has(mask)) return cache.get(mask);
      let tot = 0;
      for (const c of cb) {
        for (let j = 0; j < J; j++) {
          let z = model.b[j];
          for (let f = 0; f < n; f++) z += (mask >> f & 1 ? cx[f][j] : c[f][j]);
          tot += model.beta[j] * Math.tanh(z);
        }
      }
      tot /= cb.length; cache.set(mask, tot); return tot;
    }
    const fact = [1]; for (let i = 1; i <= n; i++) fact[i] = fact[i - 1] * i;
    const phi = [];
    for (let i = 0; i < n; i++) {
      let t = 0;
      for (let mask = 0; mask < (1 << n); mask++) {
        if (mask >> i & 1) continue;
        let k = 0; for (let m = mask; m; m &= m - 1) k++;
        t += fact[k] * fact[n - k - 1] / fact[n] * (v(mask | 1 << i) - v(mask));
      }
      phi.push(t);
    }
    return { phi, baseline: v(0), output: v((1 << n) - 1) };
  }
  const api = { encode, output, predict, shap };
  if (typeof module !== 'undefined') module.exports = api; else root.ELM = api;
})(typeof window !== 'undefined' ? window : globalThis);
