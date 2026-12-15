"use strict";
// Inference for the exported LogisticRegression + Platt calibration.
// Mirrors scoreUrl in phishpro.py (URLClassifier) with the exported weights.

(function (global) {
  function sigmoidStable(z) {
    if (z >= 0) return 1 / (1 + Math.exp(-z));
    const e = Math.exp(z);
    return e / (1 + e);
  }

  function isFiniteNumber(x) {
    return typeof x === "number" && Number.isFinite(x);
  }

  function validateModel(model) {
    if (!model || typeof model !== "object") throw new Error("Model data missing.");
    if (model.formatVersion !== 1) throw new Error("Unsupported model format version.");
    if (model.modelType !== "logistic-regression") throw new Error("Unsupported model type.");
    const names = (global.PhishProConstants || {}).FEATURE_NAMES || [];
    const modelNames = model.featureNames || [];
    if (modelNames.length !== names.length ||
        modelNames.some((n, i) => n !== names[i])) {
      throw new Error("Model feature order does not match the extractor.");
    }
    const n = names.length;
    const scaler = model.scaler || {};
    if (!Array.isArray(scaler.mean) || scaler.mean.length !== n ||
        !scaler.mean.every(isFiniteNumber)) {
      throw new Error("Model scaler.mean is invalid.");
    }
    if (!Array.isArray(scaler.scale) || scaler.scale.length !== n ||
        !scaler.scale.every(isFiniteNumber)) {
      throw new Error("Model scaler.scale is invalid.");
    }
    if (!Array.isArray(model.coef) || model.coef.length !== n ||
        !model.coef.every(isFiniteNumber)) {
      throw new Error("Model coef is invalid.");
    }
    if (!isFiniteNumber(model.intercept)) throw new Error("Model intercept is invalid.");
    if (!isFiniteNumber(model.threshold) || model.threshold <= 0 || model.threshold >= 1) {
      throw new Error("Model threshold is invalid.");
    }
    if (!Array.isArray(model.calibrations)) throw new Error("Model calibrations are invalid.");
    for (const c of model.calibrations) {
      if (!c || !isFiniteNumber(c.a) || !isFiniteNumber(c.b)) {
        throw new Error("Model calibration entry is invalid.");
      }
    }
    if (model.calibrations.length > 0 &&
        model.calibrationFormula !== "mean_sigmoid_pos" &&
        model.calibrationFormula !== "mean_sigmoid_neg") {
      throw new Error("Model calibration formula is invalid.");
    }
    return true;
  }

  function predictRaw(vector, model) {
    let z = model.intercept;
    for (let i = 0; i < vector.length; i++) {
      const scale = model.scaler.scale[i] === 0 ? 1 : model.scaler.scale[i];
      z += model.coef[i] * ((vector[i] - model.scaler.mean[i]) / scale);
    }
    return sigmoidStable(z);
  }

  function predict(vector, model) {
    const pRaw = predictRaw(vector, model);
    if (!model.calibrations || model.calibrations.length === 0) return pRaw;
    let sum = 0;
    for (const c of model.calibrations) {
      sum += model.calibrationFormula === "mean_sigmoid_neg"
        ? sigmoidStable(-(c.a * pRaw + c.b))
        : sigmoidStable(c.a * pRaw + c.b);
    }
    return sum / model.calibrations.length;
  }

  function scoreUrl(url, model) {
    const m = model || global.PhishProModelData;
    validateModel(m);
    const features = global.PhishProFeatures.extractFeaturesObject(url);
    const vector = m.featureNames.map((name) => {
      const v = features[name];
      return typeof v === "number" && Number.isFinite(v) ? v : 0;
    });
    return { pPhishing: predict(vector, m), features };
  }

  const api = { validateModel, sigmoidStable, predict, predictRaw, scoreUrl };
  global.PhishProModel = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
