/**
 * Pure TypeScript in-browser SR 11-7 Model Validation Engine (zero backend required).
 * Runs Temperature Scaling, Split Conformal Prediction (LAC), Slice Disparity Audit,
 * Monthly PSI/F1 Drift, and SR 11-7 Gate Evaluation on any binary or multi-class CSV.
 */

export interface ByoThresholds {
  minMacroF1: number;
  maxEce: number;
  maxCoverageErr: number;
  maxSliceGap: number;
  maxPsi: number;
}

export const DEFAULT_BYO_THRESHOLDS: ByoThresholds = {
  minMacroF1: 0.72,
  maxEce: 0.045,
  maxCoverageErr: 0.035,
  maxSliceGap: 0.08,
  maxPsi: 0.1,
};

export interface ByoAuditResult {
  datasetName: string;
  totalRows: number;
  calRows: number;
  evalRows: number;
  classNames: string[];
  detectedSchema: {
    targetCol: string;
    probCols: string[];
    dateCol: string | null;
    sliceCols: string[];
  };
  metrics: {
    macroF1: number;
    accuracy: number;
    eceBefore: number;
    eceAfter: number;
    temperature: number;
    brier: number;
    conformalCoverage: number;
    avgSetSize: number;
    autoRouteRate: number;
    autoRoutedAccuracy: number | null;
    abstentionRate: number;
  };
  reliabilityBefore: { bin: string; ideal: number; acc: number | null; count: number }[];
  reliabilityAfter: { bin: string; ideal: number; acc: number | null; count: number }[];
  selectiveCurve: { abstention_pct: number; selective_accuracy: number }[];
  roiCurve: {
    threshold: number;
    auto_route_rate: number;
    abstention_rate: number;
    auto_error_rate: number;
  }[];
  perClass: { product: string; precision: number; recall: number; f1: number; support: number }[];
  slices: {
    dimension: string;
    slice_value: string;
    support: number;
    macro_f1: number;
    f1_gap_vs_overall: number;
    conformal_coverage: number;
    abstention_rate: number;
  }[];
  worstSlice: string;
  maxSliceGap: number;
  monthly: {
    year_month: string;
    count: number;
    macro_f1: number;
    conformal_coverage: number;
    abstention_rate: number;
    max_feature_psi: number;
  }[];
  maxPsi: number;
  maxF1Drop: number;
  gates: {
    gate_id: string;
    description: string;
    observed: number;
    target: string;
    status: "GREEN" | "AMBER" | "RED";
    remediation: string;
  }[];
  overallRating: "GREEN" | "AMBER" | "RED";
  decision: string;
  markdownReport: string;
}

const EPS = 1e-12;

export function parseCsv(text: string): { headers: string[]; rows: Record<string, string>[] } {
  const lines: string[][] = [];
  let row: string[] = [];
  let cur = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cur += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cur.trim());
      cur = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(cur.trim());
      if (row.some((cell) => cell.length > 0)) lines.push(row);
      row = [];
      cur = "";
    } else {
      cur += ch;
    }
  }
  if (cur.length > 0 || row.length > 0) {
    row.push(cur.trim());
    if (row.some((cell) => cell.length > 0)) lines.push(row);
  }

  if (lines.length < 2) {
    throw new Error("CSV must contain a header row and data rows.");
  }

  const headers = lines[0].map((h) => h.replace(/^\uFEFF/, "").trim());
  const rows: Record<string, string>[] = [];
  for (let r = 1; r < lines.length; r++) {
    if (lines[r].length < headers.length) continue;
    const obj: Record<string, string> = {};
    for (let c = 0; c < headers.length; c++) {
      obj[headers[c]] = lines[r][c] ?? "";
    }
    rows.push(obj);
  }
  return { headers, rows };
}

function softmaxRow(logits: number[], temp: number): number[] {
  const scaled = logits.map((l) => l / temp);
  const maxL = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - maxL));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / Math.max(sum, EPS));
}

function probsToLogits(probs: number[][]): number[][] {
  return probs.map((row) => {
    const sum = row.reduce((a, b) => a + Math.max(b, EPS), 0);
    return row.map((v) => Math.log(Math.max(v, EPS) / sum));
  });
}

function fitTemperature(probsCal: number[][], yCal: number[]): number {
  const logits = probsToLogits(probsCal);
  const nll = (t: number) => {
    let total = 0;
    for (let i = 0; i < logits.length; i++) {
      const p = softmaxRow(logits[i], t);
      total -= Math.log(Math.max(p[yCal[i]], EPS));
    }
    return total / Math.max(1, logits.length);
  };
  // Golden-section search on log(T) in [-1.6, 1.8]
  let a = -1.6;
  let b = 1.8;
  const gr = (Math.sqrt(5) - 1) / 2;
  let c = b - gr * (b - a);
  let d = a + gr * (b - a);
  for (let iter = 0; iter < 32; iter++) {
    if (nll(Math.exp(c)) < nll(Math.exp(d))) {
      b = d;
    } else {
      a = c;
    }
    c = b - gr * (b - a);
    d = a + gr * (b - a);
  }
  return Math.exp((a + b) / 2);
}

function applyTemperature(probs: number[][], temp: number): number[][] {
  return probsToLogits(probs).map((row) => softmaxRow(row, temp));
}

function computeReliability(yTrue: number[], probs: number[][], nBins = 10) {
  const n = yTrue.length;
  let ece = 0;
  const bins: { bin: string; ideal: number; acc: number | null; count: number }[] = [];

  for (let b = 0; b < nBins; b++) {
    const lo = b / nBins;
    const hi = (b + 1) / nBins;
    let cnt = 0;
    let sumConf = 0;
    let sumAcc = 0;
    for (let i = 0; i < n; i++) {
      const row = probs[i];
      let best = 0;
      for (let k = 1; k < row.length; k++) if (row[k] > row[best]) best = k;
      const conf = row[best];
      const inBin = b === 0 ? conf >= lo && conf <= hi : conf > lo && conf <= hi;
      if (inBin) {
        cnt++;
        sumConf += conf;
        if (best === yTrue[i]) sumAcc += 1;
      }
    }
    const mid = Number(((lo + hi) / 2).toFixed(2));
    if (cnt > 0) {
      const avgConf = sumConf / cnt;
      const avgAcc = sumAcc / cnt;
      ece += (cnt / Math.max(1, n)) * Math.abs(avgAcc - avgConf);
      bins.push({
        bin: `${Math.round(lo * 100)}–${Math.round(hi * 100)}%`,
        ideal: mid,
        acc: Number(avgAcc.toFixed(4)),
        count: cnt,
      });
    } else {
      bins.push({
        bin: `${Math.round(lo * 100)}–${Math.round(hi * 100)}%`,
        ideal: mid,
        acc: null,
        count: 0,
      });
    }
  }
  return { ece, bins };
}

function computeMacroF1(yTrue: number[], yPred: number[], classes: number[]): number {
  if (!classes.length) return 0;
  let sumF1 = 0;
  for (const c of classes) {
    let tp = 0;
    let fp = 0;
    let fn = 0;
    for (let i = 0; i < yTrue.length; i++) {
      if (yTrue[i] === c && yPred[i] === c) tp++;
      else if (yTrue[i] !== c && yPred[i] === c) fp++;
      else if (yTrue[i] === c && yPred[i] !== c) fn++;
    }
    const denom = 2 * tp + fp + fn;
    sumF1 += denom > 0 ? (2 * tp) / denom : 0;
  }
  return sumF1 / classes.length;
}

function computeCategoricalPsi(refVals: string[], curVals: string[]): number {
  const cats = new Set([...refVals, ...curVals]);
  const rMap = new Map<string, number>();
  const cMap = new Map<string, number>();
  refVals.forEach((v) => rMap.set(v, (rMap.get(v) || 0) + 1));
  curVals.forEach((v) => cMap.set(v, (cMap.get(v) || 0) + 1));
  let psi = 0;
  cats.forEach((cat) => {
    const r = Math.max((rMap.get(cat) || 0) / Math.max(1, refVals.length), 1e-6);
    const c = Math.max((cMap.get(cat) || 0) / Math.max(1, curVals.length), 1e-6);
    psi += (c - r) * Math.log(c / r);
  });
  return psi;
}

export function runClientCsvAudit(
  csvText: string,
  datasetName: string,
  alpha = 0.1,
  confidenceFloor = 0.55,
  thresholds: ByoThresholds = DEFAULT_BYO_THRESHOLDS
): ByoAuditResult {
  const { headers, rows } = parseCsv(csvText);
  if (rows.length < 40) {
    throw new Error(`Found ${rows.length} rows; need at least 40 prediction rows to audit.`);
  }

  // Detect target col
  const targetCol =
    headers.find((h) => ["y_true", "target", "label", "actual", "ground_truth", "class"].includes(h.toLowerCase())) ??
    null;
  if (!targetCol) {
    throw new Error(`Missing target column (expected y_true, label, target, or actual). Columns: ${headers.join(", ")}`);
  }

  // Detect probability columns
  const probCols = headers.filter((h) => {
    if (h === targetCol) return false;
    const lo = h.toLowerCase();
    const looksProb =
      lo.startsWith("prob_") ||
      lo.startsWith("p_") ||
      ["prob", "probability", "score", "y_prob", "pred_prob"].includes(lo);
    if (!looksProb) return false;
    const sampleVal = Number(rows[0][h]);
    return !Number.isNaN(sampleVal);
  });
  if (!probCols.length) {
    throw new Error("Could not detect probability columns (include `prob_<class>` columns or a binary `prob` column).");
  }

  // Detect optional date column
  const dateCol =
    headers.find((h) => ["date", "date_received", "timestamp", "created_at", "event_date", "month"].includes(h.toLowerCase())) ??
    null;

  // Detect categorical slice columns (2..12 unique non-numeric values)
  const reserved = new Set([targetCol, ...probCols, ...(dateCol ? [dateCol] : [])]);
  const sliceCols = headers
    .filter((h) => {
      if (reserved.has(h) || h.toLowerCase().endsWith("id")) return false;
      const uniq = new Set(rows.map((r) => r[h]).filter(Boolean));
      return uniq.size >= 2 && uniq.size <= 12;
    })
    .slice(0, 5);

  // Sort chronologically if dateCol parses cleanly
  const work = [...rows];
  let hasDates = false;
  if (dateCol) {
    const validCount = work.filter((r) => !Number.isNaN(Date.parse(r[dateCol]))).length;
    if (validCount / work.length > 0.8) {
      work.sort((a, b) => Date.parse(a[dateCol]) - Date.parse(b[dateCol]));
      hasDates = true;
    }
  }

  // Parse probability matrix & class labels
  let classNames: string[] = [];
  const rawProbs: number[][] = [];
  const yAll: number[] = [];

  if (probCols.length === 1) {
    const uniqY = Array.from(new Set(work.map((r) => r[targetCol]))).sort();
    if (uniqY.length !== 2) {
      throw new Error(`Single probability column requires 2 target classes; found: ${uniqY.join(", ")}`);
    }
    classNames = uniqY;
    const mapIdx = new Map(classNames.map((c, i) => [c, i]));
    for (const r of work) {
      const p1 = Math.min(1 - 1e-6, Math.max(1e-6, Number(r[probCols[0]])));
      rawProbs.push([1 - p1, p1]);
      yAll.push(mapIdx.get(r[targetCol]) ?? 0);
    }
  } else {
    classNames = probCols.map((c) =>
      c.toLowerCase().startsWith("prob_") ? c.slice(5) : c.toLowerCase().startsWith("p_") ? c.slice(2) : c
    );
    const lowerMap = new Map(classNames.map((c, i) => [c.toLowerCase(), i]));
    const uniqY = Array.from(new Set(work.map((r) => r[targetCol]))).sort();
    const fallbackMap = new Map(uniqY.map((c, i) => [c, i]));

    for (const r of work) {
      const vals = probCols.map((c) => Math.max(1e-9, Number(r[c]) || 0));
      const s = vals.reduce((a, b) => a + b, 0);
      rawProbs.push(vals.map((v) => v / Math.max(s, 1e-9)));
      const direct = lowerMap.get(r[targetCol].toLowerCase());
      yAll.push(direct !== undefined ? direct : fallbackMap.get(r[targetCol]) ?? 0);
    }
  }

  // 30% calibration / 70% evaluation split
  const calN = Math.max(20, Math.round(work.length * 0.3));
  const calProbsRaw = rawProbs.slice(0, calN);
  const yCal = yAll.slice(0, calN);
  const evalProbsRaw = rawProbs.slice(calN);
  const yEval = yAll.slice(calN);
  const evalRows = work.slice(calN);

  const relBefore = computeReliability(yEval, evalProbsRaw);
  const temp = fitTemperature(calProbsRaw, yCal);
  const calProbs = applyTemperature(calProbsRaw, temp);
  const evalProbs = applyTemperature(evalProbsRaw, temp);
  const relAfter = computeReliability(yEval, evalProbs);

  // Split Conformal (LAC)
  const calScores = calProbs.map((row, i) => 1 - row[yCal[i]]).sort((a, b) => a - b);
  const qRank = Math.min(calScores.length - 1, Math.ceil((calScores.length + 1) * (1 - alpha)) - 1);
  const qHat = calScores[Math.max(0, qRank)];
  const probThresh = 1 - qHat;

  const evalSets: number[][] = evalProbs.map((row) => {
    const inc: number[] = [];
    row.forEach((p, idx) => {
      if (p >= probThresh) inc.push(idx);
    });
    if (!inc.length) {
      let best = 0;
      for (let k = 1; k < row.length; k++) if (row[k] > row[best]) best = k;
      inc.push(best);
    }
    return inc.sort((a, b) => row[b] - row[a]);
  });

  const yPred = evalProbs.map((row) => {
    let best = 0;
    for (let k = 1; k < row.length; k++) if (row[k] > row[best]) best = k;
    return best;
  });
  const topConfs = evalProbs.map((row, i) => row[yPred[i]]);
  const correct: number[] = yPred.map((p, i) => (p === yEval[i] ? 1 : 0));

  const nEval = yEval.length;
  const allClassIdx = classNames.map((_, i) => i);
  const macroF1 = computeMacroF1(yEval, yPred, allClassIdx);
  const accuracy = correct.reduce((a, b) => a + b, 0) / nEval;
  let brierSum = 0;
  for (let i = 0; i < nEval; i++) {
    for (let k = 0; k < classNames.length; k++) {
      const target = yEval[i] === k ? 1 : 0;
      brierSum += (evalProbs[i][k] - target) ** 2;
    }
  }
  const brier = brierSum / nEval;

  const coveredCount = evalSets.filter((s, i) => s.includes(yEval[i])).length;
  const conformalCoverage = coveredCount / nEval;
  const avgSetSize = evalSets.reduce((a, s) => a + s.length, 0) / nEval;

  let autoCount = 0;
  let autoCorrect = 0;
  for (let i = 0; i < nEval; i++) {
    if (evalSets[i].length === 1 && topConfs[i] >= confidenceFloor) {
      autoCount++;
      autoCorrect += correct[i];
    }
  }
  const autoRouteRate = autoCount / nEval;
  const autoRoutedAccuracy = autoCount > 0 ? autoCorrect / autoCount : null;

  // Selective accuracy curve & ROI curve
  const sortedIdx = Array.from({ length: nEval }, (_, i) => i).sort((a, b) => topConfs[b] - topConfs[a]);
  const selectiveCurve = [100, 95, 90, 85, 80, 75, 70, 60, 50].map((covPct) => {
    const k = Math.max(1, Math.round((nEval * covPct) / 100));
    let hit = 0;
    for (let j = 0; j < k; j++) hit += correct[sortedIdx[j]];
    return { abstention_pct: 100 - covPct, selective_accuracy: Number((hit / k).toFixed(4)) };
  });

  const roiCurve = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92].map((tau) => {
    let aCnt = 0;
    let aErr = 0;
    for (let i = 0; i < nEval; i++) {
      if (topConfs[i] >= tau) {
        aCnt++;
        if (!correct[i]) aErr++;
      }
    }
    return {
      threshold: tau,
      auto_route_rate: Number((aCnt / nEval).toFixed(4)),
      abstention_rate: Number((1 - aCnt / nEval).toFixed(4)),
      auto_error_rate: aCnt > 0 ? Number((aErr / aCnt).toFixed(4)) : 0,
    };
  });

  // Per-class metrics
  const perClass = classNames.map((name, c) => {
    let tp = 0, fp = 0, fn = 0, sup = 0;
    for (let i = 0; i < nEval; i++) {
      if (yEval[i] === c) sup++;
      if (yEval[i] === c && yPred[i] === c) tp++;
      else if (yEval[i] !== c && yPred[i] === c) fp++;
      else if (yEval[i] === c && yPred[i] !== c) fn++;
    }
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
    return {
      product: name,
      precision: Number(prec.toFixed(4)),
      recall: Number(rec.toFixed(4)),
      f1: Number(f1.toFixed(4)),
      support: sup,
    };
  });

  // Slice audit
  const slices: ByoAuditResult["slices"] = [];
  let maxSliceGap = 0;
  let worstSlice = "None";
  const minSup = Math.max(8, Math.floor(nEval * 0.03));

  for (const col of sliceCols) {
    const groups = new Map<string, number[]>();
    evalRows.forEach((r, idx) => {
      const v = r[col] || "Unknown";
      const arr = groups.get(v) || [];
      arr.push(idx);
      groups.set(v, arr);
    });
    groups.forEach((idxs, val) => {
      if (idxs.length < minSup) return;
      const subY = idxs.map((i) => yEval[i]);
      const subP = idxs.map((i) => yPred[i]);
      const present = Array.from(new Set(subY));
      const sF1 = computeMacroF1(subY, subP, present);
      const sCov = idxs.filter((i) => evalSets[i].includes(yEval[i])).length / idxs.length;
      const sAbs =
        idxs.filter((i) => evalSets[i].length > 1 || topConfs[i] < confidenceFloor).length /
        idxs.length;
      const gap = macroF1 - sF1;
      if (gap > maxSliceGap) {
        maxSliceGap = gap;
        worstSlice = `${col}: ${val}`;
      }
      slices.push({
        dimension: col,
        slice_value: val,
        support: idxs.length,
        macro_f1: Number(sF1.toFixed(4)),
        f1_gap_vs_overall: Number(gap.toFixed(4)),
        conformal_coverage: Number(sCov.toFixed(4)),
        abstention_rate: Number(sAbs.toFixed(4)),
      });
    });
  }

  // Monthly drift
  const monthly: ByoAuditResult["monthly"] = [];
  let maxPsi = 0;
  let maxF1Drop = 0;
  if (hasDates && dateCol) {
    const byMonth = new Map<string, number[]>();
    evalRows.forEach((r, idx) => {
      const dt = new Date(Date.parse(r[dateCol]));
      const ym = `${dt.getUTCFullYear()}-${String(dt.getUTCMonth() + 1).padStart(2, "0")}`;
      const arr = byMonth.get(ym) || [];
      arr.push(idx);
      byMonth.set(ym, arr);
    });
    const refSlice = sliceCols.length ? work.slice(0, calN).map((r) => r[sliceCols[0]] || "Unknown") : [];
    Array.from(byMonth.keys())
      .sort()
      .forEach((ym) => {
        const idxs = byMonth.get(ym) || [];
        if (idxs.length < 8) return;
        const subY = idxs.map((i) => yEval[i]);
        const subP = idxs.map((i) => yPred[i]);
        const mF1 = computeMacroF1(subY, subP, Array.from(new Set(subY)));
        const mCov = idxs.filter((i) => evalSets[i].includes(yEval[i])).length / idxs.length;
        const mAbs =
          idxs.filter((i) => evalSets[i].length > 1 || topConfs[i] < confidenceFloor).length /
          idxs.length;
        const psi = sliceCols.length
          ? computeCategoricalPsi(
              refSlice,
              idxs.map((i) => evalRows[i][sliceCols[0]] || "Unknown")
            )
          : 0;
        maxPsi = Math.max(maxPsi, psi);
        maxF1Drop = Math.max(maxF1Drop, Math.max(0, macroF1 - mF1));
        monthly.push({
          year_month: ym,
          count: idxs.length,
          macro_f1: Number(mF1.toFixed(4)),
          conformal_coverage: Number(mCov.toFixed(4)),
          abstention_rate: Number(mAbs.toFixed(4)),
          max_feature_psi: Number(psi.toFixed(4)),
        });
      });
  }

  // Evaluate SR 11-7 gates against live user thresholds
  const covErr = Math.abs(conformalCoverage - (1 - alpha));
  const evalGate = (
    id: string,
    desc: string,
    obs: number,
    dir: "high" | "low",
    green: number,
    amber: number,
    rem: string
  ) => {
    let status: "GREEN" | "AMBER" | "RED" = "GREEN";
    if (dir === "high") {
      status = obs >= green ? "GREEN" : obs >= amber ? "AMBER" : "RED";
    } else {
      status = obs <= green ? "GREEN" : obs <= amber ? "AMBER" : "RED";
    }
    return {
      gate_id: id,
      description: desc,
      observed: Number(obs.toFixed(4)),
      target: dir === "high" ? `>= ${green.toFixed(3)}` : `<= ${green.toFixed(3)}`,
      status,
      remediation: status === "GREEN" ? "Control satisfied." : rem,
    };
  };

  const gates = [
    evalGate(
      "macro_f1",
      "Evaluation Macro-F1 performance",
      macroF1,
      "high",
      thresholds.minMacroF1,
      thresholds.minMacroF1 - 0.07,
      "Improve minority-class recall or feature representation."
    ),
    evalGate(
      "ece",
      "Post-calibration Expected Calibration Error (ECE)",
      relAfter.ece,
      "low",
      thresholds.maxEce,
      thresholds.maxEce * 1.75,
      "Refit calibrator on a larger or more recent calibration cohort."
    ),
    evalGate(
      "conformal_cov",
      "Conformal coverage error vs nominal (1 - alpha)",
      covErr,
      "low",
      thresholds.maxCoverageErr,
      thresholds.maxCoverageErr * 1.8,
      "Distribution shift detected; enable Adaptive Conformal Inference (ACI)."
    ),
    evalGate(
      "slice_gap",
      "Max operational slice Macro-F1 shortfall",
      Math.max(0, maxSliceGap),
      "low",
      thresholds.maxSliceGap,
      thresholds.maxSliceGap * 1.75,
      `Audit underperforming slice (${worstSlice}) and tighten abstention floor.`
    ),
    evalGate(
      "psi",
      "Peak categorical slice PSI across monthly cohorts",
      maxPsi,
      "low",
      thresholds.maxPsi,
      thresholds.maxPsi * 2.5,
      "Investigate upstream population mix shift and schedule rolling retrain."
    ),
  ];

  const redCnt = gates.filter((g) => g.status === "RED").length;
  const amberCnt = gates.filter((g) => g.status === "AMBER").length;
  const overallRating: "GREEN" | "AMBER" | "RED" = redCnt > 0 ? "RED" : amberCnt > 0 ? "AMBER" : "GREEN";
  const decision =
    overallRating === "RED"
      ? "REJECTED_REMEDIATION_REQUIRED"
      : overallRating === "AMBER"
      ? "APPROVED_WITH_CONDITIONS"
      : "APPROVED_FOR_PRODUCTION";

  const markdownReport = [
    `# ModelGuard SR 11-7 Validation Report — ${datasetName}`,
    ``,
    `**Overall Governance Verdict:** **${decision} (${overallRating})**`,
    `**Rows Audited:** ${work.length} (${calN} calibration / ${nEval} evaluation) · **Classes:** ${classNames.join(", ")}`,
    ``,
    `## Control Gate Scorecard`,
    `| Control Gate | Observed | Target | Status | Guidance |`,
    `|---|---:|---:|:---:|---|`,
    ...gates.map(
      (g) => `| ${g.description} | \`${g.observed.toFixed(4)}\` | \`${g.target}\` | **${g.status}** | ${g.remediation} |`
    ),
    ``,
    `## Calibration & Conformal Abstention`,
    `- **Temperature Scaling (T = ${temp.toFixed(3)}):** ECE \`${relBefore.ece.toFixed(4)}\` → \`${relAfter.ece.toFixed(4)}\` (Brier \`${brier.toFixed(4)}\`)`,
    `- **Split Conformal (alpha = ${alpha}):** Empirical coverage \`${(conformalCoverage * 100).toFixed(1)}%\` (avg set size \`${avgSetSize.toFixed(2)}\`)`,
    `- **Selective Triage:** Auto-routing \`${(autoRouteRate * 100).toFixed(1)}%\` achieves \`${autoRoutedAccuracy !== null ? (autoRoutedAccuracy * 100).toFixed(2) : "N/A"}%\` accuracy`,
    ``,
    `## Worst Operational Slice`,
    `- **${worstSlice}** (Macro-F1 gap: \`${maxSliceGap.toFixed(4)}\`)`,
  ].join("\n");

  return {
    datasetName,
    totalRows: work.length,
    calRows: calN,
    evalRows: nEval,
    classNames,
    detectedSchema: { targetCol, probCols, dateCol, sliceCols },
    metrics: {
      macroF1: Number(macroF1.toFixed(4)),
      accuracy: Number(accuracy.toFixed(4)),
      eceBefore: Number(relBefore.ece.toFixed(4)),
      eceAfter: Number(relAfter.ece.toFixed(4)),
      temperature: Number(temp.toFixed(4)),
      brier: Number(brier.toFixed(4)),
      conformalCoverage: Number(conformalCoverage.toFixed(4)),
      avgSetSize: Number(avgSetSize.toFixed(3)),
      autoRouteRate: Number(autoRouteRate.toFixed(4)),
      autoRoutedAccuracy: autoRoutedAccuracy !== null ? Number(autoRoutedAccuracy.toFixed(4)) : null,
      abstentionRate: Number((1 - autoRouteRate).toFixed(4)),
    },
    reliabilityBefore: relBefore.bins,
    reliabilityAfter: relAfter.bins,
    selectiveCurve,
    roiCurve,
    perClass,
    slices,
    worstSlice,
    maxSliceGap: Number(Math.max(0, maxSliceGap).toFixed(4)),
    monthly,
    maxPsi: Number(maxPsi.toFixed(4)),
    maxF1Drop: Number(maxF1Drop.toFixed(4)),
    gates,
    overallRating,
    decision,
    markdownReport,
  };
}

/** Deterministic PRNG for built-in realistic sample CSVs so recruiters can test BYO-CSV in 1 click. */
function mulberry32(seed: number) {
  let a = seed;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function generateSampleCreditFraudCsv(): string {
  const rand = mulberry32(2026);
  const lines = ["date,y_true,prob,channel,region"];
  const channels = ["Card-Present", "Online-CNP", "Mobile-Wallet"];
  const regions = ["Northeast", "South", "Midwest", "West"];

  for (let i = 0; i < 600; i++) {
    const month = 1 + Math.floor(i / 60);
    const day = 1 + (i % 28);
    const dt = `2025-${String(month).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
    // Introduce slight channel shift & overconfidence in later months
    const chIdx = month >= 7 && rand() < 0.55 ? 1 : Math.floor(rand() * 3);
    const reg = regions[Math.floor(rand() * regions.length)];
    const z = (rand() - 0.5) * 4.2 + (chIdx === 1 ? 0.5 : -0.3);
    const trueP = 1 / (1 + Math.exp(-z));
    const y = rand() < trueP ? "Fraud" : "Legitimate";
    // Overconfident predicted probability (temperature > 1)
    const predP = Math.min(0.995, Math.max(0.005, 1 / (1 + Math.exp(-z * 1.9))));
    lines.push(`${dt},${y},${predP.toFixed(4)},${channels[chIdx]},${reg}`);
  }
  return lines.join("\n");
}

export function generateSampleSupportRouterCsv(): string {
  const rand = mulberry32(99);
  const lines = ["date,y_true,prob_Billing,prob_AccountAccess,prob_FraudAlert,prob_Technical,tier"];
  const classes = ["Billing", "AccountAccess", "FraudAlert", "Technical"];
  const tiers = ["Enterprise", "Growth", "Starter"];

  for (let i = 0; i < 600; i++) {
    const month = 1 + Math.floor(i / 75);
    const day = 1 + (i % 27);
    const dt = `2025-${String(month).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
    const tier = tiers[Math.floor(rand() * tiers.length)];
    const trueCls = Math.floor(rand() * 4);
    const logits = [0, 1, 2, 3].map((k) => (k === trueCls ? 2.4 + rand() : 0.2 + rand() * 1.3));
    const maxL = Math.max(...logits);
    const exps = logits.map((v) => Math.exp((v - maxL) * 1.4));
    const sum = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / sum);
    lines.push(
      `${dt},${classes[trueCls]},${probs.map((p) => p.toFixed(4)).join(",")},${tier}`
    );
  }
  return lines.join("\n");
}
