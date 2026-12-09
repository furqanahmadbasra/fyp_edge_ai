/* Small SVG chart helpers (no libraries, so the site works offline). */
(function (g) {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  function s(tag, attrs = {}, text) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function svg(w, h) { return s("svg", { viewBox: `0 0 ${w} ${h}`, class: "chart" }); }
  const fmt = (v, d = 3) => (typeof v === "number" ? (Math.abs(v) >= 100 ? v.toLocaleString("en-US") : v.toFixed(d)) : v);

  /** Horizontal bars. items: [{label, value, color, note}] */
  function hbars(items, { max, target, targetLabel, unit = "", digits = 2, w = 620, row = 34, labelW = 210 } = {}) {
    const h = items.length * row + 30;
    const m = max || Math.max(...items.map((i) => i.value), target || 0) * 1.1;
    const X = (v) => labelW + (v / m) * (w - labelW - 70);
    const root = svg(w, h);
    items.forEach((it, i) => {
      const y = 8 + i * row;
      root.append(s("text", { x: labelW - 10, y: y + row / 2, "text-anchor": "end", "dominant-baseline": "middle", class: "lbl" }, it.label));
      root.append(s("rect", { x: labelW, y: y + 6, width: Math.max(1, X(it.value) - labelW), height: row - 14, fill: it.color || "#1D1B2C", rx: 2 }));
      root.append(s("text", { x: X(it.value) + 6, y: y + row / 2, "dominant-baseline": "middle", class: "val" },
        `${fmt(it.value, digits)}${unit}${it.note ? "  " + it.note : ""}`));
    });
    if (target) {
      const x = X(target);
      root.append(s("line", { x1: x, x2: x, y1: 2, y2: h - 22, stroke: "#B3261E", "stroke-width": 1.5, "stroke-dasharray": "5 4" }));
      root.append(s("text", { x, y: h - 8, "text-anchor": "middle", fill: "#B3261E", style: "fill:#B3261E;font-weight:800" }, targetLabel || `target ${target}${unit}`));
    }
    return root;
  }

  /** Line chart. series: [{name, color, values:[...], dash}] over x = 1..n */
  function lines(series, { w = 620, h = 260, yMin, yMax, xLabel = "epoch", yLabel = "", log = false, digits = 2, marker } = {}) {
    const root = svg(w, h);
    const L = 48, R = 14, T = 12, B = 34;
    const all = series.flatMap((s0) => s0.values).filter((v) => v !== null && isFinite(v));
    const tr = (v) => (log ? Math.log10(v) : v);
    let lo = yMin !== undefined ? tr(yMin) : Math.min(...all.map(tr)), hi = yMax !== undefined ? tr(yMax) : Math.max(...all.map(tr));
    if (hi === lo) { hi += 1; lo -= 1; }
    const n = Math.max(...series.map((s0) => s0.values.length));
    const X = (i) => L + (i / Math.max(1, n - 1)) * (w - L - R);
    const Y = (v) => T + (1 - (tr(v) - lo) / (hi - lo)) * (h - T - B);
    for (let k = 0; k <= 4; k++) {
      const vv = lo + (k / 4) * (hi - lo); const y = T + (1 - k / 4) * (h - T - B);
      root.append(s("line", { x1: L, x2: w - R, y1: y, y2: y, class: "gl" }));
      root.append(s("text", { x: L - 6, y, "text-anchor": "end", "dominant-baseline": "middle" }, log ? (10 ** vv).toPrecision(2) : vv.toFixed(digits)));
    }
    root.append(s("line", { x1: L, x2: w - R, y1: h - B, y2: h - B, class: "ax" }));
    const step = Math.max(1, Math.ceil(n / 10));
    for (let i = 0; i < n; i += step) root.append(s("text", { x: X(i), y: h - B + 15, "text-anchor": "middle" }, i + 1));
    root.append(s("text", { x: (L + w - R) / 2, y: h - 4, "text-anchor": "middle" }, xLabel));
    if (yLabel) root.append(s("text", { x: 10, y: T + (h - T - B) / 2, transform: `rotate(-90 10 ${T + (h - T - B) / 2})`, "text-anchor": "middle" }, yLabel));
    series.forEach((se) => {
      const pts = se.values.map((v, i) => (v === null ? null : `${X(i).toFixed(1)},${Y(v).toFixed(1)}`)).filter(Boolean);
      root.append(s("polyline", { points: pts.join(" "), fill: "none", stroke: se.color, "stroke-width": se.width || 2, "stroke-dasharray": se.dash || null, opacity: se.opacity || 1 }));
      if (se.mark !== undefined && se.values[se.mark] !== undefined) {
        root.append(s("circle", { cx: X(se.mark), cy: Y(se.values[se.mark]), r: 4.5, fill: "#fff", stroke: se.color, "stroke-width": 2 }));
      }
    });
    if (marker !== undefined) root.append(s("line", { x1: X(marker), x2: X(marker), y1: T, y2: h - B, stroke: "#1D1B2C", "stroke-dasharray": "3 3" }));
    return root;
  }

  /** ROC curves. curves: [{name, color, auc, points:[[fpr,tpr]]}] */
  function roc(curves, { w = 360, h = 330 } = {}) {
    const root = svg(w, h); const L = 40, R = 10, T = 10, B = 36; const S = Math.min(w - L - R, h - T - B);
    const X = (v) => L + v * S, Y = (v) => T + (1 - v) * S;
    for (let k = 0; k <= 4; k++) {
      const v = k / 4;
      root.append(s("line", { x1: X(0), x2: X(1), y1: Y(v), y2: Y(v), class: "gl" }));
      root.append(s("line", { x1: X(v), x2: X(v), y1: Y(0), y2: Y(1), class: "gl" }));
      root.append(s("text", { x: L - 6, y: Y(v), "text-anchor": "end", "dominant-baseline": "middle" }, v.toFixed(2)));
      root.append(s("text", { x: X(v), y: Y(0) + 14, "text-anchor": "middle" }, v.toFixed(2)));
    }
    root.append(s("line", { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), stroke: "#999", "stroke-dasharray": "4 4" }));
    root.append(s("text", { x: X(0.5), y: h - 4, "text-anchor": "middle" }, "false positive rate"));
    curves.forEach((c) => root.append(s("polyline", { points: c.points.map(([a, b]) => `${X(a).toFixed(1)},${Y(b).toFixed(1)}`).join(" "), fill: "none", stroke: c.color, "stroke-width": 2.2 })));
    return root;
  }

  /** Confusion matrix as an HTML table with ink shading by row share. */
  function confusion(matrix, labels, color = "29,27,44") {
    const t = document.createElement("table"); t.className = "cm";
    let html = `<tr><th></th>${labels.map((l) => `<th>${l}</th>`).join("")}</tr>`;
    matrix.forEach((row, i) => {
      const tot = row.reduce((a, b) => a + b, 0) || 1;
      html += `<tr><th class="rl">${labels[i]}</th>` + row.map((v, j) => {
        const a = v / tot; const dark = a > 0.45;
        return `<td title="${v} of ${tot} (${(a * 100).toFixed(1)} %)" style="background:rgba(${color},${(0.06 + a * 0.85).toFixed(3)});color:${dark ? "#fff" : "#1D1B2C"};${i === j ? "outline:2px solid #1D1B2C;outline-offset:-3px" : ""}">${v}<div style="font-size:10px;font-weight:600;opacity:.8">${(a * 100).toFixed(0)}%</div></td>`;
      }).join("") + "</tr>";
    });
    t.innerHTML = html;
    return t;
  }

  /** Stacked 100 % bar for ternary shares. */
  function shareBar(neg, zero, pos, w = 240, h = 14) {
    const root = svg(w, h);
    let x = 0;
    [[neg, "#B4492D"], [zero, "#DDD5C7"], [pos, "#2F5D8A"]].forEach(([v, c]) => { root.append(s("rect", { x, y: 0, width: v * w, height: h, fill: c })); x += v * w; });
    return root;
  }

  g.Charts = { s, svg, hbars, lines, roc, confusion, shareBar, fmt };
})(window);
