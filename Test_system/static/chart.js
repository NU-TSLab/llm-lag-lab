// 理解度推移の折れ線グラフ（外部ライブラリを使わない SVG 描画）
// series: [{ label, color, points: [{ x, y }] }]
window.lineChart = function lineChart(series, opts = {}) {
  const W = 420, H = 220, L = 44, R = 14, T = 14, B = 36;
  const yTicks = opts.yTicks || [[1, "低"], [2, "中"], [3, "高"]];
  const yMin = opts.yMin ?? 0.6, yMax = opts.yMax ?? 3.4;
  const xMax = Math.max(1, ...series.flatMap(s => s.points.map(p => p.x)));
  const sx = x => L + (xMax === 1 ? (W - L - R) / 2 : ((x - 1) / (xMax - 1)) * (W - L - R));
  const sy = y => T + (1 - (y - yMin) / (yMax - yMin)) * (H - T - B);
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  const add = (tag, attrs, text) => {
    const e = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text != null) e.textContent = text;
    svg.append(e);
    return e;
  };
  const axis = "#9aa5b1", grid = "#e4e7eb", label = "#637083";
  yTicks.forEach(([v, t]) => {
    add("line", { x1: L, x2: W - R, y1: sy(v), y2: sy(v), stroke: grid });
    add("text", { x: L - 8, y: sy(v) + 4, "text-anchor": "end", "font-size": 12, fill: label }, t);
  });
  add("line", { x1: L, x2: L, y1: T, y2: H - B, stroke: axis });
  add("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: axis });
  const step = Math.max(1, Math.ceil(xMax / 10));
  for (let x = 1; x <= xMax; x += step) {
    add("text", { x: sx(x), y: H - B + 16, "text-anchor": "middle", "font-size": 11, fill: label }, x);
  }
  add("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle", "font-size": 12, fill: label },
    opts.xLabel || "対話回数");
  series.forEach(s => {
    if (!s.points.length) return;
    const d = s.points.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
    add("path", { d, fill: "none", stroke: s.color, "stroke-width": 2 });
    s.points.forEach(p => {
      const c = add("circle", { cx: sx(p.x), cy: sy(p.y), r: 3.5, fill: s.color });
      const tt = document.createElementNS(ns, "title");
      tt.textContent = `${s.label} ${p.x}回目: ${p.tip || p.y}`;
      c.append(tt);
    });
  });
  const wrap = document.createElement("div");
  wrap.className = "chart";
  wrap.append(svg);
  if (series.length > 1 || opts.legend) {
    const lg = document.createElement("div");
    lg.className = "legend";
    series.forEach(s => {
      const sp = document.createElement("span");
      sp.style.setProperty("--c", s.color);
      sp.textContent = s.label;
      lg.append(sp);
    });
    wrap.append(lg);
  }
  return wrap;
};
