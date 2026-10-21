// 分析画面のグラフ（外部ライブラリなしの SVG）。ホバーでツールチップ、SVG / PNG で保存できる
// 色：推定あり = 青、推定なし = オレンジ（色覚の違いを含めて検証済みの2色）。文字は常に文字用の色を使う
window.Charts = (() => {
  const C = {
    with: "#2a78d6", without: "#eb6834",
    grid: "#e1e0d9", axis: "#c3c2b7", muted: "#898781", ink: "#0b0b0b", ink2: "#52514e",
    deemph: "#c3c2b7", surface: "#ffffff",
  };
  const FONT = '"Hiragino Sans","Noto Sans JP","Yu Gothic UI",system-ui,sans-serif';
  const NS = "http://www.w3.org/2000/svg";
  const COND_LABEL = { with: "推定あり", without: "推定なし" };

  // ---------- 共通 ----------
  function titleText(s, text) {
    add(s, "text", { x: 0, y: 14, "font-size": 13, "font-weight": 600, fill: C.ink, class: "viz-svg-title" }, text);
  }
  function svg(w, h, title) {
    const s = document.createElementNS(NS, "svg");
    s.setAttribute("viewBox", `0 0 ${w} ${h}`);
    s.setAttribute("width", w);
    s.setAttribute("height", h);
    s.setAttribute("role", "img");
    s.setAttribute("aria-label", title);
    s.setAttribute("font-family", FONT);
    s.style.maxWidth = "100%";
    s.style.height = "auto";
    const bg = add(s, "rect", { x: 0, y: 0, width: w, height: h, fill: C.surface });
    bg.dataset.bg = "1";
    return s;
  }
  function add(parent, tag, attrs = {}, text) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
    if (text != null) e.textContent = text;
    parent.append(e);
    return e;
  }
  const fmt = v => v == null ? "—" : (Math.round(v * 100) / 100).toLocaleString("ja-JP");

  // 目盛りは 1・2・5 の倍数のきりのよい刻みにする
  function niceScale(maxVal, target = 4) {
    if (!(maxVal > 0)) return { max: 1, step: 0.25 };
    const raw = maxVal / target, p = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 5, 10].map(m => m * p).find(v => v >= raw);
    return { max: Math.ceil(maxVal / step - 1e-9) * step, step };
  }
  function ticks(max, step) {
    const out = [];
    for (let v = 0; v <= max + step / 2; v += step) out.push(Math.round(v * 1000) / 1000);
    return out;
  }

  // ツールチップ（ホバー・フォーカスで表示。値は表でも必ず読める）
  let tip;
  function attachTip(el, text) {
    el.setAttribute("tabindex", "0");
    const show = e => {
      tip = tip || Object.assign(document.body.appendChild(document.createElement("div")), { className: "viz-tip" });
      tip.textContent = text;
      tip.style.display = "block";
      const r = (e && e.clientX != null) ? { x: e.clientX, y: e.clientY } : (() => {
        const b = el.getBoundingClientRect(); return { x: b.left + b.width / 2, y: b.top };
      })();
      const w = tip.offsetWidth;
      tip.style.left = `${Math.min(Math.max(8, r.x - w / 2), window.innerWidth - w - 8)}px`;
      tip.style.top = `${r.y - tip.offsetHeight - 12}px`;
    };
    const hide = () => { if (tip) tip.style.display = "none"; };
    el.addEventListener("mousemove", show);
    el.addEventListener("focus", () => show());
    el.addEventListener("mouseleave", hide);
    el.addEventListener("blur", hide);
  }

  function legend(parent, x, y, conds) {
    let cx = x;
    for (const c of conds) {
      add(parent, "circle", { cx: cx + 5, cy: y - 4, r: 5, fill: C[c] });
      const t = add(parent, "text", { x: cx + 14, y, "font-size": 12, fill: C.ink2 }, COND_LABEL[c]);
      cx += 14 + COND_LABEL[c].length * 12 + 18;
      void t;
    }
  }

  function yAxis(g, { x0, x1, y, max, step, fmtTick = fmt }) {
    for (const t of ticks(max, step)) {
      const yy = y(t);
      add(g, "line", { x1: x0, x2: x1, y1: yy, y2: yy, stroke: t === 0 ? C.axis : C.grid, "stroke-width": 1 });
      add(g, "text", { x: x0 - 6, y: yy + 4, "text-anchor": "end", "font-size": 11, fill: C.muted,
                       "font-variant-numeric": "tabular-nums" }, fmtTick(t));
    }
  }

  // ---------- 1. 条件ごとの分布（1人 = 1点、横線 = 平均） ----------
  function strip(metric) {
    const W = 300, H = 250, L = 46, R = 14, T = 26, B = 62;
    const s = svg(W, H, `${metric.label}（条件別）`);
    const all = [...metric.values.with, ...metric.values.without].map(v => v.value);
    const { max, step } = niceScale(Math.max(0, ...all));
    const y = v => T + (1 - v / max) * (H - T - B);
    yAxis(s, { x0: L, x1: W - R, y, max, step });
    const band = (W - L - R) / 2;
    ["with", "without"].forEach((c, i) => {
      const cx = L + band * (i + 0.5);
      const vals = metric.values[c];
      // 同じ値が重なるときは横にずらす（決まった規則で配置）
      const seen = {};
      vals.forEach(v => {
        const k = v.value; const n = seen[k] = (seen[k] || 0) + 1;
        const off = n === 1 ? 0 : (n % 2 === 0 ? 1 : -1) * Math.ceil((n - 1) / 2) * 11;
        const dot = add(s, "circle", { cx: cx + off, cy: y(v.value), r: 5, fill: C[c], stroke: C.surface, "stroke-width": 2 });
        attachTip(dot, `${v.label}：${fmt(v.value)} ${metric.unit}`);
      });
      const m = metric.summary[c];
      if (m.n) {
        add(s, "line", { x1: cx - 26, x2: cx + 26, y1: y(m.mean), y2: y(m.mean), stroke: C.ink, "stroke-width": 2, "stroke-linecap": "round" });
      }
      add(s, "circle", { cx: cx - 30, cy: H - B + 20, r: 5, fill: C[c] });
      add(s, "text", { x: cx - 21, y: H - B + 24, "font-size": 12, fill: C.ink }, `${COND_LABEL[c]}（${m.n}人）`);
      // 平均値は図の中ではなく群の名前の下に置く（群どうしでラベルが重ならないように）
      if (m.n) add(s, "text", { x: cx - 21, y: H - B + 42, "font-size": 11, fill: C.ink2 }, `平均 ${fmt(m.mean)}`);
    });
    titleText(s, `${metric.label}（${metric.unit}）`);
    return s;
  }

  // ---------- 2. 理解度推移（各参加者 = 灰色の細線、条件ごとの平均 = 条件の色） ----------
  // byCond = { with: {individual, mean}, without: {individual, mean} }
  function comprehension(byCond, title) {
    const W = 520, H = 270, L = 46, R = 20, T = 44, B = 40;
    const s = svg(W, H, title);
    const conds = ["with", "without"].filter(c => byCond[c]);
    const all = conds.flatMap(c => byCond[c].mean);
    const maxTurn = Math.max(1, ...all.map(p => p.turn));
    const x = t => maxTurn === 1 ? (L + W - R) / 2 : L + (t - 1) / (maxTurn - 1) * (W - L - R);
    const y = v => T + (1 - (v - 0.7) / 2.6) * (H - T - B);
    [[1, "低"], [2, "中"], [3, "高"]].forEach(([v, t]) => {
      add(s, "line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: C.grid, "stroke-width": 1 });
      add(s, "text", { x: L - 8, y: y(v) + 4, "text-anchor": "end", "font-size": 12, fill: C.muted }, t);
    });
    const step = Math.max(1, Math.ceil(maxTurn / 10));
    for (let t = 1; t <= maxTurn; t += step) {
      add(s, "text", { x: x(t), y: H - B + 16, "text-anchor": "middle", "font-size": 11, fill: C.muted,
                       "font-variant-numeric": "tabular-nums" }, t);
    }
    add(s, "text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle", "font-size": 12, fill: C.muted }, "対話回数");
    titleText(s, title);
    legend(s, L, 30, conds);
    if (!all.length) {
      add(s, "text", { x: W / 2, y: H / 2, "text-anchor": "middle", "font-size": 13, fill: C.muted }, "データがありません");
      return s;
    }
    const path = pts => pts.map((p, i) => `${i ? "L" : "M"}${x(p.turn).toFixed(1)},${y(p.v).toFixed(1)}`).join(" ");
    conds.forEach(c => byCond[c].individual.forEach(ind => {
      const line = add(s, "path", { d: path(ind.points.map(p => ({ turn: p.turn, v: p.value }))), fill: "none",
                                    stroke: C.deemph, "stroke-width": 1.2, "stroke-linejoin": "round", "stroke-linecap": "round" });
      attachTip(line, `${ind.label}（${COND_LABEL[c]}）：${ind.points.map(p => p.level).join(" → ")}`);
    }));
    conds.forEach(c => {
      const mpts = byCond[c].mean.map(p => ({ turn: p.turn, v: p.mean, n: p.n }));
      if (!mpts.length) return;
      add(s, "path", { d: path(mpts), fill: "none", stroke: C[c], "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
      mpts.forEach(p => {
        const dot = add(s, "circle", { cx: x(p.turn), cy: y(p.v), r: 4, fill: C[c], stroke: C.surface, "stroke-width": 2 });
        attachTip(dot, `${COND_LABEL[c]}・${p.turn}回目：平均 ${fmt(p.v)}（${p.n}人）`);
      });
    });
    return s;
  }

  // ---------- 3. 難易度別の完全正答率（条件ごとの縦棒） ----------
  function columns(rows, title) {
    const W = 560, H = 270, L = 46, R = 16, T = 50, B = 36;
    const s = svg(W, H, title);
    const y = v => T + (1 - v / 100) * (H - T - B);
    yAxis(s, { x0: L, x1: W - R, y, max: 100, step: 25, fmtTick: v => `${v}%` });
    titleText(s, title);
    legend(s, L, 34, ["with", "without"]);
    const band = (W - L - R) / rows.length, bw = 24, gap = 2;
    rows.forEach((r, i) => {
      const cx = L + band * (i + 0.5);
      ["with", "without"].forEach((c, j) => {
        const v = r[c];
        const x0 = cx + (j === 0 ? -(bw + gap / 2) : gap / 2);
        if (v.rate == null) {
          add(s, "text", { x: x0 + bw / 2, y: y(0) - 6, "text-anchor": "middle", "font-size": 11, fill: C.muted }, "—");
          return;
        }
        const h = y(0) - y(v.rate), rr = Math.min(4, h);
        const bar = add(s, "path", {
          d: `M${x0},${y(0)} V${y(v.rate) + rr} Q${x0},${y(v.rate)} ${x0 + rr},${y(v.rate)} H${x0 + bw - rr} Q${x0 + bw},${y(v.rate)} ${x0 + bw},${y(v.rate) + rr} V${y(0)} Z`,
          fill: C[c],
        });
        attachTip(bar, `${COND_LABEL[c]}・難易度${r.difficulty}：${v.correct}/${v.total}問 完全正答（${fmt(v.rate)}%）`);
        add(s, "text", { x: x0 + bw / 2, y: y(v.rate) - 5, "text-anchor": "middle", "font-size": 11, fill: C.ink2,
                         "font-variant-numeric": "tabular-nums" }, `${Math.round(v.rate)}`);
      });
      add(s, "text", { x: cx, y: H - B + 18, "text-anchor": "middle", "font-size": 12, fill: C.ink }, `難易度 ${r.difficulty}`);
    });
    return s;
  }

  // ---------- 4. アンケート（項目ごとに 推定あり ↔ 推定なし の平均を結ぶ） ----------
  function wrap(text, n) {
    const lines = [];
    for (let i = 0; i < text.length && lines.length < 2; i += n) lines.push(text.slice(i, i + n));
    if (text.length > n * 2) lines[1] = lines[1].slice(0, n - 1) + "…";
    return lines;
  }
  function dumbbell(rows, title) {
    const W = 680, L = 270, R = 24, T = 54, RH = 46, B = 34;
    const H = T + rows.length * RH + B;
    const s = svg(W, H, title);
    const scaleMax = Math.max(5, ...rows.map(r => r.labels.length));
    const x = v => L + (v - 1) / (scaleMax - 1) * (W - L - R);
    titleText(s, title);
    legend(s, L, 36, ["with", "without"]);
    for (let v = 1; v <= scaleMax; v++) {
      add(s, "line", { x1: x(v), x2: x(v), y1: T - 6, y2: T + rows.length * RH, stroke: C.grid, "stroke-width": 1 });
      add(s, "text", { x: x(v), y: T + rows.length * RH + 16, "text-anchor": "middle", "font-size": 11, fill: C.muted }, v);
    }
    const lab = rows[0] ? rows[0].labels : [];
    if (lab.length) {
      add(s, "text", { x: x(1), y: H - 4, "font-size": 11, fill: C.muted }, `1 = ${lab[0]}`);
      add(s, "text", { x: x(scaleMax), y: H - 4, "text-anchor": "end", "font-size": 11, fill: C.muted }, `${lab.length} = ${lab[lab.length - 1]}`);
    }
    rows.forEach((r, i) => {
      const cy = T + i * RH + RH / 2;
      const lines = wrap(r.text, 18);
      lines.forEach((ln, k) => add(s, "text", { x: 0, y: cy + 4 + (k - (lines.length - 1) / 2) * 15, "font-size": 12, fill: C.ink }, ln));
      const a = r.with.mean, b = r.without.mean;
      if (a != null && b != null) {
        add(s, "line", { x1: x(a), x2: x(b), y1: cy, y2: cy, stroke: C.deemph, "stroke-width": 2, "stroke-linecap": "round" });
      }
      const same = a != null && b != null && Math.abs(x(a) - x(b)) < 12;
      ["without", "with"].forEach(c => {
        const m = r[c];
        if (m.mean == null) return;
        const dy = same ? (c === "with" ? -5 : 5) : 0;
        const dot = add(s, "circle", { cx: x(m.mean), cy: cy + dy, r: 6, fill: C[c], stroke: C.surface, "stroke-width": 2 });
        attachTip(dot, `${COND_LABEL[c]}：平均 ${fmt(m.mean)}${m.sd != null ? ` ± ${fmt(m.sd)}` : ""}（${m.n}人）　分布 ${m.dist.join("/")}`);
      });
    });
    return s;
  }

  // 角を丸めた縦棒（上端 4px を丸め、基線側は四角）
  function colPath(x0, yTop, yBase, bw) {
    const rr = Math.min(4, yBase - yTop);
    return `M${x0},${yBase} V${yTop + rr} Q${x0},${yTop} ${x0 + rr},${yTop} H${x0 + bw - rr} Q${x0 + bw},${yTop} ${x0 + bw},${yTop + rr} V${yBase} Z`;
  }

  // ---------- 5. 類似度の分布（条件ごとの縦棒＋しきい値の線） ----------
  function histogram(bins, threshold, title) {
    const W = 620, H = 280, L = 46, R = 16, T = 50, B = 40;
    const s = svg(W, H, title);
    const { max, step } = niceScale(Math.max(1, ...bins.flatMap(b => [b.with, b.without])));
    const y = v => T + (1 - v / max) * (H - T - B);
    yAxis(s, { x0: L, x1: W - R, y, max, step, fmtTick: v => Number.isInteger(v) ? v : "" });
    titleText(s, title);
    legend(s, L, 34, ["with", "without"]);
    const band = (W - L - R) / bins.length, bw = 22, gap = 2;
    bins.forEach((b, i) => {
      const cx = L + band * (i + 0.5);
      ["with", "without"].forEach((c, j) => {
        const v = b[c];
        const x0 = cx + (j === 0 ? -(bw + gap / 2) : gap / 2);
        if (!v) return;
        const bar = add(s, "path", { d: colPath(x0, y(v), y(0), bw), fill: C[c] });
        attachTip(bar, `${COND_LABEL[c]}・類似度 ${b.bin}：${v}件`);
        add(s, "text", { x: x0 + bw / 2, y: y(v) - 5, "text-anchor": "middle", "font-size": 11, fill: C.ink2 }, v);
      });
      add(s, "text", { x: cx, y: H - B + 18, "text-anchor": "middle", "font-size": 11, fill: C.ink }, b.bin);
      // しきい値（この値以上が応答に使われる）がこの区間の左端なら線を引く
      if (b.lo != null && Math.abs(b.lo - threshold) < 1e-9) {
        const xl = L + band * i;
        add(s, "line", { x1: xl, x2: xl, y1: T - 4, y2: y(0), stroke: C.ink2, "stroke-width": 1.5 });
        add(s, "text", { x: xl + 4, y: T + 6, "font-size": 11, fill: C.ink2 }, `しきい値 ${threshold}（右側が応答に使われる）`);
      }
    });
    add(s, "text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle", "font-size": 11, fill: C.muted }, "最も近い資料との類似度");
    return s;
  }

  // ---------- 6. よく使われた論文（横棒、条件ごと） ----------
  function hbars(rows, title) {
    const W = 760, L = 330, R = 40, T = 50, RH = 40, B = 20;
    const H = T + rows.length * RH + B;
    const s = svg(W, H, title);
    titleText(s, title);
    legend(s, L, 34, ["with", "without"]);
    const { max, step } = niceScale(Math.max(1, ...rows.flatMap(r => [r.with, r.without])));
    const x = v => L + v / max * (W - L - R);
    for (const t of ticks(max, step)) {
      add(s, "line", { x1: x(t), x2: x(t), y1: T - 4, y2: T + rows.length * RH, stroke: t === 0 ? C.axis : C.grid, "stroke-width": 1 });
      if (Number.isInteger(t)) add(s, "text", { x: x(t), y: T + rows.length * RH + 14, "text-anchor": "middle", "font-size": 11, fill: C.muted }, t);
    }
    rows.forEach((r, i) => {
      const cy = T + i * RH + RH / 2;
      const lines = wrap(r.title, 24);
      lines.forEach((ln, k) => add(s, "text", { x: 0, y: cy + 4 + (k - (lines.length - 1) / 2) * 14, "font-size": 11.5, fill: C.ink }, ln));
      ["with", "without"].forEach((c, j) => {
        const v = r[c], bh = 12, y0 = cy - bh - 1 + j * (bh + 2);
        if (!v) return;
        const w = x(v) - x(0), rr = Math.min(4, w);
        const bar = add(s, "path", {
          d: `M${x(0)},${y0} H${x(v) - rr} Q${x(v)},${y0} ${x(v)},${y0 + rr} V${y0 + bh - rr} Q${x(v)},${y0 + bh} ${x(v) - rr},${y0 + bh} H${x(0)} Z`,
          fill: C[c],
        });
        attachTip(bar, `${COND_LABEL[c]}：${v}回（${r.title}）`);
        add(s, "text", { x: x(v) + 4, y: y0 + bh - 2, "font-size": 10.5, fill: C.ink2 }, v);
      });
    });
    return s;
  }

  // ---------- 保存（SVG / PNG） ----------
  // 図の大きさ（width 属性がなければ viewBox から）
  function sizeOf(s) {
    const vb = s.viewBox && s.viewBox.baseVal;
    return { w: +s.getAttribute("width") || (vb && vb.width) || 600, h: +s.getAttribute("height") || (vb && vb.height) || 300 };
  }
  function serialize(s) {
    const clone = s.cloneNode(true);
    const { w, h } = sizeOf(s);
    clone.removeAttribute("style");
    clone.querySelectorAll("[tabindex]").forEach(e => e.removeAttribute("tabindex"));
    clone.setAttribute("xmlns", NS);
    clone.setAttribute("width", w);
    clone.setAttribute("height", h);
    if (!clone.getAttribute("font-family")) clone.setAttribute("font-family", FONT);
    if (!clone.querySelector("[data-bg]")) {  // 背景がない図は白で塗る（PNG が透明にならないように）
      const bg = document.createElementNS(NS, "rect");
      Object.entries({ x: 0, y: 0, width: w, height: h, fill: C.surface }).forEach(([k, v]) => bg.setAttribute(k, v));
      clone.insertBefore(bg, clone.firstChild);
    }
    return new XMLSerializer().serializeToString(clone);
  }
  function save(blob, name) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  function downloadSvg(s, name) { save(new Blob([serialize(s)], { type: "image/svg+xml" }), `${name}.svg`); }
  function downloadPng(s, name, scale = 2) {
    const img = new Image();
    const url = URL.createObjectURL(new Blob([serialize(s)], { type: "image/svg+xml" }));
    img.onload = () => {
      const { w, h } = sizeOf(s);
      const cv = Object.assign(document.createElement("canvas"), { width: w * scale, height: h * scale });
      const ctx = cv.getContext("2d");
      ctx.scale(scale, scale);
      ctx.drawImage(img, 0, 0, w, h);
      URL.revokeObjectURL(url);
      cv.toBlob(b => save(b, `${name}.png`), "image/png");
    };
    img.src = url;
  }

  // CSV（Excel で開けるよう BOM 付き UTF-8）
  function downloadCsv(head, rows, name) {
    const q = v => {
      const t = v == null ? "" : String(v);
      return /[",\n\r]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t;
    };
    const text = "\ufeff" + [head, ...rows].map(r => r.map(q).join(",")).join("\r\n");
    save(new Blob([text], { type: "text/csv;charset=utf-8" }), `${name}.csv`);
  }

  return { strip, comprehension, columns, dumbbell, histogram, hbars, downloadSvg, downloadPng, downloadCsv, colors: C, COND_LABEL };
})();
