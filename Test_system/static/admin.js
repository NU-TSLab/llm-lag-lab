// 管理者画面：参加者一覧（チェックボックス）・比較画面・複数比較・統計
(() => {
  const view = document.getElementById("view");
  const list = document.getElementById("p-list");
  const PHASE_LABEL = { intro: "未開始", guide: "説明", chat1: "質問1", test1: "テスト1", chat2: "質問2", test2: "テスト2", survey: "アンケート", done: "完了" };
  const END_REASON = { timeout: "時間切れ", finish_button: "終了ボタン", complete_button: "完了ボタン", start_button: "開始" };
  const PALETTE = ["#2f6fdf", "#d9822b", "#2d8a4e", "#9b51e0", "#c23b3b", "#0f9aa8", "#7b8794", "#b7791f"];
  let overview = null;
  const checked = new Set();
  let activeId = null;

  function el(tag, attrs = {}, ...children) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") e.className = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) if (c != null) e.append(c instanceof Node ? c : String(c));
    return e;
  }
  async function api(path, body, method = "POST") {
    const res = await fetch(path, body === undefined ? {} : {
      method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    if (res.status === 401) { location.href = "/admin/login"; throw new Error("ログインが必要です"); }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `通信エラー (${res.status})`);
    return data;
  }
  const badge = p => el("span", { class: `badge ${p.condition}` }, `推定${p.condition_label}`);
  // 表示名：参加者がチャット名を付けていればその名前、なければ参加者番号
  const labelOf = p => p.display_name ? `${p.display_name}（${p.code}）` : p.code;
  const nameEl = p => p.display_name
    ? el("span", {}, p.display_name, el("span", { class: "code" }, ` ${p.code}`)) : p.code;
  const exBadge = p => p.excluded ? el("span", { class: "badge excluded" }, "除外") : null;
  // 参加者画面の目印（config.json の screen_marker の記号 → 見た目）
  const MARKER_LOOK = { a: "「新規チャット」のペンに下線あり", b: "「新規チャット」のペンに下線なし" };
  const fmtSec = s => s == null ? "—" : `${Math.floor(s / 60)}分${String(Math.round(s % 60)).padStart(2, "0")}秒`;
  const fmtTime = iso => iso ? new Date(iso).toLocaleString("ja-JP") : "—";
  const v = x => x == null ? "—" : x;

  function closeModal() { document.getElementById("modal").classList.add("hidden"); }
  function openModal(...children) {
    document.getElementById("modal-body").classList.remove("wide");
    document.getElementById("modal-body").replaceChildren(...children);
    document.getElementById("modal").classList.remove("hidden");
  }

  // ---------- サイドバー ----------
  async function refresh() {
    try { overview = await api("/api/admin/overview"); } catch (e) { return; }
    document.getElementById("banner").replaceChildren(overview.test_items_sample
      ? el("div", { class: "banner" }, `テスト問題はサンプル（version: ${overview.test_items_version}）です。本番前に items/test_items.json を差し替えてください。`)
      : el("div", { class: "small muted", style: "margin:0 0 6px" },
          `使用中のテスト問題：${overview.test_items_version}（${overview.test_items_file}）。切り替えは config.json の test_items_file で行う`));
    list.replaceChildren(...overview.participants.map(p => {
      const cb = el("input", { type: "checkbox", checked: checked.has(p.id),
        onchange: e => { e.target.checked ? checked.add(p.id) : checked.delete(p.id); } });
      return el("li", { class: `p-item ${p.id === activeId ? "active" : ""} ${p.excluded ? "excluded" : ""}` }, cb,
        el("span", { class: "name", onclick: () => showDetail(p.id) },
          el("span", {}, nameEl(p), " ", badge(p), p.is_test ? el("span", { class: "badge test" }, "テスト") : null, exBadge(p)),
          el("span", { class: "sub" }, `${PHASE_LABEL[p.phase]} ・ 会話 ${p.turns.chat1 || 0}/${p.turns.chat2 || 0}`)));
    }));
  }
  document.getElementById("sel-all").onclick = () => { overview.participants.forEach(p => checked.add(p.id)); refresh(); };
  document.getElementById("sel-none").onclick = () => { checked.clear(); refresh(); };
  const needSelection = fn => () => {
    if (!checked.size) { openModal(el("p", {}, "参加者を1人以上チェックしてください。"), el("div", { class: "form-foot" }, el("button", { onclick: closeModal }, "OK"))); return; }
    fn([...checked]);
  };
  document.getElementById("act-logs").onclick = needSelection(showLogs);
  document.getElementById("act-compare").onclick = needSelection(showCompare);
  document.getElementById("act-stats").onclick = needSelection(showStats);
  // 分析：チェックした参加者、何も選んでいなければ本番参加者全員（除外中・動作確認用を除く）
  document.getElementById("act-analysis").onclick = () => showAnalysis([...checked]);
  document.getElementById("act-rag").onclick = () => showRag([...checked]);
  // 全データ ZIP：チェックした参加者があればその人たちだけ、なければ全員
  document.getElementById("dl-all").addEventListener("click", e => {
    e.currentTarget.href = `/api/admin/export/all.zip${checked.size ? `?ids=${[...checked].join(",")}` : ""}`;
  });

  // 「新」：参加者の追加
  document.getElementById("btn-new").onclick = () => {
    const kind = el("select", {}, el("option", { value: "real" }, "本番参加者（条件は自動で割り付け）"),
      el("option", { value: "test" }, "動作確認用（統計から除外）"));
    const cond = el("select", {}, el("option", { value: "with" }, "理解度推定あり"), el("option", { value: "without" }, "理解度推定なし"));
    const condRow = el("div", { class: "row hidden" }, el("label", {}, "条件"), cond);
    kind.onchange = () => condRow.classList.toggle("hidden", kind.value !== "test");
    const note = el("input", { type: "text", maxlength: 200, placeholder: "メモ（任意）" });
    const result = el("div");
    const ok = el("button", { class: "primary", onclick: async () => {
      ok.disabled = true;
      try {
        const p = await api("/api/admin/participants", { is_test: kind.value === "test", condition: cond.value, note: note.value });
        result.replaceChildren(el("p", {}, `${p.code} を作成しました。参加者にこの URL を渡してください。`),
          el("div", { class: "url-box" }, p.url),
          el("div", { class: "form-foot" },
            el("button", { onclick: () => navigator.clipboard && navigator.clipboard.writeText(p.url) }, "コピー"),
            el("a", { href: p.url, target: "_blank", rel: "noopener" }, el("button", {}, "この端末で開く"))));
        refresh();
      } catch (e) { result.replaceChildren(el("p", { style: "color:var(--danger)" }, e.message)); ok.disabled = false; }
    } }, "作成");
    openModal(el("h3", {}, "参加者の追加"), el("div", { class: "row" }, el("label", {}, "種類"), kind), condRow,
      el("div", { class: "row" }, el("label", {}, "メモ"), note), result,
      el("div", { class: "form-foot" }, el("button", { onclick: closeModal }, "閉じる"), ok));
  };

  // ---------- 比較画面（1人：1回目 / 2回目） ----------
  function seriesOf(d, ph, color, label) {
    return { label, color, points: d.chats[ph].comprehension_series.map(s => ({ x: s.turn, y: s.value, tip: s.level })) };
  }
  function chartCell(d, ph) {
    const s = seriesOf(d, ph, Charts.colors[d.condition], labelOf(d));
    if (!s.points.length) return el("p", { class: "muted small" }, "データなし");
    const chart = lineChart([s]);
    const backfilled = d.chats[ph].comprehension_series.some(p => p.source === "backfill");
    if (d.condition !== "with" || backfilled) chart.prepend(el("p", { class: "muted small", style: "margin:0 0 4px" },
      d.condition !== "with" ? "推定なし条件：推定結果は記録のみで、応答には反映していません。" : "",
      backfilled ? "後から推定した値（記録のみ）を含みます。" : ""));
    const svgEl = chart.querySelector("svg");
    const name = `${d.code}_comprehension_${ph}`;
    return el("div", {}, chart, el("div", { class: "toolbar", style: "margin-top:6px" },
      el("button", { class: "small", onclick: () => Charts.downloadPng(svgEl, name) }, "PNG"),
      el("button", { class: "small", onclick: () => Charts.downloadCsv(["対話回数", "推定理解度", "値（低=1・中=2・高=3）"],
        s.points.map(p => [p.x, p.tip, p.y]), name) }, "CSV"),
      el("button", { class: "small", onclick: () => Charts.downloadSvg(svgEl, name) }, "SVG")));
  }
  // ---------- 理解度推定の過程 ----------
  const TERM_RESULT = { exact: "完全一致", similar: "類似一致（採用）", general: "一般語（0点）", low_similarity: "類似度が低い（0点）",
                        no_match: "近い語なし（0点）", skip_invalid: "無効（計算外）", skip_error: "エラー（計算外）" };
  const SOURCE_LABEL = { live: "応答時に推定", backfill: "後から推定（記録のみ）" };
  function applyLabel(e) {
    if (!e.comprehension) return "";
    if (e.estimation_source === "backfill") return "後から推定・応答に未反映";
    return e.comprehension_applied === false ? "記録のみ・応答に未反映" : "応答に反映";
  }
  function traceView(e, title) {
    const t = e.estimation_trace;
    const f2 = v => v == null ? "—" : Number(v).toFixed(2);
    if (!t) return el("div", { class: "trace" }, el("h3", { style: "margin-top:0" }, title),
      el("p", {}, `推定理解度 ${e.comprehension || "—"}（専門語彙 ${f2(e.vocab_score)} / 文章 ${f2(e.sentence_score)}）`),
      el("p", { class: "muted small" }, e.comprehension
        ? "この発話は過程の記録を始める前に推定されたため、途中の値は残っていません。"
        : "この発話には推定の記録がありません。分析画面の「未推定の発話を推定」で後から推定できます。"),
      el("div", { class: "form-foot" }, el("button", { onclick: closeModal }, "閉じる")));
    const s = t.sentence, x = t.extraction, sp = t.specialized, c = t.classification, ref = c.reference;
    const v2 = s.method === "jreadability";  // 2026-11-09 の新方式（estimation_v2.py）
    const jr = s.jreadability || {};
    const termHit = new Set((x.terms || []));
    const chips = (arr, hit) => el("div", { class: "chips" }, arr.length ? arr.map(w => el("span", { class: `chip ${hit && termHit.has(w) ? "hit" : ""}` }, w))
      : el("span", { class: "muted small" }, "なし"));
    const termRows = sp.terms.map(r => el("tr", { class: r.value > 0 ? "adopted" : (r.value_before_low_robust != null ? "zeroed" : "") },
      el("td", { class: "t" }, r.term), el("td", { class: "t" }, TERM_RESULT[r.result] || r.result),
      el("td", { class: "t" }, r.matched ?? "—"), el("td", {}, r.similarity != null ? r.similarity.toFixed(3) : (r.result === "exact" ? "1（一致）" : "—")),
      el("td", {}, r.freq_level ?? "—"), el("td", {}, r.general_vocab_level ?? "—"),
      el("td", {}, r.value == null ? "—" : f2(r.value), r.value_before_low_robust != null ? el("span", { class: "warn small" }, `（${f2(r.value_before_low_robust)} → 0）`) : ""),
      el("td", { class: "t small" }, r.note)));
    const agree = (v) => v === c.result ? el("span", { class: "small", style: "color:var(--ok)" }, "（LLM の判定と一致）")
      : el("span", { class: "small warn" }, "（LLM の判定と異なる）");
    return el("div", { class: "trace" },
      el("h3", { style: "margin-top:0" }, title),
      el("div", { class: "result" },
        el("span", {}, "推定理解度"), el("span", { class: "big" }, c.result),
        el("span", { class: "small muted" }, `${applyLabel(e)} ・ ${SOURCE_LABEL[e.estimation_source] || ""} ・ 方法 ${t.method} ・ 推定にかかった時間 ${t.duration_sec}秒 ・ 記録の版 ${t.version}`)),
      el("p", { class: "small" }, "入力文：", el("b", {}, t.input)),

      el("h4", {}, `① 文章難易度 = ${f2(s.score)}`),
      v2 ? el("p", { class: "small muted", style: "margin:0 0 4px" }, "入力文に jReadability（日本語文章難易度判別式）を当てはめ、初級（4.5 以上）= 1、中級（2.5 以上 4.5 未満）= 2、上級（2.5 未満）= 3 とします。")
        : el("p", { class: "small muted", style: "margin:0 0 4px" }, `難易度つきの例文（1〜3）のうち、入力文と埋め込みが近い順（L2 距離が小さい順）に ${s.top_k} 件を選び、その難易度を平均します。コサイン類似度は参考（1 に近いほど似ている）。`),
      el("div", { class: "formula" }, `文章難易度 = ${s.formula}`),
      v2 ? table(["jReadability の判定値", "区分", "文章難易度"], [[jr.score != null ? jr.score.toFixed(3) : `—（${jr.error || "計算できない"}）`, jr.band || "—", jr.level]])
        : table(["順位", "引っ張られた例文", "難易度", "L2 距離", "コサイン類似度"], s.neighbors.map(n => [n.rank, n.text, n.difficulty, n.distance.toFixed(4),
        n.similarity != null ? n.similarity.toFixed(4) : "—（記録前）"])),

      el("h4", {}, `② 専門語彙難易度 = ${f2(sp.score)}`),
      el("p", { class: "small muted", style: "margin:0 0 4px" }, `対象語の取り出し方：${x.method}。緑の語が専門語彙の計算に使った語です。`),
      v2 ? null : el("div", { class: "small" }, "GiNZA の固有表現：", chips(x.entities.map(v => `${v.text}（${v.label}）`), false)),
      el("div", { class: "small" }, v2 ? "名詞のまとまり：" : "名詞句：", chips(x.noun_chunks, true)),
      v2 ? el("div", { class: "small" }, "数えない語（代名詞・形式名詞など）：", chips(x.skipped || [], false))
        : el("div", { class: "small" }, "名詞（2文字以上）：", chips(x.noun_tokens, true)),
      el("div", { class: "small" }, "計算に使った語（重複を除いた後）：", chips(x.terms, true)),
      el("div", { class: "table-wrap", style: "margin-top:8px" }, el("table", { class: "data" },
        el("thead", {}, el("tr", {}, ["語", "判定", v2 ? "辞書で一致・最も近い語" : "辞書で最も近い専門用語", "類似度", v2 ? "辞書の難易度" : "freq_level", v2 ? "BCCWJ の段階" : "一般語彙の難易度", "値", "説明"].map(h => el("th", {}, h)))),
        el("tbody", {}, termRows.length ? termRows : el("tr", {}, el("td", { colspan: 8 }, "対象語なし"))))),
      v2 ? el("p", { class: "small muted" }, `判定の順番：新しい辞書（4,035 語・難易度 0〜3）に最長一致 → その難易度。なければその語自身を BCCWJ の語彙表で引き、`,
        `段階 3 以下なら一般語として 0。それ以外は辞書で埋め込みが最も近い語を探し、類似度 ≥ 0.85 なら 1 + (難易度 − 1) × 類似度（難易度 0 なら 0）、類似度 < 0.85 なら 0。`)
        : el("p", { class: "small muted" }, `判定の順番：辞書（technical_terms）に完全一致 → そのレベル。なければ埋め込みが最も近い専門用語を探し、`,
        `一般語（一般語彙の難易度 ≤ 2）なら 0、類似度 < 0.5 なら 0、それ以外は 1 + (freq_level − 1) × 類似度。`),
      sp.low_robust_applied ? el("p", { class: "small warn" }, `完全一致が 0 語で、0 より大きい値が 1 語以下のため、すべての語を 0 にしました（易しい文での過大評価を防ぐ規則）。`) : null,
      el("div", { class: "formula" }, `${sp.weight_formula}\n専門語彙難易度 = ${sp.formula}`),

      el("h4", {}, `③ 判定（LLM）= ${c.result}`),
      el("p", { class: "small muted", style: "margin:0 0 4px" }, "①と②の値を分類プロンプトに入れ、LLM が低・中・高を判定します。参考として、プロンプトに書かれた基準を式どおりに当てはめた結果も示します。"),
      table(["", "結果", "計算"], [
        ["LLM の出力", c.raw + (c.parsed ? "" : "（読み取れないため「中」）"), "—"],
        [el("span", {}, "参考：しきい値の基準"), el("span", {}, ref.threshold_rule, agree(ref.threshold_rule)), ref.threshold_detail],
        [el("span", {}, "参考：6:4 加重平均"), el("span", {}, ref.weighted_rule, agree(ref.weighted_rule)), ref.weighted_detail]]),
      el("details", {}, el("summary", { class: "small" }, "分類プロンプトの全文"), el("pre", { class: "json" }, c.prompt)),
      el("div", { class: "form-foot" },
        el("button", { onclick: () => Charts.downloadCsv(["項目", "値"], [["入力文", t.input], ["推定理解度", c.result], ["文章難易度", s.score], ...(v2 ? [["jReadability", `${jr.score ?? "—"}（${jr.band || "—"}）`]] : []),
          ...s.neighbors.map(n => [`例文${n.rank}（難易度${n.difficulty}・距離${n.distance}・類似度${n.similarity ?? "—"}）`, n.text]),
          ["専門語彙難易度", sp.score], ...sp.terms.map(r => [`語「${r.term}」`, `${TERM_RESULT[r.result] || r.result}／${r.note}`]),
          ["LLM の出力", c.raw], ["参考：しきい値", ref.threshold_rule], ["参考：加重平均", `${ref.weighted_rule}（${ref.weighted_value}）`]],
          `estimation_trace_${e.id}`) }, "CSV"),
        el("button", { onclick: closeModal }, "閉じる")));
  }
  function openTrace(e, title) {
    openModal(traceView(e, title));
    document.getElementById("modal-body").classList.add("wide");
  }

  function logView(exchanges) {
    if (!exchanges.length) return el("p", { class: "muted small" }, "質問なし");
    let n = 0;
    return el("div", { class: "log" }, exchanges.map(e => {
      if (e.status === "ok") n++;
      const k = n;
      return el("div", { class: `turn ${e.status !== "ok" ? "err" : ""}` },
        el("div", { class: "meta" }, `${e.status === "ok" ? `${n}回目` : "エラー"} ・ ${fmtTime(e.user_sent_at)}`,
          e.latency_ms != null ? ` ・ 応答 ${(e.latency_ms / 1000).toFixed(1)}秒` : "",
          e.comprehension ? ` ・ 推定理解度 ${e.comprehension}（専門語彙 ${e.vocab_score?.toFixed(2)} / 文章 ${e.sentence_score?.toFixed(2)}）`
            + (applyLabel(e) !== "応答に反映" ? `【${applyLabel(e)}】` : "") : "",
          e.status === "ok" ? el("button", { class: "small trace-btn", onclick: () => openTrace(e, `${k}回目の推定の過程`) }, "推定の過程") : null),
        el("div", { class: "u" }, "Q. ", e.user_text),
        e.status === "ok" ? turnAnalysisLine(e) : null,
        e.status === "ok" ? el("div", { class: "a" }, "A. ", e.assistant_text)
          : el("div", { class: "a", style: "color:var(--danger)" }, e.error || "応答待ち"),
        e.clarified_query ? el("details", {}, el("summary", { class: "small" }, "内部情報"),
          el("pre", { class: "json" }, JSON.stringify({ pipeline_version: e.pipeline_version, query_processing: e.query_processing,
            estimation_method: e.estimation_method, specialized_terms: e.specialized_terms,
            classification_raw: e.classification_raw, clarified_query: e.clarified_query, state_summary: e.state_summary, retrieved: e.retrieved }, null, 2))) : null);
    }));
  }
  // ---------- 対話の分析（発話の種類・応答の難しさ） ----------
  const TURN_TYPES = { new: "新しい質問", term: "用語の聞き返し", rephrase: "言い換え・説明の依頼", deepen: "掘り下げ", other: "その他" };
  const REQUESTION = new Set(["term", "rephrase"]);
  function turnAnalysisLine(e) {
    const sel = el("select", { class: "small", onchange: async () => {
      const val = sel.value === "auto" ? null : sel.value;
      try { await api(`/api/admin/exchanges/${e.id}/turn_type`, { turn_type: val }); }
      catch (err) { alert(err.message); return; }
      e.turn_type_manual = val; e.turn_type = val || e.turn_type_auto;
      e.turn_type_source = val ? "manual" : (e.turn_type_auto ? "auto" : null);
      line.replaceWith(turnAnalysisLine(e));
    } },
      el("option", { value: "auto", selected: !e.turn_type_manual }, e.turn_type_auto ? `自動：${TURN_TYPES[e.turn_type_auto]}` : "未分類"),
      Object.entries(TURN_TYPES).map(([k, l]) => el("option", { value: k, selected: e.turn_type_manual === k }, `手動：${l}`)));
    const rd = e.response_difficulty;
    const line = el("div", { class: "small muted", style: "margin:2px 0 4px" },
      "発話の種類 ", sel,
      e.turn_type ? el("span", { class: REQUESTION.has(e.turn_type) ? "warn" : "" },
        ` ${REQUESTION.has(e.turn_type) ? "【再質問】" : ""}${e.turn_type_source === "manual" ? "（手動で修正）" : ""}`) : "",
      rd ? ` ・ 応答の難しさ ${rd.level}（${rd.weighted.toFixed(2)} = 0.6×文章 ${rd.sentence_score.toFixed(2)} + 0.4×専門語彙 ${rd.vocab_score.toFixed(2)}）`
        + (e.user_weighted != null ? ` ・ 質問の難しさ ${e.user_weighted.toFixed(2)}（ずれ ${(rd.weighted - e.user_weighted >= 0 ? "+" : "")}${(rd.weighted - e.user_weighted).toFixed(2)}）` : "")
        : (e.analysis_error ? ` ・ 分析エラー：${e.analysis_error}` : " ・ 応答の難しさ 未分析"));
    return line;
  }
  // ダミー項目（参加者に研究の狙いを悟られないための項目）は管理者画面でだけ印を付ける
  const surveyText = it => it.dummy ? `${it.text}［ダミー］` : it.text;
  function surveyView(d) {
    return el("div", { class: "table-wrap" }, el("table", { class: "data" }, el("tbody", {},
      overview.survey_items.map(it => {
        let val = d.survey[it.id];
        if (it.type === "likert" && val) val = `${val}（${it.labels[Number(val) - 1]}）`;
        return el("tr", {}, el("td", {}, surveyText(it)), el("td", { style: "text-align:left" }, v(val || null)));
      }))));
  }
  function testSummary(d, name) {
    const m = d.metrics;
    const rows = d.tests.filter(t => t.test_name === name);
    if (!rows.length) return el("span", { class: "muted small" }, "未回答");
    return el("div", { class: "kv" },
      el("div", {}, "完全正答 ", el("b", {}, m[`${name}_exact`]), ` / ${rows.length}`),
      el("div", {}, "部分点 ", el("b", {}, m[`${name}_partial`])),
      el("div", { class: "small muted" }, ["低", "中", "高"].map(dl => {
        const r = rows.filter(t => t.difficulty === dl);
        return r.length ? `${dl}:${r.filter(t => t.exact).length}/${r.length} ` : "";
      })));
  }

  async function showDetail(pid) {
    stopAuto();
    activeId = pid;
    if (location.hash !== `#p=${pid}`) history.replaceState(null, "", `#p=${pid}`);
    refresh();
    let d;
    try { d = await api(`/api/admin/participants/${pid}`); } catch (e) { view.replaceChildren(el("p", {}, e.message)); return; }
    const m = d.metrics;
    const grid = el("div", { class: "compare-grid" },
      el("div", { class: "col-head" }, ""), el("div", { class: "col-head" }, "1回目（10分）"), el("div", { class: "col-head" }, "2回目（制限なし）"),
      el("div", { class: "row-head" }, "回数・時間"),
      ...["chat1", "chat2"].map(ph => el("div", { class: "cell" }, el("div", { class: "kv" },
        el("div", {}, "会話回数 ", el("b", {}, m[`${ph}_turns`])),
        el("div", {}, "時間 ", el("b", {}, fmtSec(m[`${ph}_duration_sec`]))),
        el("div", { class: "small muted" }, `終了: ${END_REASON[d.chats[ph].end_reason] || "—"}`)))),
      el("div", { class: "row-head" }, "理解度推移"),
      ...["chat1", "chat2"].map(ph => el("div", { class: "cell" }, chartCell(d, ph))),
      el("div", { class: "row-head" }, "質問全体"),
      ...["chat1", "chat2"].map(ph => el("div", { class: "cell" }, logView(d.chats[ph].exchanges))),
      el("div", { class: "row-head" }, "テスト"),
      ...["test1", "test2"].map(t => el("div", { class: "cell" }, testSummary(d, t))),
      el("div", { class: "row-head" }, "アンケート"),
      el("div", { class: "full" }, Object.keys(d.survey).length ? surveyView(d) : el("span", { class: "muted small" }, "未回答")));

    const url = `${location.origin}/c/${encodeURIComponent(d.token)}`;
    const marker = overview.screen_marker[d.condition];
    view.replaceChildren(
      el("div", { style: "display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px" },
        el("h2", { style: "margin:0" }, `${labelOf(d)} の比較画面 `, badge(d), d.is_test ? el("span", { class: "badge test" }, "テスト") : null, exBadge(d)),
        el("div", { class: "toolbar" },
          el("a", { href: url, target: "_blank", rel: "noopener" }, el("button", {}, "参加者画面を開く")),
          el("button", { onclick: () => navigator.clipboard && navigator.clipboard.writeText(url) }, "URL をコピー"),
          el("button", { onclick: () => openExclude(d) }, d.excluded ? "除外を解除" : "統計から除外"),
          el("button", { class: "danger", onclick: () => openDelete(d) }, "削除"))),
      d.excluded ? el("div", { class: "banner" }, "この参加者は統計から除外されています",
        d.exclusion_reason ? `（理由: ${d.exclusion_reason}）` : "", "。データは残っています。") : "",
      el("p", { class: "small muted" }, `段階: ${PHASE_LABEL[d.phase]} ・ 作成: ${fmtTime(d.created_at)} ・ 割り付け: ${d.assignment_method}`,
        d.note ? ` ・ メモ: ${d.note}` : "", d.display_name ? ` ・ チャット名: ${d.display_name}` : "",
        ` ・ 参加者画面の目印: ${MARKER_LOOK[marker] || marker}`),
      exportButtons([d.id]),
      estimatePanel([d.id], () => showDetail(d.id)),
      analysisPanel([d.id], () => showDetail(d.id)),
      grid,
      el("details", { style: "margin-top:14px" }, el("summary", {}, "実験条件のスナップショット（再現用）"),
        el("pre", { class: "json" }, JSON.stringify(d.config_snapshot, null, 2))));
  }

  // ---------- 除外・削除 ----------
  function openExclude(d) {
    const msg = el("div");
    if (d.excluded) {
      const ok = el("button", { class: "primary", onclick: async () => {
        ok.disabled = true;
        try { await api(`/api/admin/participants/${d.id}/exclude`, { excluded: false }); closeModal(); showDetail(d.id); }
        catch (e) { msg.replaceChildren(el("p", { style: "color:var(--danger)" }, e.message)); ok.disabled = false; }
      } }, "除外を解除");
      openModal(el("h3", {}, `${labelOf(d)} の除外を解除`), el("p", {}, "統計の対象に戻します。"), msg,
        el("div", { class: "form-foot" }, el("button", { onclick: closeModal }, "キャンセル"), ok));
      return;
    }
    const reason = el("input", { type: "text", maxlength: 200, placeholder: "例：途中で中断した、手順の説明に誤りがあった" });
    const ok = el("button", { class: "primary", onclick: async () => {
      ok.disabled = true;
      try { await api(`/api/admin/participants/${d.id}/exclude`, { excluded: true, reason: reason.value }); closeModal(); showDetail(d.id); }
      catch (e) { msg.replaceChildren(el("p", { style: "color:var(--danger)" }, e.message)); ok.disabled = false; }
    } }, "除外する");
    openModal(el("h3", {}, `${labelOf(d)} を統計から除外`),
      el("p", { class: "small" }, "統計（あり／なし）の集計から外します。対話ログなどのデータは残り、あとから解除できます。"),
      el("div", { class: "row" }, el("label", {}, "理由（任意）"), reason), msg,
      el("div", { class: "form-foot" }, el("button", { onclick: closeModal }, "キャンセル"), ok));
  }

  function openDelete(d) {
    const input = el("input", { type: "text", placeholder: d.code, autocomplete: "off" });
    const msg = el("div");
    const ok = el("button", { class: "danger", disabled: true, onclick: async () => {
      ok.disabled = true;
      try {
        const r = await api(`/api/admin/participants/${d.id}`, { confirm_code: input.value }, "DELETE");
        closeModal();
        checked.delete(d.id);
        activeId = null;
        history.replaceState(null, "", location.pathname);
        view.replaceChildren(el("p", {}, `${r.code} を削除しました。`,
          r.freed_allocation_seq != null ? `割り付け枠 ${r.freed_allocation_seq} は次の参加者に使われます。` : ""));
        refresh();
      } catch (e) { msg.replaceChildren(el("p", { style: "color:var(--danger)" }, e.message)); ok.disabled = false; }
    } }, "完全に削除");
    input.addEventListener("input", () => { ok.disabled = input.value.trim().toUpperCase() !== d.code; });
    openModal(el("h3", {}, `${labelOf(d)} を削除`),
      el("p", { class: "small" }, "この参加者の対話ログ・テスト・アンケート・操作記録をすべて削除します。",
        el("b", {}, "元に戻せません。"), "統計から外すだけなら「統計から除外」を使ってください。"),
      el("div", { class: "row" }, el("label", {}, `確認のため参加者番号「${d.code}」を入力`), input), msg,
      el("div", { class: "form-foot" }, el("button", { onclick: closeModal }, "キャンセル"), ok));
    input.focus();
  }

  // ---------- ログ確認（複数） ----------
  async function showLogs(ids) {
    stopAuto();
    activeId = null; refresh();
    const { participants } = await api(`/api/admin/compare?ids=${ids.join(",")}`);
    view.replaceChildren(el("h2", {}, "ログ確認"), exportButtons(ids),
      ...participants.map(d => el("div", { class: "card", style: "margin-bottom:12px" },
        el("h3", {}, labelOf(d), " ", badge(d)),
        el("div", { class: "compare-grid" },
          el("div", { class: "col-head" }, ""), el("div", { class: "col-head" }, "1回目"), el("div", { class: "col-head" }, "2回目"),
          el("div", { class: "row-head" }, "質問全体"),
          ...["chat1", "chat2"].map(ph => el("div", { class: "cell" }, logView(d.chats[ph].exchanges)))))));
  }

  // ---------- 比較（複数） ----------
  function metricsTable(participants) {
    return el("div", { class: "table-wrap" }, el("table", { class: "data" },
      el("thead", {}, el("tr", {}, el("th", {}, "指標"), participants.map(d => el("th", {}, labelOf(d), " ", badge(d))))),
      el("tbody", {}, overview.metrics.map(([k, label]) => el("tr", {}, el("td", {}, label),
        participants.map(d => el("td", {}, k.endsWith("_sec") && k.startsWith("chat") ? fmtSec(d.metrics[k]) : v(d.metrics[k]))))))));
  }
  async function showCompare(ids) {
    stopAuto();
    activeId = null; refresh();
    const { participants } = await api(`/api/admin/compare?ids=${ids.join(",")}`);
    const withEst = participants.filter(d => d.condition === "with");
    const charts = ["chat1", "chat2"].map(ph => el("div", { class: "card" },
      el("h3", {}, ph === "chat1" ? "理解度推移：1回目" : "理解度推移：2回目"),
      withEst.length ? lineChart(withEst.map((d, i) => seriesOf(d, ph, PALETTE[i % PALETTE.length], labelOf(d))), { legend: true })
        : el("p", { class: "muted small" }, "理解度推定あり条件の参加者が選ばれていません。")));
    view.replaceChildren(el("h2", {}, "比較"), exportButtons(ids), metricsTable(participants),
      el("div", { style: "display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;margin-top:14px" }, charts),
      el("h3", { style: "margin-top:16px" }, "アンケート"),
      el("div", { class: "table-wrap" }, el("table", { class: "data" },
        el("thead", {}, el("tr", {}, el("th", {}, "項目"), participants.map(d => el("th", {}, labelOf(d))))),
        el("tbody", {}, overview.survey_items.filter(it => it.type !== "text").map(it =>
          el("tr", {}, el("td", {}, surveyText(it)), participants.map(d => el("td", {}, v(d.survey[it.id] || null)))))))));
  }

  // ---------- 統計（あり / なし） ----------
  async function showStats(ids) {
    stopAuto();
    activeId = null; refresh();
    const r = await api(`/api/admin/stats?ids=${ids.join(",")}`);
    const cell = s => s.n ? `${s.mean}${s.sd != null ? ` ± ${s.sd}` : ""}（n=${s.n}）` : "—";
    const notes = [];
    if (r.excluded.length) notes.push(`除外中のため集計に入れていない参加者: ${r.excluded.join(", ")}`);
    if (r.incomplete.length) notes.push(`未完了の参加者を含みます: ${r.incomplete.join(", ")}`);
    if (r.test_participants.length) notes.push(`動作確認用の参加者を含みます: ${r.test_participants.join(", ")}`);
    view.replaceChildren(el("h2", {}, "統計（理解度推定 あり / なし）"),
      notes.length ? el("div", { class: "banner" }, notes.join(" ／ ")) : "",
      exportButtons(ids),
      el("p", { class: "small muted" }, "平均 ± 標準偏差（n）。検定は CSV を出力して別途行ってください。"),
      el("div", { class: "table-wrap" }, el("table", { class: "data" },
        el("thead", {}, el("tr", {}, el("th", {}, "指標"), el("th", {}, "あり"), el("th", {}, "なし"))),
        el("tbody", {}, overview.metrics.map(([k, label]) => el("tr", {}, el("td", {}, label),
          el("td", {}, cell(r.stats.with.metrics[k])), el("td", {}, cell(r.stats.without.metrics[k]))))))),
      el("h3", { style: "margin-top:16px" }, "アンケート（5段階）"),
      el("div", { class: "table-wrap" }, el("table", { class: "data" },
        el("thead", {}, el("tr", {}, el("th", {}, "項目"), el("th", {}, "あり"), el("th", {}, "なし"))),
        el("tbody", {}, overview.survey_items.filter(it => it.type === "likert").map(it => el("tr", {}, el("td", {}, surveyText(it)),
          el("td", {}, cell(r.stats.with.survey[it.id])), el("td", {}, cell(r.stats.without.survey[it.id])))))) ),
      el("p", { class: "small muted" }, `あり: ${r.stats.with.participants.join(", ") || "—"} ／ なし: ${r.stats.without.participants.join(", ") || "—"}`));
  }

  // ---------- 分析（グラフ・表の自動作成） ----------
  let autoTimer = null;
  function stopAuto() { clearInterval(autoTimer); autoTimer = null; }
  const AUTO_SEC = 30;
  let testChoice = "all";

  function chartCard(title, chartEl, fileName, tableEl, note) {
    return el("div", { class: "card viz-card", "data-file": fileName },
      el("div", { class: "viz-head" },
        el("h3", { style: "margin:0" }, title),
        el("div", { class: "toolbar" },
          el("button", { class: "small", onclick: () => Charts.downloadPng(chartEl, fileName) }, "PNG"),
          tableEl ? el("button", { class: "small", onclick: () => Charts.downloadCsv(tableEl._csv.head, tableEl._csv.rows, fileName) }, "CSV") : null,
          el("button", { class: "small", onclick: () => Charts.downloadSvg(chartEl, fileName) }, "SVG"))),
      note ? el("p", { class: "small muted", style: "margin:4px 0 8px" }, note) : null,
      el("div", { class: "viz-body" }, chartEl),
      tableEl ? el("details", {}, el("summary", { class: "small" }, "表で見る"), tableEl) : null);
  }
  // 数値（「5.25 ± 1.5」「62.5%」「3/5」なども含む）は右寄せ、それ以外の文字は左寄せにする
  const isNumCell = c => c == null || typeof c === "number" || /^[-+]?[\d.,]+(\s*(±|\/)\s*[\d.,]+)?\s*(%|人|回|問)?$/.test(String(c).trim()) || c === "—";
  // rawRows / rawHead：CSV に書き出す生の値（省略時は画面の表と同じ）
  function table(head, rows, rawRows, rawHead) {
    const w = el("div", { class: "table-wrap", style: "margin-top:8px" }, el("table", { class: "data" },
      el("thead", {}, el("tr", {}, head.map(h => el("th", {}, h)))),
      el("tbody", {}, rows.map(r => el("tr", {}, r.map(c => el("td", { class: isNumCell(c) ? null : "t" }, c ?? "—")))))));
    w._csv = { head: rawHead || head, rows: rawRows || rows };
    return w;
  }
  const ms = s => s.n ? `${fmtN(s.mean)}${s.sd != null ? ` ± ${fmtN(s.sd)}` : ""}` : "—";
  const fmtN = v => v == null ? "—" : (Math.round(v * 100) / 100).toLocaleString("ja-JP");
  const condKey = c => el("span", { class: "cond-key" }, el("i", { style: `background:${Charts.colors[c]}` }), Charts.COND_LABEL[c]);

  async function showAnalysis(ids, keepScroll = false) {
    stopAuto();
    activeId = null;
    if (!keepScroll) refresh();
    let r;
    try { r = await api(`/api/admin/analysis?ids=${ids.join(",")}`); }
    catch (e) { view.replaceChildren(el("p", {}, e.message)); return; }
    const a = r.analysis;
    const main = view.parentElement, scroll = main.scrollTop;

    const notes = [];
    if (r.excluded.length) notes.push(`除外中のため集計に入れていない参加者: ${r.excluded.join(", ")}`);
    if (r.incomplete.length) notes.push(`未完了の参加者を含みます: ${r.incomplete.join(", ")}`);
    if (r.test_participants.length) notes.push(`動作確認用の参加者を含みます: ${r.test_participants.join(", ")}`);

    // KPI：条件ごとの人数
    const kpis = el("div", { class: "kpi-row" }, ["with", "without"].map(c => el("div", { class: "kpi" },
      el("div", { class: "kpi-label" }, condKey(c)),
      el("div", { class: "kpi-value" }, `${a.groups[c].n}人`),
      el("div", { class: "small muted" }, `完了 ${a.groups[c].completed}人`))));

    // 主要指標：集計表 + 条件ごとの分布（小さなグラフを並べる）
    const summaryTable = table(
      ["指標", "推定あり 平均 ± SD", "推定なし 平均 ± SD", "中央値（あり / なし）", "人数（あり / なし）", "差（あり − なし）", "効果量 d"],
      a.metrics.map(m => [`${m.label}（${m.unit}）`, ms(m.summary.with), ms(m.summary.without),
        `${fmtN(m.summary.with.median)} / ${fmtN(m.summary.without.median)}`,
        `${m.summary.with.n} / ${m.summary.without.n}`, fmtN(m.diff), fmtN(m.d)]));
    const summaryCsv = {
      head: ["指標", "単位", "条件", "人数", "平均", "標準偏差", "中央値", "最小", "最大", "差（あり−なし）", "効果量d"],
      rows: a.metrics.flatMap(m => ["with", "without"].map(c => {
        const x = m.summary[c];
        return [m.label, m.unit, Charts.COND_LABEL[c], x.n, x.mean, x.sd, x.median, x.min, x.max, m.diff, m.d];
      })),
    };
    const strips = a.metrics.map(m => {
      const chart = Charts.strip(m);
      const rows = ["with", "without"].flatMap(c => m.values[c].map(v => [Charts.COND_LABEL[c], v.label, fmtN(v.value)]));
      const raw = ["with", "without"].flatMap(c => m.values[c].map(v => [Charts.COND_LABEL[c], v.label, v.value]));
      return chartCard(m.label, chart, `analysis_${m.key}`, table(["条件", "参加者", `値（${m.unit}）`], rows, raw));
    });

    // 理解度推移（両条件。なし条件の推定値は記録のみで、応答には反映していない）
    const comp = ["chat1", "chat2"].map(ph => {
      const d = a.comprehension[ph];
      const title = ph === "chat1" ? "理解度推移：1回目（10分）" : "理解度推移：2回目（制限なし）";
      const turns = [...new Set(["with", "without"].flatMap(c => d[c].mean.map(p => p.turn)))].sort((x, y) => x - y);
      const at = (c, t) => d[c].mean.find(p => p.turn === t);
      const rows = turns.map(t => [`${t}回目`,
        at("with", t) ? `${fmtN(at("with", t).mean)}（${at("with", t).n}人）` : "—",
        at("without", t) ? `${fmtN(at("without", t).mean)}（${at("without", t).n}人）` : "—"]);
      // CSV には平均に加えて各参加者の値も入れる
      const raw = ["with", "without"].flatMap(c => [
        ...d[c].mean.map(p => [Charts.COND_LABEL[c], "平均", p.turn, p.mean, "", p.n, c === "with" ? 1 : 0]),
        ...d[c].individual.flatMap(ind => ind.points.map(p => [Charts.COND_LABEL[c], ind.label, p.turn, p.value, p.level, 1, c === "with" ? 1 : 0]))]);
      const lv = c => `${Charts.COND_LABEL[c]} 低${d[c].levels.低}・中${d[c].levels.中}・高${d[c].levels.高}`;
      return chartCard(title, Charts.comprehension(d, title), `analysis_comprehension_${ph}`,
        table(["対話回数", "推定あり 平均（人数）", "推定なし 平均（人数）"], rows, raw,
          ["条件", "系列", "対話回数", "値（低=1・中=2・高=3）", "推定理解度", "人数", "応答に反映"]),
        `灰色の線 = 各参加者、色の線 = 条件ごとの平均（低=1・中=2・高=3）。推定なし条件の値は記録のみで、応答には反映していません。推定結果の内訳：${lv("with")} ／ ${lv("without")}`);
    });

    // 理解度の水位（条件 × 段階、参加者ごと）
    const L = a.comprehension_levels, PHL = { all: "全体", chat1: "1回目", chat2: "2回目" };
    const lvCells = x => [x.n, ms(x.value), fmtN(x.value.median),
      ...["低", "中", "高"].map(v => x.n ? `${x.levels[v]}（${x.percent[v]}%）` : "—")];
    const lvRaw = x => [x.n, x.value.mean, x.value.sd, x.value.median, ...["低", "中", "高"].flatMap(v => [x.levels[v], x.percent[v]]),
      x.applied, x.backfill, x.with_trace];
    const lvRawHead = ["推定数", "平均", "SD", "中央値", "低", "低(%)", "中", "中(%)", "高", "高(%)", "応答に反映", "後から推定", "過程あり"];
    const levelRows = [], levelRaw = [];
    ["with", "without"].forEach(c => ["all", "chat1", "chat2"].forEach(k => {
      const x = L.by_condition[`${c}_${k}`];
      levelRows.push([Charts.COND_LABEL[c], PHL[k], ...lvCells(x), c === "with" ? `${x.applied}件` : "記録のみ"]);
      levelRaw.push([Charts.COND_LABEL[c], PHL[k], ...lvRaw(x)]);
    }));
    const levelTable = table(["条件", "段階", "推定数", "平均 ± SD（低=1・中=2・高=3）", "中央値", "低", "中", "高", "応答への反映"],
      levelRows, levelRaw, ["条件", "段階", ...lvRawHead]);
    const levelPartTable = table(["参加者", "条件", "推定数", "平均（全体）", "1回目 平均", "2回目 平均", "低 / 中 / 高", "未推定"],
      L.participants.map(p => [p.label, Charts.COND_LABEL[p.condition], p.all.n, fmtN(p.all.value.mean), fmtN(p.chat1.value.mean),
        fmtN(p.chat2.value.mean), `${p.all.levels.低} / ${p.all.levels.中} / ${p.all.levels.高}`, p.not_estimated || "—"]),
      L.participants.flatMap(p => ["all", "chat1", "chat2"].map(k => [p.label, Charts.COND_LABEL[p.condition], PHL[k], ...lvRaw(p[k]), p.not_estimated])),
      ["参加者", "条件", "段階", ...lvRawHead, "未推定"]);
    const csvBtnA = (t, name) => el("button", { class: "small", onclick: () => Charts.downloadCsv(t._csv.head, t._csv.rows, name) }, "CSV");

    // 再質問と応答の難しさ（対話の分析）
    const TA = a.turn_analysis, TT = Object.keys(TA.types);
    const reqRows = [], reqRaw = [];
    ["with", "without"].forEach(c => ["all", "chat1", "chat2"].forEach(k => {
      const x = TA.by_condition[`${c}_${k}`];
      reqRows.push([Charts.COND_LABEL[c], PHL[k], x.turns, x.requestions, ms(x.rate), ...TT.map(t => x.counts[t]), x.not_analyzed || "—"]);
      reqRaw.push([Charts.COND_LABEL[c], PHL[k], x.turns, x.requestions, x.rate.n, x.rate.mean, x.rate.sd, x.rate.median,
        ...TT.map(t => x.counts[t]), x.not_analyzed]);
    }));
    const reqTable = table(["条件", "段階", "分類した発話", "再質問", "再質問の割合（参加者ごとの平均 ± SD, %）", ...TT.map(t => TA.types[t]), "未分析"],
      reqRows, reqRaw, ["条件", "段階", "分類した発話", "再質問", "人数", "再質問の割合 平均(%)", "SD", "中央値", ...TT.map(t => TA.types[t]), "未分析"]);
    const reqPartTable = table(["参加者", "条件", "1回目 再質問 / 発話", "1回目 割合", "2回目 再質問 / 発話", "2回目 割合", "応答の難しさ 平均", "ずれ 平均", "未分析"],
      TA.participants.map(p => [p.label, Charts.COND_LABEL[p.condition], `${p.chat1_requestions} / ${p.chat1_turns}`,
        p.chat1_rate == null ? "—" : `${p.chat1_rate}%`, `${p.chat2_requestions} / ${p.chat2_turns}`, p.chat2_rate == null ? "—" : `${p.chat2_rate}%`,
        fmtN(p.mean_response_difficulty), fmtN(p.mean_mismatch), p.not_analyzed || "—"]),
      TA.participants.map(p => [p.label, Charts.COND_LABEL[p.condition], p.chat1_requestions, p.chat1_turns, p.chat1_rate,
        p.chat2_requestions, p.chat2_turns, p.chat2_rate, p.mean_response_difficulty, p.mean_mismatch, p.not_analyzed]),
      ["参加者", "条件", "1回目 再質問", "1回目 発話", "1回目 割合(%)", "2回目 再質問", "2回目 発話", "2回目 割合(%)", "応答の難しさ 平均", "ずれ 平均", "未分析"]);
    const rlRows = [], rlRaw = [];
    ["with", "without"].forEach(c => ["低", "中", "高"].forEach(lv => {
      const x = TA.response_by_level[`${c}_${lv}`];
      rlRows.push([Charts.COND_LABEL[c], lv, x.n, ms(x), x.n ? `${x.levels.低} / ${x.levels.中} / ${x.levels.高}` : "—"]);
      rlRaw.push([Charts.COND_LABEL[c], lv, x.n, x.mean, x.sd, x.median, x.levels.低, x.levels.中, x.levels.高]);
    }));
    const rlTable = table(["条件", "ユーザの推定理解度", "応答の数", "応答の難しさ 平均 ± SD（0〜3）", "応答の難しさ 低 / 中 / 高"], rlRows, rlRaw,
      ["条件", "ユーザの推定理解度", "応答の数", "平均", "SD", "中央値", "応答 低", "応答 中", "応答 高"]);
    const mmTable = table(["条件", "ずれ（絶対値）平均 ± SD", "ずれ（応答 − 質問）平均 ± SD", "応答の段階と推定理解度の一致"],
      ["with", "without"].map(c => { const m = TA.mismatch[c]; return [Charts.COND_LABEL[c], ms(m.abs), ms(m.signed),
        m.level_agree.n ? `${m.level_agree.agree} / ${m.level_agree.n}（${m.level_agree.rate}%）` : "—"]; }),
      ["with", "without"].map(c => { const m = TA.mismatch[c]; return [Charts.COND_LABEL[c], m.abs.n, m.abs.mean, m.abs.sd, m.signed.mean, m.signed.sd,
        m.level_agree.agree, m.level_agree.n, m.level_agree.rate]; }),
      ["条件", "応答の数", "ずれ（絶対値）平均", "SD", "ずれ（応答−質問）平均", "SD", "段階が一致", "比べた応答", "一致率(%)"]);

    // テストの難易度別正答率
    const TEST_LABEL = { all: "テスト1・2の合計", test1: "テスト1", test2: "テスト2" };
    const testRows = a.test_difficulty.filter(t => t.test === testChoice);
    const testTitle = `難易度別の完全正答率（${TEST_LABEL[testChoice]}）`;
    const testCard = chartCard(testTitle, Charts.columns(testRows, testTitle), `analysis_test_${testChoice}`,
      table(["難易度", "推定あり 正答/問題数", "推定あり 正答率", "推定なし 正答/問題数", "推定なし 正答率"],
        testRows.map(t => [t.difficulty, `${t.with.correct}/${t.with.total}`, t.with.rate == null ? "—" : `${t.with.rate}%`,
          `${t.without.correct}/${t.without.total}`, t.without.rate == null ? "—" : `${t.without.rate}%`]),
        testRows.map(t => [TEST_LABEL[testChoice], t.difficulty, t.with.correct, t.with.total, t.with.rate,
          t.without.correct, t.without.total, t.without.rate]),
        ["対象", "難易度", "推定あり 完全正答", "推定あり 問題数", "推定あり 正答率(%)", "推定なし 完全正答", "推定なし 問題数", "推定なし 正答率(%)"]),
      "完全正答 = 正解の選択肢を過不足なく選べた問題。問題数は参加者全員の延べ数。");
    const testSwitch = el("div", { class: "toolbar", style: "margin-bottom:8px" }, Object.entries(TEST_LABEL).map(([k, l]) =>
      el("button", { class: `small ${k === testChoice ? "primary" : ""}`, onclick: () => { testChoice = k; showAnalysis(ids, true); } }, l)));

    // アンケート
    const surveyTitle = "アンケート（5段階）の平均";
    const surveyCard = a.survey.length ? chartCard(surveyTitle, Charts.dumbbell(a.survey, surveyTitle), "analysis_survey",
      table(["項目", "推定あり 平均 ± SD（人数）", "推定なし 平均 ± SD（人数）", "推定あり 分布 1〜5", "推定なし 分布 1〜5"],
        a.survey.map(s => [s.text, `${ms(s.with)}（${s.with.n}）`, `${ms(s.without)}（${s.without.n}）`, s.with.dist.join(" / "), s.without.dist.join(" / ")]),
        a.survey.flatMap(s => ["with", "without"].map(c => [s.id, s.text, Charts.COND_LABEL[c], s[c].n, s[c].mean, s[c].sd, s[c].median, ...s[c].dist])),
        ["項目ID", "項目", "条件", "人数", "平均", "標準偏差", "中央値", "回答1の人数", "回答2の人数", "回答3の人数", "回答4の人数", "回答5の人数"])) : null;

    const scopeText = r.scope === "all" ? "本番参加者全員（除外中・動作確認用を除く）" : `選択した参加者 ${ids.length}人`;
    const content = el("div", {},
      el("div", { class: "viz-title" },
        el("h2", { style: "margin:0" }, "分析"),
        el("span", { class: "small muted" }, `対象: ${scopeText} ・ ${new Date(r.generated_at).toLocaleTimeString("ja-JP")} 時点 ・ ${AUTO_SEC}秒ごとに自動更新`),
        el("div", { class: "toolbar" }, el("button", { class: "small", onclick: () => showAnalysis(ids, true) }, "今すぐ更新"))),
      el("div", { class: "toolbar", style: "margin-bottom:12px" },
        el("span", { class: "small muted" }, "ダウンロード:"),
        el("button", { class: "small", onclick: () => saveAllPng() }, "すべての図（PNG）"),
        el("button", { class: "small", onclick: () => Charts.downloadCsv(summaryCsv.head, summaryCsv.rows, "analysis_summary") }, "集計表（CSV）"),
        el("a", { href: `/api/admin/export/all.zip${ids.length ? `?ids=${ids.join(",")}` : ""}` },
          el("button", { class: "small" }, "全データ（CSV一式・ZIP）"))),
      notes.length ? el("div", { class: "banner" }, notes.join(" ／ ")) : "",
      kpis,
      el("h3", { class: "viz-section" }, "主要な指標（条件別）"),
      el("p", { class: "small muted" }, "記述統計のみ。効果量 d は（あり − なし）÷ プールした標準偏差で、各条件2人以上のときに表示。検定は CSV を出力して行ってください。"),
      el("div", { class: "card" },
        el("div", { class: "viz-head" }, el("h3", { style: "margin:0" }, "集計表"),
          el("button", { class: "small", onclick: () => Charts.downloadCsv(summaryCsv.head, summaryCsv.rows, "analysis_summary") }, "CSV")),
        summaryTable),
      el("div", { class: "viz-grid" }, strips),
      el("h3", { class: "viz-section" }, "理解度の水位（推定あり・なしの比較）"),
      el("div", { class: "card" },
        el("p", { class: "small muted", style: "margin-top:0" },
          "推定は両条件で同じ方法で行っています。推定なし条件の値は記録のみで、応答には反映していません。",
          "各発話の推定の過程は、参加者の比較画面の「推定の過程」から確認できます。"),
        estimatePanel(ids, () => showAnalysis(ids, true)),
        el("div", { class: "viz-head" }, el("h3", { style: "margin:0" }, "条件・段階ごと"), csvBtnA(levelTable, "comprehension_levels")), levelTable,
        el("div", { class: "viz-head", style: "margin-top:12px" }, el("h3", { style: "margin:0" }, "参加者ごと"), csvBtnA(levelPartTable, "comprehension_levels_participants")),
        levelPartTable),
      el("h3", { class: "viz-section" }, "再質問と応答の難しさ（対話の分析）"),
      el("div", { class: "card" },
        el("p", { class: "small muted", style: "margin-top:0" },
          "再質問 = 「用語の聞き返し」と「言い換え・説明の依頼」。発話の種類は LLM で自動分類し、参加者の詳細画面で手動で直せます（手動の値を優先）。",
          "応答の難しさ = ユーザの理解度推定と同じ計算（文章難易度・専門語彙難易度）を応答文に当てはめ、0.6 × 文章 + 0.4 × 専門語彙（0〜1 低・1〜2 中・2〜3 高）。"),
        analysisPanel(ids, () => showAnalysis(ids, true)),
        el("div", { class: "viz-head" }, el("h3", { style: "margin:0" }, "再質問（条件・段階ごと）"), csvBtnA(reqTable, "requestions")), reqTable,
        el("div", { class: "viz-head", style: "margin-top:12px" }, el("h3", { style: "margin:0" }, "参加者ごと"), csvBtnA(reqPartTable, "requestions_participants")), reqPartTable,
        el("div", { class: "viz-head", style: "margin-top:12px" }, el("h3", { style: "margin:0" }, "ユーザの推定理解度ごとの応答の難しさ（操作の確認）"), csvBtnA(rlTable, "response_difficulty_by_level")),
        el("p", { class: "small muted", style: "margin:4px 0 0" }, "推定ありでは、推定理解度が低いほど応答が易しくなっているはず。推定なしでは差がないはず。"), rlTable,
        el("div", { class: "viz-head", style: "margin-top:12px" }, el("h3", { style: "margin:0" }, "応答とユーザのずれ"), csvBtnA(mmTable, "response_mismatch")),
        el("p", { class: "small muted", style: "margin:4px 0 0" }, "ずれ = 応答の難しさ − ユーザの質問の難しさ（同じ尺度）。正なら応答の方が難しい。"), mmTable),
      el("h3", { class: "viz-section" }, "理解度推移"),
      el("div", { class: "viz-grid wide" }, comp),
      el("h3", { class: "viz-section" }, "テスト"),
      testSwitch, testCard,
      surveyCard ? el("h3", { class: "viz-section" }, "アンケート") : null, surveyCard);
    // 自動更新しても、開いていた「表で見る」とスクロール位置は保つ
    const opened = keepScroll ? [...view.querySelectorAll("details")].map(d => d.open) : [];
    view.replaceChildren(content);
    view.querySelectorAll("details").forEach((d, i) => { if (opened[i]) d.open = true; });
    if (keepScroll) main.scrollTop = scroll;
    autoTimer = setInterval(() => showAnalysis(ids, true), AUTO_SEC * 1000);
  }

  // ---------- 推定を記録していない過去の発話を後から推定（記録のみ） ----------
  let estPanel = null, estTimer = null, estIds = [], estWasRunning = false, estAfter = null;
  function estimatePanel(ids, after) {
    estIds = ids; estAfter = after;
    estPanel = el("div", { class: "toolbar", style: "margin:6px 0" }, el("span", { class: "small muted" }, "確認中…"));
    updateEstimate();
    return estPanel;
  }
  async function updateEstimate() {
    clearTimeout(estTimer);
    const panel = estPanel;
    if (!panel || !panel.isConnected) return;
    let s;
    try { s = await api(`/api/admin/estimate/status?ids=${estIds.join(",")}`); }
    catch (e) { panel.replaceChildren(el("span", { class: "small", style: "color:var(--danger)" }, e.message)); return; }
    const run = async () => {
      if (!confirm(`推定を記録していない発話 ${s.pending} 件を、今の推定方法で推定して記録します（応答には関係しません）。\n1件あたり10秒前後かかり、参加者の応答と同じサーバーを使います。開始しますか？`)) return;
      try { await api("/api/admin/estimate/run", { ids: estIds }); } catch (e) { alert(e.message); }
      updateEstimate();
    };
    const parts = [];
    if (s.running) {
      parts.push(el("span", { class: "small" }, `推定中: ${s.done} / ${s.total} 件` + (s.errors ? `（エラー ${s.errors} 件）` : "")),
        el("button", { class: "small", onclick: async () => { await api("/api/admin/estimate/stop", {}).catch(() => {}); updateEstimate(); } }, "停止"));
    } else if (s.pending) {
      parts.push(el("button", { class: "small", onclick: run }, `未推定の発話を推定（${s.pending}件・記録のみ）`),
        el("span", { class: "small muted" }, "推定の記録を始める前の発話には理解度がありません。"));
    } else {
      parts.push(el("span", { class: "small muted" }, "すべての発話に推定の記録があります。"));
    }
    if (!s.running && s.finished_at) parts.push(el("span", { class: "small muted" },
      `前回: ${s.done} / ${s.total} 件` + (s.errors ? `、エラー ${s.errors} 件（${s.last_error || ""}）` : "")));
    panel.replaceChildren(...parts);
    if (s.running) { estWasRunning = true; estTimer = setTimeout(updateEstimate, 3000); }
    else if (estWasRunning) { estWasRunning = false; if (estAfter) estAfter(); }
  }

  // ---------- 対話の分析（発話の種類・応答の難しさ）の実行ボタン ----------
  let anPanel = null, anTimer = null, anIds = [], anWasRunning = false, anAfter = null;
  function analysisPanel(ids, after) {
    anIds = ids; anAfter = after;
    anPanel = el("div", { class: "toolbar", style: "margin:6px 0" }, el("span", { class: "small muted" }, "確認中…"));
    updateAnalysis();
    return anPanel;
  }
  async function updateAnalysis() {
    clearTimeout(anTimer);
    const panel = anPanel;
    if (!panel || !panel.isConnected) return;
    let s;
    try { s = await api(`/api/admin/analysis/status?ids=${anIds.join(",")}`); }
    catch (e) { panel.replaceChildren(el("span", { class: "small", style: "color:var(--danger)" }, e.message)); return; }
    const run = async () => {
      if (!confirm(`まだ分析していない発話 ${s.pending} 件について、発話の種類の分類と応答の難しさの計算を行います（応答には関係しません）。\n1件あたり10〜20秒かかり、参加者の応答と同じサーバーを使うので、実験中は実行しないでください。開始しますか？`)) return;
      try { await api("/api/admin/analysis/run", { ids: anIds }); } catch (e) { alert(e.message); }
      updateAnalysis();
    };
    const parts = [];
    if (s.running) {
      parts.push(el("span", { class: "small" }, `分析中: ${s.done} / ${s.total} 件` + (s.errors ? `（エラー ${s.errors} 件）` : "")),
        el("button", { class: "small", onclick: async () => { await api("/api/admin/analysis/stop", {}).catch(() => {}); updateAnalysis(); } }, "停止"));
    } else if (s.pending) {
      parts.push(el("button", { class: "small", onclick: run }, `未分析の発話を分析（${s.pending}件）`));
    } else {
      parts.push(el("span", { class: "small muted" }, "すべての発話を分析済みです。"));
    }
    if (!s.running && s.finished_at) parts.push(el("span", { class: "small muted" },
      `前回: ${s.done} / ${s.total} 件` + (s.errors ? `、エラー ${s.errors} 件（${s.last_error || ""}）` : "")));
    panel.replaceChildren(...parts);
    if (s.running) { anWasRunning = true; anTimer = setTimeout(updateAnalysis, 3000); }
    else if (anWasRunning) { anWasRunning = false; if (anAfter) anAfter(); }
  }

  // ---------- RAGChecker による評価（実行ボタンと進み具合） ----------
  const RC_LABEL = { faithfulness: "Faithfulness", hallucination: "Hallucination", precision: "Precision", recall: "Recall",
                     f1: "F1", claim_recall: "Claim Recall", context_precision: "Context Precision" };
  const RC_STATUS = { ok: "評価済み", no_reference: "正解なし", error: "エラー" };
  let rcPanel = null, rcTimer = null, rcIds = [], rcWasRunning = false;
  function ragcheckPanel(ids) {
    rcIds = ids;
    rcPanel = el("div", { class: "toolbar", style: "margin:8px 0" }, el("span", { class: "small muted" }, "状況を確認中…"));
    updateRagcheck();
    return rcPanel;
  }
  async function updateRagcheck() {
    clearTimeout(rcTimer);
    const panel = rcPanel;
    if (!panel || !panel.isConnected) return;
    let s;
    try { s = await api(`/api/admin/ragcheck/status?ids=${rcIds.join(",")}`); }
    catch (e) { panel.replaceChildren(el("span", { class: "small", style: "color:var(--danger)" }, e.message)); return; }
    const run = async () => {
      if (!confirm(`未評価の応答 ${s.pending} 件を RAGChecker で評価します。\n1件あたり数十秒〜数分かかり、参加者の応答と同じ LLM サーバーを使います。\n実験の合間か終了後に実行してください。開始しますか？`)) return;
      try { await api("/api/admin/ragcheck/run", { ids: rcIds }); } catch (e) { alert(e.message); }
      updateRagcheck();
    };
    const stop = async () => { try { await api("/api/admin/ragcheck/stop", {}); } catch (e) { alert(e.message); } updateRagcheck(); };
    const parts = [];
    if (s.running) {
      parts.push(el("span", { class: "small" }, `評価中: ${s.done} / ${s.total} 件` + (s.errors ? `（エラー ${s.errors} 件）` : "")),
                 el("button", { class: "small", onclick: stop }, "停止（評価中の1件が終わってから止まります）"));
    } else {
      parts.push(el("button", { class: "small", onclick: run, disabled: !s.pending }, `RAGChecker で評価（未評価 ${s.pending} 件）`));
      if (s.finished_at) parts.push(el("span", { class: "small muted" },
        `前回: ${new Date(s.finished_at).toLocaleTimeString("ja-JP")} に${s.stopped ? "停止" : "終了"}（${s.done} / ${s.total} 件` +
        (s.errors ? `、エラー ${s.errors} 件：${s.last_error || ""}` : "") + "）"));
    }
    panel.replaceChildren(...parts);
    if (s.running) { rcWasRunning = true; rcTimer = setTimeout(updateRagcheck, 3000); }
    else if (rcWasRunning) { rcWasRunning = false; showRag(rcIds, true); }  // 終わったら表を更新する
  }

  // ---------- RAG（検索）の評価 ----------
  async function showRag(ids, keepScroll = false) {
    stopAuto();
    activeId = null;
    if (!keepScroll) refresh();
    let r;
    try { r = await api(`/api/admin/rag?ids=${ids.join(",")}`); }
    catch (e) { view.replaceChildren(el("p", {}, e.message)); return; }
    const g = r.rag, main = view.parentElement, scroll = main.scrollTop;
    const pct = v => v == null ? "—" : `${v}%`;
    const C2 = ["with", "without"];

    const notes = [];
    if (r.excluded.length) notes.push(`除外中のため集計に入れていない参加者: ${r.excluded.join(", ")}`);
    if (r.test_participants.length) notes.push(`動作確認用の参加者を含みます: ${r.test_participants.join(", ")}`);

    const kpis = el("div", { class: "kpi-row" }, C2.map(c => {
      const x = g.by_condition[c];
      return el("div", { class: "kpi" },
        el("div", { class: "kpi-label" }, condKey(c)),
        el("div", { class: "kpi-value" }, pct(x.hit_rate)),
        el("div", { class: "small muted" }, `検索ヒット率（${x.hits}/${x.questions}問）・最も近い資料の類似度 平均 ${fmtN(x.top_similarity.mean)}`));
    }));

    // 条件 × 段階の集計表
    const PH = { chat1: "1回目", chat2: "2回目" };
    const sumRows = [], sumRaw = [];
    C2.forEach(c => {
      [["all", g.by_condition[c]], ["chat1", g.by_phase[`${c}_chat1`]], ["chat2", g.by_phase[`${c}_chat2`]]].forEach(([k, x]) => {
        const ph = k === "all" ? "全体" : PH[k];
        sumRows.push([Charts.COND_LABEL[c], ph, x.questions, x.hits, pct(x.hit_rate), ms(x.top_similarity),
                      fmtN(x.top_similarity.median), fmtN(x.mean_used_docs)]);
        sumRaw.push([Charts.COND_LABEL[c], ph, x.questions, x.hits, x.hit_rate, x.top_similarity.mean, x.top_similarity.sd,
                     x.top_similarity.median, x.top_similarity.min, x.top_similarity.max, x.mean_used_docs]);
      });
    });
    const sumTable = table(["条件", "段階", "質問数", "ヒット数", "ヒット率", "最も近い資料の類似度 平均 ± SD", "中央値", "応答に使った資料数（平均）"],
      sumRows, sumRaw, ["条件", "段階", "質問数", "ヒット数", "ヒット率(%)", "類似度平均", "類似度SD", "類似度中央値", "類似度最小", "類似度最大", "使用資料数平均"]);

    const histTitle = "最も近い資料との類似度の分布";
    const histCard = chartCard(histTitle, Charts.histogram(g.histogram, g.threshold, histTitle), "rag_similarity_histogram",
      table(["類似度", "推定あり（件）", "推定なし（件）"], g.histogram.map(h => [h.bin, h.with, h.without])),
      `1回の質問につき、検索で最も近かった資料の類似度を1件として数えています。しきい値 ${g.threshold} 以上の資料だけが応答の根拠に使われます。`);

    const top = g.papers.slice(0, 10);
    const paperTitle = "応答に使われた回数の多い論文（上位10件）";
    const paperCard = g.papers.length ? chartCard(paperTitle, Charts.hbars(top, paperTitle), "rag_papers",
      table(["論文", "推定あり（回）", "推定なし（回）", "合計", "平均類似度"],
        g.papers.map(p => [p.title, p.with, p.without, p.total, fmtN(p.mean_similarity)]),
        g.papers.map(p => [p.title, p.pdf_name, p.with, p.without, p.total, p.mean_similarity]),
        ["論文", "PDF", "推定あり（回）", "推定なし（回）", "合計", "平均類似度"]),
      "1回の質問で同じ論文の複数の箇所が使われた場合は1回と数えています。「表で見る」に全件があります。")
      : el("p", { class: "muted small" }, "応答に使われた論文はまだありません。");

    const partTable = table(["参加者", "条件", "質問数", "ヒット率", "類似度 平均 ± SD"],
      g.participants.map(p => [p.label, Charts.COND_LABEL[p.condition], p.questions, pct(p.hit_rate), ms(p.top_similarity)]),
      g.participants.map(p => [p.label, Charts.COND_LABEL[p.condition], p.questions, p.hits, p.hit_rate, p.top_similarity.mean, p.top_similarity.sd]),
      ["参加者", "条件", "質問数", "ヒット数", "ヒット率(%)", "類似度平均", "類似度SD"]);

    const missShown = g.misses.slice(0, 100);
    const missTable = table(["参加者", "段階", "回", "質問", "明確化した質問", "最も近い資料", "類似度"],
      missShown.map(m => [m.label, PH[m.phase], m.turn, m.question, m.clarified_query,
        m.candidates[0] ? m.candidates[0].title : "（検索結果なし）", fmtN(m.top_similarity)]),
      g.misses.map(m => [m.label, Charts.COND_LABEL[m.condition], PH[m.phase], m.turn, m.question, m.clarified_query,
        m.candidates[0] ? m.candidates[0].title : "", m.top_similarity]),
      ["参加者", "条件", "段階", "回", "質問", "明確化した質問", "最も近い資料", "類似度"]);

    const surveyBlock = g.survey.length ? el("div", { class: "card" },
      el("div", { class: "viz-head" }, el("h3", { style: "margin:0" }, `アンケート：${g.survey[0].text}`)),
      table(["条件", "人数", "平均 ± SD（1〜5）", "中央値"],
        C2.map(c => [Charts.COND_LABEL[c], g.survey[0][c].n, ms(g.survey[0][c]), fmtN(g.survey[0][c].median)]))) : null;

    // RAGChecker（値は %。Hallucination だけは低いほど良い）
    const rc = g.ragchecker, RCM = rc.metrics;
    const rcRows = [], rcRaw = [];
    C2.forEach(c => {
      [["all", rc.by_condition[c]], ["chat1", rc.by_phase[`${c}_chat1`]], ["chat2", rc.by_phase[`${c}_chat2`]]].forEach(([k, x]) => {
        const ph = k === "all" ? "全体" : PH[k];
        rcRows.push([Charts.COND_LABEL[c], ph, `${x.ok} / ${x.answers}`, x.no_reference, x.error, ...RCM.map(m => ms(x[m]))]);
        rcRaw.push([Charts.COND_LABEL[c], ph, x.answers, x.evaluated, x.ok, x.no_reference, x.error,
                    ...RCM.flatMap(m => [x[m].mean, x[m].sd, x[m].n])]);
      });
    });
    const rcTable = table(["条件", "段階", "評価済み / 応答数", "正解なし", "エラー", ...RCM.map(m => `${RC_LABEL[m]}（%）`)], rcRows, rcRaw,
      ["条件", "段階", "応答数", "評価した数", "評価済み", "正解なし", "エラー", ...RCM.flatMap(m => [`${m}_mean`, `${m}_sd`, `${m}_n`])]);
    const rcEx = g.exchanges.filter(x => x.ragcheck);
    const rcShown = rcEx.slice(0, 100);
    const pctV = v => v == null ? "—" : `${Math.round(v * 1000) / 10}`;
    const rcExTable = table(["参加者", "条件", "段階", "回", "質問", "結果", ...RCM.map(m => RC_LABEL[m])],
      rcShown.map(x => [x.label, Charts.COND_LABEL[x.condition], PH[x.phase], x.turn, x.question,
        RC_STATUS[x.ragcheck.status] || x.ragcheck.status, ...RCM.map(m => pctV(x.ragcheck.metrics[m]))]),
      rcEx.map(x => [x.label, Charts.COND_LABEL[x.condition], PH[x.phase], x.turn, x.question, x.ragcheck.status,
        ...RCM.map(m => x.ragcheck.metrics[m]), x.ragcheck.gt_answer, x.ragcheck.error]),
      ["参加者", "条件", "段階", "回", "質問", "結果", ...RCM, "参照回答", "エラー"]);
    const rcDetails = rcShown.filter(x => x.ragcheck.status !== "error").map(x => el("details", {},
      el("summary", { class: "small" }, `${x.label} ${PH[x.phase]} ${x.turn}回目：${x.question}`),
      el("pre", { class: "json" }, JSON.stringify({
        参照回答: x.ragcheck.gt_answer, 参照した論文: (x.ragcheck.gt_papers || []).map(p => p.title),
        応答: x.answer, 応答の主張: x.ragcheck.details.response_claims, 参照回答の主張: x.ragcheck.details.gt_answer_claims,
        評価に使った資料: x.ragcheck.context_source === "re_searched" ? "検索し直して再現" : "記録したチャンク",
        その他の指標: x.ragcheck.extra_metrics, 評価: x.ragcheck.evaluator }, null, 2))));

    const csvBtn = (t, name) => el("button", { class: "small", onclick: () => Charts.downloadCsv(t._csv.head, t._csv.rows, name) }, "CSV");
    const scopeText = r.scope === "all" ? "本番参加者全員（除外中・動作確認用を除く）" : `選択した参加者 ${ids.length}人`;
    const q = ids.length ? `?ids=${ids.join(",")}` : "";
    const content = el("div", {},
      el("div", { class: "viz-title" },
        el("h2", { style: "margin:0" }, "RAG 評価（検索）"),
        el("span", { class: "small muted" }, `対象: ${scopeText} ・ ${new Date(r.generated_at).toLocaleTimeString("ja-JP")} 時点 ・ ${AUTO_SEC}秒ごとに自動更新`),
        el("div", { class: "toolbar" }, el("button", { class: "small", onclick: () => showRag(ids, true) }, "今すぐ更新"))),
      el("div", { class: "toolbar", style: "margin-bottom:12px" },
        el("span", { class: "small muted" }, "ダウンロード:"),
        el("button", { class: "small", onclick: () => saveAllPng() }, "すべての図（PNG）"),
        el("a", { href: `/api/admin/export/rag.csv${q}` }, el("button", { class: "small" }, "検索結果の全記録（CSV）"))),
      notes.length ? el("div", { class: "banner" }, notes.join(" ／ ")) : "",
      el("p", { class: "small muted" }, `検索ヒット = 類似度がしきい値（${g.threshold}）以上の資料が1件以上見つかり、応答の根拠に使われた質問。`,
        "ヒットしなかった質問には、資料なしで応答しています。記録された検索結果からの集計で、回答内容の正しさ（根拠との一致）までは評価していません。"),
      kpis,
      el("h3", { class: "viz-section" }, "RAGChecker による評価"),
      el("div", { class: "card" },
        el("p", { class: "small muted", style: "margin-top:0" },
          "応答ごとに、関連する論文（上位3本）の全文から LLM で参照回答（擬似正解）を作り、RAGChecker で応答・検索した資料と比べます。",
          "値は % で、Hallucination だけは低いほど良い指標です。論文に答えがない質問（あいさつなど）は「正解なし」として集計に入れません。",
          "評価は自動では行われません。実験の合間か終了後に下のボタンで実行してください。"),
        ragcheckPanel(ids),
        el("div", { class: "viz-head" }, el("h3", { style: "margin:0" }, "条件・段階ごとの平均 ± SD"),
          el("div", { class: "toolbar" }, csvBtn(rcTable, "ragchecker_summary"),
            el("a", { href: `/api/admin/export/ragchecker.csv${q}` }, el("button", { class: "small" }, "全記録（CSV）")))),
        rcTable,
        el("div", { class: "viz-head", style: "margin-top:12px" },
          el("h3", { style: "margin:0" }, `応答ごとの評価（${rcEx.length}件）`),
          el("div", { class: "toolbar" },
            el("span", { class: "small muted" }, rcEx.length > 100 ? "画面には先頭100件（CSV には全件）" : ""),
            csvBtn(rcExTable, "ragchecker_answers"))),
        rcEx.length ? rcExTable : el("p", { class: "muted small" }, "まだ評価していません"),
        rcDetails.length ? el("div", { style: "margin-top:8px" }, el("div", { class: "small muted" }, "参照回答と主張の内訳"), rcDetails) : null),
      el("h3", { class: "viz-section" }, "集計"),
      el("div", { class: "card" }, el("div", { class: "viz-head" }, el("h3", { style: "margin:0" }, "条件・段階ごとの検索結果"), csvBtn(sumTable, "rag_summary")), sumTable),
      histCard,
      el("h3", { class: "viz-section" }, "使われた論文"),
      paperCard,
      surveyBlock ? el("h3", { class: "viz-section" }, "参加者の評価") : null, surveyBlock,
      el("h3", { class: "viz-section" }, "参加者ごと"),
      el("div", { class: "card" }, el("div", { class: "viz-head" }, el("h3", { style: "margin:0" }, "参加者ごとの検索結果"), csvBtn(partTable, "rag_participants")), partTable),
      el("h3", { class: "viz-section" }, `ヒットしなかった質問（${g.misses.length}件）`),
      el("div", { class: "card" },
        el("div", { class: "viz-head" },
          el("span", { class: "small muted" }, g.misses.length > 100 ? "画面には先頭100件を表示（CSV には全件）" : "RAG が答えられなかった質問。資料の不足や質問の傾向の確認に使えます。"),
          csvBtn(missTable, "rag_misses")),
        g.misses.length ? missTable : el("p", { class: "muted small" }, "ありません")));
    const opened = keepScroll ? [...view.querySelectorAll("details")].map(d => d.open) : [];
    view.replaceChildren(content);
    view.querySelectorAll("details").forEach((d, i) => { if (opened[i]) d.open = true; });
    if (keepScroll) main.scrollTop = scroll;
    autoTimer = setInterval(() => showRag(ids, true), AUTO_SEC * 1000);
  }

  // 画面に描いた図を順番に PNG で保存する（ブラウザが複数ファイルの保存を確認することがある）
  function saveAllPng() {
    // 画面に表示中の図だけを対象にする（描画が重なっても二重に保存しない）
    [...view.querySelectorAll(".viz-card[data-file]")].forEach((card, i) => {
      const svgEl = card.querySelector(".viz-body svg");
      if (svgEl) setTimeout(() => Charts.downloadPng(svgEl, card.dataset.file), i * 500);
    });
  }

  const EXPORTS = [["metrics", "指標"], ["exchanges", "対話ログ"], ["tests", "テスト回答"], ["survey", "アンケート回答"],
                   ["phases", "段階の時刻"], ["events", "操作ログ"], ["rag", "RAG 検索結果"], ["ragchecker", "RAGChecker 評価"],
                   ["estimation", "推定の過程"], ["turn_analysis", "対話の分析"]];
  function exportButtons(ids) {
    const q = `?ids=${ids.join(",")}`;
    return el("div", { class: "toolbar", style: "margin-bottom:12px" },
      el("span", { class: "small muted" }, "CSV 出力:"),
      EXPORTS.map(([k, l]) => el("a", { href: `/api/admin/export/${k}.csv${q}` }, el("button", { class: "small" }, l))),
      el("a", { href: `/api/admin/export/all.zip${q}` }, el("button", { class: "small" }, "まとめて（ZIP）")));
  }

  document.getElementById("modal").addEventListener("click", e => { if (e.target.id === "modal") closeModal(); });
  // URL の #p=ID で参加者の比較画面を直接開く（再読み込みしても同じ画面に戻れる）
  const openFromHash = () => {
    const m = location.hash.match(/^#p=(\d+)$/);
    if (m) showDetail(Number(m[1]));
  };
  window.addEventListener("hashchange", openFromHash);
  refresh().then(openFromHash);
  // 実験中の進行状況を一覧に反映する（表示中の画面は自動更新しない）
  setInterval(refresh, 10000);
})();
