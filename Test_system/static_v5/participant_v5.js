// 参加者画面（ChatGPT 風）：サーバーの段階（phase）に合わせてメイン領域を切り替える
// ▶️ participant_v5.js（2026-11-18）：static_v4/participant_v4.js のコピー。app_v5.py（templates_v5/participant.html）が使う
//   1. 段階：chat1 → survey1（1回目のアンケート）→ test1 → chat2 → test2 → survey
//   2. チャット画面に課題（答えを見つける3つの問い。/state の task）を出す。ヘッダーの「3つの問い」でいつでも見られる
//   3. 回答ごとに「分かった／分からなかった」のボタン（/feedback。記録だけで、回答には影響しない）
//   4. テストは正解1つ（state.single_answer のときラジオボタン）
//   5. 説明文：テストは画面の3つの問いから出ること、テストの問題や答えをシステムに聞かないこと
//   待ち時間・制限時間・時間の記録は v4 と同じ
// ▶️ participant_v4.js（2026-11-18）：static_v3/participant_v3.js のコピー。app_v4.py（templates_v4/participant.html）が使う
//   直したのは残り時間・経過時間の表示だけ（制限時間・待ち時間・流れ・記録は v3 と同じ）
//   - v3 は performance.now() で数えていたため、スマホのスリープ・別のアプリ・別のタブのあいだ時計が止まり、
//     画面の残り時間がサーバー（終了の判定に使う実際の時刻）より多く表示されていた
//   - v4 は Date.now()（実際の時刻）で数え、画面に戻ったとき（visibilitychange・pageshow・focus・online）と
//     表示中は 30 秒ごとに /state の経過時間で合わせ直す。離れているあいだに時間が来ていたら、戻った時点ですぐ終了の案内を出す
//   - 画面を切り替えたら、チャット画面で付けたイベントを外す（v3 では残っていた）
// ▶️ participant_v3.js（2026-11-17）：static_v2/participant_v2.js のコピーに、質問ごとの時間の記録を足したもの。app_v3.py（templates_v3/participant.html）が使う
//   足したのは記録だけで、画面・待ち時間・流れは participant_v2.js と同じ。記録は質問と一緒に送り（/chat の timing）、回答が表示されたら /timing_shown で送る
//   - 読む・考える時間 = 回答が表示されて（1問目はチャット画面が出て）から、入力を始めるまで
//   - 入力時間 = 入力を始めてから送信まで。そのうち 5 秒以上手が止まった時間の合計を「入力中の止まり」として分ける
//   - 別の画面にいた時間 = ページが隠れていた（別のタブ・アプリ）時間。回答の表示から送信までの合計
//   - 待ちながら入力 = 前の回答を待っているあいだに次の質問を書き始めた
// ▼ 以下、元のファイルの説明
// ▶️ participant_v2.js（2026-11-12）：static/participant.js のコピー。app_v2.py（templates_v2/participant.html）が使う。static/participant.js は変更しない
//   変更点：質問のしかたに「質問の目標」（研究の背景と目的・方法と考え方・結果を人に説明できるようになる）を書いた。
//           2回目の質問の終わり方を「十分だと思ったら」→「目標を説明できると思ったら」にした（やり取りの量を、目標に届くまでの量として比べられるように）。
//           チャット画面の最初の案内にも目標を出す。回答を待つ時間の目安を今の実測（30秒〜1分）に合わせた
(() => {
  const TOKEN = window.EXP_TOKEN;
  const API = TOKEN ? `/api/p/${encodeURIComponent(TOKEN)}` : null;
  const STEP_LABELS = {
    intro: "はじめに", guide: "質問のしかた", chat1: "質問（1回目）", test1: "テスト（1回目）",
    chat2: "質問（2回目）", test2: "テスト（2回目）", survey: "アンケート", survey1: "アンケート（1回目）", done: "終了",
  };
  const FLOW = ["chat1", "survey1", "test1", "chat2", "test2", "survey"];
  const SESSIONS_KEY = "exp-sessions";
  const $ = id => document.getElementById(id);
  const body = $("body"), composerWrap = $("composer-wrap"), headRight = $("head-right");
  let state = null;
  let timerId = null;
  let screenCleanup = [];  // v4：画面を切り替えるときに外すイベント・タイマー
  let sending = false;

  // ---------- 共通 ----------
  function el(tag, attrs = {}, ...children) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") e.className = v;
      else if (k === "html") e.innerHTML = v;  // 固定の SVG アイコンにのみ使用
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) if (c != null) e.append(c instanceof Node ? c : String(c));
    return e;
  }

  async function request(url, payload) {
    const res = await fetch(url, payload === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    let data = {};
    try { data = await res.json(); } catch (_) { /* 応答が JSON でない */ }
    if (!res.ok) throw Object.assign(new Error(data.error || `通信エラー (${res.status})`), { status: res.status });
    return data;
  }
  const api = (path, payload) => request(API + path, payload);

  function showModal(message, buttons, node = null) {  // v5：node（課題カードなど）も出せる
    const back = $("modal");
    $("modal-body").replaceChildren(...(message ? [el("p", {}, message)] : []), ...(node ? [node] : []),
      el("div", { class: "acts" }, buttons.map(b => el("button", {
        class: `cg-btn ${b.primary ? "primary" : ""}`,
        onclick: () => { back.classList.add("hidden"); b.action && b.action(); },
      }, b.label))));
    back.classList.remove("hidden");
  }
  const alertModal = (msg, then) => showModal(msg, [{ label: "OK", primary: true, action: then }]);
  const confirmModal = (msg, ok) => showModal(msg, [{ label: "キャンセル" }, { label: "OK", primary: true, action: ok }]);

  // 端末内の保存（使えない環境でも動作する）
  function store(key, value) {
    try {
      if (value === undefined) return JSON.parse(localStorage.getItem(key) || "null");
      if (value === null) localStorage.removeItem(key);
      else localStorage.setItem(key, JSON.stringify(value));
    } catch (_) { /* 保存不可 */ }
    return null;
  }
  const draftKey = phase => `exp-draft:${TOKEN}:${phase}`;

  function fmt(sec) {
    sec = Math.max(0, Math.floor(sec));
    return `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(sec % 60).padStart(2, "0")}`;
  }

  // ---------- サイドバー（この端末で作ったチャットの一覧） ----------
  function localSessions() { return store(SESSIONS_KEY) || []; }

  // サーバーで削除されたチャットを、この端末の一覧と入力途中の下書きから消す
  function forgetSessions(tokens) {
    if (!tokens.length) return;
    const gone = new Set(tokens);
    store(SESSIONS_KEY, localSessions().filter(s => !gone.has(s.token)));
    try {
      for (let i = localStorage.length - 1; i >= 0; i--) {
        const k = localStorage.key(i);
        if (k && k.startsWith("exp-draft:") && gone.has(k.split(":")[1])) localStorage.removeItem(k);
      }
    } catch (_) { /* 保存不可 */ }
  }

  function rememberSession(token, code) {
    const list = localSessions().filter(s => s.token !== token);
    list.unshift({ token, code });
    store(SESSIONS_KEY, list.slice(0, 50));
  }

  async function renderSessions() {
    let list = localSessions();
    if (TOKEN && !list.some(s => s.token === TOKEN)) list = [{ token: TOKEN, code: "" }, ...list];
    let info = null;  // null = サーバーで確認できなかった
    if (list.length) {
      try {
        const r = await request("/api/sessions", { tokens: list.map(s => s.token) });
        info = Object.fromEntries(r.sessions.map(s => [s.token, s]));
      } catch (_) { /* 通信できないときは、保存してある一覧をそのまま出す */ }
    }
    if (info) {
      forgetSessions(list.filter(s => !info[s.token]).map(s => s.token));
      list = list.filter(s => info[s.token]);
    }
    $("sessions").replaceChildren(...list.map(s => sessionItem(s, (info && info[s.token]) || {})));
  }

  const EDIT_ICON = '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>';
  const chatName = (name, code) => name || `チャット ${code}`;

  // チャット一覧の1項目。鉛筆ボタン（またはダブルクリック）で名前を変更できる
  function sessionItem(s, i) {
    const code = i.code || s.code;
    let name = i.display_name || "";
    const label = el("span", { class: "name" }, chatName(name, code));
    const link = el("a", { href: `/c/${encodeURIComponent(s.token)}`, class: s.token === TOKEN ? "active" : "" },
      label, el("span", { class: "sub" }, i.phase ? STEP_LABELS[i.phase] : ""));
    const editBtn = el("button", { class: "cg-item-edit", title: "名前を変更", "aria-label": "名前を変更", html: EDIT_ICON });
    const li = el("li", { class: "cg-item" }, link, editBtn);

    function startEdit(e) {
      e.preventDefault();
      e.stopPropagation();
      const input = el("input", { class: "cg-rename", type: "text", maxlength: 50, value: name, placeholder: `チャット ${code}` });
      let done = false;
      const finish = async save => {
        if (done) return;
        done = true;
        const next = input.value.trim();
        input.replaceWith(label);
        if (!save || next === name) return;
        try {
          const r = await request(`/api/p/${encodeURIComponent(s.token)}/rename`, { name: next });
          name = r.display_name;
          label.textContent = chatName(name, code);
          if (s.token === TOKEN && state) { state.display_name = name; renderHeader(); }
        } catch (err) {
          alertModal(`名前を変更できませんでした：${err.message}`);
        }
      };
      input.addEventListener("keydown", ev => {
        if (ev.isComposing || ev.keyCode === 229) return;  // 日本語の変換確定では確定しない
        if (ev.key === "Enter") { ev.preventDefault(); finish(true); }
        if (ev.key === "Escape") { ev.preventDefault(); finish(false); }
      });
      input.addEventListener("blur", () => finish(true));
      input.addEventListener("click", ev => { ev.preventDefault(); ev.stopPropagation(); });
      label.replaceWith(input);
      input.focus();
      input.select();
    }
    editBtn.addEventListener("click", startEdit);
    link.addEventListener("dblclick", startEdit);
    return li;
  }

  $("btn-new").addEventListener("click", async e => {
    e.currentTarget.disabled = true;
    try {
      const r = await request("/api/new", {});
      rememberSession(r.token, r.code);
      location.href = `/c/${encodeURIComponent(r.token)}`;
    } catch (err) {
      alertModal(err.message);
      e.currentTarget.disabled = false;
    }
  });
  $("btn-menu").addEventListener("click", () => $("cg").classList.toggle("menu-open"));
  $("overlay").addEventListener("click", () => $("cg").classList.remove("menu-open"));
  body.addEventListener("scroll", () => $("header").classList.toggle("scrolled", body.scrollTop > 0));

  // ---------- ヘッダー ----------
  function renderHeader() {
    $("title").textContent = state ? chatName(state.display_name, state.code) : "";
    const steps = $("steps");
    if (!state || state.phase === "intro" || state.phase === "guide") { steps.replaceChildren(); return; }
    const idx = FLOW.indexOf(state.phase);
    const parts = [];
    FLOW.forEach((p, i) => {
      if (i) parts.push(el("i", {}, "›"));
      const cls = state.phase === "done" || i < idx ? "done" : i === idx ? "current" : "";
      parts.push(el("span", { class: cls }, STEP_LABELS[p]));
    });
    steps.replaceChildren(...parts);
  }

  function clearScreenHooks() {
    clearInterval(timerId);
    screenCleanup.splice(0).forEach(f => { try { f(); } catch (_) { /* 何もしない */ } });
  }
  function setScreen(content, { composer = null, right = [] } = {}) {
    clearScreenHooks();
    body.replaceChildren(content);
    body.scrollTop = 0;
    headRight.replaceChildren(...right.filter(Boolean));
    composerWrap.replaceChildren(...(composer ? [composer] : []));
    composerWrap.classList.toggle("hidden", !composer);
  }

  async function load() {
    clearScreenHooks();
    if (!TOKEN) { renderEmpty(); return; }
    try {
      state = await api("/state");
    } catch (e) {
      if (e.status === 404) { renderMissing(TOKEN); return; }  // 表示中に管理者がこのチャットを削除した
      setScreen(el("div", { class: "cg-empty" }, el("p", {}, `読み込みに失敗しました：${e.message}`),
        el("button", { class: "cg-btn", onclick: load }, "再読み込み")));
      return;
    }
    rememberSession(TOKEN, state.code);
    $("pen-line").style.display = state.marker === "a" ? "" : "none";
    renderHeader();
    renderSessions();
    ({ intro: renderIntro, guide: renderGuide, chat1: renderChat, chat2: renderChat, test1: renderTest, test2: renderTest,
       survey: renderSurvey, survey1: renderSurvey, done: renderDone })[state.phase]();
  }

  // ---------- 空の状態 ----------
  // 削除されたチャット：この端末の一覧から消し、案内を出す
  function renderMissing(token) {
    clearInterval(timerId);
    forgetSessions([token]);
    state = null;
    renderHeader();
    renderSessions();
    setScreen(el("div", { class: "cg-empty" },
      el("h1", {}, "このチャットは見つかりません"),
      el("p", { class: "cg-count" }, "削除されたか、URL が正しくない可能性があります。"),
      window.EXP_ALLOW_NEW ? el("button", { class: "cg-btn primary", onclick: () => $("btn-new").click() }, "新規チャット") : null),
      { right: [] });
  }

  function renderEmpty() {
    renderHeader();
    renderSessions();
    setScreen(el("div", { class: "cg-empty" },
      el("h1", {}, "「新規チャット」から始めてください"),
      window.EXP_ALLOW_NEW
        ? el("button", { class: "cg-btn primary", onclick: () => $("btn-new").click() }, "新規チャット")
        : el("p", { class: "cg-count" }, "実験者から受け取った URL を開いてください。")));
  }

  // ---------- はじめに（新規チャット直後の画面） ----------
  // config.json の chat1_time_limit_sec を「10分」のような文にする
  function chat1LimitText() {
    const sec = state.chat1_time_limit_sec;
    return sec == null ? "時間制限なし" : sec % 60 === 0 ? `${sec / 60}分` : `${Math.floor(sec / 60)}分${sec % 60}秒`;
  }

  function renderIntro() {
    const limitText = chat1LimitText();
    const start = el("button", { class: "cg-btn primary", onclick: async () => {
      start.disabled = true;
      try { await api("/start", {}); } catch (err) { alertModal(err.message); }
      load();
    } }, "開始");
    setScreen(el("div", { class: "cg-empty" }, el("div", { class: "cg-intro" },
      el("h1", {}, "はじめに"),
      el("p", {}, "これから次の順番で進みます。"),
      el("ol", {},
        el("li", {}, `研究A についてシステムに質問する（${limitText}）`),
        el("li", {}, "短いアンケート（1〜2分）"),
        el("li", {}, `研究A のテスト（${state.test_count}問）`),
        el("li", {}, "研究B についてシステムに質問する（時間制限なし。3つの問いの答えを説明できると思ったら「質問を終了」を押してください）"),
        el("li", {}, `研究B のテスト（${state.test_count}問）`),
        el("li", {}, "アンケート")),
      el("p", {}, "全体で30〜40分ほどかかります。"),
      el("p", { class: "cg-count" }, "「開始」を押すと、質問のしかたの説明が表示されます。"),
      start)));
  }

  // ---------- 質問のしかたの説明（時間制限なし。「質問を始める」で1回目の質問時間が始まる） ----------
  // 話題の具体例や専門用語は出さない（質問の内容が参加者のあいだでそろうのと、テストの手がかりになるのを避ける）
  function renderGuide() {
    const limitText = chat1LimitText();
    const begin = el("button", { class: "cg-btn primary", onclick: async () => {
      begin.disabled = true;
      try { await api("/begin_chat", {}); } catch (err) { alertModal(err.message); }
      load();
    } }, "質問を始める");
    setScreen(el("div", { class: "cg-empty" }, el("div", { class: "cg-intro" },
      el("h1", {}, "質問のしかた"),
      el("p", {}, "このあと、交通信号の制御に関する研究について、AI のシステムに質問しながら学んでいただきます。"
        + "システムは、この分野の研究論文の内容をもとに答えます。"),
      el("h2", {}, "質問の目標"),
      el("p", {}, "質問の時間は2回あり、それぞれ1つの研究について学びます（1回目 = 研究A、2回目 = 研究B）。"
        + "質問の画面の上に、その研究について「答えを見つける3つの問い」が出ます。"
        + "研究についてまったく知らない人に、3つの問いの答えを自分の言葉で説明できるようになることが目標です。"),
      el("p", {}, "細かい数値や式を覚える必要はありません。研究の流れと考え方を、自分が納得できるまでつかんでください。"
        + "質問のあとのテストは、この3つの問いの中身から出ます。"),
      el("h2", {}, "質問の進め方"),
      el("p", {}, "3つの問いをそのまま聞いても、自分の言葉で言いかえて聞いてもかまいません。たとえば、次のような聞き方があります。"),
      el("ul", {},
        el("li", {}, "知らないことを聞く：「〜とは何ですか？」"),
        el("li", {}, "理由を聞く：「なぜ〜するのですか？」"),
        el("li", {}, "結果を聞く：「〜するとどうなりましたか？」"),
        el("li", {}, "回答に分からない言葉があれば聞き返す：「〇〇とは何ですか？」"),
        el("li", {}, "回答をさらに掘り下げる：「もう少し詳しく教えてください」「具体的にはどういうことですか？」")),
      el("p", {}, "回答の下の「分かった」「分からなかった」のどちらかを、回答ごとに押してください（あとから押し直せます）。"
        + "分からないところは、そのままにせず質問してかまいません。"),
      el("p", {}, "テストの問題や答えそのものを、システムに聞かないでください（テストが終わったあとも同じです）。"
        + "インターネットやほかの AI は使わず、このシステムだけで調べてください。"),
      el("p", {}, `1回目の質問は${limitText}で、時間になると自動で次に進みます。2回目は時間制限がありません。`
        + "3つの問いの答えを説明できると思ったら「質問を終了」を押してください。回答が出るまで30秒〜1分ほどかかります。"),
      el("p", { class: "cg-count" }, `「質問を始める」を押すと、1回目の質問時間（${limitText}）が始まります。`),
      begin)));
  }

  // ---------- チャット ----------
  const SEND_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>';

  function renderChat() {
    const limited = state.time_limit_sec != null;
    const timer = el("span", { class: "cg-timer" });
    const task = state.task;
    const taskBox = () => el("div", { class: "cg-task" },
      el("div", { class: "cg-task-title" }, task.title),
      el("div", { class: "cg-task-lead" }, "答えを見つける3つの問い"),
      el("ol", {}, task.questions.map(q => el("li", {}, q))));
    const taskBtn = task ? el("button", { class: "cg-btn", onclick: () => showModal("", [{ label: "閉じる", primary: true }], taskBox()) }, "3つの問い") : null;
    const finishBtn = limited ? null : el("button", { class: "cg-btn", onclick: onFinish }, "質問を終了");
    const msgs = el("div", { class: "cg-msgs" });
    const col = el("div", { class: "cg-col" }, msgs);
    const input = el("textarea", { rows: 1, placeholder: "質問を入力してください" });
    const sendBtn = el("button", { class: "cg-send", "aria-label": "送信", html: SEND_ICON, onclick: onSend });
    const composer = el("div", {},
      el("div", { class: "cg-composer" }, input, sendBtn),
      el("div", { class: "cg-note" }, limited
        ? "Enter で送信、Shift + Enter で改行。時間になると自動でテストに進みます。"
        : "Enter で送信、Shift + Enter で改行。目標を説明できると思ったら右上の「質問を終了」を押してください。"));
    setScreen(col, { composer, right: [taskBtn, timer, finishBtn] });
    if (task) col.prepend(taskBox());

    const scrollDown = () => { body.scrollTop = body.scrollHeight; };
    function feedbackRow(xid) {
      const btns = [["understood", "分かった"], ["not_understood", "分からなかった"]].map(([v, label]) => {
        const b = el("button", { class: "cg-fb", onclick: async () => {
          try { await api("/feedback", { xid, value: v }); btns.forEach(x => x.classList.toggle("on", x === b)); }
          catch (err) { alertModal(err.message); }
        } }, label);
        return b;
      });
      return el("div", { class: "cg-fb-row" }, btns);
    }
    function addMsg(m) {
      if (m.role === "assistant") {
        msgs.append(el("div", { class: "cg-msg assistant" }, el("div", { class: "avatar" }, "AI"),
          el("div", { class: "text" }, m.content, m.xid ? feedbackRow(m.xid) : null)));
      } else {
        msgs.append(el("div", { class: `cg-msg ${m.role}` }, m.content));
      }
      scrollDown();
    }
    if (!state.messages.length) {
      msgs.append(el("div", { class: "cg-hint" }, limited
        ? "上の3つの問いの答えを見つけるように質問してください。どの問いから始めてもかまいません。"
        : "2回目の質問です。上の3つの問いの答えを見つけるように質問してください。説明できると思ったら右上の「質問を終了」を押してください。"));
    }
    state.messages.forEach(addMsg);

    let typing = null;
    function setWaiting(on) {
      sending = on;
      sendBtn.disabled = on || timeUp;
      if (finishBtn) finishBtn.disabled = on;
      if (on && !typing) {
        typing = el("div", { class: "cg-msg assistant cg-typing" }, el("div", { class: "avatar" }, "AI"),
          el("div", { class: "text cg-dots" }, el("span"), el("span"), el("span")));
        msgs.append(typing);
      }
      if (!on && typing) { typing.remove(); typing = null; }
      scrollDown();
    }

    input.addEventListener("input", () => {
      input.style.height = "auto";
      input.style.height = `${Math.min(input.scrollHeight, 200)}px`;
    });

    // ---- 時間の記録（v3 で追加） ----
    const PAUSE_MS = 5000;
    const now = () => performance.now();
    let tm = null;
    function resetTiming(kind) {
      tm = { anchor: now(), anchorKind: kind, firstInput: null, lastInput: null, inputs: 0, deletes: 0, pastes: 0,
             pauseMs: 0, hiddenMs: 0, hiddenSince: document.hidden ? now() : null, typedDuringWait: false };
    }
    resetTiming(state.messages.length ? "resume" : "start");
    function onAnyInput(e) {
      const t = now();
      if (tm.firstInput == null) { tm.firstInput = t; if (sending) tm.typedDuringWait = true; }
      else if (t - tm.lastInput >= PAUSE_MS) tm.pauseMs += t - tm.lastInput;
      tm.lastInput = t;
      tm.inputs += 1;
      const it = e && e.inputType || "";
      if (it.startsWith("delete")) tm.deletes += 1;
      if (it === "insertFromPaste") tm.pastes += 1;
    }
    input.addEventListener("input", onAnyInput);
    input.addEventListener("compositionstart", () => { if (tm.firstInput == null) onAnyInput(null); });
    const onVis = () => {
      if (!tm) return;
      if (document.hidden) tm.hiddenSince = now();
      else if (tm.hiddenSince != null) { tm.hiddenMs += now() - tm.hiddenSince; tm.hiddenSince = null; }
    };
    document.addEventListener("visibilitychange", onVis);
    screenCleanup.push(() => document.removeEventListener("visibilitychange", onVis));
    function timingPayload(text) {
      const t = now();
      if (tm.hiddenSince != null) { tm.hiddenMs += t - tm.hiddenSince; tm.hiddenSince = document.hidden ? t : null; }
      const first = tm.firstInput == null ? t : tm.firstInput;
      const r = x => Math.round(x);
      return { v: 1, anchor_kind: tm.anchorKind, think_ms: r(Math.max(0, first - tm.anchor)),
               type_ms: r(t - first), pause_ms: r(tm.pauseMs), hidden_ms: r(tm.hiddenMs),
               typed_during_wait: tm.typedDuringWait, inputs: tm.inputs, deletes: tm.deletes, pastes: tm.pastes,
               text_len: text.length, client_sent_epoch_ms: Date.now() };
    }
    input.addEventListener("keydown", e => {
      // 日本語入力の変換確定（isComposing / keyCode 229）では送信しない
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); onSend(); }
    });

    let timeUp = false;
    async function onSend() {
      const text = input.value.trim();
      if (!text || sending || timeUp) return;
      msgs.querySelector(".cg-hint")?.remove();  // 課題カード（.cg-task）は残す
      addMsg({ role: "user", content: text });
      input.value = "";
      input.style.height = "auto";
      const timing = timingPayload(text);
      const sentAt = now();
      // 待っているあいだの入力は次の質問の記録にする
      tm = { anchor: sentAt, anchorKind: "waiting", firstInput: null, lastInput: null, inputs: 0, deletes: 0, pastes: 0,
             pauseMs: 0, hiddenMs: 0, hiddenSince: document.hidden ? sentAt : null, typedDuringWait: false };
      setWaiting(true);
      let tid = null, ok = false;
      try {
        const r = await api("/chat", { text, timing });
        tid = r.tid ?? null; ok = true;
        addMsg({ role: "assistant", content: r.response, xid: r.xid });
      } catch (err) {
        addMsg({ role: "error", content: err.message });
      }
      setWaiting(false);
      // 回答が表示された時点から「読む・考える」を数え直す（待っているあいだに書き始めていた分は残す）
      const shown = now();
      const pre = tm;
      resetTiming("answer");
      if (pre.firstInput != null) {
        Object.assign(tm, { firstInput: pre.firstInput, lastInput: pre.lastInput, inputs: pre.inputs, deletes: pre.deletes,
                            pastes: pre.pastes, pauseMs: pre.pauseMs, typedDuringWait: true });
      }
      tm.hiddenMs = 0;
      if (tid != null) {
        api("/timing_shown", { tid, ok, client_wait_ms: Math.round(shown - sentAt),
                               hidden_while_waiting_ms: Math.round(pre.hiddenMs + (pre.hiddenSince != null ? shown - pre.hiddenSince : 0)) })
          .catch(() => {});
      }
      if (timeUp) onTimeUp();
      else input.focus();
    }

    function onFinish() {
      confirmModal("質問を終了してテストに進みます。よろしいですか？（戻ることはできません）", async () => {
        try { await api("/finish_chat", {}); } catch (err) { alertModal(err.message); }
        load();
      });
    }

    // 残り時間は表示用。終了の判定はサーバー側の開始時刻で行う
    // v4：実際の時刻（Date.now）で数え、画面に戻ったときと 30 秒ごとにサーバーの経過時間で合わせ直す
    let baseElapsed = state.elapsed_sec, baseAt = Date.now();
    let syncing = false, closed = false;
    screenCleanup.push(() => { closed = true; });
    function tick() {
      const elapsed = baseElapsed + Math.max(0, Date.now() - baseAt) / 1000;
      if (limited) {
        const remain = state.time_limit_sec - elapsed;
        timer.textContent = `残り ${fmt(remain)}`;
        timer.classList.toggle("warn", remain <= 60);
        if (remain <= 0 && !timeUp) {
          timeUp = true;
          sendBtn.disabled = true;
          input.disabled = true;
          if (!sending) onTimeUp();
        }
      } else {
        timer.textContent = `経過 ${fmt(elapsed)}`;
      }
    }
    let timeUpShown = false;
    async function onTimeUp() {
      if (timeUpShown) return;
      timeUpShown = true;
      clearInterval(timerId);
      try { await api("/finish_chat", {}); } catch (_) { /* サーバー側で時間切れ処理済みの場合 */ }
      alertModal("質問時間が終了しました。テストに進みます。", load);
    }
    async function resync() {
      if (closed || syncing || document.hidden || timeUp) return;
      syncing = true;
      try {
        const t0 = Date.now();
        const s = await api("/state");
        if (closed) return;
        if (s.phase !== state.phase) {
          // 離れているあいだにサーバー側で時間切れになった（または別の画面で進んだ）
          if (limited) {
            timeUp = true;
            sendBtn.disabled = true;
            input.disabled = true;
            if (!sending) onTimeUp();
          } else if (!sending) {
            load();
          }
          return;
        }
        if (typeof s.elapsed_sec === "number") {
          baseElapsed = s.elapsed_sec + (Date.now() - t0) / 2000;  // 通信の往復の半分を足す
          baseAt = Date.now();
        }
        tick();
      } catch (_) { /* 通信できないときは手元の時計で表示を続ける */ }
      finally { syncing = false; }
    }
    const onBack = () => { if (!document.hidden) { tick(); resync(); } };
    document.addEventListener("visibilitychange", onBack);
    window.addEventListener("pageshow", onBack);
    window.addEventListener("focus", onBack);
    window.addEventListener("online", onBack);
    const syncId = setInterval(resync, 30000);
    screenCleanup.push(() => {
      document.removeEventListener("visibilitychange", onBack);
      window.removeEventListener("pageshow", onBack);
      window.removeEventListener("focus", onBack);
      window.removeEventListener("online", onBack);
      clearInterval(syncId);
    });
    tick();
    timerId = setInterval(tick, 500);

    if (state.pending) {
      // 再読み込み時に応答待ちだった場合：届くまで状態を取り直す
      setWaiting(true);
      setTimeout(load, 3000);
    } else {
      input.focus();
    }
  }

  // ---------- テスト ----------
  function renderTest() {
    const phase = state.phase;
    const draft = store(draftKey(phase)) || {};
    const col = el("div", { class: "cg-col" },
      el("div", { class: "cg-lead" }, state.single_answer
        ? "各問題について、正しいと思うものを1つ選んでください。分からないときも、いちばん近いと思うものを選んでください。"
        : "各問題について、正しいと思う選択肢をすべて選んでください（1つ以上）。"));
    const boxes = {};
    state.items.forEach((it, qi) => {
      const box = el("div", { class: "cg-q" }, el("div", { class: "q" }, `問${qi + 1}. ${it.question}`));
      it.options.forEach((opt, oi) => {
        const cb = el("input", { type: state.single_answer ? "radio" : "checkbox", name: `q-${it.id}`, value: oi, checked: (draft[it.id] || []).includes(oi) });
        cb.addEventListener("change", () => {
          draft[it.id] = [...box.querySelectorAll("input:checked")].map(x => Number(x.value));
          store(draftKey(phase), draft);
          box.classList.remove("unanswered");
          updateCount();
        });
        box.append(el("label", { class: "cg-opt" }, cb, el("span", {}, `${"ABCD"[oi]}. ${opt}`)));
      });
      boxes[it.id] = box;
      col.append(box);
    });
    const count = el("span", { class: "cg-count" });
    const submit = el("button", { class: "cg-btn primary", onclick: onSubmit }, "完了");
    col.append(el("div", { class: "cg-foot" }, count, submit));
    setScreen(col);

    const answers = () => Object.fromEntries(state.items.map(it =>
      [it.id, [...boxes[it.id].querySelectorAll("input:checked")].map(x => Number(x.value))]));
    function updateCount() {
      const done = Object.values(answers()).filter(v => v.length).length;
      count.textContent = `回答済み ${done} / ${state.items.length}`;
    }
    updateCount();

    function onSubmit() {
      const a = answers();
      const missing = state.items.filter(it => !a[it.id].length);
      missing.forEach(it => boxes[it.id].classList.add("unanswered"));
      if (missing.length) {
        boxes[missing[0].id].scrollIntoView({ behavior: "smooth", block: "center" });
        alertModal(`未回答の問題が ${missing.length} 問あります。`);
        return;
      }
      confirmModal("テストを提出します。提出後は変更できません。よろしいですか？", async () => {
        submit.disabled = true;
        try { await api("/test", { answers: a }); store(draftKey(phase), null); }
        catch (err) { alertModal(err.message); submit.disabled = false; return; }
        load();
      });
    }
  }

  // ---------- アンケート ----------
  function renderSurvey() {
    const sk = draftKey(state.phase);
    const draft = store(sk) || {};
    const col = el("div", { class: "cg-col" }, el("div", { class: "cg-lead" }, state.lead || "最後にアンケートにお答えください。"));
    const inputs = {};
    state.items.forEach((it, i) => {
      const box = el("div", { class: "cg-q" },
        el("div", { class: "q" }, `${i + 1}. ${it.text}`, it.required ? "" : el("span", { class: "cg-count" }, "（任意）")));
      if (it.type === "likert" || it.type === "choice") {
        const values = it.type === "likert" ? it.labels.map((_, k) => String(k + 1)) : it.options;
        const labels = it.type === "likert" ? it.labels.map((l, k) => `${k + 1}. ${l}`) : it.options;
        const name = `s-${it.id}`;
        box.append(el("div", { class: "cg-scale" }, values.map((v, k) => el("label", {},
          el("input", { type: "radio", name, value: v, checked: draft[it.id] === v,
                        onchange: () => { draft[it.id] = v; store(sk, draft); } }),
          labels[k]))));
        inputs[it.id] = () => box.querySelector("input:checked")?.value || "";
      } else {
        const ta = el("textarea", { maxlength: 4000 });
        ta.value = draft[it.id] || "";
        ta.addEventListener("input", () => { draft[it.id] = ta.value; store(sk, draft); });
        box.append(ta);
        inputs[it.id] = () => ta.value;
      }
      col.append(box);
    });
    const submit = el("button", { class: "cg-btn primary", onclick: onSubmit }, "完了");
    col.append(el("div", { class: "cg-foot" }, submit));
    setScreen(col);

    function onSubmit() {
      const a = Object.fromEntries(state.items.map(it => [it.id, inputs[it.id]()]));
      if (state.items.some(it => it.required && !a[it.id])) { alertModal("未回答の項目があります。"); return; }
      confirmModal("アンケートを提出します。よろしいですか？", async () => {
        submit.disabled = true;
        try { await api("/survey", { answers: a }); store(sk, null); }
        catch (err) { alertModal(err.message); submit.disabled = false; return; }
        load();
      });
    }
  }

  function renderDone() {
    setScreen(el("div", { class: "cg-empty" },
      el("h1", {}, "ご協力ありがとうございました"),
      el("p", {}, "以上で実験は終了です。")));
  }

  if (window.EXP_MISSING) renderMissing(window.EXP_MISSING);
  else load();
})();
