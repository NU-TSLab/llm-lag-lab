// 参加者画面（ChatGPT 風）：サーバーの段階（phase）に合わせてメイン領域を切り替える
// ▶️ participant_v7.js（2026-12-02）：static_v6/participant_v6.js のコピー。app_v7.py（templates_v7/participant.html）が使う
//   変えたのは文だけ（流れ・記録は v6 と同じ）：テストの問題数を回ごとに出す（テスト1 = 練習 5問、テスト2 = 15問。state.test_counts）、
//   テスト1の画面の最初に「練習です。2回目の質問で何を聞けばよいかの参考に」の一文を出す
//   2026-12-04：チャット画面の入力欄の上に、聞いてほしい4つの問い（「質問のしかた」と同じ）をいつも出す（開閉できる。TOPICS・topicsPanel）
//   2026-12-02b：
//   - 最初の画面（URL が / のとき）を学籍番号の入力にした。同じ番号なら同じチャットに戻る（/api/login）。初めての番号は確認してから始める
//     サイドバーには今のチャットだけを出す（同じ端末を別の参加者が使っても、前の人のチャットが見えないように）
//   - 質問の回数（参加者には知らせない）：サーバーの can_finish（その回で決まった回数に届いたか）を見て
//     1回目：時間になっても届いていなければ、時間の表示を消してそのまま質問を続けられるようにし、届いた時点でいつもの終了の案内を出す
//     2回目：「質問を終了」のボタンと、その案内の文を、届くまで出さない
// ▶️ participant_v6.js（2026-11-19）：static_v4/participant_v4.js のコピー。app_v6.py（templates_v6/participant.html）が使う
//   足したのは、チャット画面の一番上に出す AI のあいさつ文（config_v6.json の greeting.chat1 / greeting.chat2）だけ
//   - 画面に出すだけで、モデルへの入力・対話履歴・DB の記録には入れない（前回のデータと同じ形で記録する）
//   - あいさつ文が空（null）なら、チャット画面の一番上には何も出さない。流れ・制限時間・待ち時間・時間の記録は v4 と同じ
//   2026-11-19b：画面の文を「質問の目標（3つを説明できるようになる）」から「こんなことを聞いてみてください（4つの問いの例）」に書き換えた
//     実際の参加者は目標を深く読まず「交通ではどんな研究をしていますか」から始めるため、聞いてほしいことを問いの形で見せる。
//     4つの問い：どんな研究が行われているのか／なぜ必要なのか／どんな方法か／どんな結果が出て、実際に使うと何が変わるのか
//     書き換えたのは「はじめに」の 3、「質問のしかた」、チャット画面の薄い字の案内と入力欄の下の注意。2回目の終わり方は「満足したら、または理解できたと思ったら」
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
    chat2: "質問（2回目）", test2: "テスト（2回目）", survey: "アンケート", done: "終了",
  };
  const FLOW = ["chat1", "test1", "chat2", "test2", "survey"];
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

  function showModal(message, buttons) {
    const back = $("modal");
    $("modal-body").replaceChildren(el("p", {}, message),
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
    // v7：今のチャットだけ（この端末で前に開いたほかの人のチャットは出さない）
    let list = TOKEN ? [{ token: TOKEN, code: "" }] : [];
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
    if (!TOKEN) { renderLogin(); return; }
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
       survey: renderSurvey, done: renderDone })[state.phase]();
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
      el("button", { class: "cg-btn primary", onclick: () => { location.href = "/"; } }, "学籍番号の入力に戻る")),
      { right: [] });
  }

  // ---------- v7：最初の画面（学籍番号の入力） ----------
  function renderLogin() {
    renderHeader();
    renderSessions();
    const input = el("input", { type: "text", class: "cg-rename", maxlength: 32, autocomplete: "off", autocapitalize: "off",
                                spellcheck: "false", placeholder: "学籍番号", "aria-label": "学籍番号",
                                style: "width:100%;max-width:320px;font-size:1rem;padding:10px 12px;margin:8px 0 4px;" });
    const err = el("p", { class: "cg-count", style: "color:#c0392b;min-height:1.4em;" });
    const go = el("button", { class: "cg-btn primary", onclick: submit }, "はじめる");
    async function call(create) {
      return request("/api/login", { student_id: input.value, create });
    }
    async function submit() {
      err.textContent = "";
      if (!input.value.trim()) { err.textContent = "学籍番号を入力してください。"; input.focus(); return; }
      go.disabled = true;
      try {
        const r = await call(false);
        if (r.token) { location.href = `/c/${encodeURIComponent(r.token)}`; return; }  // 前の続きから
        confirmModal(`学籍番号「${r.student_id}」で始めます。よろしいですか？`, async () => {
          try {
            const r2 = await call(true);
            location.href = `/c/${encodeURIComponent(r2.token)}`;
          } catch (e) { err.textContent = e.message; go.disabled = false; }
        });
        go.disabled = false;
      } catch (e) {
        err.textContent = e.message;
        go.disabled = false;
      }
    }
    input.addEventListener("keydown", ev => {
      if (ev.isComposing || ev.keyCode === 229) return;
      if (ev.key === "Enter") { ev.preventDefault(); submit(); }
    });
    setScreen(el("div", { class: "cg-empty" }, el("div", { class: "cg-intro" },
      el("h1", {}, "学籍番号を入力してください"),
      el("p", {}, "入力して「はじめる」を押すと、実験が始まります。"),
      el("p", { class: "cg-count" }, "途中で画面を閉じてしまったときは、同じ学籍番号を入力すると続きから再開できます。"),
      input, err, go)));
    input.focus();
  }

  // ---------- はじめに（新規チャット直後の画面） ----------
  // config.json の chat1_time_limit_sec を「10分」のような文にする
  function chat1LimitText() {
    const sec = state.chat1_time_limit_sec;
    return sec == null ? "時間制限なし" : sec % 60 === 0 ? `${sec / 60}分` : `${Math.floor(sec / 60)}分${sec % 60}秒`;
  }

  // 回ごとの問題数（app_v7 の state.test_counts。なければ v6 と同じ test_count）
  function testCount(name) {
    return (state.test_counts && state.test_counts[name] != null) ? state.test_counts[name] : state.test_count;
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
        el("li", {}, `システムに質問する（${limitText}）`),
        el("li", {}, `テスト（${testCount("test1")}問。練習です）`),
        el("li", {}, "もう一度システムに質問する（時間制限なし。満足したら、または理解できたと思ったら「質問を終了」を押してください）"),
        el("li", {}, `テスト（${testCount("test2")}問）`),
        el("li", {}, "アンケート")),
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
      el("p", {}, "このあと、AI のチャットボットに、交通分野の研究について質問してもらいます。"
        + "チャットボットは、交通の研究論文の内容をもとに答えます。"),
      el("h2", {}, "こんなことを聞いてみてください"),
      el("ol", {}, ...TOPICS.map((t) => el("li", {}, t))),
      el("p", {}, "どれから聞いてもかまいません。回答に分からない言葉があれば、そのまま「〇〇って何？」と聞き返してください。"
        + "細かい数字や式を覚える必要はありません。"),
      el("h2", {}, "進め方"),
      el("ul", {},
        el("li", {}, `1回目の質問は${limitText}です。時間になると、自動でテスト（練習）に進みます。`),
        el("li", {}, "テストのあとに、2回目の質問があります。時間制限はありません。満足したら、または理解できたと思ったら「質問を終了」を押してください。"),
        el("li", {}, "回答が出るまで30秒〜1分ほどかかります。インターネットやほかの AI は使わないでください。")),
      el("p", { class: "cg-count" }, `「質問を始める」を押すと、1回目の質問（${limitText}）が始まります。`),
      begin)));
  }

  // ---------- チャット ----------
  // 2026-12-04：聞いてほしい4つの問い（「質問のしかた」と同じ文）を、チャット画面の入力欄の上にいつも出す（両条件で同じ。押しても入力はしない）
  //   開閉できる。広い画面では開いた状態、スマホ（幅 760px 以下）では閉じた状態で始め、開閉はそのチャットのあいだ覚えておく
  const TOPICS = ["交通分野では、どんな研究が行われているのか", "なぜ、その研究が必要なのか",
    "研究では、どんな方法が使われているのか", "どんな結果が出て、実際に使うと何が変わるのか"];
  let topicsOpen = null;
  function topicsPanel() {
    if (topicsOpen === null) topicsOpen = !window.matchMedia("(max-width: 760px)").matches;
    const d = el("details", { class: "cg-topics" },
      el("summary", {}, "こんなことを聞いてみてください"),
      el("ol", {}, ...TOPICS.map((t) => el("li", {}, t))));
    d.open = topicsOpen;
    d.addEventListener("toggle", () => { topicsOpen = d.open; });
    return d;
  }
  const SEND_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>';

  function renderChat() {
    const limited = state.time_limit_sec != null;
    const timer = el("span", { class: "cg-timer" });
    const finishBtn = limited ? null : el("button", { class: "cg-btn", onclick: onFinish }, "質問を終了");
    // v7：決まった回数に届いたか（サーバーが判定。回数そのものは画面に送られない）。古いサーバーなら常に終われる
    let canFinish = state.can_finish !== false;
    const NOTE_BASE = "Enter で送信、Shift + Enter で改行。";
    const NOTE_FINISH = "Enter で送信、Shift + Enter で改行。満足したら、または理解できたと思ったら右上の「質問を終了」を押してください。";
    const HINT_BASE = "分からなかったことや、もっと知りたいことを質問してください。";
    const HINT_FINISH = "満足したら、または理解できたと思ったら、右上の「質問を終了」を押してください。";
    const msgs = el("div", { class: "cg-msgs" });
    const col = el("div", { class: "cg-col" }, msgs);
    const input = el("textarea", { rows: 1, placeholder: "質問を入力してください" });
    const sendBtn = el("button", { class: "cg-send", "aria-label": "送信", html: SEND_ICON, onclick: onSend });
    const note = el("div", { class: "cg-note" }, limited
      ? "Enter で送信、Shift + Enter で改行。時間になると自動でテストに進みます。"
      : (canFinish ? NOTE_FINISH : NOTE_BASE));
    const composer = el("div", {}, topicsPanel(), el("div", { class: "cg-composer" }, input, sendBtn), note);
    setScreen(col, { composer, right: [timer, finishBtn] });
    function applyCanFinish() {
      if (limited) return;  // 1回目は tick() で扱う
      finishBtn.style.display = canFinish ? "" : "none";
      note.textContent = canFinish ? NOTE_FINISH : NOTE_BASE;
      const h = msgs.querySelector(".cg-hint");
      if (h) h.textContent = canFinish ? HINT_FINISH : HINT_BASE;
    }
    function setCanFinish(v) {
      if (typeof v !== "boolean" || v === canFinish) return;
      canFinish = v;
      applyCanFinish();
      tick();
    }

    const scrollDown = () => { body.scrollTop = body.scrollHeight; };
    function addMsg(m) {
      if (m.role === "assistant") {
        msgs.append(el("div", { class: "cg-msg assistant" }, el("div", { class: "avatar" }, "AI"), el("div", { class: "text" }, m.content)));
      } else {
        msgs.append(el("div", { class: `cg-msg ${m.role}` }, m.content));
      }
      scrollDown();
    }
    const greeting = (window.EXP_GREETING || {})[state.phase];
    if (greeting) {
      msgs.append(el("div", { class: "cg-msg assistant cg-greeting" }, el("div", { class: "avatar" }, "AI"), el("div", { class: "text" }, greeting)));
    }
    if (!state.messages.length) {
      msgs.append(el("div", { class: "cg-hint" }, limited
        ? "どれから聞いてもかまいません。10分たつと、自動でテストに進みます。"
        : (canFinish ? HINT_FINISH : HINT_BASE)));
    }
    state.messages.forEach(addMsg);
    applyCanFinish();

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
      msgs.querySelector(".cg-hint")?.remove();
      addMsg({ role: "user", content: text });
      input.value = "";
      input.style.height = "auto";
      const timing = timingPayload(text);
      const sentAt = now();
      // 待っているあいだの入力は次の質問の記録にする
      tm = { anchor: sentAt, anchorKind: "waiting", firstInput: null, lastInput: null, inputs: 0, deletes: 0, pastes: 0,
             pauseMs: 0, hiddenMs: 0, hiddenSince: document.hidden ? sentAt : null, typedDuringWait: false };
      setWaiting(true);
      let tid = null, ok = false, r_can;
      try {
        const r = await api("/chat", { text, timing });
        tid = r.tid ?? null; ok = true; r_can = r.can_finish;
        addMsg({ role: "assistant", content: r.response });
      } catch (err) {
        addMsg({ role: "error", content: err.message });
      }
      setWaiting(false);
      if (ok) setCanFinish(r_can);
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
        if (remain <= 0 && !canFinish) {
          // v7：時間になっても決まった回数に届いていない：時間の表示を消して、そのまま質問を続けられるようにする
          timer.textContent = "";
          timer.classList.remove("warn");
          return;
        }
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
        if (typeof s.can_finish === "boolean" && s.can_finish !== canFinish) { canFinish = s.can_finish; applyCanFinish(); }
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
    const col = el("div", { class: "cg-col" });
    if (phase === "test1") {
      col.append(el("div", { class: "cg-lead" }, "このテストは練習です。2回目の質問で、どんなことを聞けばよいかの参考にしてください。"));
    }
    col.append(el("div", { class: "cg-lead" }, "各問題について、正しいと思う選択肢をすべて選んでください（1つ以上）。"));
    const boxes = {};
    state.items.forEach((it, qi) => {
      const box = el("div", { class: "cg-q" }, el("div", { class: "q" }, `問${qi + 1}. ${it.question}`));
      it.options.forEach((opt, oi) => {
        const cb = el("input", { type: "checkbox", value: oi, checked: (draft[it.id] || []).includes(oi) });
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
    const draft = store(draftKey("survey")) || {};
    const col = el("div", { class: "cg-col" }, el("div", { class: "cg-lead" }, "最後にアンケートにお答えください。"));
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
                        onchange: () => { draft[it.id] = v; store(draftKey("survey"), draft); } }),
          labels[k]))));
        inputs[it.id] = () => box.querySelector("input:checked")?.value || "";
      } else {
        const ta = el("textarea", { maxlength: 4000 });
        ta.value = draft[it.id] || "";
        ta.addEventListener("input", () => { draft[it.id] = ta.value; store(draftKey("survey"), draft); });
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
        try { await api("/survey", { answers: a }); store(draftKey("survey"), null); }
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
