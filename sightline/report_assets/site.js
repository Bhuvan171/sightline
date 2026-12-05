// SightLine results site: grading demo, pill-nav scrollspy, reveal-on-scroll, leaderboard panels, findings,
// question explorer. Model text is always inserted with textContent, never as HTML.
(function () {
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const root = document.documentElement;
  root.classList.add("js");
  const still = /static/.test(location.search) || matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (still) root.classList.add("static");

  // ---- tooltip for [data-tip]
  const tip = $("#tip");
  function showTip(el, x, y) {
    tip.textContent = el.getAttribute("data-tip");
    tip.style.display = "block";
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - w - 8)) + "px";
    tip.style.top = (y - h - 12 < 0 ? y + 16 : y - h - 12) + "px";
  }
  document.addEventListener("pointermove", e => {
    const el = e.target.closest && e.target.closest("[data-tip]");
    if (el) showTip(el, e.clientX, e.clientY); else tip.style.display = "none";
  });

  // ---- reveal on scroll, and the pill nav follows the section in view
  const rv = $$(".rv, .lb");
  if (still || !("IntersectionObserver" in window)) rv.forEach(el => el.classList.add("in"));
  else {
    const io = new IntersectionObserver(es => es.forEach(e => {
      if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
    }), { threshold: 0.12 });
    rv.forEach(el => io.observe(el));
    const links = $$(".pill-nav a[href^='#']");
    const spy = new IntersectionObserver(es => es.forEach(e => {
      if (!e.isIntersecting) return;
      links.forEach(a => a.classList.toggle("on", a.getAttribute("href") === "#" + e.target.id));
    }), { rootMargin: "-45% 0px -50% 0px" });
    $$("section[id]").forEach(s => spy.observe(s));
  }

  // ---- the grading demo
  const demo = $("#demo");
  const data = demo ? JSON.parse($("#demo-data").textContent) : [];
  let timers = [], cur = 0, auto = !still, played = false;
  const later = (ms, f) => timers.push(setTimeout(f, ms));
  function chip(a, i) {
    const b = document.createElement("button");
    b.className = "chip-a " + (a.ok ? "ok" : "no");
    b.type = "button";
    const nm = document.createElement("span"); nm.className = "nm"; nm.textContent = a.m;
    const an = document.createElement("span"); an.className = "an"; an.textContent = a.a;
    const vd = document.createElement("span"); vd.className = "vd"; vd.textContent = a.ok ? "✓" : "✗";
    vd.setAttribute("aria-label", a.ok ? "right" : "wrong");
    b.append(nm, an, vd);
    b.addEventListener("click", () => { auto = false; say(a, b); });
    return b;
  }
  function say(a, b) {
    const box = $(".said", demo);
    $$(".chip-a", demo).forEach(c => c.classList.toggle("sel", c === b));
    box.hidden = false;
    $(".hint", demo).hidden = true;
    box.textContent = "";
    const head = document.createElement("b");
    head.textContent = a.m + " said “" + a.a + "”" + (b.classList.contains("scored") ? (a.ok ? " ✓" : " ✗") : "") + ": ";
    box.append(head, document.createTextNode(a.say || "(no explanation)"));
  }
  function setStep(n) {
    $$(".steps li", demo).forEach((li, i) => {
      li.classList.toggle("on", i + 1 === n);
      li.classList.toggle("done", i + 1 < n || n > 4);
    });
  }
  function play(i, instant) {
    timers.forEach(clearTimeout); timers = [];
    cur = (i + data.length) % data.length;
    const d = data[cur];
    $$(".thumb", demo).forEach((t, k) => t.classList.toggle("on", k === cur));
    const stage = $(".stage", demo);
    stage.classList.remove("reveal-drone");
    $("img.cam", stage).src = d.image;
    $("img.drone", stage).src = d.drone;
    $(".tag", stage).textContent = "What the model sees";
    const bubble = $(".bubble", stage);
    const box = $(".answers", demo);
    box.replaceChildren(...d.answers.map(chip));
    $(".said", demo).hidden = true;
    $(".hint", demo).hidden = false;
    const truth = $(".truthbox", demo), score = $(".score", demo);
    truth.classList.remove("in"); score.classList.remove("in");
    $(".ans", truth).textContent = d.truth;
    $(".why", truth).textContent = d.why;
    $(".prof", truth).replaceChildren(document.getElementById("dp-" + d.id).content.cloneNode(true));
    const right = d.answers.filter(a => a.ok).length;
    $("b", score).textContent = "0 / " + d.answers.length;
    $(".lbl", score).textContent = "models right on this question";
    const chips = $$(".chip-a", box);
    const finish = () => {
      setStep(5);
      stage.classList.add("reveal-drone");
      $(".tag", stage).textContent = "What the drone really sees";
      bubble.textContent = d.q;
      chips.forEach(c => c.classList.add("in", "scored"));
      truth.classList.add("in"); score.classList.add("in");
      $("b", score).textContent = right + " / " + d.answers.length;
    };
    if (instant) { finish(); return; }
    // 1: the picture and the question
    setStep(1);
    bubble.textContent = "";
    const caret = document.createElement("span"); caret.className = "caret";
    let t = 300;
    for (let k = 1; k <= d.q.length; k++) later(t + k * 28, () => { bubble.textContent = d.q.slice(0, k); bubble.append(caret); });
    t += d.q.length * 28 + 700;
    // 2: every model answers
    later(t, () => setStep(2));
    chips.forEach((c, k) => later(t + 200 + k * 170, () => c.classList.add("in")));
    t += 200 + chips.length * 170 + 700;
    // 3: geometry gives the truth
    later(t, () => {
      setStep(3); stage.classList.add("reveal-drone");
      $(".tag", stage).textContent = "What the drone really sees";
      bubble.textContent = d.q; truth.classList.add("in");
    });
    t += 1900;
    // 4: automatic scoring
    later(t, () => { setStep(4); score.classList.add("in"); });
    let n = 0;
    chips.forEach((c, k) => later(t + 250 + k * 110, () => {
      c.classList.add("scored");
      if (c.classList.contains("ok")) $("b", score).textContent = (++n) + " / " + d.answers.length;
    }));
    t += 250 + chips.length * 110 + 600;
    later(t, () => setStep(5));
    later(t + 5200, () => { if (auto) play(cur + 1); });
  }
  if (demo) {
    $$(".thumb", demo).forEach((t, k) => t.addEventListener("click", () => { auto = false; play(k); }));
    $("#replay").addEventListener("click", () => { auto = false; play(cur); });
    if (still) play(0, true);
    else {
      play(0, true);                                     // something visible straight away
      const io = new IntersectionObserver(es => {
        if (es[0].isIntersecting && !played) { played = true; play(0); }
      }, { threshold: 0.35 });
      io.observe(demo);
    }
  }

  // ---- why cards: details on click
  $$(".why-grid .card").forEach(c => c.addEventListener("click", () => {
    const m = $(".more", c), open = m.hidden;
    m.hidden = !open;
    $(".plus", c).textContent = open ? "Less" : "More";
    c.setAttribute("aria-expanded", String(open));
  }));

  // ---- leaderboard rows open a panel
  $$(".lb-row").forEach(r => r.addEventListener("click", () => {
    const p = r.nextElementSibling, open = p.hidden;
    p.hidden = !open;
    r.setAttribute("aria-expanded", String(open));
  }));

  // ---- findings: one panel under the tiles
  const fp = $("#fact-panel");
  $$(".fact").forEach(f => f.addEventListener("click", () => {
    const open = f.getAttribute("aria-expanded") === "true";
    $$(".fact").forEach(x => x.setAttribute("aria-expanded", "false"));
    if (open) { fp.hidden = true; return; }
    f.setAttribute("aria-expanded", "true");
    fp.replaceChildren(document.getElementById(f.dataset.panel).content.cloneNode(true));
    fp.hidden = false;
  }));

  // ---- method: more on click
  const mm = $("#method-more-btn");
  if (mm) mm.addEventListener("click", () => {
    const m = $("#method-more"), open = m.hidden;
    m.hidden = !open;
    mm.textContent = open ? "Less" : "How exactly?";
  });

  // ---- question explorer
  const grid = $(".qgrid");
  const st = { region: "all", answer: "all", all: false };
  function shownCards() { return $$(".q", grid).filter(c => !c.hidden); }
  function apply() {
    const cards = $$(".q", grid);
    let k = 0;
    cards.forEach(c => {
      const ok = (st.region === "all" || c.dataset.region === st.region) && (st.answer === "all" || c.dataset.answer === st.answer);
      c.hidden = !ok || (!st.all && k >= 12);
      if (ok) k++;
    });
    const more = $("#qmore");
    more.hidden = st.all || k <= 12;
    more.textContent = "Show all " + k;
  }
  if (grid) {
    $$(".filters [data-f]").forEach(b => b.addEventListener("click", () => {
      st[b.dataset.f] = b.dataset.v;
      $$(`.filters [data-f="${b.dataset.f}"]`).forEach(x => x.setAttribute("aria-pressed", String(x === b)));
      apply();
    }));
    $("#qmore").addEventListener("click", () => { st.all = true; apply(); });
    apply();
  }
  const dlg = $("#qdlg");
  let open = null;
  function openQ(id) {
    const tpl = document.getElementById("q-" + id);
    if (!tpl) return;
    open = id;
    const body = $(".dlg-body", dlg);
    body.replaceChildren(tpl.content.cloneNode(true));
    $(".dlg-head .t", dlg).textContent = tpl.dataset.title;
    $$(".chip-a", body).forEach(c => c.addEventListener("click", () => {
      const box = $(".said", body);
      $$(".chip-a", body).forEach(x => x.classList.toggle("sel", x === c));
      box.hidden = false;
      box.textContent = "";
      const head = document.createElement("b");
      head.textContent = $(".nm", c).textContent + " said “" + $(".an", c).textContent + "”: ";
      box.append(head, document.createTextNode($(".say", c).textContent || "(no explanation)"));
    }));
    if (!dlg.open) dlg.showModal();
    dlg.scrollTop = 0;
  }
  function step(dir) {
    const ids = shownCards().map(c => c.dataset.q);
    if (!ids.length) return;
    openQ(ids[(ids.indexOf(open) + dir + ids.length) % ids.length]);
  }
  document.addEventListener("click", e => {
    const t = e.target.closest("[data-q]");
    if (t) { e.preventDefault(); openQ(t.dataset.q); }
  });
  if (dlg) {
    $("#qprev").addEventListener("click", () => step(-1));
    $("#qnext").addEventListener("click", () => step(1));
    $("#qclose").addEventListener("click", () => dlg.close());
    dlg.addEventListener("click", e => { if (e.target === dlg) dlg.close(); });
    dlg.addEventListener("keydown", e => { if (e.key === "ArrowRight") step(1); if (e.key === "ArrowLeft") step(-1); });
  }
})();
