// Static demo (Hugging Face static Space): no server. Loaded before app.js; answers the
// page's /api/* calls from JSON saved at build time (deploy/hf-space/build.py), so the
// precomputed analyses open instantly. Anything that needs computation explains that the
// installed app is required.
"use strict";
(() => {
  const NEEDS_APP = "This static demo only shows precomputed analyses. To look up stars, load your own transit times or run a search, install the full version: pip install \"ttv-companion-finder[all] @ git+https://github.com/victoria-lpt/umbra\" and run `ttvcompanion ui`.";
  const KEY = "ttvcompanion-static-example";
  const EMPTY = { busy: false, run: {} };
  let current = null;  // id of the example on screen
  let firstSim = null; // the explorer's starting query, answered from api/simulate.json
  try { current = sessionStorage.getItem(KEY); } catch (e) { /* storage blocked */ }
  // app.js reads this to word things for the demo and to offer the examples
  window.TTVCOMPANION_DEMO = { examples: () => { if (box) box.hidden = false; } };
  const BLURB = {
    kepler88: ["Kepler-88", "The textbook case: one hidden planet explains transits that swing by ±10 hours."],
    kepler396: ["Kepler-396", "Both planets transit and are fitted together; the fit says another planet is likely."],
  };
  const LINKS = `<a href="https://github.com/victoria-lpt/umbra" target="_blank" rel="noopener">GitHub</a> · <a href="https://pypi.org/project/umbra-ttv/" target="_blank" rel="noopener">PyPI</a> · <a href="https://doi.org/10.5281/zenodo.25021272" target="_blank" rel="noopener">Kepler-396 predictions (Zenodo)</a>`;

  const fetch0 = window.fetch.bind(window);
  const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  const file = async (path) => { const r = await fetch0(path); if (!r.ok) throw new Error(path + ": " + r.status); return r.json(); };
  const state = async () => (current ? file(`api/state/${current}.json`).catch(() => EMPTY) : EMPTY);
  const open = async (id) => {
    const st = await file(`api/state/${encodeURIComponent(id)}.json`);
    current = id;
    try { sessionStorage.setItem(KEY, id); } catch (e) { /* ignore */ }
    links();
    return st;
  };

  async function answer(url, init) {
    const path = url.pathname, method = (init.method || "GET").toUpperCase();
    if (path === "/api/state") return json(await state());
    if (path === "/api/files") return file("api/files.json").then(json);
    if (path === "/api/history") return file("api/history.json").then(json);
    if (path === "/api/history/restore") return json(await open(JSON.parse(init.body || "{}").id));
    if (path === "/api/example") return json(await open("kepler88"));
    if (path === "/api/models") return json(await file(`api/models/${current || "kepler88"}.json`).catch(() => []));
    if (path === "/api/models/history") {
      const idx = await file("api/model-history.json").catch(() => ({}));
      const f = idx[url.searchParams.get("path")];
      return f ? file(f).then(json) : json({ detail: "No training history saved for this model." }, 404);
    }
    if (path === "/api/simulate") {
      const q = url.searchParams.toString();
      if (firstSim === null) firstSim = q;
      if (q === firstSim) return file("api/simulate.json").then(json);
      return json({ error: "Moving the planets needs live N-body simulations, which this static demo can't run. " + NEEDS_APP });
    }
    return json({ detail: NEEDS_APP }, method === "GET" ? 404 : 403);
  }

  window.fetch = (input, init = {}) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.href);
    if (url.origin === location.origin && url.pathname.startsWith("/api/")) {
      return answer(url, init).catch((e) => json({ detail: e.message }, 500));
    }
    return fetch0(input, init);
  };

  // downloads are plain links in the page: point them at the files saved for this example
  function links() {
    document.querySelectorAll("a[data-export]").forEach((a) => {
      const name = (a.dataset.file = a.dataset.file || a.getAttribute("href").split("/").pop());
      a.setAttribute("href", `download/${current || "kepler88"}/${name}`);
      a.setAttribute("download", name);
    });
  }

  // a small "Demo" badge in the left rail with the examples and what's out of scope
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const css = `
  .demo-pill { position: fixed; left: 8px; bottom: 150px; width: 48px; z-index: 50; padding: 6px 0; cursor: pointer;
    font: 500 10px var(--mono, monospace); letter-spacing: .12em; color: var(--warn, #ddb06a); background: #0b0e16;
    border: 1px solid var(--warn, #ddb06a); border-radius: 8px; text-transform: uppercase; }
  .demo-pill:hover { background: #ddb06a1a; }
  .rail .demo-pill { position: static; margin-bottom: 4px; }
  @media (max-width: 760px) {
    .rail .demo-pill { width: auto; padding: 6px 8px; margin: 0 4px 0 0; }
    .demo-box { left: 8px; right: 8px; bottom: 8px; width: auto; max-height: calc(100% - 68px); padding: 14px 16px; }
  }
  .demo-notice { margin: 0 auto 16px; max-width: 420px; font-size: 13px; line-height: 1.5; color: var(--warn, #ddb06a);
    border: 1px solid #ddb06a55; border-radius: 8px; padding: 8px 12px; }
  .demo-start { display: grid; gap: 8px; text-align: left; }
  .demo-start button { display: block; width: 100%; text-align: left; background: rgba(141,182,214,.08); color: var(--text, #e3e6ec);
    border: 1px solid rgba(141,182,214,.45); border-radius: 10px; padding: 10px 14px; cursor: pointer; font-size: 14px; }
  .demo-start button:hover { background: rgba(141,182,214,.16); }
  .demo-start small { display: block; margin-top: 2px; color: var(--muted, #7f889a); font-size: 12.5px; line-height: 1.4; }
  .empty .recent { display: none; }
  .demo-box { position: fixed; left: 76px; bottom: 24px; z-index: 50; width: min(520px, calc(100% - 92px));
    max-height: calc(100% - 48px); overflow: auto;
    font: 13px/1.5 var(--sans, system-ui); color: var(--text, #e3e6ec); background: #0b0e16; border: 1px solid var(--line2, #283043);
    border-radius: 12px; padding: 14px 18px; box-shadow: 0 12px 40px #000a; }
  .demo-box ul { margin: 6px 0 10px; padding-left: 18px; color: var(--muted, #7f889a); }
  .demo-box a { color: var(--vis, #8db6d6); }
  .demo-box .demo-ex { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px; }
  .demo-box .demo-ex button { background: none; border: 1px solid var(--line2, #283043); border-radius: 8px; color: inherit; cursor: pointer; padding: 6px 10px; text-align: left; }
  .demo-box .demo-ex button:hover { border-color: var(--text, #e3e6ec); }
  .demo-box .demo-ex small { display: block; color: var(--muted, #7f889a); }`;

  async function openExample(id, btn) {
    btn.disabled = true;
    const small = btn.querySelector("small"), was = small ? small.textContent : "";
    try {
      ST = await post("/api/history/restore", { id }); // app.js globals
      render(); closeDrawers(); setPlaying(true); loadModels().catch(() => {});
      box.hidden = true;
    } catch (e) { if (small) small.textContent = e.message; }
    btn.disabled = false;
    if (small && was && small.textContent !== was) setTimeout(() => { small.textContent = was; }, 4000);
  }

  let box = null;
  async function build() {
    links();
    const style = document.createElement("style"); style.textContent = css; document.head.appendChild(style);
    const ex = await file("api/history.json").catch(() => []);
    const pill = document.createElement("button");
    pill.type = "button"; pill.className = "demo-pill"; pill.textContent = "Demo";
    pill.title = "Static demo: precomputed examples";
    box = document.createElement("div");
    box.className = "demo-box"; box.hidden = true;
    box.innerHTML = `<div><b>Precomputed examples</b> (open instantly)</div>
      <div class="demo-ex">${ex.map((r) => `<button type="button" data-ex="${esc(r.id)}">${esc(r.planet)}${r.kind === "joint" ? " + c" : ""} · ${esc(r.verdict)}<small>${r.mass_earth ? Number(r.mass_earth).toFixed(0) + " M⊕ · " + Number(r.period_days).toFixed(1) + " d" : ""}</small></button>`).join("")}</div>
      <div style="margin-top:12px"><b>This is a static demo</b></div>
      <ul>
        <li>It shows finished analyses: the network posterior, the exact N-body physics check, the timing fit and the report.</li>
        <li>The models look for <b>one</b> companion (two-planet model). A poor or ambiguous fit can mean another planet.</li>
        <li>In Kepler-396 both planets transit, so their Kepler + TESS times are fitted together. The fit shows that another planet is likely.</li>
        <li>Looking up other stars, uploading transit times, new searches, forecasts and the orrery explorer need the installed app.</li>
      </ul>
      <div>Run it yourself: <code>pip install "ttv-companion-finder[all] @ git+https://github.com/victoria-lpt/umbra"</code>, then <code>ttvcompanion ui</code></div>
      <div style="margin-top:6px">${LINKS}</div>`;
    pill.onclick = () => { box.hidden = !box.hidden; };
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") box.hidden = true; });
    box.querySelectorAll("[data-ex]").forEach((b) => { b.onclick = () => openExample(b.dataset.ex, b); });
    startScreen(ex);
    // "Run on another star" and "Choose a star" can't work here: offer the examples instead
    const another = document.querySelector('.actions [data-drawer="star"]');
    if (another) another.textContent = "Try another example";
    document.addEventListener("click", (e) => {
      if (e.target.closest('.actions [data-drawer="star"], .empty [data-drawer="star"]')) {
        e.stopPropagation(); e.preventDefault(); box.hidden = false;
      }
    }, true);
    const spacer = document.querySelector(".rail .sp");
    if (spacer) spacer.after(pill); else document.body.append(pill);
    document.body.append(box);
  }
  // first screen: say it's a demo and put the two examples one tap away
  function startScreen(ex) {
    const empty = document.getElementById("empty"), cta = empty && empty.querySelector(".cta");
    if (!cta) return;
    const notice = document.createElement("div");
    notice.className = "demo-notice";
    notice.textContent = "Demo: precomputed examples only. Analysing other stars needs the full version (free, open source).";
    cta.before(notice);
    cta.className = "demo-start";
    cta.removeAttribute("style");
    cta.innerHTML = ex.map((r) => {
      const [name, text] = BLURB[r.id] || [r.planet, r.verdict];
      return `<button type="button" data-ex="${esc(r.id)}"><b>Open the ${esc(name)} example</b><small>${esc(text)}</small></button>`;
    }).join("");
    cta.querySelectorAll("[data-ex]").forEach((b) => { b.onclick = () => openExample(b.dataset.ex, b); });
    const links = empty.querySelector(".links");
    if (links) links.innerHTML = "Open source · " + LINKS;
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build); else build();
})();
