// Public demo mode (UMBRA_DEMO=1): loaded before app.js only when the server runs as a demo.
// Gives this browser tab its own analysis (a random session id sent with every request),
// and shows a small banner with the demo's limits and the precomputed examples.
"use strict";
(() => {
  const KEY = "umbra-demo-session";
  let sid = null;
  try { sid = sessionStorage.getItem(KEY); } catch (e) { /* storage blocked: id lives for this page only */ }
  if (!sid || !/^[A-Za-z0-9_-]{8,64}$/.test(sid)) {
    sid = (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36)).replace(/[^A-Za-z0-9_-]/g, "");
    try { sessionStorage.setItem(KEY, sid); } catch (e) { /* ignore */ }
  }
  const sameOrigin = (u) => { try { return new URL(u, location.href).origin === location.origin; } catch (e) { return false; } };
  const fetch0 = window.fetch.bind(window);
  window.fetch = (input, init = {}) => {
    const url = typeof input === "string" ? input : input.url;
    if (!sameOrigin(url)) return fetch0(input, init);
    const headers = new Headers(init.headers || (typeof input === "string" ? undefined : input.headers));
    headers.set("X-Umbra-Session", sid);
    return fetch0(input, { ...init, headers });
  };

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const css = `
  .demo-pill { position: fixed; left: 8px; bottom: 150px; width: 48px; z-index: 50; padding: 6px 0; cursor: pointer;
    font: 500 10px var(--mono, monospace); letter-spacing: .12em; color: var(--warn, #ddb06a); background: #0b0e16;
    border: 1px solid var(--warn, #ddb06a); border-radius: 8px; text-transform: uppercase; }
  .demo-pill:hover { background: #ddb06a1a; }
  .rail .demo-pill { position: static; margin-bottom: 4px; }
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
    try {
      ST = await post("/api/history/restore", { id }); // app.js globals
      render(); closeDrawers(); setPlaying(true); loadModels().catch(() => {});
      box.hidden = true;
    } catch (e) { btn.querySelector("small").textContent = e.message; }
    btn.disabled = false;
  }

  let box = null;
  async function build() {
    const style = document.createElement("style"); style.textContent = css; document.head.appendChild(style);
    const info = await fetch("/api/demo").then((r) => r.json()).catch(() => ({ limits: {} }));
    const L = info.limits || {};
    const ex = await fetch("/api/history").then((r) => r.json()).catch(() => []);
    const pill = document.createElement("button");
    pill.type = "button"; pill.className = "demo-pill"; pill.textContent = "Demo";
    pill.title = "Public demo: precomputed examples and limits";
    box = document.createElement("div");
    box.className = "demo-box"; box.hidden = true;
    box.innerHTML = `<div><b>Precomputed examples</b> (open instantly)</div>
      <div class="demo-ex">${ex.map((r) => `<button type="button" data-ex="${esc(r.id)}">${esc(r.planet)} · ${esc(r.verdict)}<small>${r.mass_earth ? Number(r.mass_earth).toFixed(0) + " M⊕ · " + Number(r.period_days).toFixed(1) + " d" : esc(r.source || "")}</small></button>`).join("") || "<span>None shipped.</span>"}</div>
      <div style="margin-top:12px"><b>This is a public demo on a small shared machine</b></div>
      <ul>
        <li>Models search for <b>one</b> hidden companion (two-planet model). A poor fit can mean another planet.</li>
        <li>One search at a time for everyone; the physics check stops after ${esc(Math.round((L.check_seconds || 0) / 60))} min and uses ${esc(L.workers || "?")} worker processes.</li>
        <li>Up to ${esc(L.max_transits || "?")} transits per upload and ${esc(L.max_samples || "?")} posterior samples; no light-curve downloads, MCMC or nested sampling.</li>
        <li>Your analysis lives in this tab only and is not saved.</li>
      </ul>
      <div>For full runs: <code>pip install "umbra-ttv[all]"</code> · <a href="https://github.com/victoria-lpt/umbra" target="_blank" rel="noopener">github.com/victoria-lpt/umbra</a></div>`;
    pill.onclick = () => { box.hidden = !box.hidden; };
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") box.hidden = true; });
    box.querySelectorAll("[data-ex]").forEach((b) => { b.onclick = () => openExample(b.dataset.ex, b); });
    const spacer = document.querySelector(".rail .sp");
    if (spacer) spacer.after(pill); else document.body.append(pill);
    document.body.append(box);
    // downloads are plain links, so they carry the session in the URL
    document.querySelectorAll('a[href^="/api/download"]').forEach((a) => {
      const u = new URL(a.getAttribute("href"), location.href); u.searchParams.set("sid", sid); a.href = u.pathname + u.search;
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build); else build();
})();
