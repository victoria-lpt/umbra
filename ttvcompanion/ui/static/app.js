// TTV Companion Finder: front end. Plain JS, no build step.
// Colours carry meaning: blue = measured / visible planet, purple = hidden planet,
// yellow = best-fit model, vermillion = published values, green = posterior.
"use strict";
const C = { vis: "#8db6d6", hid: "#c79bc2", model: "#e6d3a0", pub: "#d0906a", post: "#74b39a", good: "#86c3a3",
  warn: "#ddb06a", bad: "#e0897f", muted: "#7f889a", line: "#1a2130", line2: "#283043", text: "#e3e6ec", star: "#ffe3b8" };
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const fmt = (x, d = 2) => (x == null || !isFinite(x) ? "–" : Number(x).toFixed(d));

async function api(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : r.statusText);
  return j;
}
const post = (p, body) => api(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });

let ST = {};          // server state (/api/state)
let SIM = null;       // explorer simulation
let mode = "report";  // "report" | "explore"
let files = { transits: [], reports: [], configs: [] };
let models = [];
let exported = false;    // step 4 shows as done after a download or copy

// --------------------------------------------------------------- the scene
// A scene is what the orrery and the timeline draw: planets (elements at t = 0),
// times of the visible planet's transits since t = 0, and O−C curves in minutes.
let scene = null;

function buildScene() {
  if (mode === "explore") {
    if (!SIM || SIM.error) return null;
    return mkScene(SIM.system, SIM.t_rel, SIM.epochs, { model: SIM.oc_min }, SIM.t_rel.map((d) => d / 365.25));
  }
  const tr = ST.transits;
  if (!tr) return null;
  const pub = ST.published;
  const prev = ST.previous ? ST.previous.oc_min : null;
  if (ST.fit) return mkScene(ST.fit.system, ST.fit.t_rel, tr.epochs, { obs: tr.oc_min, sig: tr.sigma_min, model: ST.fit.oc_min, prev, pub }, tr.year);
  const mstar = ST.target ? ST.target.mstar : 1;
  const t0 = tr.times[0];
  const sys = { mstar, planets: [{ m: NaN, P: tr.period, e: 0, w: 0, M: 0 }] };
  return mkScene(sys, tr.times.map((t) => t - t0), tr.epochs, { obs: tr.oc_min, sig: tr.sigma_min, pub }, tr.year);
}

function mkScene(sys, tRel, epochs, curves, years) {
  const pl = sys.planets;
  const n = tRel.length;
  let sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0;
  tRel.forEach((t, i) => { if (isFinite(t)) { const e = epochs[i]; sx += e; sy += t; sxx += e * e; sxy += e * t; m++; } });
  const pMean = m > 1 ? (m * sxy - sx * sy) / (m * sxx - sx * sx) : pl[0].P;
  const stretch = pMean / pl[0].P;  // mean transit spacing keeps the sketch in step with the real transits
  const aAU = pl.map((p) => Math.cbrt(sys.mstar * (p.P / 365.25) ** 2));
  const S = { sys, tRel, epochs, curves, years, stretch, aAU, rot: 0, n };
  const first = tRel.findIndex(isFinite);
  const p0 = pos(S, 0, tRel[first]);
  S.rot = -Math.PI / 2 - Math.atan2(p0[1], p0[0]);  // first transit on the line to Earth
  S.t0 = tRel[first];
  // mean anomaly of the visible planet when it is on the line to Earth
  const b = pl[0], fTr = -Math.PI / 2 - b.w - S.rot;
  const Etr = 2 * Math.atan(Math.sqrt((1 - b.e) / (1 + b.e)) * Math.tan(fTr / 2));
  S.mTransit = Etr - b.e * Math.sin(Etr);
  S.t1 = tRel[n - 1];
  return S;
}

function kepler(M, e) {
  M = ((M % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
  let E = M;
  for (let k = 0; k < 25; k++) E -= (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
  return E;
}
function pos(S, i, t) {
  const p = S.sys.planets[i];
  // The visible planet's phase follows its actual transit times: exactly on the line
  // to Earth at every transit, early or late between them as the TTVs say.
  const M = i === 0 && S.mTransit != null
    ? S.mTransit + 2 * Math.PI * (epochAt(S, t) - S.epochs[0])
    : p.M + (2 * Math.PI * t) / (p.P * S.stretch);
  const E = kepler(M, p.e);
  const f = 2 * Math.atan2(Math.sqrt(1 + p.e) * Math.sin(E / 2), Math.sqrt(1 - p.e) * Math.cos(E / 2));
  const r = S.aAU[i] * (1 - p.e * Math.cos(E));
  const a = p.w + f + S.rot;
  return [r * Math.cos(a), r * Math.sin(a)];
}
function orbitPath(S, i, N = 240) {
  const p = S.sys.planets[i], out = [];
  for (let k = 0; k <= N; k++) {
    const f = (2 * Math.PI * k) / N;
    const r = (S.aAU[i] * (1 - p.e * p.e)) / (1 + p.e * Math.cos(f));
    out.push([r * Math.cos(p.w + f + S.rot), r * Math.sin(p.w + f + S.rot)]);
  }
  return out;
}
function nearest(S, t) {
  let best = 0;
  for (let i = 0; i < S.n; i++) if (Math.abs(S.tRel[i] - t) < Math.abs(S.tRel[best] - t)) best = i;
  return best;
}

// --------------------------------------------------------------- drawing
const cv = $("#sky"), cx = cv.getContext("2d");
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
let W = 0, H = 0, t = 0, playing = true, drag = false;
let seekTo = null;                       // eased scrubbing target (days)
let starLayer = null, twinkles = [];
let lastTs = 0, clock = 0;
let sceneKey = "";
const reveal = { companion: 1, model: 1, points: 1 };  // 0 → 1 when something new appears
let pulses = [], lastK = -1;
let speed = 1;          // playback speed multiplier
let searching = false;  // a search job is running
const dpr = window.devicePixelRatio || 1;

function rgb(hex) { const h = hex.replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); }
function mix(hex, to, f) { const a = rgb(hex), b = rgb(to); return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * f)).join(",")})`; }
function rgba(hex, a) { return `rgba(${rgb(hex).join(",")},${a})`; }

// The canvas fills the stage: the whole window on wide screens; on phones the stage is a
// block between the header and the result card, and the page scrolls.
const stage = $("#stage");
const PHONE = matchMedia("(max-width: 760px)");
const phone = () => PHONE.matches;
function resize() {
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!w || !h || (w === W && h === H && starLayer)) return;
  W = w; H = h;
  cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + "px"; cv.style.height = H + "px";
  cx.setTransform(dpr, 0, 0, dpr, 0, 0);
  buildStarfield();
}

// Static sky drawn once to an offscreen canvas: a faint gradient, two very dim
// nebula clouds, thousands of tinted stars; a few dozen twinkle live.
function buildStarfield() {
  starLayer = document.createElement("canvas");
  starLayer.width = W * dpr; starLayer.height = H * dpr;
  const g = starLayer.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const sky = g.createLinearGradient(0, 0, 0, H);
  sky.addColorStop(0, "#0a0e18"); sky.addColorStop(1, "#05070c");
  g.fillStyle = sky; g.fillRect(0, 0, W, H);
  for (const [x, y, r, col, a] of [[0.72, 0.28, 0.55, "#2b3a5c", 0.10], [0.25, 0.75, 0.45, "#3a2d4a", 0.07], [0.5, 0.1, 0.35, "#24344a", 0.06]]) {
    const n = g.createRadialGradient(x * W, y * H, 0, x * W, y * H, r * Math.max(W, H));
    n.addColorStop(0, rgba(col, a)); n.addColorStop(1, rgba(col, 0));
    g.fillStyle = n; g.fillRect(0, 0, W, H);
  }
  let seed = 11;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const tints = ["#ffffff", "#dce6ff", "#ffeedd", "#fff6e8"];
  const n = Math.round((W * H) / 1800);
  twinkles = [];
  for (let i = 0; i < n; i++) {
    const x = rnd() * W, y = rnd() * H, m = rnd() ** 3, r = 0.25 + m * 1.0, a = 0.08 + m * 0.55;
    const col = tints[Math.floor(rnd() * tints.length)];
    if (m > 0.55 && twinkles.length < 50) { twinkles.push([x, y, r, col, a, rnd() * 6.28, 0.4 + rnd() * 1.2]); continue; }
    g.fillStyle = rgba(col, a); g.beginPath(); g.arc(x, y, r, 0, 7); g.fill();
    if (m > 0.8) { const h = g.createRadialGradient(x, y, 0, x, y, r * 5); h.addColorStop(0, rgba(col, a * 0.25)); h.addColorStop(1, rgba(col, 0)); g.fillStyle = h; g.fillRect(x - r * 5, y - r * 5, r * 10, r * 10); }
  }
}
addEventListener("resize", resize);
if (window.ResizeObserver) new ResizeObserver(resize).observe(stage);
resize();
// pointer position in stage coordinates (the stage is not at the page origin on phones)
const at = (e) => { const r = stage.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };

// Left edge of the scene: the rail, plus any open panel (the scene slides aside, never hidden).
let leftCur = 64;
const leftTarget = () => (phone() ? 0 : mode === "explore" ? 404 : document.body.classList.contains("shifted") ? 484 : 64);
const LEFT = () => leftCur;
const narrow = () => W < 1350;
// The timing strip sits under its heading, which can wrap to two lines on narrow screens.
let tlH = 192, tlHead = 28;
function measureStrip() { const tl = $("#timeline"); if (tl.offsetHeight) { tlH = tl.offsetHeight; tlHead = tl.querySelector(".tl-head").offsetHeight; } }
const TL = () => ({ x0: LEFT() + (phone() ? 56 : 72), x1: W - (phone() ? 16 : 32), y0: Math.max(H - 150, H - tlH + tlHead + 14), y1: H - (phone() ? 30 : 40) });
function panelW() { return phone() || mode === "explore" || (narrow() && document.body.classList.contains("shifted")) ? 0 : W > 1100 ? 380 : 320; }

// Called by render(): start reveal animations when something new appears.
function noteScene() {
  const key = scene ? [mode, scene.sys.planets.length, !!scene.curves.model, !!scene.curves.obs, scene.n, scene.tRel[0]].join("|") : "";
  if (key === sceneKey) return;
  const before = sceneKey.split("|");
  sceneKey = key;
  if (!scene || REDUCED) { reveal.companion = reveal.model = reveal.points = 1; return; }
  const sameData = before[4] === String(scene.n) && before[0] === mode;
  if (!sameData) reveal.points = 0;
  if (scene.sys.planets.length > 1 && (before[1] !== "2" || !sameData)) reveal.companion = 0;
  if (scene.curves.model && (before[2] !== "true" || !sameData)) reveal.model = 0;
  pulses = []; lastK = -1; zoom = null;
}

function sphere(x, y, r, color, lx, ly) {
  const g = cx.createRadialGradient(x + lx * r * 0.5, y + ly * r * 0.5, r * 0.05, x, y, r * 1.1);
  g.addColorStop(0, mix(color, "#ffffff", 0.45)); g.addColorStop(0.5, color); g.addColorStop(1, mix(color, "#05070c", 0.7));
  cx.fillStyle = g; cx.beginPath(); cx.arc(x, y, r, 0, 7); cx.fill();
}

function draw(ts) {
  const dt = Math.min(0.05, Math.max(0, (ts - (lastTs || ts)) / 1000));
  lastTs = ts; clock += dt;
  leftCur += (leftTarget() - leftCur) * (REDUCED ? 1 : 1 - Math.exp(-dt * 9));
  if (Math.abs(leftTarget() - leftCur) < 0.5) leftCur = leftTarget();
  for (const k of ["companion", "model", "points"]) reveal[k] = Math.min(1, reveal[k] + dt / (k === "model" ? 1.6 : 1.1));

  cx.clearRect(0, 0, W, H);
  if (starLayer) cx.drawImage(starLayer, 0, 0, W, H);
  for (const [x, y, r, col, a, ph, sp] of twinkles) {
    const f = REDUCED ? 1 : 0.65 + 0.35 * Math.sin(clock * sp + ph);
    cx.fillStyle = rgba(col, a * f); cx.beginPath(); cx.arc(x, y, r, 0, 7); cx.fill();
  }
  const S = scene;
  const left = LEFT(), right = W - panelW() - 32;
  measureStrip();
  const top = phone() ? 30 : 112, bottom = H - tlH - 20;
  const cxm = left + (right - left) / 2, cym = (top + bottom) / 2;
  const hasTarget = !!ST.target || mode === "explore";
  if (!hasTarget) { setLabel("#lb"); setLabel("#lc"); setLabel("#le"); setLabel("#lx"); requestAnimationFrame(draw); return; }

  // advance time: one orbit of the visible planet every ~4 s; scrubbing eases in
  if (S) {
    if (seekTo != null) {
      t += (seekTo - t) * (1 - Math.exp(-dt * (REDUCED ? 1e3 : 9)));
      if (Math.abs(seekTo - t) < 0.01) { t = seekTo; seekTo = null; }
    } else if (playing && !drag) {
      t += (S.sys.planets[0].P * S.stretch / 4) * dt * speed;
      if (t > S.t1) t = S.t0;
    }
  }

  // star: small warm core, soft corona that breathes very slightly
  const look = (mode !== "explore" && ST.target && ST.target.look) || {};
  const starCol = teffColor(look.teff || 5600);
  const starR = Math.max(8, Math.min(20, 12 * Math.sqrt(look.radius_rsun || 1)));
  const breathe = REDUCED ? 1 : 1 + 0.03 * Math.sin(clock * 0.8);
  const co = cx.createRadialGradient(cxm, cym, 0, cxm, cym, starR * 6 * breathe);
  co.addColorStop(0, rgba(starCol, 0.30)); co.addColorStop(0.2, rgba(starCol, 0.11)); co.addColorStop(1, rgba(starCol, 0));
  cx.fillStyle = co; cx.beginPath(); cx.arc(cxm, cym, starR * 6 * breathe, 0, 7); cx.fill();
  const core = cx.createRadialGradient(cxm - starR * 0.25, cym - starR * 0.25, 1, cxm, cym, starR * 1.05);
  core.addColorStop(0, mix(starCol, "#ffffff", 0.7)); core.addColorStop(0.7, starCol); core.addColorStop(1, mix(starCol, "#7a4a22", 0.35));
  cx.fillStyle = core; cx.beginPath(); cx.arc(cxm, cym, starR, 0, 7); cx.fill();
  if (searching) drawSearching(cxm, cym, Math.min((right - left) / 2 - 40, (bottom - top) / 2));
  setLabel("#lb"); setLabel("#lc"); setLabel("#le"); setLabel("#lx");
  if (!S) { requestAnimationFrame(draw); return; }

  const maybe = possiblePlanet(S);                 // only when the check warns: never fitted
  const reach = Math.max(...S.aAU.map((a, i) => a * (1 + S.sys.planets[i].e)), ...(maybe ? maybe.rings.map((r) => r.a * 1.06) : []));
  const scale = Math.max(30, Math.min((right - left) / 2 - 30, (bottom - top) / 2)) / (reach * 1.04);
  const P = ([x, y]) => [cxm + x * scale, cym - y * scale];
  const earthY = Math.min(bottom + 4, cym + Math.max(60, reach * scale * 1.04));
  cx.setLineDash([1, 6]); cx.strokeStyle = rgba(C.text, 0.18); cx.beginPath(); cx.moveTo(cxm, cym + 22); cx.lineTo(cxm, earthY); cx.stroke(); cx.setLineDash([]);
  setLabel("#le", cxm + 8, earthY - 14, "to Earth ↓");

  if (maybe) drawPossible(maybe, cxm, cym, scale, top);
  else setLabel("#lx");
  // orbits (the hidden planet's traces itself in when it is first found)
  S.sys.planets.forEach((_, i) => {
    const col = i ? C.hid : C.vis, path = orbitPath(S, i, 360);
    const upto = i ? Math.ceil(path.length * easeOut(reveal.companion)) : path.length;
    cx.strokeStyle = rgba(col, 0.26); cx.lineWidth = 1; cx.beginPath();
    path.slice(0, upto).forEach((p, k) => { const [x, y] = P(p); k ? cx.lineTo(x, y) : cx.moveTo(x, y); });
    cx.stroke();
    if (!i || reveal.companion > 0.9) {           // period written along the top of each orbit
      const top = path.reduce((a, b) => (b[1] > a[1] ? b : a));
      const [x, y] = P(top);
      cx.font = "10.5px ui-monospace, monospace"; cx.textAlign = "center"; cx.fillStyle = rgba(col, 0.75);
      cx.fillText(`${fmt(S.sys.planets[i].P, 2)} d`, x, y - 6); cx.textAlign = "start";
    }
  });
  drawScaleBar(left + (phone() ? 16 : 36), bottom - (phone() ? 4 : 56), scale);

  // planets with fading trails along their orbits, lit from the star
  const bodies = S.sys.planets.map((p, i) => {
    const xy = P(pos(S, i, t));
    const re = i === 0 && look.planet_radius_earth && ST.target ? look.planet_radius_earth[ST.target.name] : null;
    const r = i === 0 ? (re ? Math.max(4, Math.min(9, 2.5 + 1.4 * Math.sqrt(re))) : 5.5) : Math.max(6, Math.min(12, 4 + 2.4 * Math.log10(Math.max(1, p.m))));
    return { i, xy, r, col: i ? C.hid : C.vis, a: i ? easeOut(reveal.companion) : 1 };
  });
  for (const b of bodies) {
    if (b.a <= 0.01) continue;
    const period = S.sys.planets[b.i].P * S.stretch, N = 28, span = period * 0.16;
    for (let k = N; k > 0; k--) {
      const p1 = P(pos(S, b.i, t - (span * k) / N)), p2 = P(pos(S, b.i, t - (span * (k - 1)) / N));
      cx.strokeStyle = rgba(b.col, 0.45 * (1 - k / N) * b.a); cx.lineWidth = 0.6 + 1.6 * (1 - k / N);
      cx.beginPath(); cx.moveTo(p1[0], p1[1]); cx.lineTo(p2[0], p2[1]); cx.stroke();
    }
  }
  cx.lineWidth = 1;
  let lined = 0;
  if (bodies[1] && bodies[1].a > 0.01) {
    const a0 = Math.atan2(bodies[0].xy[1] - cym, bodies[0].xy[0] - cxm), a1 = Math.atan2(bodies[1].xy[1] - cym, bodies[1].xy[0] - cxm);
    const d = Math.abs(Math.atan2(Math.sin(a0 - a1), Math.cos(a0 - a1)));
    lined = Math.max(0, 1 - d / 0.25);              // 1 when lined up, 0 beyond ~14°
    cx.strokeStyle = rgba(C.hid, (0.08 + 0.35 * lined) * bodies[1].a); cx.lineWidth = 1 + lined;
    cx.beginPath(); cx.moveTo(cxm, cym); cx.lineTo(bodies[1].xy[0], bodies[1].xy[1]); cx.stroke(); cx.lineWidth = 1;
  }
  // transit pulse: a soft ring at the moment the visible planet crosses the line to Earth
  const k = nearest(S, t), kk = lastAt(S, t);
  if (kk > lastK && lastK !== -1 && playing && seekTo == null && !REDUCED) pulses.push({ k: kk, age: 0, xy: bodies[0].xy.slice() });
  lastK = kk;
  pulses = pulses.filter((p) => (p.age += dt) < 1.4);
  for (const p of pulses) {
    const f = p.age / 1.4;
    cx.strokeStyle = rgba(C.vis, 0.4 * (1 - f)); cx.lineWidth = 1;
    cx.beginPath(); cx.arc(p.xy[0], p.xy[1], 6 + 18 * easeOut(f), 0, 7); cx.stroke();
  }
  for (const b of bodies) {
    if (b.a <= 0.01) continue;
    const dx = cxm - b.xy[0], dy = cym - b.xy[1], d = Math.hypot(dx, dy) || 1;
    cx.globalAlpha = b.a; sphere(b.xy[0], b.xy[1], b.r, b.col, dx / d, dy / d); cx.globalAlpha = 1;
  }
  const planetName = mode === "explore" ? "visible planet" : (ST.target ? ST.target.name.split(" ").pop() : "b");
  const mb = S.sys.planets[0].m ?? NaN;
  setLabel("#lb", bodies[0].xy[0] + 10, bodies[0].xy[1] - 7, `${planetName}${isFinite(mb) ? ` · ${fmt(mb, 1)} M⊕` : ""} · transits`, C.muted);
  if (bodies[1]) setLabel("#lc", bodies[1].xy[0] + bodies[1].r + 6, bodies[1].xy[1] - 7, `${ST.check && ST.check.kind === "joint" && mode !== "explore" ? "companion" : "hidden"} · ${fmt(S.sys.planets[1].m, 0)} M⊕${lined > 0.5 ? " · lined up: strongest pull" : ""}`, C.hid, bodies[1].a);
  drawEdgeOn(S, left + 32, 118, starCol);
  drawTimeline(S, k);
  requestAnimationFrame(draw);
}
const easeOut = (x) => 1 - (1 - x) ** 3;

// A possible extra planet that the physics check warns about. The check only finds
// timing structure the two-planet model can't explain; it does not say where that
// planet is. So: known candidate orbits when the report carries them (from research,
// e.g. Kepler-396 d), else one generic ring just outside the outermost modelled orbit.
// Faint, dashed, no mass or fitted period: hypothetical, not part of the fit.
function possiblePlanet(S) {
  const xp = mode !== "explore" && ST.check ? ST.check.extra_planet : null;
  if (!xp || !xp.level || xp.level === "none") return null;
  const cand = xp.candidates && xp.candidates.orbits && xp.candidates.orbits.length ? xp.candidates : null;
  if (cand) {
    const rings = cand.orbits.map((o) => ({ a: Math.cbrt(S.sys.mstar * (o.period_days / 365.25) ** 2), P: o.period_days, preferred: !!o.preferred }));
    return { level: xp.level, cand, rings };
  }
  const outer = Math.max(...S.aAU.map((a, i) => a * (1 + S.sys.planets[i].e)));
  return { level: xp.level, rings: [{ a: outer * 1.3, generic: true }] };
}
const POSSIBLE_TIP = "The physics check found timing structure the two-planet model can't explain, so another planet may be there. It can't say where: this ring is a reminder, not an orbit.";
function drawPossible(M, cxm, cym, scale, top) {
  const strong = M.level === "likely";
  cx.lineWidth = 1;
  if (M.cand) {
    // candidate orbits (circles: their eccentricities differ between solutions)
    M.rings.forEach((r, j) => {
      const R = r.a * scale;
      cx.setLineDash([4, 6]); cx.strokeStyle = rgba(C.text, r.preferred ? 0.34 : 0.17);
      cx.beginPath(); cx.arc(cxm, cym, R, 0, 7); cx.stroke(); cx.setLineDash([]);
      const ang = -0.35 - 0.2 * j;                        // tags spread along the lower right
      cx.font = "10px ui-monospace, monospace"; cx.textAlign = "left";
      cx.fillStyle = rgba(C.text, r.preferred ? 0.62 : 0.42);
      cx.fillText(`~${fmt(r.P, 0)} d?`, cxm + Math.cos(ang) * R + 5, cym - Math.sin(ang) * R + 4);
    });
    const R = Math.max(...M.rings.map((r) => r.a)) * scale;
    const c = M.cand, text = `${esc(c.label || "Possible planet " + c.planet)}`;
    const html = c.link ? `<a href="${esc(c.link)}" target="_blank" rel="noopener">${text} ↗</a>` : text;
    // phones: above the rings; wider screens: off the outer ring's upper right
    if (phone()) { const w = Math.min(210, W - 32); setLabel("#lx", Math.max(LEFT() + 8, cxm - w / 2), Math.max(top - 26, cym - R - 40), html, rgba(C.text, 0.72), 1, true); }
    else setLabel("#lx", cxm + R * 0.72 + 6, cym - R * 0.72 - 30, html, rgba(C.text, 0.72), 1, true);
    $("#lx").classList.remove("one-line");
    $("#lx").title = c.orbits.map((o) => `~${fmt(o.period_days, 0)} d: ${o.source}${o.note ? ` (${o.note})` : ""}`).join("\n");
    return;
  }
  // generic: a soft band with a dashed ring, and a blurred "?" body drifting very slowly
  const R = M.rings[0].a * scale;
  const band = cx.createRadialGradient(cxm, cym, R * 0.9, cxm, cym, R * 1.1);
  band.addColorStop(0, rgba(C.text, 0)); band.addColorStop(0.5, rgba(C.text, strong ? 0.05 : 0.03)); band.addColorStop(1, rgba(C.text, 0));
  cx.fillStyle = band; cx.beginPath(); cx.arc(cxm, cym, R * 1.1, 0, 2 * Math.PI);
  cx.moveTo(cxm + R * 0.9, cym); cx.arc(cxm, cym, R * 0.9, 2 * Math.PI, 0, true); cx.fill();
  cx.setLineDash([2, 7]); cx.strokeStyle = rgba(C.text, strong ? 0.3 : 0.2);
  cx.beginPath(); cx.arc(cxm, cym, R, 0, 7); cx.stroke(); cx.setLineDash([]);
  const ang = 2.35 + (REDUCED ? 0 : clock * 0.015);
  const x = cxm + Math.cos(ang) * R, y = cym - Math.sin(ang) * R, rb = 11;
  const g = cx.createRadialGradient(x, y, 0, x, y, rb);
  g.addColorStop(0, rgba(C.text, strong ? 0.38 : 0.26)); g.addColorStop(0.6, rgba(C.text, strong ? 0.16 : 0.1)); g.addColorStop(1, rgba(C.text, 0));
  cx.fillStyle = g; cx.beginPath(); cx.arc(x, y, rb, 0, 7); cx.fill();
  cx.font = "600 11px ui-monospace, monospace"; cx.textAlign = "center"; cx.textBaseline = "middle";
  cx.fillStyle = rgba(C.text, strong ? 0.8 : 0.62); cx.fillText("?", x, y + 0.5);
  cx.textAlign = "start"; cx.textBaseline = "alphabetic";
  setLabel("#lx", x + rb + 4, y - 7, "Possible extra planet: orbit unknown", rgba(C.text, strong ? 0.7 : 0.55), 1, true);
  $("#lx").title = POSSIBLE_TIP; $("#lx").classList.add("one-line");
}

// Approximate blackbody colour of a star (K → sRGB), softened.
function teffColor(T) {
  const stops = [[3000, "#ffb27a"], [4000, "#ffcd9c"], [5000, "#ffe2bd"], [5800, "#fff0dc"], [6600, "#fbf6ff"], [8000, "#e4ebff"], [12000, "#cfdcff"]];
  if (T <= stops[0][0]) return stops[0][1];
  for (let i = 1; i < stops.length; i++) if (T <= stops[i][0]) {
    const f = (T - stops[i - 1][0]) / (stops[i][0] - stops[i - 1][0]);
    const m = mix(stops[i - 1][1], stops[i][1], f).match(/\d+/g).map(Number);
    return "#" + m.map((v) => v.toString(16).padStart(2, "0")).join("");
  }
  return stops[stops.length - 1][1];
}

function drawScaleBar(x, y, scale) {
  const au = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5].find((v) => v * scale > 50) || 5;
  const w = au * scale;
  cx.strokeStyle = rgba(C.text, 0.35); cx.lineWidth = 1;
  cx.beginPath(); cx.moveTo(x, y - 3); cx.lineTo(x, y); cx.lineTo(x + w, y); cx.lineTo(x + w, y - 3); cx.stroke();
  cx.fillStyle = C.muted; cx.font = "10.5px ui-monospace, monospace"; cx.fillText(`${au} AU`, x + w + 8, y + 3);
}

// "View from Earth": the system edge-on. The visible planet crosses the star's face
// at each transit; the hidden one passes above it (its tilt is unknown: illustrative).
function drawEdgeOn(S, x0, y0, starCol) {
  if (W - panelW() - LEFT() < 760) return;          // not enough room: skip the inset
  const w = 230, h = 96, R = 22, cxI = x0 + w / 2, cyI = y0 + h / 2 + 4;
  cx.fillStyle = "rgba(9,12,20,0.72)"; cx.strokeStyle = rgba(C.text, 0.08);
  cx.beginPath(); cx.roundRect(x0, y0, w, h, 8); cx.fill(); cx.stroke();
  cx.fillStyle = C.muted; cx.font = "10px ui-monospace, monospace";
  cx.fillText("VIEW FROM EARTH · EDGE-ON SKETCH", x0 + 10, y0 + 15);
  const reach = Math.max(...S.aAU), k = (w / 2 - 14) / reach;
  const items = S.sys.planets.map((_, i) => {
    const [x, y] = pos(S, i, t);                     // top-down: Earth is toward −y
    const front = y < 0;
    const sx = cxI + x * k * (i === 0 ? 1 : 1), sy = cyI + (i === 0 ? 0.25 * R : -1.55 * R);
    return { i, sx, sy, front, r: i === 0 ? 3 : 4, col: i ? C.hid : C.vis, a: i ? easeOut(reveal.companion) : 1 };
  });
  const drawP = (p) => { if (p.a < 0.02) return; cx.globalAlpha = p.a * (p.front ? 1 : 0.45); cx.fillStyle = p.front && p.i === 0 && Math.abs(p.sx - cxI) < R ? "#0b0e16" : p.col; cx.beginPath(); cx.arc(p.sx, p.sy, p.r, 0, 7); cx.fill(); cx.globalAlpha = 1; };
  items.filter((p) => !p.front).forEach(drawP);
  // limb-darkened star disk
  const g = cx.createRadialGradient(cxI, cyI, 0, cxI, cyI, R);
  g.addColorStop(0, mix(starCol, "#ffffff", 0.5)); g.addColorStop(0.75, starCol); g.addColorStop(1, mix(starCol, "#8a5a2a", 0.45));
  cx.fillStyle = g; cx.beginPath(); cx.arc(cxI, cyI, R, 0, 7); cx.fill();
  items.filter((p) => p.front).forEach(drawP);
  const b = items[0], transiting = b.front && Math.abs(b.sx - cxI) < R;
  cx.font = "10px ui-monospace, monospace"; cx.fillStyle = transiting ? C.vis : rgba(C.text, 0.35);
  cx.fillText(transiting ? "▼ transit: the star dims" : "", x0 + 10, y0 + h - 8);
}

// While a search runs: faint rings sweep outward through the candidate orbits.
function drawSearching(cxm, cym, rmax) {
  for (let j = 0; j < 4; j++) {
    const f = ((clock * 0.25 + j / 4) % 1);
    cx.strokeStyle = rgba(C.hid, 0.22 * Math.sin(Math.PI * f)); cx.setLineDash([2, 7]);
    cx.beginPath(); cx.arc(cxm, cym, 30 + f * rmax, 0, 7); cx.stroke(); cx.setLineDash([]);
  }
}
// index of the last transit at or before t (-1 before the first); tolerates model gaps (NaN)
function lastAt(S, t) { let k = -1; for (let i = 0; i < S.n; i++) if (S.tRel[i] <= t) k = i; return k; }
// epoch at time t, interpolated between transits so the playhead glides
function epochAt(S, t) {
  const k = lastAt(S, t);
  if (k < 0) return S.epochs[0];
  let j = k + 1; while (j < S.n && !isFinite(S.tRel[j])) j++;
  if (j >= S.n) return S.epochs[k];
  return S.epochs[k] + ((t - S.tRel[k]) / (S.tRel[j] - S.tRel[k])) * (S.epochs[j] - S.epochs[k]);
}

let placed = {};  // label boxes drawn this frame, to keep the planet labels apart
function setLabel(id, x, y, text, color, alpha = 1, html = false) {
  const el = $(id);
  if (x == null) { el.style.opacity = 0; el.style.visibility = "hidden"; delete placed[id]; return; }  // hidden: not clickable, not read out
  if (html) { if (el.dataset.html !== text) { el.innerHTML = text; el.dataset.html = text; } }
  else if (el.textContent !== text) el.textContent = text;
  const w = el.offsetWidth, limit = W - panelW() - 40;
  if (x + w > limit) x = Math.max(LEFT() + 8, x - w - 24);  // flip to the left near the edge
  for (const [k, b] of Object.entries(placed)) {             // nudge down past an overlapping label
    if (k !== id && x < b[0] + b[2] && x + w > b[0] && Math.abs(y - b[1]) < 14) y = b[1] + (y >= b[1] ? 14 : -14);
  }
  placed[id] = [x, y, w];
  el.style.visibility = "visible"; el.style.opacity = alpha; el.style.transform = `translate(${x}px, ${y}px)`;
  if (color) el.style.color = color;
}

// The timing strip. View: "oc" (O−C with the model) or "resid" (data − model in σ).
// Zoom: mouse wheel over the strip, double-click to reset. Hover shows values.
let tlView = "oc", zoom = null, hoverI = -1;

function stripGeom(S) {
  const T = TL();
  const e0 = zoom ? zoom[0] : S.epochs[0], e1 = zoom ? zoom[1] : S.epochs[S.n - 1];
  const X = (e) => T.x0 + ((e - e0) / (e1 - e0 || 1)) * (T.x1 - T.x0);
  const Xinv = (x) => e0 + ((x - T.x0) / (T.x1 - T.x0)) * (e1 - e0);
  const cur = S.curves, resid = tlView === "resid" && cur.model && cur.obs;
  const val = (i) => (resid ? (cur.obs[i] - cur.model[i]) / cur.sig[i] : cur.obs ? cur.obs[i] : cur.model[i]);
  const inView = (i) => S.epochs[i] >= e0 && S.epochs[i] <= e1;
  const vals = [];
  for (let i = 0; i < S.n; i++) if (inView(i)) { const v = val(i); if (isFinite(v)) vals.push(v); if (!resid && cur.model && isFinite(cur.model[i])) vals.push(cur.model[i]); }
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (resid) { const m = Math.max(4, Math.abs(lo), Math.abs(hi)) * 1.1; lo = -m; hi = m; }
  else { const pad = 0.12 * (hi - lo || 1); lo -= pad; hi += pad; }
  const Y = (v) => T.y1 - ((v - lo) / (hi - lo)) * (T.y1 - T.y0);
  return { T, e0, e1, X, Xinv, Y, lo, hi, resid, val, inView };
}

function drawTimeline(S, k) {
  const G = stripGeom(S), { T, X, Y, lo, hi, resid, val, inView } = G, cur = S.curves;
  cx.save();
  cx.fillStyle = "rgba(255,255,255,0.015)"; cx.fillRect(T.x0, T.y0, T.x1 - T.x0, T.y1 - T.y0);
  cx.font = "11px ui-monospace, monospace"; cx.textAlign = "right";
  // y axis
  const hours = !resid && hi - lo > 150;
  const step = resid ? (hi > 12 ? 5 : 3) : niceStep((hi - lo) / 3, hours ? 60 : 1);
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
    cx.strokeStyle = v === 0 ? rgba(C.text, 0.16) : rgba(C.text, 0.05);
    cx.setLineDash(resid && v !== 0 && Math.abs(v) === 3 ? [3, 4] : []);
    cx.beginPath(); cx.moveTo(T.x0, Y(v)); cx.lineTo(T.x1, Y(v)); cx.stroke(); cx.setLineDash([]);
    const sgn = v > 0 ? "+" : v < 0 ? "−" : "";
    const lab = v === 0 ? "0" : resid ? `${sgn}${Math.abs(v)}σ` : hours ? `${sgn}${fmt(Math.abs(v) / 60, step < 60 ? 1 : 0)} h` : `${sgn}${fmt(Math.abs(v), 0)} min`;
    cx.fillStyle = C.muted; cx.fillText(lab, T.x0 - 10, Y(v) + 4);
  }
  if (resid) { for (const v of [-3, 3]) if (v > lo && v < hi) { cx.strokeStyle = rgba(C.warn, 0.25); cx.setLineDash([3, 4]); cx.beginPath(); cx.moveTo(T.x0, Y(v)); cx.lineTo(T.x1, Y(v)); cx.stroke(); cx.setLineDash([]); } }
  // x axis: years (or years since start in the explorer)
  cx.textAlign = "center";
  const yrs = S.years, ok = (i) => isFinite(yrs[i]);
  const iA = S.epochs.findIndex((e) => e >= G.e0), iB = S.n - 1 - [...S.epochs].reverse().findIndex((e) => e <= G.e1);
  if (iA >= 0 && iB > iA && ok(iA) && ok(iB)) {
    const y0 = yrs[iA], y1 = yrs[iB], ystep = niceStep((y1 - y0) / Math.max(2, Math.min(6, (T.x1 - T.x0) / 80)) || 0.1, 1) || 1;
    const perYear = (S.epochs[iB] - S.epochs[iA]) / (y1 - y0 || 1);
    for (let y = Math.ceil(y0 / ystep) * ystep; y <= y1 + 1e-9; y += ystep) {
      const x = X(S.epochs[iA] + (y - y0) * perYear);
      cx.strokeStyle = rgba(C.text, 0.08); cx.beginPath(); cx.moveTo(x, T.y1); cx.lineTo(x, T.y1 + 4); cx.stroke();
      cx.fillStyle = C.muted;
      cx.fillText(mode === "explore" ? `${fmt(y, ystep < 1 ? 1 : 0)} yr` : fmt(y, ystep < 1 ? 1 : 0), x, T.y1 + 16);
    }
  }
  cx.beginPath(); cx.rect(T.x0, T.y0 - 8, T.x1 - T.x0, T.y1 - T.y0 + 16); cx.clip();
  const shownTo = (r) => T.x0 + (T.x1 - T.x0) * easeOut(r);
  if (!resid && cur.pub && $("#show-pub") && $("#show-pub").checked) {
    cx.strokeStyle = rgba(C.pub, 0.55); cx.lineWidth = 0.8;
    cur.pub.epochs.forEach((e, i) => { const v = cur.pub.oc_min[i]; if (e >= G.e0 && e <= G.e1 && X(e) <= shownTo(reveal.points)) { cx.beginPath(); cx.arc(X(e), Y(v), 4.5, 0, 7); cx.stroke(); } });
    cx.lineWidth = 1;
  }
  if (!resid && cur.prev && $("#show-prev") && $("#show-prev").checked) {
    cx.strokeStyle = rgba(C.model, 0.45); cx.lineWidth = 1.2; cx.setLineDash([4, 4]); cx.beginPath();
    let pen = false;
    S.epochs.forEach((e, i) => { const v = cur.prev[i], x = X(e); if (!isFinite(v) || e < G.e0 || e > G.e1) { pen = false; return; } pen ? cx.lineTo(x, Y(v)) : cx.moveTo(x, Y(v)); pen = true; });
    cx.stroke(); cx.setLineDash([]); cx.lineWidth = 1;
  }
  if (!resid && cur.model) {
    const edge = shownTo(reveal.model);
    cx.strokeStyle = mode === "explore" ? C.hid : C.model; cx.lineWidth = 1.5; cx.beginPath();
    let pen = false;
    S.epochs.forEach((e, i) => { const v = cur.model[i], x = X(e); if (!isFinite(v) || x > edge) { pen = false; return; } pen ? cx.lineTo(x, Y(v)) : cx.moveTo(x, Y(v)); pen = true; });
    cx.stroke(); cx.lineWidth = 1;
  }
  if (cur.obs) {
    const edge = shownTo(reveal.points);
    for (let i = 0; i < S.n; i++) {
      if (!inView(i)) continue;
      const x = X(S.epochs[i]), v = val(i); if (x > edge || !isFinite(v)) continue;
      const a = Math.min(0.9, 0.25 + (edge - x) / 60);
      const eb = resid ? 1 : cur.sig[i];             // error bar (1σ)
      const y1 = Y(v - eb), y2 = Y(v + eb);
      if (y1 - y2 > 3) { cx.strokeStyle = rgba(C.vis, a * 0.5); cx.beginPath(); cx.moveTo(x, y1); cx.lineTo(x, y2); cx.stroke(); }
      const out = resid && Math.abs(v) > 3;
      cx.fillStyle = out ? rgba(C.warn, a) : rgba(C.vis, a);
      cx.beginPath(); cx.arc(x, Y(v), i === hoverI ? 3.6 : 2.1, 0, 7); cx.fill();
    }
  }
  const xk = X(S.epochs[k]), xt = X(epochAt(S, t)), yv = val(k);
  const grad = cx.createLinearGradient(0, T.y0, 0, T.y1);
  grad.addColorStop(0, rgba(C.text, 0)); grad.addColorStop(0.5, rgba(C.text, 0.35)); grad.addColorStop(1, rgba(C.text, 0));
  cx.strokeStyle = grad; cx.beginPath(); cx.moveTo(xt, T.y0 - 6); cx.lineTo(xt, T.y1); cx.stroke();
  if (isFinite(yv)) {
    for (const p of pulses) if (p.k === k) { cx.strokeStyle = rgba(C.model, 0.4 * (1 - p.age / 1.4)); cx.beginPath(); cx.arc(xk, Y(yv), 6 + 10 * easeOut(p.age / 1.4), 0, 7); cx.stroke(); }
    cx.strokeStyle = C.model; cx.lineWidth = 1.6; cx.beginPath(); cx.arc(xk, Y(yv), 5.5, 0, 7); cx.stroke();
  }
  cx.restore();
  const oc = cur.obs ? cur.obs[k] : cur.model[k];
  const yr = S.years && mode !== "explore" ? ` · ${fmt(S.years[k], 2)}` : "";
  const late = oc >= 0, amount = Math.abs(oc) >= 90 ? `${fmt(Math.abs(oc) / 60, 1)} h` : `${fmt(Math.abs(oc), 1)} min`;
  const title = `Transit timing · <b>transit ${S.epochs[k]}${yr} · ${late ? "+" : "−"}${amount} ${late ? "late" : "early"}</b>` +
    (zoom ? ` <button class="btn small" id="unzoom">Reset zoom</button>` : "");
  if ($("#tl-title").dataset.html !== title) { $("#tl-title").dataset.html = title; $("#tl-title").innerHTML = title; const u = $("#unzoom"); if (u) u.onclick = () => { zoom = null; }; }
}
function niceStep(raw, unit) {
  const x = raw / unit, p = 10 ** Math.floor(Math.log10(x)), m = x / p;
  return unit * p * (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10);
}

// --- strip interaction: scrub, hover, zoom, keys
const inStrip = (e) => { if (!scene) return false; const p = at(e), T = TL(); return p.y > T.y0 - 24 && p.y < T.y1 + 24 && p.x > T.x0 - 10 && p.x < T.x1 + 10; };
cv.addEventListener("pointerdown", (e) => { if (inStrip(e)) { drag = true; seek(e); } });
addEventListener("pointermove", (e) => { if (drag) seek(e); hover(e); });
addEventListener("pointerup", () => { drag = false; });
cv.addEventListener("dblclick", (e) => { if (inStrip(e)) zoom = null; });
cv.addEventListener("wheel", (e) => {
  if (!inStrip(e)) return;
  e.preventDefault();
  const S = scene, G = stripGeom(S), ex = G.Xinv(at(e).x);
  const full = [S.epochs[0], S.epochs[S.n - 1]];
  const f = Math.exp(e.deltaY * 0.0015);
  let a = ex - (ex - G.e0) * f, b = ex + (G.e1 - ex) * f;
  if (b - a < 8) return;
  if (a < full[0]) { b += full[0] - a; a = full[0]; }
  if (b > full[1]) { a -= b - full[1]; b = full[1]; }
  zoom = b - a >= full[1] - full[0] - 1e-6 ? null : [Math.max(full[0], a), Math.min(full[1], b)];
}, { passive: false });
function nearestInView(S, x) {
  const G = stripGeom(S); let best = -1, d = 1e9;
  for (let i = 0; i < S.n; i++) { if (!G.inView(i)) continue; const dd = Math.abs(G.X(S.epochs[i]) - x); if (dd < d) { d = dd; best = i; } }
  return d < 14 ? best : -1;
}
function hover(e) {
  const tip = $("#tip");
  if (!scene || drag || !inStrip(e)) { hoverI = -1; tip.hidden = true; return; }
  const S = scene, i = nearestInView(S, at(e).x);
  hoverI = i;
  if (i < 0) { tip.hidden = true; return; }
  const cur = S.curves, rows = [[`Transit ${S.epochs[i]}`, mode === "explore" ? `${fmt(S.years[i], 2)} yr` : fmt(S.years[i], 3)]];
  if (cur.obs) rows.push(["O − C", `${fmt(cur.obs[i], 1)} ± ${fmt(cur.sig[i], 1)} min`]);
  if (cur.model && isFinite(cur.model[i])) rows.push([mode === "explore" ? "Simulated" : "Model", `${fmt(cur.model[i], 1)} min`]);
  if (cur.obs && cur.model && isFinite(cur.model[i])) rows.push(["Residual", `${fmt((cur.obs[i] - cur.model[i]) / cur.sig[i], 2)} σ`]);
  tip.innerHTML = rows.map(([a, b]) => `<span>${a}</span><span>${b}</span>`).join("");
  tip.hidden = false;
  const G = stripGeom(S), x = G.X(S.epochs[i]);
  tip.style.transform = `translate(${Math.max(8, Math.min(x + 14, W - 230))}px, ${TL().y0 - 96}px)`;
}
function stepTransit(d) {
  const S = scene; if (!S) return;
  let k = nearest(S, seekTo ?? t) + d;
  while (k >= 0 && k < S.n && !isFinite(S.tRel[k])) k += d;
  if (k < 0 || k >= S.n) return;
  seekTo = S.tRel[k]; setPlaying(false);
}
function seek(e) {
  const S = scene, G = stripGeom(S);
  const ep = G.Xinv(Math.min(G.T.x1, Math.max(G.T.x0, at(e).x)));
  let best = 0;
  S.epochs.forEach((x, i) => { if (isFinite(S.tRel[i]) && Math.abs(x - ep) < Math.abs(S.epochs[best] - ep)) best = i; });
  seekTo = S.tRel[best];
  setPlaying(false);
}
function setPlaying(on) { playing = on; $("#play").textContent = on ? "❚❚ Pause" : "▶ Play"; }
$("#play").onclick = () => setPlaying(!playing);
$$("[data-speed]").forEach((b) => { b.onclick = () => { speed = +b.dataset.speed; $$("[data-speed]").forEach((x) => x.classList.toggle("on", x === b)); if (!playing) setPlaying(true); }; });

// --------------------------------------------------------------- words
function massPhrase(m) {
  if (m >= 60) return `${fmt(m / 317.8, 2)}-Jupiter-mass planet`;
  if (m >= 25) return "Neptune-mass planet";
  if (m >= 2) return "super-Earth";
  return "Earth-mass planet";
}
function resonancePhrase(ratio) {
  const j = Math.max(2, Math.round(ratio / (ratio - 1)));
  const off = ratio / (j / (j - 1)) - 1;
  const name = `${j}:${j - 1}`;
  if (Math.abs(off) < 0.005) return `in the ${name} resonance with`;
  if (Math.abs(off) < 0.05) return `just ${off > 0 ? "outside" : "inside"} the ${name} resonance with`;
  if (Math.abs(off) < 0.15) return `near the ${name} resonance with`;
  return "away from any strong resonance with";
}
function systemTitle(tg) {
  const other = (tg.system || []).map((r) => r.pl_name).find((n) => !n.startsWith(tg.host));
  return other ? other.replace(/\s+[a-z]$/, "") : tg.host;
}
function knownNear(periodDays) {
  const rows = (ST.target && ST.target.system) || [];
  let best = null;
  for (const r of rows) {
    const p = parseFloat(r.pl_orbper);
    if (r.pl_name === ST.target.name || !isFinite(p)) continue;
    if (Math.abs(p / periodDays - 1) < 0.05 && (!best || Math.abs(p - periodDays) < Math.abs(parseFloat(best.pl_orbper) - periodDays))) best = r;
  }
  return best;
}

// Plain-language explanations for the few technical words on screen (hover, focus or tap).
const TERMS = {
  chi2: "χ² (chi-squared): how far the model's transit times are from the measured ones, in units of their error bars, squared and summed. A good fit has χ² close to the expected value (roughly one per transit).",
  osc: "Osculating: the orbit at one reference moment. The planets keep tugging on each other, so this period differs slightly from the long-run average that catalogues list.",
  ratio: "The hidden planet's orbital period divided by the visible planet's. Near simple ratios like 2:1 or 3:2 the tugs add up, so the timing shifts grow.",
  fams: "Hidden planets at different period ratios (near 2:1, 3:2, …) can produce similar timing patterns. Each of these families is refitted with an exact N-body simulation; Δχ² shows how much worse each one fits than the best.",
  net: "The neural network's quick first estimate (68% range), before the exact physics check. The final error bars are narrower.",
  oc: "O − C: observed minus calculated. How early (−) or late (+) each transit came compared with a perfectly regular orbit.",
};
const term = (text, key) => `<span class="term" tabindex="0" data-tip="${esc(TERMS[key])}">${text}</span>`;
// The static demo (deploy/hf-space) sets window.TTVCOMPANION_DEMO (UMBRA_DEMO in older
// builds): precomputed examples, no server.
const DEMO = () => window.TTVCOMPANION_DEMO || window.UMBRA_DEMO || null;
const demoFoot = () => (DEMO() ? `<div class="note demo-foot">Demo: a precomputed analysis. <button class="linkish" data-demo-examples>See the other example</button> · to analyse any star, install the full version (<code>pip install "ttv-companion-finder[all] @ git+https://github.com/victoria-lpt/umbra"</code>).</div>` : "");
const mcmcNote = () => (DEMO() ? "The full version can also run MCMC for proper error bars." : "For proper error bars, run MCMC from the report (<code>examples/mcmc_from_check.py</code>).");

// --------------------------------------------------------------- panels
function render() {
  scene = buildScene();
  if (scene) t = Math.max(scene.t0, Math.min(t, scene.t1)) || scene.t0;
  noteScene();
  const tg = ST.target, tr = ST.transits, ck = ST.check;
  const exploring = mode === "explore";
  $("#empty").hidden = !!tg || exploring;
  for (const id of ["#timeline", "#actions", "#hint"]) $(id).hidden = !scene;
  $("#result").hidden = !tg || exploring;
  document.body.classList.toggle("no-target", !tg && !exploring);
  $("#report-btn").hidden = exploring || !tr;
  $$('.actions [data-drawer="star"]').forEach((b) => { b.hidden = exploring; });

  // header
  if (exploring) {
    $("#eyebrow").textContent = "TTV Companion Finder · Orrery explorer";
    $("#title").textContent = "What a hidden planet does";
    $("#sub").textContent = SIM && !SIM.error ? `${SIM.t_rel.length} transits simulated with ${SIM.backend} (exact N-body)` : "";
  } else if (tg) {
    $("#eyebrow").textContent = `TTV Companion Finder · ${tg.host}`;
    $("#title").textContent = systemTitle(tg);
    if (tr) {
      const y0 = Math.floor(tr.year[0]), y1 = Math.floor(tr.year[tr.year.length - 1]);
      const sig = [...tr.sigma_min].sort((a, b) => a - b)[Math.floor(tr.n / 2)];
      $("#sub").textContent = `${tr.n} transits of ${tg.name} · ${y0}–${y1} · σ ≈ ${fmt(sig, 1)} min`;
    } else $("#sub").textContent = `${tg.name} · P = ${fmt(tg.period, 4)} d · M★ = ${fmt(tg.mstar, 2)} M☉`;
  } else { $("#eyebrow").textContent = ""; $("#title").textContent = ""; $("#sub").textContent = ""; }

  // legend
  const leg = [];
  if (!exploring && tr) leg.push(`<span><i style="background:${C.vis};height:6px;width:6px;border-radius:50%"></i>measured</span>`);
  if (!exploring && ST.fit) leg.push(`<span><i style="background:${C.model}"></i>best-fit model</span>`);
  if (exploring) leg.push(`<span><i style="background:${C.hid}"></i>simulated</span>`);
  if (!exploring && ST.fit) leg.unshift(`<span class="seg"><button data-view="oc" class="${tlView === "oc" ? "on" : ""}" title="${esc(TERMS.oc)}">O − C</button><button data-view="resid" class="${tlView === "resid" ? "on" : ""}" title="Data minus the best-fit model, in units of each transit's error bar (σ)">Residuals</button></span>`);
  if (!ST.fit && tlView === "resid") tlView = "oc";
    if (!exploring && ST.previous && ST.fit) leg.push(`<label title="The result before this one, for comparison"><input type="checkbox" id="show-prev" ${$("#show-prev") && !$("#show-prev").checked ? "" : "checked"} style="accent-color:${C.model}"> previous (${esc(ST.previous.label)})</label>`);
  if (!exploring && ST.published) leg.push(`<label><input type="checkbox" id="show-pub" ${$("#show-pub") && $("#show-pub").checked ? "checked" : ""} style="accent-color:${C.pub}"> published</label>`);
  $("#legend").innerHTML = leg.join("");
  $$("[data-view]").forEach((b) => { b.onclick = () => { tlView = b.dataset.view; render(); }; });

  if (exploring) setHTML($("#explore-summary"), explorePanel());
  else { setHTML($("#result"), resultPanel()); drawCompanionMini(); }
  $("#hint").textContent = exploring
    ? "Each transit of the visible planet happens when it crosses the line to Earth. Move the hidden planet and watch the timing pattern change."
    : ST.fit
      ? "Every time the visible planet crosses the line to Earth, it transits. The hidden planet's pull makes it arrive early or late — drag along the timeline to see where the companion was each time."
      : "Each dot is one transit: how early or late it came compared with a perfectly regular orbit.";

  // rail state
  const done = { star: !!tg, transits: !!tr, search: !!ck, export: exported && !!ck };
  const next = !tg ? "star" : !tr ? "transits" : !ck ? "search" : "export";
  $$(".rail button[data-drawer]").forEach((b) => {
    const k = b.dataset.drawer;
    b.classList.toggle("done", done[k]); b.classList.toggle("next", !exploring && k === next && !done[k]);
    b.querySelector(".step").textContent = done[k] ? "✓" : { star: 1, transits: 2, search: 3, export: 4 }[k];
  });
  $$(".rail .view").forEach((b) => b.classList.toggle("active", location.hash === b.dataset.go));
  fillDrawers();
  bindPanelButtons();
}

function resultPanel() {
  const tg = ST.target, tr = ST.transits, ck = ST.check;
  if (!tg) return "";
  if (!tr) {
    return `<div class="badge" style="--c:${C.vis}">Next · transit times</div>
      <div class="big">Load or measure the transit times of ${esc(tg.name)}.</div>
      <div class="kv"><span>Period</span><span>${fmt(tg.period, 5)} d</span><span>Depth</span><span>${fmt(tg.depth_ppm, 0)} ppm</span>
      <span>Duration</span><span>${fmt(tg.duration_h, 2)} h</span><span>Star mass</span><span>${fmt(tg.mstar, 2)} M☉</span></div>
      <div class="cta"><button class="btn solid" data-drawer="transits">Transit times</button></div>`;
  }
  const pg = ST.periodogram;
  const ptp = Math.max(...tr.oc_min) - Math.min(...tr.oc_min);
  const sig = [...tr.sigma_min].sort((a, b) => a - b)[Math.floor(tr.n / 2)];
  const amp = ptp / 2 >= 90 ? `${fmt(ptp / 120, 1)} hours` : `${fmt(ptp / 2, 0)} minutes`;
  if (!ck) {
    const periodic = pg.of === "raw" && pg.peak_fap < 1e-3;
    return `<div class="badge" style="--c:${C.vis}">Transit timing · no search yet</div>
      <div class="big">${esc(tg.name)} arrives up to ${amp} early or late${periodic ? `, in a pattern that repeats every ~${fmt(pg.peak_period, 0)} days` : ""} — ${ptp / 2 > 5 * sig ? `far more than its ${fmt(sig, 1)}-minute timing errors` : `comparable to its ${fmt(sig, 1)}-minute timing errors`}.</div>
      <div class="kv"><span>Transits</span><span>${tr.n}</span><span>Timing error (median)</span><span>${fmt(sig, 1)} min</span>
      <span>TTV peak-to-peak</span><span class="v">${ptp >= 120 ? fmt(ptp / 60, 1) + " h" : fmt(ptp, 1) + " min"}</span>
      <span>Strongest period</span><span>${fmt(pg.peak_period, 0)} d</span><span>False-alarm probability</span><span>${pg.peak_fap < 1e-6 ? "< 1e-6" : pg.peak_fap.toExponential(1)}</span>
      ${ST.companion_transits ? `<span>Companion's transits</span><span class="h">${ST.companion_transits.n} · fitted too</span>` : ""}</div>
      <div class="cta"><button class="btn solid" data-drawer="search">Search for a hidden planet</button></div>`;
  }
  if (ck.kind === "joint") return jointPanel(tg, ck);
  const c = { ...(ck.companion || {}) };
  // Show the companion actually simulated in the best fit (osculating elements at the
  // reference time), the same kind of period the archive lists.
  if (ST.fit && ST.fit.system.planets[1]) { c.period_days = ST.fit.system.planets[1].P; c.osculating = true; }
  const verdictC = { confirmed: C.good, ambiguous: C.warn, "poor fit": C.bad }[ck.verdict];
  const badge = { confirmed: "One hidden planet · fits", ambiguous: "Ambiguous · several orbits fit", "poor fit": "Poor fit · something is missing" }[ck.verdict];
  let big;
  const desc = c.mass_earth ? `${massPhrase(c.mass_earth)} on a ${fmt(c.period_days, 1)}-day orbit, ${resonancePhrase(c.ratio)} ${esc(tg.name.split(" ").pop())},` : "";
  if (ck.verdict === "confirmed") big = `A ${desc} explains every transit to within the error bars.`;
  else if (ck.verdict === "ambiguous") big = `More than one hidden-planet orbit explains the transits about equally well. The best is a ${desc.replace(/,$/, "")}.`;
  else big = "No single hidden planet explains these transits. Something the two-planet model lacks is likely: another planet, or error bars that are too small.";
  const known = c.period_days ? knownNear(c.period_days) : null;
  const notes = [];
  if (ST.fit && ST.fit.mismatch) notes.push(`<div class="note warn">Re-simulating the best fit gives χ² = ${fmt(ST.fit.chi2, 1)}, not the reported ${fmt(ST.fit.reported_chi2, 1)}: the config or stellar mass probably differs from the run that made this report, so the curves may be off.</div>`);
  const xp = ck.extra_planet;
  if (xp && xp.level !== "none") notes.push(`<div class="banner ${xp.level}" role="status"><b>${xp.level === "likely" ? "This system may have another planet that the two-planet model does not include; the companion estimate below may be wrong." : "Another planet is possible; treat the companion estimate below with caution."}</b><span>${esc(xp.reason || xp.note)}</span></div>`);
  if (ck.verdict === "poor fit") notes.push(`<div class="note">Best attempt below, for reference only: don't quote it as a detection.${ck.jitter ? "" : " Try the jitter option in step 3."}</div>`);
  if (ck.verdict === "confirmed") notes.push(`<div class="note">Best-fit values from the exact N-body fit${ST.posterior ? "; the 68% ranges are the network's first guess (wider than the final error bars)" : ""}. ${mcmcNote()}</div>`);
  // bars: how much worse each family fits than the best (Δχ²); the best fills the bar
  const bestChi = Math.min(...ck.families.map((f) => f.chi2 ?? Infinity));
  const dmax = Math.max(1, ...ck.families.map((f) => (f.chi2 != null ? f.chi2 - bestChi : 0)));
  const fams = ck.families.slice().sort((a, b) => (a.chi2 ?? 1e12) - (b.chi2 ?? 1e12)).map((f) => {
    const d = f.chi2 != null ? f.chi2 - bestChi : null;
    const w = d == null ? 0 : 100 * (1 - Math.log10(1 + d) / Math.log10(1 + dmax)) * 0.92 + (d === 0 ? 8 : 0);
    const lab = d == null ? "no fit" : d === 0 ? "best" : `+${d >= 1000 ? fmt(d / 1000, 1) + "k" : fmt(d, 0)}`;
    return `<div class="fam ${f.status}" title="χ² = ${f.chi2 != null ? fmt(f.chi2, 1) : "–"}"><span>${esc(f.name)}</span><span class="bar"><i style="width:${Math.max(2, w)}%"></i></span><span>${lab}</span></div>`;
  }).join("");
  const pr = ST.posterior;
  const rng = (k, d, unit) => (pr ? `<small title="${esc(TERMS.net)}">network 68%: ${fmt(pr[k][0], d)}–${fmt(pr[k][2], d)}${unit}</small>` : "");
  return `<div class="badge" style="--c:${verdictC}">${badge}</div>
    <div class="big">${big}</div>${notes.join("")}
    <div class="kv">
      <span>Mass</span><span class="h">${fmt(c.mass_earth, 0)} M⊕${rng("mass_earth", 0, " M⊕")}</span>
      <span>Period${c.osculating ? ` (${term("osculating", "osc")})` : ""}</span><span class="h">${fmt(c.period_days, 2)} d${rng("period_days", 2, " d")}</span>
      <span>${term("Period ratio", "ratio")}</span><span>${fmt(c.ratio, 3)}</span>
      <span>Eccentricity</span><span>${fmt(c.ecc, 3)}${rng("ecc", 2, "")}</span>
      <span>${term("χ²", "chi2")} / expected</span><span>${fmt(c.chi2, 0)} / ${ck.dof}</span>
      ${ck.jitter ? `<span>Extra timing error</span><span>${fmt(ck.families.find((f) => f.status === "best").jitter_min, 1)} min</span>` : ""}
      ${ST.previous && ST.previous.companion ? `<span>Previous run (${esc(ST.previous.label)})</span><span>${esc(ST.previous.verdict)} · ${fmt(ST.previous.companion.mass_earth, 0)} M⊕ · ${fmt(ST.previous.companion.period_days, 2)} d</span>` : ""}
      ${known ? `<span>Known: ${esc(known.pl_name)}</span><span class="p">${fmt(+known.pl_bmasse, 0)} M⊕ · ${fmt(+known.pl_orbper, 2)} d</span>` : ""}
    </div>
    <div class="fams"><div class="eyebrow" style="margin-bottom:8px">${term("Period-ratio families", "fams")} · Δχ² vs best</div>${fams}</div>${demoFoot()}`;
}

// Both planets transit: the physics check fitted their transit times together.
function jointPanel(tg, ck) {
  const c = { ...(ck.companion || {}) };
  if (ST.fit && ST.fit.system.planets[1]) { c.period_days = ST.fit.system.planets[1].P; c.osculating = true; }
  const known = c.period_days ? knownNear(c.period_days) : null;
  const cName = known ? esc(known.pl_name) : "the companion", bName = esc(tg.name);
  const badge = ck.fits ? "Both planets fitted · fits" : "Both planets fitted · poor fit";
  const big = ck.fits
    ? `Fitted together, ${bName} and ${cName} (a ${massPhrase(c.mass_earth)} on a ${fmt(c.period_days, 1)}-day orbit) explain every transit of both planets to within the error bars.`
    : `Fitted together, ${bName} and ${cName} can't explain every transit on their own: some arrive far from where the two-planet model puts them.`;
  const notes = [];
  if (ST.fit && ST.fit.mismatch) notes.push(`<div class="note warn">Re-simulating the best fit gives χ² = ${fmt(ST.fit.chi2, 1)}, not the reported ${fmt(ST.fit.reported_chi2, 1)}: the config or stellar mass probably differs from the run that made this report, so the curves may be off.</div>`);
  const xp = ck.extra_planet;
  if (xp && xp.level !== "none") notes.push(`<div class="banner ${xp.level}" role="status"><b>${xp.level === "likely" ? "This system may have another planet that the two-planet model does not include; the masses below may be wrong." : "Another planet is possible; treat the masses below with caution."}</b><span>${esc(xp.reason || xp.note)}</span></div>`);
  else if (!ck.fits) notes.push(`<div class="note">Something the two-planet model lacks: another planet, or error bars that are too small.${ck.jitter ? "" : " Try the jitter option in step 3."} Best attempt below, for reference only.</div>`);
  if (ck.fits) notes.push(`<div class="note">Best-fit values from the exact N-body fit of both planets. ${mcmcNote().replace(" (<code>examples/mcmc_from_check.py</code>)", "")}</div>`);
  const chi = (x, n) => `${fmt(x, 0)} / ${n}`;
  return `<div class="badge" style="--c:${ck.fits ? C.good : C.bad}">${badge}</div>
    <div class="big">${big}</div>${notes.join("")}
    <div class="kv">
      <span>Companion mass</span><span class="h">${fmt(c.mass_earth, 1)} M⊕</span>
      <span>Companion period${c.osculating ? ` (${term("osculating", "osc")})` : ""}</span><span class="h">${fmt(c.period_days, 2)} d</span>
      <span>${term("Period ratio", "ratio")}</span><span>${fmt(c.ratio, 3)}</span>
      <span>Companion eccentricity</span><span>${fmt(c.ecc, 3)}</span>
      <span>${bName} mass</span><span class="v">${fmt(ck.planet_b.mass_earth, 1)} M⊕</span>
      <span>χ² ${bName} / transits</span><span>${chi(ck.chi2_b, ck.n_b)}</span>
      <span>χ² companion / transits</span><span>${chi(ck.chi2_c, ck.n_c)}</span>
      <span>${term("χ²", "chi2")} total / expected</span><span>${chi(ck.chi2, ck.dof)}</span>
      ${ck.jitter ? `<span>Extra timing error</span><span>${fmt(ck.jitter_min, 1)} min</span>` : ""}
      ${ST.previous && ST.previous.companion ? `<span>Previous run (${esc(ST.previous.label)})</span><span>${esc(ST.previous.verdict)} · ${fmt(ST.previous.companion.mass_earth, 0)} M⊕ · ${fmt(ST.previous.companion.period_days, 2)} d</span>` : ""}
      ${known ? `<span>Known: ${esc(known.pl_name)}</span><span class="p">${known.pl_bmasse ? fmt(+known.pl_bmasse, 0) + " M⊕ · " : ""}${fmt(+known.pl_orbper, 2)} d</span>` : ""}
    </div>
    ${ST.fit && ST.fit.companion ? `<div class="fams"><div class="eyebrow">${known ? cName : "Companion"}'s transits · O − C</div><div class="plot mini" id="p-cmini"></div>
    <p class="mini-cap">Dots: measured (1σ bars); line: the joint best fit. The timeline below shows ${bName}.</p></div>` : ""}${demoFoot()}`;
}

// The companion's O−C with the joint fit's model, in the result panel.
function drawCompanionMini() {
  const el = $("#p-cmini"), cf = ST.fit && ST.fit.companion;
  if (!el || !cf || el.classList.contains("js-plotly-plot")) return;
  const all = [...cf.oc_min, ...cf.curve_oc_min].filter(isFinite);
  const hours = Math.max(...all) - Math.min(...all) > 150, k = hours ? 1 / 60 : 1;
  const sc = (a) => a.map((v) => (v == null || !isFinite(v) ? null : v * k));
  Plotly.react(el, [
    { x: cf.curve_year, y: sc(cf.curve_oc_min), mode: "lines", line: { color: C.model, width: 1.4 }, hoverinfo: "skip" },
    { x: cf.year, y: sc(cf.oc_min), mode: "markers", marker: { color: C.hid, size: 5 },
      error_y: { type: "data", array: sc(cf.sigma_min), color: rgba(C.hid, 0.5), thickness: 1, width: 0 },
      customdata: cf.resid_sigma, hovertemplate: `%{x:.2f}<br>%{y:.${hours ? 2 : 1}f} ${hours ? "h" : "min"}<br>%{customdata:.1f}σ from the model<extra></extra>` },
  ], { ...PL, height: 170, plot_bgcolor: "rgba(0,0,0,0)", margin: { l: 44, r: 6, t: 6, b: 26 }, font: { color: C.text, size: 10.5 },
    xaxis: { ...AX, mirror: false, tickformat: "d" }, yaxis: { ...AX, mirror: false, title: { text: hours ? "O − C [h]" : "O − C [min]", font: { size: 10.5 } } } },
  { displayModeBar: false, responsive: true });
}

function explorePanel() {
  if (!SIM) return `<div class="badge">Simulating…</div>`;
  if (SIM.error) return `<div class="badge" style="--c:${C.bad}">Unstable</div><div class="big">${esc(SIM.error)}</div>`;
  const v = sliderValues();
  const a = Math.cbrt(v.m_star * ((v.p_b * v.ratio) / 365.25) ** 2);
  return `<div class="badge" style="--c:${C.hid}">Simulated system</div>
    <div class="big">The visible planet's transits shift by up to ${fmt(SIM.ptp_min / 2, 1)} minutes, repeating every ${SIM.super_period < 1e5 ? fmt(SIM.super_period, 0) + " days" : "— (exact resonance)"}.</div>
    <div class="kv"><span>TTV peak-to-peak</span><span class="h">${fmt(SIM.ptp_min, 1)} min</span>
    <span>Nearest resonance</span><span>${SIM.resonance} (Δ = ${SIM.offset >= 0 ? "+" : ""}${fmt(SIM.offset, 3)})</span>
    <span>Super-period</span><span>${SIM.super_period < 1e5 ? fmt(SIM.super_period, 0) + " d" : "∞"}</span>
    <span>Hidden planet</span><span>${fmt(10 ** v.m_c, 1)} M⊕ · ${fmt(v.p_b * v.ratio, 2)} d · ${fmt(a, 3)} AU</span></div>
    <div class="note" style="margin-top:14px">Transit times are exact N-body; the orbit view is a Keplerian sketch with bodies enlarged.</div>`;
}

// Replace a panel's content only when it changed, and let it fade in.
function setHTML(el, html) {
  if (el.dataset.html === html) return;
  el.dataset.html = html; el.innerHTML = html;
  el.classList.remove("enter"); void el.offsetWidth; el.classList.add("enter");
}

function bindPanelButtons() {
  $$("[data-drawer]").forEach((b) => { b.onclick = () => openDrawer(b.dataset.drawer); });
  $$("[data-demo-examples]").forEach((b) => { b.onclick = () => DEMO() && DEMO().examples(); });
  const sp = $("#show-pub"); if (sp) sp.onchange = () => {};
}

// --------------------------------------------------------------- drawers
function openDrawer(name) {
  if (mode === "explore") location.hash = "#/";
  $$(".drawer").forEach((d) => d.classList.toggle("open", d.id === "d-" + name && !d.classList.contains("open")));
  document.body.classList.toggle("shifted", $$(".drawer.open").some((d) => d.id !== "d-explore"));
  $$(".rail button[data-drawer]").forEach((b) => b.classList.toggle("open", $("#d-" + b.dataset.drawer).classList.contains("open")));
}
function closeDrawers() {
  $$(".drawer").forEach((d) => { if (d.id !== "d-explore") d.classList.remove("open"); });
  $$(".rail button").forEach((b) => b.classList.remove("open"));
  document.body.classList.remove("shifted");
}
$$("[data-close]").forEach((b) => { b.onclick = closeDrawers; });
$$("[data-go]").forEach((b) => { b.onclick = () => { location.hash = b.dataset.go; }; });
$$(".tabs").forEach((tabs) => tabs.querySelectorAll("button").forEach((b) => {
  b.onclick = () => {
    tabs.querySelectorAll("button").forEach((x) => { x.classList.toggle("on", x === b); $("#" + x.dataset.tab).hidden = x !== b; });
  };
}));

function status(id, text, kind) { const el = $(id); el.hidden = !text; el.textContent = text || ""; el.className = "status" + (kind ? " " + kind : ""); }

function fillDrawers() {
  const tg = ST.target;
  $("#system").innerHTML = tg ? `<div><span class="eyebrow">Known planets around ${esc(tg.host)}</span><span></span></div>` + tg.system.map((r) =>
    `<div><span>${esc(r.pl_name)} <span style="color:var(--muted)">· ${esc(r.discoverymethod)}</span></span><span>${fmt(+r.pl_orbper, 2)} d · ${r.pl_bmasse ? fmt(+r.pl_bmasse, 0) + " M⊕" : "–"}</span></div>`).join("") : "";
  if (tg && !$("#f-mstar").dataset.touched) $("#f-mstar").value = fmt(tg.mstar, 2);
  $("#tex").textContent = ST.check ? ST.check.latex : "Run the search first.";
  const ct = ST.companion_transits;
  $("#companion-box").hidden = !ST.transits;
  $("#cclear").hidden = !ct;
  $("#cload").textContent = ct ? "Replace companion" : "Load companion";
  $("#joint-note").hidden = !ct;
  if (ct && $("#s-companion").hidden) status("#s-companion", `Loaded ${ct.n} transits (${ct.source.split("/").pop()}). The search will fit both planets.`, "ok");
  if (!ct && $("#s-companion").classList.contains("ok")) status("#s-companion", "");
  const rep = reproRows().map(([k, v]) => `<div><span>${esc(k)}</span><span>${esc(v)}</span></div>`).join("");
  $("#repro").innerHTML = rep; $("#repro2").innerHTML = rep;
}
function reproRows() {
  const r = ST.run || {};
  return [["Transit times", ST.transits ? ST.transits.source : "–"],
    ...(ST.companion_transits ? [["Companion's transit times", ST.companion_transits.source]] : []), ["Model", r.model || (r.report_file ? "– (report opened from file)" : "–")],
    ["Report file", r.report_file || "–"], ["Config", r.cfg_path || "–"], ["Stellar mass", r.m_star ? fmt(r.m_star, 3) + " M☉" : "–"],
    ["Posterior samples", r.n ? String(r.n) : "–"], ["Sampling seed", r.model ? "0" : "–"]];
}

async function loadFiles() {
  files = await api("/api/files");
  const opt = (arr, none) => (none ? `<option value="">${none}</option>` : "") + arr.map((p) => `<option>${esc(p)}</option>`).join("");
  $("#f-tfile").innerHTML = opt(files.transits, "choose a file…");
  $("#f-cfile").innerHTML = opt(files.transits, "choose a file…");
  $("#f-rfile").innerHTML = opt(files.reports, "choose a report…");
  $("#f-rcfg").innerHTML = opt(files.configs);
  $("#f-tcfg").innerHTML = opt(files.configs);
  guessConfig(); trainCmd();
  await loadModels();
}
let modelsFor = null;
async function loadModels() {
  models = await api("/api/models");
  modelsFor = ST.transits ? ST.transits.n + "|" + ST.transits.period : "";
  const keep = $("#f-model").value;
  const label = (m) => `${m.recommended ? "★ " : ""}${m.name}${m.suits === false ? " — doesn't cover this star" : ""}${!m.passed ? " — not calibrated" : ""}`;
  $("#f-model").innerHTML = models.length ? models.map((m) => `<option value="${esc(m.path)}" ${m.suits === false ? 'class="dim"' : ""}>${esc(label(m))}</option>`).join("") : `<option value="">${DEMO() ? "searches need the full version (not this demo)" : "no trained models in models/"}</option>`;
  const rec = models.find((m) => m.recommended);
  $("#f-model").value = models.some((m) => m.path === keep) && keep ? keep : rec ? rec.path : models.length ? models[0].path : "";
  gate();
}
function gate() {
  const m = models.find((x) => x.path === $("#f-model").value);
  const g = $("#gate");
  if (!m) { g.className = "gate fail"; g.innerHTML = DEMO() ? "This demo shows precomputed examples only. Install the full version to search other stars." : "No trained models. See Models (bottom of the left rail)."; $("#override-row").hidden = true; return; }
  const r = m.ranges || {};
  const lines = [];
  if (m.recommended) lines.push(`<span class="pass">★ Recommended for this star</span>`);
  lines.push(m.passed ? `<span class="pass">✓ Calibration passed: credible intervals are trustworthy on held-out simulations${m.scope && m.scope.startsWith("local") ? " (local check)" : ""}.</span>`
    : `<span class="fail">✗ Calibration ${m.validated ? "failed: " + esc(m.problems.join("; ")) : "not validated yet"}.</span>`);
  if (m.suits === false) lines.push(`<span class="fail">✗ ${esc(m.suits_why)}.</span>`);
  else if (m.suits) lines.push(`<span class="pass">✓ Covers this star's period and transit count.</span>`);
  if (r.period_days) lines.push(`<span class="dimtxt">Trained on: visible planet ${fmt(r.period_days[0], 1)}–${fmt(r.period_days[1], 1)} d · period ratio ${fmt(r.ratio[0], 2)}–${fmt(r.ratio[1], 2)} · companion ${fmt(10 ** r.log10_mass[0], 1)}–${fmt(10 ** r.log10_mass[1], 0)} M⊕ · ${esc(m.method)}</span>`);
  g.className = "gate"; g.innerHTML = lines.join("<br>");
  $("#override-row").hidden = m.passed;
  $("#infer").disabled = m.suits === false;
}
$("#f-model").onchange = gate;
$("#f-mstar").oninput = () => { $("#f-mstar").dataset.touched = "1"; };
function guessConfig() {
  const up = $("#f-rup").files[0];
  const stem = (up ? up.name : $("#f-rfile").value).split("/").pop().replace(/\.json$/, "");
  const cfgs = files.configs;
  const hit = cfgs.find((c) => stem.startsWith(c.split("/").pop().replace(/\.yaml$/, "") + "_")) || cfgs.find((c) => c.endsWith("default.yaml")) || cfgs[0];
  if (hit) $("#f-rcfg").value = hit;
}
$("#f-rfile").onchange = guessConfig; $("#f-rup").onchange = guessConfig;
function trainCmd() {
  const cfg = $("#f-tcfg").value || "configs/default.yaml", name = cfg.split("/").pop().replace(/\.yaml$/, "");
  $("#train-cmd").textContent = `uv run ttvcompanion simulate --config ${cfg}\nuv run ttvcompanion simulate --config ${cfg} --n 300 --seed 1001   # test set\nuv run ttvcompanion train data/simulations/<sims file> --config ${cfg}\nuv run ttvcompanion validate models/${name}/posterior.pt data/simulations/sims_300_seed1001.npz --config ${cfg}`;
}
$("#f-tcfg").onchange = trainCmd;
for (const [inp, out, unit] of [["#f-search", "#v-search", " h"], ["#f-thresh", "#v-thresh", ""], ["#f-draws", "#v-draws", ""], ["#f-year", "#v-year", ""]])
  $(inp).oninput = () => { $(out).textContent = $(inp).value + unit; };

let busyPoll = null;
async function refresh() {
  ST = await api("/api/state");
  searching = !!ST.busy;
  clearTimeout(busyPoll);
  if (ST.busy) busyPoll = setTimeout(() => refresh().catch(() => {}), 3000);
  render();
  const key = ST.transits ? ST.transits.n + "|" + ST.transits.period : "";
  if (modelsFor !== null && key !== modelsFor) loadModels().catch(() => {});
}

// Long jobs: live log, elapsed time and a running bar. The orrery shows a
// searching animation while a model search runs. Jobs can't be stopped midway
// (the N-body fits run in worker processes), but the panel can be closed.
const TYPICAL = { infer: "usually 1–3 minutes with the physics check", "infer-joint": "usually 3–10 minutes for the joint fit", "infer-quick": "usually under 30 seconds", measure: "a few minutes per mission on first download", forecast: "seconds to a minute" };
async function runJob(req, statusId, kind = "") {
  const el = $(statusId), t0 = Date.now();
  const show = (log, cls) => {
    const sec = Math.round((Date.now() - t0) / 1000);
    el.hidden = false; el.className = "status" + (cls ? " " + cls : "");
    el.innerHTML = esc(log) + (cls ? "" : `<div class="run"><i></i></div><div class="elapsed">${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")} elapsed${TYPICAL[kind] ? " · " + TYPICAL[kind] : ""} · you can close this panel and keep exploring</div>`);
  };
  try {
    const { job } = await req;
    if (kind.startsWith("infer")) searching = true;
    show("Starting…");
    for (;;) {
      await new Promise((r) => setTimeout(r, 800));
      const j = await api("/api/jobs/" + job);
      if (j.status === "error") { show((j.log.join("\n") + "\n" + j.error).trim(), "err"); return false; }
      if (j.status === "done") { searching = false; await refresh(); loadHistory(); show(j.log.join("\n") + "\nDone.", "ok"); return true; }
      show(j.log.join("\n"));
    }
  } catch (e) { show(e.message, "err"); return false; }
  finally { if (kind.startsWith("infer")) searching = false; }
}
async function act(statusId, fn, okText) {
  status(statusId, "Working…");
  try {
    ST = await fn(); render(); status(statusId, okText, "ok");
    const key = ST.transits ? ST.transits.n + "|" + ST.transits.period : "";
    if (key !== modelsFor) loadModels().catch(() => {});
    return true;
  }
  catch (e) { status(statusId, e.message, "err"); return false; }
}
const readFile = (f) => new Promise((res, rej) => { const r = new FileReader(); r.onload = () => res(r.result); r.onerror = rej; r.readAsText(f); });

async function example(statusId) {
  if (await act(statusId, () => post("/api/example"), "Loaded Kepler-88 b and 122 measured transits.")) { closeDrawers(); setPlaying(true); }
}
$("#example").onclick = () => example("#s-star");
$("#example2").onclick = () => example("#s-star");
$("#lookup").onclick = () => act("#s-star", () => api(`/api/planet?name=${encodeURIComponent($("#f-name").value)}&koi=${encodeURIComponent($("#f-koi").value)}`), "Found. Next: transit times (step 2).");
$("#tload").onclick = async () => {
  const up = $("#f-tup").files[0];
  const body = up ? { text: await readFile(up), name: up.name } : { path: $("#f-tfile").value };
  if (!up && !body.path) return status("#s-transits", "Choose or upload a file first.", "err");
  if (await act("#s-transits", () => post("/api/transits", body), "Loaded.")) closeDrawers();
};
$("#cload").onclick = async () => {
  const up = $("#f-cup").files[0];
  const body = up ? { text: await readFile(up), name: up.name } : { path: $("#f-cfile").value };
  if (!up && !body.path) return status("#s-companion", "Choose or upload the companion's file first.", "err");
  status("#s-companion", "");
  await act("#s-companion", () => post("/api/companion", body), "");
  if (ST.companion_transits) status("#s-companion", `Loaded ${ST.companion_transits.n} transits. The search (step 3) will fit both planets together.`, "ok");
};
$("#cclear").onclick = async () => {
  await act("#s-companion", () => post("/api/companion", { clear: true }), "Removed. The search will fit the visible planet only.");
};
$("#measure").onclick = async () => {
  const missions = ["kepler", "tess"].filter((m) => $("#m-" + m).checked);
  if (await runJob(post("/api/measure", { missions, search_h: +$("#f-search").value, thresh: +$("#f-thresh").value }), "#s-transits", "measure")) closeDrawers();
};
$("#infer").onclick = async () => {
  const body = { model: $("#f-model").value, m_star: +$("#f-mstar").value, n: +$("#f-n").value, check: $("#f-check").checked, jitter: $("#f-jitter").checked, override: $("#f-override").checked };
  if (!body.model) return status("#s-search", "No trained model to run.", "err");
  const kind = !body.check ? "infer-quick" : ST.companion_transits ? "infer-joint" : "infer";
  if (await runJob(post("/api/infer", body), "#s-search", kind)) { closeDrawers(); setPlaying(true); }
};
$("#ropen").onclick = async () => {
  const up = $("#f-rup").files[0];
  const body = up ? { text: await readFile(up), config: $("#f-rcfg").value } : { path: $("#f-rfile").value, config: $("#f-rcfg").value };
  if (!up && !body.path) return status("#s-search", "Choose or upload a report first.", "err");
  if (await act("#s-search", () => post("/api/report", body), "Report opened.")) { closeDrawers(); setPlaying(true); }
};
$("#copy-tex").onclick = () => { if (navigator.clipboard) navigator.clipboard.writeText($("#tex").textContent); $("#copy-tex").textContent = "Copied"; exported = true; render(); };
$$("[data-export]").forEach((a) => a.addEventListener("click", () => { exported = true; setTimeout(render, 50); }));

// --------------------------------------------------------------- report overlay (Plotly)
const PL = { paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "#090c14", font: { color: C.text, size: 12 }, margin: { l: 56, r: 16, t: 10, b: 44 }, showlegend: false };
const AX = { gridcolor: "#151c2b", zerolinecolor: C.line2, linecolor: C.line2, tickcolor: C.line2, mirror: true };
function fresh(el) { if (!el.classList.contains("js-plotly-plot")) el.innerHTML = ""; return el; }
const CFG = { displaylogo: false, responsive: true, toImageButtonOptions: { format: "svg", filename: "ttv_figure" }, modeBarButtonsToRemove: ["lasso2d", "select2d"] };
const LBL = { log10_mass_c_earth: "log₁₀ M_c [M⊕]", period_ratio: "P_c / P_b", ecc_c: "e_c" };

function openReport() {
  $("#report").hidden = false; closeDrawers();
  $("#r-eyebrow").textContent = ST.target ? `${systemTitle(ST.target)} · ${ST.target.name}` : "";
  drawCorner(); drawPgram(); drawForecast(); famTable();
}
$("#report-btn").onclick = openReport; $("#open-report2").onclick = openReport;
$("[data-close-report]").onclick = () => { $("#report").hidden = true; };

function drawCorner() {
  const el = $("#p-corner");
  if (!ST.corner) { el.innerHTML = `<p class="cap" style="padding-top:40px">Needs network posterior samples: run a model in step 3 (a report opened from file has none).</p>`; return; }
  const { keys, samples, bounds } = ST.corner, n = keys.length, gap = 0.04, w = (1 - gap * (n - 1)) / n;
  const best = {}, truth = {};
  if (ST.check && ST.check.companion) { const c = ST.check.companion; best.log10_mass_c_earth = Math.log10(c.mass_earth); best.period_ratio = c.ratio; best.ecc_c = c.ecc; }
  const known = ST.check && ST.check.companion ? knownNear(ST.check.companion.period_days) : null;
  if (known) { truth.log10_mass_c_earth = Math.log10(+known.pl_bmasse); truth.period_ratio = +known.pl_orbper / ST.transits.period; truth.ecc_c = +known.pl_orbeccen; }
  const lims = {};
  keys.forEach((k) => { const s = [...samples[k]].sort((a, b) => a - b), lo = s[Math.floor(s.length * 0.005)], hi = s[Math.floor(s.length * 0.995)], p = 0.08 * (hi - lo || 1);
    lims[k] = [Math.max(bounds[k][0], lo - p), Math.min(bounds[k][1], hi + p)]; });
  const traces = [], layout = { ...PL, height: 460, margin: { l: 60, r: 10, t: 10, b: 50 } };
  const dom = (i) => [i * (w + gap), i * (w + gap) + w];
  let ax = 0;
  keys.forEach((ky, i) => keys.forEach((kx, j) => {
    if (j > i) return;
    ax++;
    const xa = "x" + ax, ya = "y" + ax;
    layout["xaxis" + ax] = { ...AX, domain: dom(j), anchor: ya, range: lims[kx], showticklabels: i === n - 1, title: i === n - 1 ? { text: LBL[kx] } : undefined };
    layout["yaxis" + ax] = { ...AX, domain: dom(n - 1 - i), anchor: xa, range: i === j ? undefined : lims[ky], showticklabels: j === 0 && i !== j, title: j === 0 && i !== j ? { text: LBL[ky] } : undefined };
    if (i === j) {
      traces.push({ type: "histogram", x: samples[kx], xaxis: xa, yaxis: ya, marker: { color: C.post }, opacity: 0.85, nbinsx: 50 });
      for (const [v, col] of [[truth[kx], C.pub], [best[kx], C.model]]) if (v != null && isFinite(v)) traces.push({ type: "scatter", mode: "lines", x: [v, v], y: [0, 1], yaxis: ya, xaxis: xa, line: { color: col, width: 2 }, hoverinfo: "skip" });
    } else {
      traces.push({ type: "histogram2dcontour", x: samples[kx], y: samples[ky], xaxis: xa, yaxis: ya, ncontours: 12, showscale: false, hoverinfo: "skip",
        colorscale: [[0, "rgba(0,0,0,0)"], [0.15, "rgba(116,179,154,0.22)"], [1, C.post]], contours: { coloring: "fill", showlines: false } });
      for (const [v, col, sym] of [[truth, C.pub, "diamond"], [best, C.model, "x"]]) if (isFinite(v[kx]) && isFinite(v[ky])) traces.push({ type: "scatter", mode: "markers", x: [v[kx]], y: [v[ky]], xaxis: xa, yaxis: ya, marker: { color: col, size: 11, symbol: sym } });
    }
  }));
  // vertical lines on diagonal panels span the axis: use shapes in paper y per panel
  layout.shapes = [];
  const diag = traces.filter((tr) => tr.type === "scatter" && tr.mode === "lines");
  diag.forEach((tr) => { layout.shapes.push({ type: "line", xref: tr.xaxis, yref: tr.yaxis + " domain", x0: tr.x[0], x1: tr.x[0], y0: 0, y1: 1, line: tr.line }); });
  Plotly.react(fresh(el), traces.filter((tr) => !(tr.type === "scatter" && tr.mode === "lines")), layout, CFG);
}

function drawPgram() {
  const pg = ST.periodogram, el = $("#p-pgram");
  if (!pg) { el.innerHTML = ""; return; }
  $("#pg-title").textContent = pg.of === "residuals" ? "Periodogram of the residuals" : "Periodogram of the transit timing";
  $("#pg-cap").textContent = pg.of === "residuals"
    ? "What's left after the best-fit model. No peak above the dashed 0.1% false-alarm line = nothing periodic left unexplained."
    : "The strongest peak is the period of the timing pattern (the super-period near a resonance).";
  const shapes = Object.entries(pg.fap_levels).map(([fap, y]) => ({ type: "line", xref: "paper", x0: 0, x1: 1, y0: y, y1: y, line: { color: C.warn, dash: fap === "0.001" ? "dash" : "dot", width: 1 } }));
  const sp = ST.check && ST.check.companion ? ST.check.companion.super_period : null;
  if (sp) shapes.push({ type: "line", yref: "paper", x0: sp, x1: sp, y0: 0, y1: 1, line: { color: C.hid, dash: "dash", width: 1 } });
  Plotly.react(fresh(el), [{ x: pg.period, y: pg.power, mode: "lines", line: { color: C.vis, width: 1.3 }, hovertemplate: "%{x:.1f} d<br>power %{y:.3f}<extra></extra>" }],
    { ...PL, height: 220, shapes, xaxis: { ...AX, type: "log", dtick: "D2", title: { text: "period [days]" } }, yaxis: { ...AX, title: { text: "power" } } }, CFG);
}

function drawForecast() {
  const el = $("#p-forecast"), fc = ST.forecast, tr = ST.transits;
  $("#forecast").disabled = !ST.corner;
  if (!fc) { el.innerHTML = ST.corner ? "" : `<p class="cap">Needs network posterior samples: run a model in step 3.</p>`; return; }
  const [q2, q16, q50, q84, q97] = fc.q;
  const band = (lo, hi, a) => [{ x: fc.epochs, y: hi, mode: "lines", line: { width: 0 }, hoverinfo: "skip" },
    { x: fc.epochs, y: lo, mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: `rgba(116,179,154,${a})`, hoverinfo: "skip" }];
  Plotly.react(fresh(el), [...band(q2, q97, 0.18), ...band(q16, q84, 0.38), { x: fc.epochs, y: q50, mode: "lines", line: { color: C.post, width: 1 } },
    { x: tr.epochs, y: tr.oc_min, mode: "markers", marker: { color: C.vis, size: 4 } }],
  { ...PL, height: 240, xaxis: { ...AX, title: { text: "transit number" } }, yaxis: { ...AX, title: { text: "O − C [min]" } } }, CFG);
}
$("#forecast").onclick = async () => { if (await runJob(post("/api/forecast", { draws: +$("#f-draws").value, end_year: +$("#f-year").value }), "#s-forecast", "forecast")) drawForecast(); };

function famTable() {
  const ck = ST.check;
  $("#fam-title").textContent = ck && ck.kind === "joint" ? "Joint fit of both planets" : "Period-ratio families";
  if (!ck) { $("#fam-tbl").innerHTML = ""; $("#fam-cap").textContent = "Run the search (step 3) to compare families."; return; }
  if (ck.kind === "joint") {
    $("#fam-cap").textContent = `Both planets' transit times fitted together with an exact N-body model. χ² measures how far the model's transit times are from the measured ones, in units of the error bars; pure noise gives about ${ck.dof} in total. ${ck.explain}`;
    const row = (name, n, x) => `<tr><td>${name}</td><td>${n}</td><td>${fmt(x, 1)}</td><td>${fmt(x / n, 1)}</td></tr>`;
    $("#fam-tbl").innerHTML = `<tr><th>Planet</th><th>Transits</th><th>χ²</th><th>χ² per transit</th></tr>` +
      row(esc(ST.target ? ST.target.name : "visible planet"), ck.n_b, ck.chi2_b) + row("companion", ck.n_c, ck.chi2_c) +
      `<tr><td>total (expected ≈ ${ck.dof})</td><td>${ck.n_b + ck.n_c}</td><td>${fmt(ck.chi2, 1)}</td><td></td></tr>`;
    return;
  }
  $("#fam-cap").textContent = `χ² measures how far the model's transit times are from the measured ones, in units of the error bars; pure noise gives about ${ck.dof}. A family is excluded when its χ² is worse than the best by more than ${ck.delta_chi2}.` +
    (ck.residual_fap != null ? ` Periodic signal left in the best fit's residuals: false-alarm probability ${ck.residual_fap.toPrecision(2)}.` : "");
  $("#fam-tbl").innerHTML = `<tr><th>Family</th><th>Network share</th><th>χ² (exact fit)</th><th>Status</th>${ck.jitter ? "<th>Jitter [min]</th>" : ""}</tr>` +
    ck.families.map((f) => `<tr><td>${esc(f.name)}</td><td>${fmt(100 * f.share, 1)}%</td><td>${f.chi2 ? fmt(f.chi2, 1) : "–"}</td><td style="color:${f.status === "best" ? C.good : C.muted}">${f.status}</td>${ck.jitter ? `<td>${fmt(f.jitter_min, 2)}</td>` : ""}</tr>`).join("");
}

// --------------------------------------------------------------- explorer
const SLIDERS = [
  ["Visible planet"], ["p_b", "Period [d]", 1, 60, 0.05, 10.95], ["m_b", "log₁₀ mass [M⊕]", 0, 2.5, 0.01, 0.98], ["e_b", "Eccentricity", 0, 0.3, 0.01, 0],
  ["Hidden planet"], ["m_c", "log₁₀ mass [M⊕]", -0.5, 3.5, 0.01, 2.33], ["ratio", "Period ratio P_c/P_b", 1.1, 5, 0.001, 2.033], ["e_c", "Eccentricity", 0, 0.5, 0.005, 0.057],
  ["w_c", "Argument of pericentre [deg]", 0, 359, 1, 120], ["mean_c", "Phase (mean anomaly) [deg]", 0, 359, 1, 230],
  ["Setup"], ["m_star", "Star mass [M☉]", 0.3, 2, 0.01, 0.99], ["years", "Time span [years]", 1, 16, 1, 4],
];
$("#sliders").innerHTML = SLIDERS.map((s) => s.length === 1 ? `<div class="eyebrow" style="margin:16px 0 10px">${s[0]}</div>` :
  `<div class="field"><label>${s[1]} <span class="val" id="v-${s[0]}">${s[5]}</span></label><input type="range" id="s-${s[0]}" min="${s[2]}" max="${s[3]}" step="${s[4]}" value="${s[5]}"></div>`).join("");
function sliderValues() { const v = {}; SLIDERS.forEach((s) => { if (s.length > 1) v[s[0]] = +$("#s-" + s[0]).value; }); return v; }
let simTimer = null, simSeq = 0;
function simulate() {
  clearTimeout(simTimer);
  simTimer = setTimeout(async () => {
    const seq = ++simSeq, v = sliderValues();
    const r = await api("/api/simulate?" + new URLSearchParams(v)).catch((e) => ({ error: e.message }));
    if (seq !== simSeq) return;
    SIM = r; if (mode === "explore") render();
  }, 120);
}
SLIDERS.forEach((s) => { if (s.length > 1) $("#s-" + s[0]).oninput = () => { $("#v-" + s[0]).textContent = $("#s-" + s[0]).value; simulate(); }; });
$("#reset-k88").onclick = () => { SLIDERS.forEach((s) => { if (s.length > 1) { $("#s-" + s[0]).value = s[5]; $("#v-" + s[0]).textContent = s[5]; } }); simulate(); };

// --------------------------------------------------------------- models overlay
async function showModels() {
  if (!models.length) models = await api("/api/models").catch(() => []);
  const el = $("#model-cards");
  if (!models.length) { el.innerHTML = DEMO() ? `<div class="card"><h3>Model cards aren't included in this demo</h3><p class="cap">In the full version this page shows each trained model's training record and calibration. Training runs from the terminal with the commands below.</p></div>` : `<div class="card"><h3>No trained models yet</h3><p class="cap">Train one from the terminal with the commands below. Models live in <code>models/</code>.</p></div>`; return; }
  el.innerHTML = models.map((m, i) => {
    const r = m.record || {}, tr = r.training || {}, d = r.data || {}, g = r.git || {}, cal = r.calibration;
    const rounds = r.rounds ? `<table class="tbl" style="margin-top:12px"><tr><th>Round</th><th>Kept / simulated</th><th>Acceptance</th><th>Training systems</th><th>Epochs</th><th>Minutes</th><th>P ratio 16/50/84%</th></tr>` +
      r.rounds.map((x) => `<tr><td>${x.round}</td><td>${x.accepted.toLocaleString()} / ${x.simulated.toLocaleString()}</td><td>${fmt(100 * x.acceptance, 1)}%</td><td>${x.training_systems.toLocaleString()}</td><td>${x.epochs}</td><td>${fmt(x.seconds / 60, 1)}</td><td>${x.quantiles_16_50_84.period_ratio.map((v) => fmt(v, 3)).join(" / ")}</td></tr>`).join("") + "</table>" : "";
    return `<div class="card" style="margin-bottom:18px"><div class="grid2"><div>
      <h3>${esc(m.path)}</h3><p class="cap">${esc(m.method)} · config <code>${esc(m.config || "–")}</code></p>
      <div class="badge" style="--c:${m.passed ? C.good : C.bad}">${m.passed ? "Calibration passed" : m.validated ? "Calibration failed" : "Not validated"}${cal ? ` · ${cal.n_test} held-out sims · ${esc(m.scope)}` : ""}</div>
      ${!r.training ? `<p class="cap" style="margin-top:10px">No run record (trained before run records existed).</p>` : `
      <div class="kv" style="margin-top:14px"><span>Training systems</span><span>${(d.n_systems || 0).toLocaleString()}</span><span>Epochs (best)</span><span>${tr.epochs ?? "–"} (${tr.best_epoch ?? "–"})</span>
      <span>Training time</span><span>${fmt((tr.seconds || 0) / 60, 1)} min</span><span>Peak RAM</span><span>${fmt(tr.peak_rss_mb || 0, 0)} MB</span>
      <span>Git commit</span><span>${esc((g.commit || "–").slice(0, 7))}${g.dirty ? " (dirty)" : ""}</span></div>`}
      ${m.problems.length && !m.passed ? `<p class="note warn" style="margin-top:10px">${m.problems.map(esc).join("; ")}</p>` : ""}
      <div class="cta"><button class="btn small" data-hist="${i}">Training curve</button></div><div class="plot" id="hist-${i}" style="height:0"></div>
      </div><div><p class="cap">Calibration: on the dashed line, a 68% credible interval contains the truth 68% of the time. Below it = overconfident.</p><div class="plot" id="cov-${i}" style="height:260px"></div></div></div>${rounds}</div>`;
  }).join("");
  models.forEach((m, i) => {
    const cal = m.record && m.record.calibration, el2 = $("#cov-" + i);
    if (!cal) { el2.innerHTML = `<p class="cap">Not validated yet: run <code>ttvcompanion validate</code>.</p>`; return; }
    const curve = cal.curve || { levels: cal.levels, coverage: cal.coverage };
    const cols = [C.vis, C.hid, C.post, C.warn, C.pub];
    Plotly.react(el2, [{ x: [0, 1], y: [0, 1], mode: "lines", line: { color: C.muted, dash: "dash" }, name: "perfect" },
      ...Object.entries(curve.coverage).map(([k, v], j) => ({ x: curve.levels, y: v, mode: "lines+markers", name: k, line: { color: cols[j % cols.length] } }))],
    { ...PL, height: 260, margin: { l: 56, r: 150, t: 10, b: 44 }, showlegend: true, legend: { x: 1.02, y: 1, font: { size: 10 } }, xaxis: { ...AX, title: { text: "nominal level" } }, yaxis: { ...AX, title: { text: "coverage" } } }, CFG);
  });
  $$("[data-hist]").forEach((b) => { b.onclick = async () => {
    const i = +b.dataset.hist, el2 = $("#hist-" + i);
    b.textContent = "Loading model…";
    try {
      const h = await api("/api/models/history?path=" + encodeURIComponent(models[i].path));
      el2.style.height = "220px";
      Plotly.react(el2, [{ x: h.map((r) => r.epoch), y: h.map((r) => r.train_loss), name: "train", line: { color: C.vis } }, { x: h.map((r) => r.epoch), y: h.map((r) => r.val_loss), name: "validation", line: { color: C.warn } }],
        { ...PL, height: 220, showlegend: true, legend: { orientation: "h", y: 1.15 }, xaxis: { ...AX, title: { text: "epoch" } }, yaxis: { ...AX, title: { text: "loss" } } }, CFG);
      b.textContent = "Training curve";
    } catch (e) { b.textContent = e.message; }
  }; });
}

// --------------------------------------------------------------- routing
function route() {
  const h = location.hash || "#/";
  mode = h === "#/explore" ? "explore" : "report";
  document.body.classList.toggle("explore", mode === "explore");
  $("#models").hidden = h !== "#/models";
  $("#report").hidden = true;
  $("#d-explore").classList.toggle("open", mode === "explore");
  if (mode === "explore") { closeDrawers(); if (!SIM) simulate(); }
  if (h === "#/models") showModels();
  render();
  if (h === "#/report" && ST.transits) openReport();  // direct link to the report
}
addEventListener("hashchange", route);
addEventListener("keydown", (e) => {
  if (e.target.matches("input, select, textarea")) return;
  if (e.key === " ") { e.preventDefault(); setPlaying(!playing); }
  if (e.key === "ArrowRight") { e.preventDefault(); stepTransit(1); }
  if (e.key === "ArrowLeft") { e.preventDefault(); stepTransit(-1); }
  if (e.key === "Escape") { closeDrawers(); $("#report").hidden = true; }
});

async function loadHistory() {
  const h = await api("/api/history").catch(() => []);
  const html = !h.length ? "" : `<div class="eyebrow">Recent analyses</div>` + h.map((r) =>
    `<button class="rec" data-restore="${esc(r.id)}"><span>${esc(r.planet)} <span class="v-${r.verdict.replace(" ", "")}">· ${esc(r.verdict)}</span></span><span>${r.mass_earth ? fmt(r.mass_earth, 0) + " M⊕ · " + fmt(r.period_days, 2) + " d" : ""}</span><span class="when">${esc(r.when.replace("T", " ").slice(0, 16))}</span></button>`).join("");
  for (const id of ["#recent", "#recent2"]) $(id).innerHTML = html;
  $$("[data-restore]").forEach((b) => { b.onclick = async () => {
    b.disabled = true;
    try { ST = await post("/api/history/restore", { id: b.dataset.restore }); render(); closeDrawers(); setPlaying(true); loadModels().catch(() => {}); }
    catch (e) { b.querySelector(".when").textContent = e.message; }
    b.disabled = false;
  }; });
}

(async function init() {
  await refresh().catch(() => {});
  route();
  loadFiles().catch(() => {});
  loadHistory();
  requestAnimationFrame(draw);
})();
