// app/static/js/discovery_ui.js
// Presentation layer of Discovery. It only reads the form, the results table and
// the saved plan: every filter still works through main.js.
(function () {
  const form = document.getElementById("playlist_form");
  if (!form) return;
  const $ = (id) => document.getElementById(id);
  const num = (v) => (v === "" || v == null || !Number.isFinite(Number(v)) ? null : Number(v));
  const val = (id) => ($(id)?.value || "").trim();
  const list = (id) => val(id).split(",").map((x) => x.trim()).filter(Boolean);

  function add(parent, tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text != null) el.textContent = text;
    parent.appendChild(el);
    return el;
  }

  // Middle of a 0-100 slider pair, as 0-1.
  const mid = (name) => ((num($(`${name}_min_ui`)?.value) ?? 50) + (num($(`${name}_max_ui`)?.value) ?? 50)) / 200;
  function bpmRange() {
    const lo = num(val("tempo_min")), hi = num(val("tempo_max"));
    return { lo, hi, mid: lo != null && hi != null ? (lo + hi) / 2 : (lo ?? hi ?? 110) };
  }
  const level = (v, words) => words[v < 0.4 ? 0 : v < 0.68 ? 1 : 2];

  // ---------- presets ----------
  const preset = $("preset");
  $("presetPills").addEventListener("click", (e) => {
    const pill = e.target.closest("[data-preset]");
    if (!pill) return;
    preset.value = pill.dataset.preset;
    preset.dispatchEvent(new Event("change", { bubbles: true }));
    refresh();
  });

  // ---------- summary ----------
  function refresh() {
    const name = preset.value;
    document.querySelectorAll("[data-preset]").forEach((p) => {
      const on = p.dataset.preset === name;
      p.classList.toggle("is-active", on);
      p.setAttribute("aria-pressed", String(on));
    });
    $("heroTitle").textContent = name ? name.split(" (")[0] : "Personalizzato";

    const { lo, hi } = bpmRange();
    const bpm = lo != null && hi != null ? `${lo}–${hi} BPM` : lo != null ? `da ${lo} BPM` : hi != null ? `fino a ${hi} BPM` : "BPM liberi";
    const tags = [
      bpm,
      `Mood ${level(mid("valence"), ["malinconico", "neutro", "positivo"])}`,
      `Energia ${level(mid("energy"), ["bassa", "media", "alta"])}`,
    ];
    $("heroTags").replaceChildren();
    tags.forEach((t) => add($("heroTags"), "span", "tag", t));

    const some = (items, all) => (items.length ? items.slice(0, 4).join(", ") + (items.length > 4 ? ` +${items.length - 4}` : "") : all);
    const yMin = val("year_min"), yMax = Number(val("year_max")) >= new Date().getFullYear() ? "" : val("year_max");
    const rows = [
      ["Preset", name ? name.split(" (")[0] : ""],
      ["Energia", $("energy_out").textContent],
      ["Danceability", $("danceability_out").textContent],
      ["Mood", $("valence_out").textContent],
      ["Volume", $("loudness_out").textContent],
      ["BPM", lo != null || hi != null ? bpm.replace(" BPM", "") : "Liberi"],
      ["Andamento", $("flow").selectedOptions[0]?.textContent.split(":")[0]],
      ["Brano di partenza", $("enable_song_mode").checked ? val("song_query") : ""],
      ["Generi", some(list("genres"), "Tutti")],
      ["Artisti", some(list("artists"), "Tutti")],
      ["Regioni", some(list("region_isos"), "Tutto il mondo")],
      ["Parole chiave", some(list("keywords"), "")],
      ["Esclusi", some([...list("exclude_genres"), ...list("exclude_artists"), ...list("exclude_keywords")], "")],
      ["Anni", yMin ? `${yMin}–${yMax || "oggi"}` : yMax ? `fino al ${yMax}` : "Tutti"],
      ["Popolarità", $("popularity_tier").selectedOptions[0]?.textContent],
      ["Testi espliciti", $("allow_explicit").selectedOptions[0]?.textContent],
    ];
    const dl = $("activeSelection");
    dl.replaceChildren();
    rows.filter(([, v]) => v).forEach(([k, v]) => { const r = add(dl, "div"); add(r, "dt", "", k); add(r, "dd", "", v); });
  }
  // main.js also changes fields from code (presets, chips, regions), without events.
  let state = "";
  setInterval(() => {
    const now = new URLSearchParams(new FormData(form)).toString() + $("enable_song_mode").checked + val("song_query");
    if (now !== state) { state = now; refresh(); }
  }, 300);
  refresh();

  // ---------- same selection, opened in Visualizer ----------
  $("btn_visualize").addEventListener("click", () => {
    const discovery = {};
    for (const [k, v] of new FormData(form)) if (v && !k.startsWith("planner_") && k !== "track_id") discovery[k] = v;
    sessionStorage.setItem("sisma_visualize", JSON.stringify({ name: $("heroTitle").textContent, discovery }));
    window.location.href = "/visualizer/";
  });

  // ---------- wave: height = energy, speed = BPM, twist = danceability, brightness = mood ----------
  const canvas = $("soundWave");
  const ctx = canvas.getContext("2d");
  const still = window.matchMedia("(prefers-reduced-motion: reduce)");
  const wave = { energy: 0.5, bpm: 110, dance: 0.5, mood: 0.5 };
  let phase = 1.2, last = 0, W = 0, H = 0, visible = true;

  function resize() {
    const r = canvas.getBoundingClientRect(), d = Math.min(window.devicePixelRatio || 1, 2);
    W = r.width; H = r.height;
    canvas.width = Math.round(W * d); canvas.height = Math.round(H * d);
    ctx.setTransform(d, 0, 0, d, 0, 0);
    draw();
  }

  function drawGrid() {
    const horizon = H * 0.66, cx = W * 0.62;
    ctx.lineWidth = 1;
    for (let i = -14; i <= 14; i++) {
      ctx.strokeStyle = "rgba(220,230,225,.13)";
      ctx.beginPath(); ctx.moveTo(cx + i * W * 0.035, horizon); ctx.lineTo(cx + i * W * 0.17, H); ctx.stroke();
    }
    for (let i = 0; i < 7; i++) {
      const y = horizon + (H - horizon) * Math.pow(i / 6, 1.9);
      ctx.strokeStyle = `rgba(220,230,225,${0.05 + i * 0.015})`;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }
  }

  function draw() {
    if (!W) return;
    ctx.clearRect(0, 0, W, H);
    drawGrid();
    const x0 = W * 0.36, span = W - x0, base = H * 0.5, amp = H * (0.09 + wave.energy * 0.3);
    const light = 52 + wave.mood * 20;
    for (let ribbon = 0; ribbon < 2; ribbon++) {
      const lines = 34, dir = ribbon ? -0.75 : 1;
      for (let l = 0; l < lines; l++) {
        const k = l / (lines - 1);
        ctx.beginPath();
        for (let x = 0; x < span + 9; x += 9) {
          const u = x / span, grow = Math.min(1, u * 1.9);
          const a = u * (7.2 + wave.dance * 2.6) + phase * dir + ribbon * 1.7;
          const twist = Math.sin(u * 5 - phase * 0.6 + ribbon) * (0.35 + wave.dance * 0.55);
          const y = base + Math.sin(a) * amp * grow * (0.55 + 0.45 * Math.sin(u * 3.1 + ribbon * 2)) + (k - 0.5) * H * 0.24 * twist * grow;
          x ? ctx.lineTo(x0 + x, y) : ctx.moveTo(x0, y);
        }
        const g = ctx.createLinearGradient(x0, 0, W, 0);
        const alpha = ribbon ? 0.3 : 0.55;
        g.addColorStop(0, `hsla(75,100%,${light}%,0)`);
        g.addColorStop(0.3, `hsla(75,100%,${light}%,${alpha * (0.45 + k * 0.55)})`);
        g.addColorStop(1, `hsla(75,100%,${light}%,${alpha})`);
        ctx.strokeStyle = g;
        ctx.stroke();
      }
    }
  }

  function frame(t) {
    requestAnimationFrame(frame);
    if (!visible || document.hidden || t - last < 33) return;
    const dt = Math.min(0.1, (t - last) / 1000);
    last = t;
    const target = { energy: mid("energy"), bpm: bpmRange().mid, dance: mid("danceability"), mood: mid("valence") };
    let moving = false;
    for (const k in wave) {
      const d = target[k] - wave[k];
      if (Math.abs(d) > 0.002) moving = true;
      wave[k] += still.matches ? d : d * Math.min(1, dt * 4);
    }
    if (still.matches && !moving) return;
    if (!still.matches) phase += dt * (wave.bpm / 60) * 0.42;
    draw();
  }
  new ResizeObserver(resize).observe(canvas);
  new IntersectionObserver((e) => { visible = e[0].isIntersecting; }).observe(canvas);
  requestAnimationFrame(frame);

  // ---------- loader: a circular seismograph beating at the chosen BPM ----------
  (function initLoader() {
    const screen = $("loading-screen"), pulse = $("loaderPulse"), c = pulse.getContext("2d");
    const BARS = 180;
    let raf = 0, t0 = 0, beat = 0.55, w = 0, h = 0;

    function size() {
      const d = Math.min(window.devicePixelRatio || 1, 2);
      w = window.innerWidth; h = window.innerHeight;
      pulse.width = w * d; pulse.height = h * d;
      c.setTransform(d, 0, 0, d, 0, 0);
    }

    function paint(sec) {
      c.clearRect(0, 0, w, h);
      const cx = w / 2, cy = h / 2, R = Math.min(w, h, 900) * 0.2 + 30, n = sec / beat;
      const hit = Math.exp(-(n % 1) * 3.6); // 1 on the beat, then it fades
      const energy = 0.35 + wave.energy * 0.9;

      const glow = c.createRadialGradient(cx, cy, R * 0.6, cx, cy, R * 2.1);
      glow.addColorStop(0, `rgba(217,255,101,${0.05 + hit * 0.09})`);
      glow.addColorStop(1, "rgba(217,255,101,0)");
      c.fillStyle = glow;
      c.fillRect(0, 0, w, h);

      // shock waves: one per beat, travelling to the edge of the screen
      const reach = Math.hypot(w, h) / 2, life = 5;
      for (let i = 0; i < life; i++) {
        const age = (n % 1) + i;
        if (age > n) break;
        const f = age / life;
        c.strokeStyle = `rgba(217,255,101,${0.42 * (1 - f) ** 2})`;
        c.lineWidth = 2.5 * (1 - f) + 0.4;
        c.beginPath(); c.arc(cx, cy, R * 1.12 + (reach - R) * f ** 1.25, 0, Math.PI * 2); c.stroke();
      }

      // seismograph ring
      c.lineCap = "round";
      c.lineWidth = Math.max(1.6, (R * Math.PI * 2) / BARS * 0.42);
      for (let i = 0; i < BARS; i++) {
        const a = (i / BARS) * Math.PI * 2 - Math.PI / 2;
        const noise = Math.abs(Math.sin(i * 0.35 + sec * 2.1) * Math.sin(i * 0.11 - sec * 1.3) + 0.5 * Math.sin(i * 0.9 + sec * 3.4));
        const len = 4 + R * 0.42 * energy * noise * (0.35 + 0.65 * hit);
        const lit = 0.35 + 0.65 * Math.max(0, Math.cos(a - sec * 1.5)); // light sweeping around
        c.strokeStyle = `hsla(75,100%,${58 + lit * 14}%,${0.3 + lit * 0.7})`;
        c.beginPath();
        c.moveTo(cx + Math.cos(a) * (R - len * 0.25), cy + Math.sin(a) * (R - len * 0.25));
        c.lineTo(cx + Math.cos(a) * (R + len), cy + Math.sin(a) * (R + len));
        c.stroke();
      }
    }

    function loop(now) {
      paint((now - t0) / 1000);
      raf = requestAnimationFrame(loop);
    }

    new MutationObserver(() => {
      const on = !screen.classList.contains("is-hidden");
      if (on && !raf) {
        const { lo, hi, mid: bpm } = bpmRange();
        const name = preset.value ? preset.value.split(" (")[0] : "";
        beat = 60 / Math.min(190, Math.max(45, bpm));
        $("loadingSub").textContent = [name, lo != null && hi != null ? `${lo}–${hi} BPM` : ""].filter(Boolean).join(" · ");
        size();
        if (still.matches) { paint(beat * 0.1); return; } // the CSS makes it fade gently instead
        t0 = performance.now();
        raf = requestAnimationFrame(loop);
      } else if (!on && raf) {
        cancelAnimationFrame(raf);
        raf = 0;
        $("loadingText").textContent = "Creo la playlist";
      }
    }).observe(screen, { attributes: true, attributeFilter: ["class"] });
    window.addEventListener("resize", () => { if (raf) size(); });
  })();

  // ---------- generated playlist ----------
  const tbody = document.querySelector(".song-table tbody");
  const NS = "http://www.w3.org/2000/svg";
  function svg(parent, tag, attrs, text) {
    const el = document.createElementNS(NS, tag);
    for (const k in attrs) el.setAttribute(k, attrs[k]);
    if (text != null) el.textContent = text;
    parent.appendChild(el);
    return el;
  }

  function renderFlow() {
    const rows = [...tbody.querySelectorAll("tr")].filter((r) => r.querySelector(".include-track")?.checked);
    const get = (key) => rows.map((r) => num(r.dataset[key]));
    const avg = (a) => { const v = a.filter((x) => x != null); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };
    const bpm = get("bpm"), energy = get("energy");
    const pct = (v) => (v == null ? "—" : `${Math.round(v * 100)}%`);
    $("resultsStats").textContent = `${rows.length} brani · ${avg(bpm) == null ? "—" : Math.round(avg(bpm))} BPM medi · energia ${pct(avg(energy))} · mood ${pct(avg(get("valence")))} · danceability ${pct(avg(get("danceability")))}`;

    const box = $("flowChart"), w = box.clientWidth, h = box.clientHeight, L = 34, R = 40, T = 10, B = 10;
    box.replaceChildren();
    box.setAttribute("viewBox", `0 0 ${w} ${h}`);
    const known = bpm.filter((x) => x != null);
    if (rows.length < 2 || !known.length) return;
    const lo = Math.floor((Math.min(...known) - 3) / 10) * 10, hi = Math.ceil((Math.max(...known) + 3) / 10) * 10;
    const x = (i) => L + (i / (rows.length - 1)) * (w - L - R);
    const y = (v, a, b) => T + (1 - (v - a) / (b - a)) * (h - T - B);
    [0, 0.5, 1].forEach((f) => {
      const yy = T + (1 - f) * (h - T - B);
      svg(box, "line", { x1: L, x2: w - R, y1: yy, y2: yy, class: "flow-grid" });
      svg(box, "text", { x: L - 8, y: yy + 4, "text-anchor": "end", class: "flow-axis" }, Math.round(lo + f * (hi - lo)));
      svg(box, "text", { x: w - R + 8, y: yy + 4, class: "flow-axis" }, `${Math.round(f * 100)}%`);
    });
    const path = (data, a, b) => {
      let pen = false;
      return data.map((v, i) => {
        if (v == null) { pen = false; return ""; }
        const c = `${pen ? "L" : "M"}${x(i).toFixed(1)} ${y(v, a, b).toFixed(1)}`;
        pen = true;
        return c;
      }).join("");
    };
    svg(box, "path", { d: path(energy, 0, 1), class: "flow-line flow-energy" });
    svg(box, "path", { d: path(bpm, lo, hi), class: "flow-line flow-bpm" });
    rows.forEach((r, i) => {
      if (bpm[i] == null) return;
      const dot = svg(box, "circle", { cx: x(i), cy: y(bpm[i], lo, hi), r: 6, class: "flow-dot" });
      svg(dot, "title", {}, `${i + 1}. ${r.querySelector(".cell-title")?.textContent.trim()} · ${Math.round(bpm[i])} BPM · energia ${pct(energy[i])}`);
    });
  }
  if (tbody) {
    let queued = false;
    const later = () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; renderFlow(); }); } };
    tbody.addEventListener("change", later);
    new MutationObserver(later).observe(tbody, { childList: true });
    new ResizeObserver(later).observe($("flowChart"));
    window.addEventListener("load", later); // spotify.js may restore a previous selection
  }

  // ---------- covers: asked only for the rows that come into view ----------
  if (tbody) {
    const waiting = new Map(); // track id -> its link
    let timer = 0;
    const load = async () => {
      timer = 0;
      const batch = new Map([...waiting].slice(0, 12));
      batch.forEach((_, id) => waiting.delete(id));
      if (waiting.size) timer = setTimeout(load, 50);
      try {
        const found = await (await fetch(`/api/covers?ids=${[...batch.keys()].join(",")}`)).json();
        for (const [id, url] of Object.entries(found)) {
          const img = document.createElement("img");
          img.alt = "";
          img.onload = () => batch.get(id).replaceChildren(img); // otherwise the note stays
          img.src = url;
        }
      } catch { /* the note stays */ }
    };
    const seen = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        seen.unobserve(e.target);
        waiting.set(e.target.dataset.cover, e.target);
        if (!timer) timer = setTimeout(load, 50);
      }
    }, { rootMargin: "200px" });
    tbody.querySelectorAll("[data-cover]").forEach((a) => seen.observe(a));
  }

  // ---------- this week, from the plan saved by the Planner ----------
  (function renderWeek() {
    let plan;
    try { plan = JSON.parse(localStorage.getItem("sisma_planner_plan_v1") || "null"); } catch { return; }
    const slots = Object.values(plan?.slots || {});
    if (!slots.length) return;
    const iso = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
    const now = new Date(), start = new Date(now);
    start.setDate(now.getDate() - ((now.getDay() + 6) % 7));
    const grid = $("weekGrid");
    let found = 0;
    for (let i = 0; i < 7; i++) {
      const day = new Date(start);
      day.setDate(start.getDate() + i);
      const col = add(grid, "div", "week-day" + (iso(day) === iso(now) ? " is-today" : ""));
      add(col, "div", "week-head", day.toLocaleDateString("it-IT", { weekday: "short", day: "numeric" }));
      slots.filter((s) => (s.playlistsByDay?.[iso(day)] || []).length)
        .sort((a, b) => String(a.start).localeCompare(String(b.start)))
        .forEach((s) => {
          found++;
          const block = add(col, "div", "week-block");
          if (/^#[0-9a-f]{6}$/i.test(s.color || "")) block.style.setProperty("--block-color", s.color);
          add(block, "strong", "", s.name || "Fascia");
          add(block, "span", "", `${s.start}–${s.end}`);
        });
    }
    $("weekCard").hidden = !found;
  })();
})();
