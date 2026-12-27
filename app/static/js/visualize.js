// app/static/js/visualize.js
// The whole catalogue is in memory as columns: every count is recomputed here
// while a limit is dragged. The server only answers for genres, regions,
// popularity and for how much the generator widens the limits.
(async function () {
  const $ = (id) => document.getElementById(id);
  const YEAR = new Date().getFullYear();
  const pct = (v) => Math.round(v * 100), unpct = (v) => v / 100, same = (v) => v;
  // lo/hi: ends of the chart. A limit on an end means "no limit".
  const FEATURES = [
    { key: "tempo", label: "BPM", lo: 50, hi: 200, step: 1, widen: 5, unit: "BPM", show: same, read: same, bins: 50 },
    { key: "energy", label: "Energia", lo: 0, hi: 1, step: 0.01, widen: 0.05, unit: "%", show: pct, read: unpct, bins: 50 },
    { key: "danceability", label: "Danceability", lo: 0, hi: 1, step: 0.01, widen: 0.05, unit: "%", show: pct, read: unpct, bins: 50 },
    { key: "valence", label: "Mood", lo: 0, hi: 1, step: 0.01, widen: 0.05, unit: "%", show: pct, read: unpct, bins: 50 },
    { key: "loudness", label: "Volume", lo: -30, hi: 0, step: 0.5, widen: 1, unit: "dB", show: same, read: same, bins: 60 },
    { key: "year", label: "Anno", lo: 1950, hi: YEAR, step: 1, widen: 5, unit: "anni", show: same, read: same, bins: YEAR - 1950 + 1 },
  ];
  const NF = FEATURES.length;
  const PLAYLIST = 50, PER_ARTIST = 2;
  const css = getComputedStyle(document.body);
  const LIME = css.getPropertyValue("--accent").trim(), BLUE = css.getPropertyValue("--b").trim(), GREY = "#59636a";
  const fmt = (n) => n.toLocaleString("it-IT", { useGrouping: "always" });
  const debounce = (fn, ms) => { let t; return () => { clearTimeout(t); t = setTimeout(fn, ms); }; };

  function el(parent, tag, className, text) {
    const e = document.createElement(tag);
    if (className) e.className = className;
    if (text != null) e.textContent = text;
    parent?.appendChild(e);
    return e;
  }
  const ready = () => $("workspace").setAttribute("aria-busy", "false");
  function fail(e) {
    console.error(e);
    ready();
    $("vzError").hidden = false;
    $("vzError").textContent = "Non riesco a leggere i dati. Controlla che SISMA sia acceso e ricarica la pagina.";
  }
  async function api(path, body) {
    const res = await fetch(`/visualizer/api/${path}`, body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
    return res;
  }

  // ---------- catalogue ----------
  const col = {};
  let meta;
  try {
    meta = await (await api("meta")).json();
    const res = await api("columns");
    if (res.headers.get("X-Dataset-Version") !== String(meta.version)) return window.location.reload();
    const buffer = await res.arrayBuffer();
    const types = { f4: Float32Array, i4: Int32Array, i2: Int16Array, u1: Uint8Array };
    let offset = 0;
    for (const { name, dtype } of meta.columns) {
      col[name] = new types[dtype](buffer, offset, meta.n);
      offset += col[name].byteLength;
    }
  } catch (e) { return fail(e); }
  const N = meta.n;
  let artists = 0;
  for (let i = 0; i < N; i++) if (col.artist[i] >= artists) artists = col.artist[i] + 1;
  for (const f of FEATURES) {
    f.data = col[f.key];
    f.bin = new Uint8Array(N);
    for (let i = 0; i < N; i++) f.bin[i] = Math.max(0, Math.min(f.bins - 1, Math.floor(((f.data[i] - f.lo) / (f.hi - f.lo)) * f.bins)));
  }
  $("vzDataset").textContent = `${fmt(N)} canzoni`;

  // ---------- counting ----------
  const cleanRange = (f, r) => {
    const lo = r?.[0], hi = r?.[1];
    return [lo == null || lo <= f.lo ? null : +lo, hi == null || hi >= f.hi ? null : +hi];
  };
  const cleanRanges = (r) => Object.fromEntries(FEATURES.map((f) => [f.key, cleanRange(f, r?.[f.key])]));
  const isFree = (r) => r[0] == null && r[1] == null;
  const bounds = (ranges) => FEATURES.map((f) => ranges[f.key].map((v, side) => (v == null ? (side ? Infinity : -Infinity) : Math.fround(v))));

  function count(mask, ranges, detail) {
    const B = bounds(ranges), member = new Uint8Array(N), cumulative = new Int32Array(NF), only = new Int32Array(NF), near = new Int32Array(NF);
    const hist = detail && FEATURES.map((f) => new Int32Array(f.bins));
    const W = FEATURES.map((f, k) => [B[k][0] - f.widen - 1e-6, B[k][1] + f.widen + 1e-6]);
    const data = FEATURES.map((f) => f.data);
    let total = 0;
    for (let i = 0; i < N; i++) {
      if (!mask[i]) continue;
      let fails = 0, first = NF;
      for (let k = 0; k < NF; k++) {
        const v = data[k][i];
        if (v < B[k][0] || v > B[k][1]) { if (!fails) first = k; if (++fails > 1) break; }
      }
      for (let k = 0; k < first; k++) cumulative[k]++;
      if (!fails) {
        member[i] = 1; total++;
        if (hist) for (let k = 0; k < NF; k++) hist[k][FEATURES[k].bin[i]]++;
      } else if (fails === 1 && hist) {
        hist[first][FEATURES[first].bin[i]]++;
        only[first]++;
        const v = data[first][i];
        if (v >= W[first][0] && v <= W[first][1]) near[first]++;
      }
    }
    return { member, total, cumulative, only, near, hist };
  }

  // Playlists of 50 different tracks, at most 2 per artist each: the planner's rules.
  function playlists(member) {
    const per = new Int32Array(artists);
    for (let i = 0; i < N; i++) if (member[i]) per[col.artist[i]]++;
    const sizes = per.filter((c) => c);
    const enough = (d) => { let s = 0; for (const c of sizes) s += Math.min(c, PER_ARTIST * d); return s >= PLAYLIST * d; };
    let lo = 0, hi = Math.floor(sizes.reduce((s, c) => s + c, 0) / PLAYLIST);
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (enough(m)) lo = m; else hi = m - 1; }
    return lo;
  }

  // ---------- selections ----------
  const RANGE_KEY = /^(dc_)?(tempo|energy|danceability|valence|loudness|year|mood)(_min|_max)?$/;
  const DROP = new Set(["preset", "preset_name", "ranges", "track_id", "user_input", "dontcare", "pool_size"]);
  const asList = (v) => (Array.isArray(v) ? v : String(v || "").split(",")).map((x) => String(x).trim()).filter(Boolean);
  // The filters that are not limits on a chart
  function filtersOf(discovery) {
    const out = {};
    for (const [k, v] of Object.entries(discovery)) if (!RANGE_KEY.test(k) && !DROP.has(k) && v !== "" && v != null) out[k] = v;
    return out;
  }
  const universes = new Map();
  function universe(discovery) {
    const key = JSON.stringify(discovery);
    if (!universes.has(key)) {
      const job = api("universe", { discovery }).then((r) => r.json()).then((u) => {
        if (u.version !== meta.version) { window.location.reload(); return new Promise(() => {}); }
        const bits = Uint8Array.from(atob(u.mask), (c) => c.charCodeAt(0));
        const mask = new Uint8Array(N);
        for (let i = 0; i < N; i++) mask[i] = (bits[i >> 3] >> (i & 7)) & 1;
        return { ...u, mask };
      });
      job.catch(() => universes.delete(key));
      universes.set(key, job);
      if (universes.size > 40) universes.delete(universes.keys().next().value);
    }
    return universes.get(key);
  }
  const withRanges = (filters, ranges) => {
    const d = { ...filters };
    for (const f of FEATURES) {
      if (ranges[f.key][0] != null) d[`${f.key}_min`] = ranges[f.key][0];
      if (ranges[f.key][1] != null) d[`${f.key}_max`] = ranges[f.key][1];
    }
    return d;
  };

  const now = { id: null, name: "", filters: {}, ranges: cleanRanges(), uni: null, result: null, exact: null };
  let pinned = null, ticket = 0, exactTicket = 0;

  async function open(name, discovery, id) {
    const mine = ++ticket;
    try {
      const u = await universe(discovery);
      if (mine !== ticket) return;
      Object.assign(now, { id, name, filters: { ...filtersOf(discovery), flow: u.flow }, ranges: cleanRanges(u.ranges), uni: u });
      changed();
    } catch (e) { fail(e); }
  }
  // After editing a filter: same limits, new universe
  async function refilter() {
    const mine = ++ticket;
    now.id = null;
    try {
      const u = await universe(now.filters);
      if (mine !== ticket) return;
      now.uni = u;
      changed();
    } catch (e) { fail(e); }
  }

  let frame = 0;
  function changed() {
    now.exact = null;
    exactTicket++;
    if (!frame) frame = requestAnimationFrame(() => { frame = 0; recount(); });
    settle();
  }
  function setRange(f, lo, hi) {
    const snap = (v) => Math.round(v / f.step) * f.step;
    lo = Math.max(f.lo, Math.min(f.hi, +snap(lo).toFixed(3)));
    hi = Math.max(f.lo, Math.min(f.hi, +snap(hi).toFixed(3)));
    if (hi < lo) [lo, hi] = [hi, lo];
    now.ranges[f.key] = cleanRange(f, [lo, hi]);
    now.id = null;
    changed();
  }

  function recount() {
    if (!now.uni) return;
    now.result = count(now.uni.mask, now.ranges, true);
    now.member = now.result.member;
    now.total = now.result.total;
    now.playlists = playlists(now.member);
    render();
  }

  const settle = debounce(async () => {
    const mine = exactTicket, discovery = withRanges(now.filters, now.ranges);
    sessionStorage.setItem("sisma_visualize", JSON.stringify({ name: now.name, id: now.id, discovery }));
    try {
      const p = await (await api("pool", { discovery })).json();
      if (mine !== exactTicket) return;
      if (p.version !== meta.version) return window.location.reload();
      now.exact = p;
      if (p.strict) {
        now.member = new Uint8Array(N);
        for (const i of p.strict) now.member[i] = 1;
        now.total = p.strict.length;
        now.playlists = playlists(now.member);
      }
      render();
      songs();
    } catch (e) { fail(e); }
  }, 220);

  // ---------- numbers ----------
  const TIERS = { mainstream: "Molto noti", balanced: "Equilibrata", niche: "Di nicchia", deep: "Poco noti" };
  const text = (f, r) => {
    const s = (v) => String(f.show(v)).replace("-", "−").replace(".", ",");
    if (isFree(r)) return "liberi";
    return (r[0] == null ? `fino a ${s(r[1])}` : r[1] == null ? `da ${s(r[0])}` : r[0] < 0 ? `da ${s(r[0])} a ${s(r[1])}` : `${s(r[0])}–${s(r[1])}`) + (f.unit === "%" ? "%" : "");
  };
  const count50 = (n) => (n > 99 ? "oltre 99" : String(n));

  function render() {
    const { result, uni, exact } = now;
    const pending = uni.tier && !exact;
    $("vzName").textContent = now.name + (now.id ? "" : " · modificato");
    $("vzCount").textContent = fmt(now.total);
    $("vzLive").textContent = `${fmt(now.total)} canzoni`;
    $("vzCount").classList.toggle("is-pending", !!pending);
    $("vzVerdict").textContent = pending ? "Calcolo la popolarità…"
      : now.total < PLAYLIST ? "Non bastano per una playlist da 50 brani."
      : !now.playlists ? "Troppi brani degli stessi artisti: non bastano per una playlist da 50."
      : now.playlists === 1 ? "Bastano per 1 playlist da 50 brani."
      : `Bastano per ${count50(now.playlists)} playlist da 50 brani, tutti diversi.`;
    renderWide();
    renderCompare();
    renderFunnel();
    renderHists();
    renderFilters();
    document.querySelectorAll("#vzSlots tr").forEach((tr) => tr.classList.toggle("is-active", tr.dataset.id === now.id));
    drawPool();

    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(withRanges(now.filters, now.ranges))) q.set(k, Array.isArray(v) ? v.join(",") : typeof v === "boolean" ? +v : v);
    // Discovery aims at the middle of each range
    for (const f of FEATURES) {
      const [lo, hi] = now.ranges[f.key];
      if (f.key !== "year" && lo != null && hi != null) q.set(f.key, ((lo + hi) / 2).toFixed(3));
    }
    $("vzGenerate").href = `/generate?${q}#results`;
  }

  function renderWide() {
    const box = $("vzWide"), e = now.exact;
    box.replaceChildren();
    if (!e || e.wide == null || !Object.keys(e.widened).length) return;
    const parts = Object.entries(e.widened).map(([k, r]) => {
      const f = FEATURES.find((x) => x.key === k);
      return f ? `${f.label.toLowerCase()} ${text(f, cleanRange(f, r))}` : null;
    }).filter(Boolean);
    box.append("Sono poche per una playlist varia: SISMA usa prima queste, poi completa pescando da ");
    el(box, "strong", "", `${fmt(e.wide)} canzoni`);
    box.append(` allargando i tuoi limiti (${parts.join(", ")}).`);
  }

  function renderCompare() {
    const box = $("vzCompare");
    box.hidden = !pinned;
    for (const id of ["vzKeyB", "vzMapKeyB"]) { $(id).hidden = !pinned; $(id).textContent = pinned?.name || ""; }
    $("vzPin").textContent = pinned ? "Fissa questa al suo posto" : "Fissa per confronto";
    if (!pinned) return;
    let common = 0;
    for (let i = 0; i < N; i++) common += now.member[i] & pinned.member[i];
    box.replaceChildren();
    const a = el(box, "span"); el(a, "strong", "", pinned.name); a.append(`: ${fmt(pinned.total)} canzoni`);
    el(box, "span", "", `${fmt(common)} in comune`);
    const off = el(box, "button", "link", "Togli");
    off.type = "button";
    off.onclick = () => { pinned = null; render(); };
  }

  function renderFunnel() {
    const list = $("vzFunnel");
    list.replaceChildren();
    const steps = now.uni.steps.map((s) => ({ ...s }));
    FEATURES.forEach((f, k) => {
      if (!isFree(now.ranges[f.key])) steps.push({ label: f.label, detail: text(f, now.ranges[f.key]), count: now.result.cumulative[k] });
    });
    if (now.uni.tier && now.exact?.strict) steps.push({ label: "Popolarità", detail: TIERS[now.uni.tier] || now.uni.tier, count: now.exact.strict.length });
    steps.forEach((s, i) => {
      const before = i ? steps[i - 1].count : s.count, kept = before ? s.count / before : 0;
      const li = el(list, "li");
      const label = el(li, "span", "", s.label);
      if (s.detail) { label.append(" "); el(label, "small", "", s.detail); label.title = `${s.label}: ${s.detail}`; }
      el(el(li, "div", "vz-track"), "i").style.width = `${kept * 100}%`;
      el(li, "b", "", fmt(s.count));
      const cut = (1 - kept) * 100;
      el(li, "em", "", i ? (s.count === before ? "0%" : `−${cut < 1 ? "<1" : cut > 99 && s.count ? ">99" : Math.round(cut)}%`) : "");
    });
  }

  // ---------- limits ----------
  function fit(canvas) {
    const r = canvas.getBoundingClientRect(), d = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(r.width * d), h = Math.round(r.height * d);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    return { w: r.width, h: r.height, d };
  }
  const PAD = 9;
  for (const f of FEATURES) {
    const card = el($("vzHists"), "div", "vz-hist");
    const head = el(card, "header");
    el(head, "h3", "", f.label);
    const box = el(head, "div", "vz-bounds");
    f.inputs = ["minimo", "massimo"].map((side, s) => {
      if (s) box.append("–");
      const input = el(box, "input");
      Object.assign(input, { type: "number", step: f.key === "loudness" ? 0.5 : 1, min: f.show(f.lo), max: f.show(f.hi) });
      input.setAttribute("aria-label", `${f.label}, ${side}`);
      input.onchange = () => {
        const v = f.inputs.map((x, k) => (x.value === "" ? (k ? f.hi : f.lo) : f.read(Number(x.value))));
        setRange(f, v[0], v[1]);
      };
      return input;
    });
    if (f.unit !== "anni") box.append(f.unit);
    f.canvas = el(card, "canvas");
    f.canvas.setAttribute("aria-hidden", "true");
    f.gain = el(card, "div", "vz-gain");

    const valueAt = (e) => {
      const r = f.canvas.getBoundingClientRect();
      return f.lo + Math.max(0, Math.min(1, (e.clientX - r.left - PAD) / (r.width - 2 * PAD))) * (f.hi - f.lo);
    };
    let grab = null;
    f.canvas.addEventListener("pointerdown", (e) => {
      const [lo, hi] = ends(f), v = valueAt(e), slack = ((f.hi - f.lo) * 14) / f.canvas.clientWidth;
      const free = isFree(now.ranges[f.key]);
      const nearest = Math.abs(v - lo) <= Math.abs(v - hi) ? "lo" : "hi";
      const inside = v > lo + slack && v < hi - slack;
      grab = { mode: inside && !free ? "move" : nearest, v, lo, hi };
      f.canvas.setPointerCapture(e.pointerId);
      if (!inside || free) drag(e);
    });
    const drag = (e) => {
      if (!grab) return;
      const v = valueAt(e);
      if (grab.mode === "move") {
        const w = grab.hi - grab.lo, lo = Math.max(f.lo, Math.min(f.hi - w, grab.lo + v - grab.v));
        setRange(f, lo, lo + w);
      } else if (grab.mode === "lo") setRange(f, Math.min(v, grab.hi - f.step), grab.hi);
      else setRange(f, grab.lo, Math.max(v, grab.lo + f.step));
    };
    f.canvas.addEventListener("pointermove", drag);
    for (const type of ["pointerup", "pointercancel"]) f.canvas.addEventListener(type, () => { grab = null; });
  }
  const ends = (f, ranges = now.ranges) => [ranges[f.key][0] ?? f.lo, ranges[f.key][1] ?? f.hi];

  function renderHists() {
    FEATURES.forEach((f, k) => {
      const { w, h, d } = fit(f.canvas), c = f.canvas.getContext("2d");
      if (!w) return;
      const x = (v) => PAD + ((v - f.lo) / (f.hi - f.lo)) * (w - 2 * PAD);
      const base = h - 24, bins = now.result.hist[k], top = Math.max(1, ...bins), bw = (w - 2 * PAD) / f.bins;
      const [lo, hi] = ends(f);
      c.setTransform(d, 0, 0, d, 0, 0);
      c.clearRect(0, 0, w, h);
      c.fillStyle = "#1b2125";
      c.fillRect(x(lo), 0, x(hi) - x(lo), base);
      const bars = (color) => {
        c.fillStyle = color;
        bins.forEach((n, i) => { if (n) { const bh = Math.max(1.5, (n / top) * (base - 8)); c.fillRect(PAD + i * bw, base - bh, Math.max(1, bw - 1), bh); } });
      };
      bars(GREY);
      c.save(); c.beginPath(); c.rect(x(lo), 0, x(hi) - x(lo), base); c.clip(); bars(LIME); c.restore();
      if (pinned) { const [a, b] = ends(f, pinned.ranges); c.fillStyle = BLUE; c.fillRect(x(a), base + 1, Math.max(2, x(b) - x(a)), 3); }
      for (const v of [lo, hi]) {
        c.fillStyle = "#f2f3f0";
        c.fillRect(x(v) - 1, 0, 2, base);
        c.beginPath(); c.roundRect(x(v) - 4, base / 2 - 13, 8, 26, 4); c.fill();
      }
      c.fillStyle = "#a5abb1"; c.font = `12px ${css.fontFamily}`; c.textBaseline = "bottom";
      [f.lo, (f.lo + f.hi) / 2, f.hi].forEach((v, i) => { c.textAlign = ["left", "center", "right"][i]; c.fillText(String(Math.round(f.show(v))).replace("-", "−"), [PAD - 6, w / 2, w - PAD + 6][i], h); });

      const r = now.ranges[f.key];
      f.inputs.forEach((input, s) => { if (Number(input.value) !== f.show([lo, hi][s]) || input.value === "") input.value = f.show([lo, hi][s]); });
      // Same buttons: keep them, or a click in progress would be lost
      const state = `${r}|${now.result.near[k]}|${now.result.only[k]}`;
      if (f.state === state) return;
      f.state = state;
      f.gain.replaceChildren();
      if (isFree(r)) return;
      const offer = (label, n, act) => {
        const b = el(f.gain, "button", "", `${label} `);
        b.type = "button";
        el(b, "strong", "", `+${fmt(n)}`);
        b.onclick = act;
      };
      const amount = f.unit === "%" ? `${Math.round(f.widen * 100)} punti` : `${f.widen} ${f.unit}`;
      offer(`Allarga di ${amount}`, now.result.near[k], () => setRange(f, r[0] == null ? f.lo : r[0] - f.widen, r[1] == null ? f.hi : r[1] + f.widen));
      offer("Togli il limite", now.result.only[k], () => setRange(f, f.lo, f.hi));
    });
  }

  // ---------- other filters ----------
  const CHIPS = [["include_genres", ""], ["genres", ""], ["genres_include", ""], ["include_artists", ""], ["artists", ""], ["region_isos", "Regione "], ["selected_regions", "Regione "],
    ["exclude_genres", "Senza "], ["exclude_artists", "Senza "], ["exclude_keywords", "Senza "]];
  const MAX_CHIPS = 12;
  let allChips = false;
  function renderFilters() {
    if (document.activeElement !== $("vzTier")) $("vzTier").value = now.uni.tier || "";
    $("vzExplicit").checked = now.uni.allow_explicit;
    const box = $("vzChips"), state = JSON.stringify([now.filters, allChips]);
    if (box.dataset.state === state) return;
    box.dataset.state = state;
    box.replaceChildren();
    for (const [key, prefix] of CHIPS) for (const value of asList(now.filters[key])) {
      const b = el(box, "button", "", `${prefix}${value} ×`);
      b.type = "button";
      b.setAttribute("aria-label", `Togli ${prefix}${value}`);
      b.onclick = () => {
        const rest = asList(now.filters[key]).filter((v) => v !== value);
        if (rest.length) now.filters[key] = rest.join(","); else delete now.filters[key];
        refilter();
      };
    }
    const chips = [...box.children];
    if (chips.length <= MAX_CHIPS + 2) return;
    if (!allChips) chips.slice(MAX_CHIPS).forEach((c) => c.remove());
    const more = el(box, "button", "vz-more", allChips ? "Mostra meno" : `Mostra altri ${chips.length - MAX_CHIPS}`);
    more.type = "button";
    more.onclick = () => { allChips = !allChips; renderFilters(); };
  }
  $("vzTier").onchange = (e) => { now.filters.popularity_tier = e.target.value; refilter(); };
  $("vzExplicit").onchange = (e) => { now.filters.allow_explicit = e.target.checked ? 1 : 0; refilter(); };
  let known = [];
  const addGenre = () => {
    const g = $("vzGenre").value.trim().toLowerCase();
    if (!known.includes(g)) return;
    const key = ["include_genres", "genres_include", "genres"].find((k) => asList(now.filters[k]).length) || "genres";
    now.filters[key] = [...new Set([...asList(now.filters[key]), g])].join(",");
    $("vzGenre").value = "";
    refilter();
  };
  const suggest = debounce(async () => {
    const q = $("vzGenre").value.trim();
    if (q.length < 2) return;
    try {
      known = (await (await fetch(`/genre_search?q=${encodeURIComponent(q)}`)).json()).slice(0, 40);
      $("vzGenres").replaceChildren(...known.map((g) => { const o = document.createElement("option"); o.value = g; return o; }));
    } catch (e) { console.error(e); }
  }, 180);
  $("vzGenre").addEventListener("input", (e) => { if (e.inputType === "insertReplacementText" || !e.inputType) addGenre(); else suggest(); });
  $("vzGenre").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); addGenre(); } });

  // ---------- buttons ----------
  $("vzPin").onclick = () => {
    pinned = { name: now.name + (now.id ? "" : " (modificato)"), total: now.total, member: now.member.slice(), ranges: structuredClone(now.ranges) };
    render();
  };
  $("vzCopy").onclick = async () => {
    const lines = FEATURES.filter((f) => !isFree(now.ranges[f.key])).map((f) => {
      const v = (x) => (x == null ? "None" : String(+x.toFixed(3)));
      return `${f.key}_min=${v(now.ranges[f.key][0])}, ${f.key}_max=${v(now.ranges[f.key][1])},`;
    });
    let ok = true;
    try { await navigator.clipboard.writeText(lines.join("\n")); } catch { ok = false; }
    $("vzCopy").textContent = ok ? "Copiati" : "Copia non riuscita";
    setTimeout(() => { $("vzCopy").textContent = "Copia parametri"; }, 1600);
  };

  // ---------- map ----------
  const baseCanvas = $("vzMapBase"), mapCanvas = $("vzMapPool"), tip = $("vzTip");
  const view = { k: 1, x: 0, y: 0 };
  $("vzAxisL").textContent = meta.axes[0].low && `← ${meta.axes[0].low}`; $("vzAxisR").textContent = meta.axes[0].high && `${meta.axes[0].high} →`;
  $("vzAxisB").textContent = meta.axes[1].low && `↓ ${meta.axes[1].low}`; $("vzAxisT").textContent = meta.axes[1].high && `↑ ${meta.axes[1].high}`;
  // map units -> pixels of a canvas w x h
  const place = (w, h) => { const sx = (w / 2.36) * view.k, sy = (h / 2.36) * view.k; return { sx, sy: -sy, ox: w / 2 - view.x * sx, oy: h / 2 + view.y * sy }; };

  function drawBase() {
    fit(baseCanvas);
    const w = baseCanvas.width, h = baseCanvas.height;
    if (!w) return;
    const p = place(w, h), density = new Float32Array(w * h), { x, y } = col;
    for (let i = 0; i < N; i++) {
      const px = (x[i] * p.sx + p.ox) | 0, py = (y[i] * p.sy + p.oy) | 0;
      if (px > 0 && py > 0 && px < w - 1 && py < h - 1) { const q = py * w + px; density[q]++; density[q + 1] += 0.6; density[q + w] += 0.6; density[q + w + 1] += 0.4; }
    }
    const c = baseCanvas.getContext("2d"), img = c.createImageData(w, h);
    for (let q = 0; q < density.length; q++) if (density[q]) {
      img.data[q * 4] = 140; img.data[q * 4 + 1] = 155; img.data[q * 4 + 2] = 165;
      img.data[q * 4 + 3] = Math.min(190, 38 + 34 * density[q]);
    }
    c.putImageData(img, 0, 0);
  }
  function drawPool() {
    if (!now.member) return;
    const { w, h, d } = fit(mapCanvas), c = mapCanvas.getContext("2d");
    if (!w) return;
    const p = place(w, h);
    c.setTransform(d, 0, 0, d, 0, 0);
    c.clearRect(0, 0, w, h);
    const dots = (member, total, color) => {
      const size = Math.min(8, Math.max(1.2, 7 - Math.log10(total + 1) * 1.35) * Math.sqrt(view.k));
      c.fillStyle = color;
      // While a limit is dragged a sample is enough; the full map follows
      const every = now.exact ? 1 : Math.ceil(total / 12000);
      c.globalAlpha = total > 20000 ? 0.45 : 0.85;
      if (total < 4000) {
        for (let i = 0; i < N; i++) if (member[i]) { c.beginPath(); c.arc(col.x[i] * p.sx + p.ox, col.y[i] * p.sy + p.oy, size / 2 + 0.5, 0, 7); c.fill(); }
      } else for (let i = 0, seen = 0; i < N; i++) if (member[i] && seen++ % every === 0) c.fillRect(col.x[i] * p.sx + p.ox - size / 2, col.y[i] * p.sy + p.oy - size / 2, size, size);
      c.globalAlpha = 1;
    };
    if (pinned) dots(pinned.member, pinned.total, BLUE);
    dots(now.member, now.total, LIME);
    if (hovered >= 0) {
      c.beginPath(); c.arc(col.x[hovered] * p.sx + p.ox, col.y[hovered] * p.sy + p.oy, 8, 0, 7);
      c.strokeStyle = "#fff"; c.lineWidth = 2; c.stroke();
    }
  }
  let hovered = -1, mapFrame = 0;
  const redrawMap = () => { if (!mapFrame) mapFrame = requestAnimationFrame(() => { mapFrame = 0; drawBase(); drawPool(); }); };
  function zoom(factor) {
    if (!factor) Object.assign(view, { k: 1, x: 0, y: 0 });
    else view.k = Math.max(1, Math.min(24, view.k * factor));
    if (view.k === 1) view.x = view.y = 0;
    hover(-1);
    redrawMap();
  }
  document.querySelectorAll("[data-zoom]").forEach((b) => { b.onclick = () => zoom(Number(b.dataset.zoom)); });
  mapCanvas.addEventListener("wheel", (e) => { if (e.ctrlKey || e.metaKey) { e.preventDefault(); zoom(Math.exp(-e.deltaY * 0.01)); } }, { passive: false });

  const songCache = new Map();
  async function songInfo(row) {
    if (!songCache.has(row)) songCache.set(row, (await (await api(`names?rows=${row}`)).json())[0]);
    return songCache.get(row);
  }
  function hover(row, px, py) {
    if (row === hovered) return;
    hovered = row;
    mapCanvas.classList.toggle("is-song", row >= 0);
    tip.hidden = true;
    drawPool();
    if (row < 0) return;
    setTimeout(async () => {
      if (hovered !== row) return;
      try {
        const s = await songInfo(row);
        if (hovered !== row) return;
        tip.replaceChildren();
        el(tip, "strong", "", s.name);
        el(tip, "div", "", s.artists);
        el(tip, "div", "", `${s.bpm} BPM · energia ${pct(s.energy)}% · mood ${pct(s.valence)}% · ${s.year || "anno ignoto"}`);
        tip.hidden = false;
        const box = $("vzMap");
        tip.style.left = `${Math.max(6, Math.min(px + 14, box.clientWidth - tip.offsetWidth - 6))}px`;
        tip.style.top = `${py + 16 + tip.offsetHeight > box.clientHeight ? py - tip.offsetHeight - 12 : py + 16}px`;
      } catch (e) { console.error(e); }
    }, 70);
  }
  let pan = null;
  mapCanvas.addEventListener("pointerdown", (e) => { pan = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y, moved: false }; mapCanvas.setPointerCapture(e.pointerId); });
  mapCanvas.addEventListener("pointermove", (e) => {
    const r = mapCanvas.getBoundingClientRect(), p = place(r.width, r.height);
    if (pan) {
      const dx = e.clientX - pan.x, dy = e.clientY - pan.y;
      if (!pan.moved && Math.hypot(dx, dy) < 5) return;
      pan.moved = true;
      mapCanvas.classList.add("is-drag");
      const edge = 1.18 * (1 - 1 / view.k) + 0.0001;
      view.x = Math.max(-edge, Math.min(edge, pan.vx - dx / p.sx));
      view.y = Math.max(-edge, Math.min(edge, pan.vy - dy / p.sy));
      hover(-1);
      return redrawMap();
    }
    if (!now.member) return;
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = -1, near = 12 * 12;
    for (let i = 0; i < N; i++) if (now.member[i] || pinned?.member[i]) {
      const dx = col.x[i] * p.sx + p.ox - mx, dy = col.y[i] * p.sy + p.oy - my, q = dx * dx + dy * dy;
      if (q < near) { near = q; best = i; }
    }
    hover(best, mx, my);
  });
  mapCanvas.addEventListener("pointerup", async (e) => {
    const click = pan && !pan.moved;
    pan = null;
    mapCanvas.classList.remove("is-drag");
    if (click && hovered >= 0 && e.pointerType === "mouse") {
      const tab = window.open("", "_blank");
      try { const s = await songInfo(hovered); if (tab) { tab.opener = null; tab.location = `https://open.spotify.com/track/${encodeURIComponent(s.id)}`; } } catch { tab?.close(); }
    }
  });
  mapCanvas.addEventListener("pointercancel", () => { pan = null; mapCanvas.classList.remove("is-drag"); });
  mapCanvas.addEventListener("pointerleave", () => hover(-1));

  // ---------- songs ----------
  let order = "top", songTicket = 0;
  async function songs() {
    const mine = ++songTicket, rows = [], starred = order === "starred", chosen = order === "choices";
    for (let i = 0; i < N; i++) if (now.member[i]) rows.push(i);
    if (order === "top") rows.sort((a, b) => col.popularity[b] - col.popularity[a]);
    else for (let i = 0; i < Math.min(15, rows.length); i++) { const j = i + Math.floor(Math.random() * (rows.length - i)); [rows[i], rows[j]] = [rows[j], rows[i]]; }
    try {
      const list = starred ? await (await api("favorites")).json()
        : chosen ? await (await api("song_choices")).json()
        : rows.length ? await (await api(`names?rows=${rows.slice(0, 15).join(",")}`)).json() : [];
      if (mine !== songTicket) return;
      const body = $("vzSongs");
      body.replaceChildren();
      $("vzSongsTitle").textContent = starred ? "I tuoi preferiti" : chosen ? "Aggiunte ed escluse da te" : "Chi c'è nel pool";
      if (!list.length) el(el(body, "tr"), "td", "", starred ? "Nessun preferito: clicca la stella accanto a un brano." : chosen ? "Nessuna: cerca una canzone in “Dove va questa canzone?” per aggiungerla a una fascia o escluderla." : "Nessuna canzone rispetta tutte le scelte: allarga un limite.").colSpan = 9;
      for (const s of list) {
        const tr = el(body, "tr");
        el(tr, "td").append(SismaStars.button(s.id, s.name));
        const cell = el(el(tr, "td"), "div", "cell-song");
        cell.append(SismaCovers.link(s.id));
        const title = el(cell, "div"), a = el(title, "a", "", s.name);
        if (chosen) {
          const b = el(title, "button", "vz-choice", s.choices.map((c) => `${c.action === "add" ? "Aggiunta a" : "Esclusa da"} ${c.scope === "*" ? "tutto SISMA" : c.scope.split("|").slice(0, 2).join(", ")}`).join(" · ") + ". Cambia");
          b.type = "button";
          b.onclick = () => { where(s); $("vzFind").scrollIntoView({ behavior: "smooth", block: "center" }); };
        }
        if (starred && !now.member[s.row]) el(title, "small", "", "Fuori da questa selezione");
        a.href = `https://open.spotify.com/track/${encodeURIComponent(s.id)}`; a.target = "_blank"; a.rel = "noopener";
        for (const v of [s.artists, s.genres.join(", "), s.year || "—", s.bpm, `${pct(s.energy)}%`, `${pct(s.valence)}%`, s.popularity]) el(tr, "td", "", v);
      }
      SismaStars.paint(body);
      SismaCovers.watch(body);
    } catch (e) { fail(e); }
  }
  const pick = (kind) => () => { order = kind; $("vzTop").setAttribute("aria-pressed", String(kind === "top")); $("vzRandom").setAttribute("aria-pressed", String(kind === "random")); $("vzStarred").setAttribute("aria-pressed", String(kind === "starred")); $("vzChoices").setAttribute("aria-pressed", String(kind === "choices")); songs(); };
  $("vzTop").onclick = pick("top");
  $("vzRandom").onclick = pick("random");
  $("vzStarred").onclick = pick("starred");
  $("vzChoices").onclick = pick("choices");

  // ---------- time slots: presets, then the ones saved in the Planner ----------
  function daysOf(weekdays) {
    const names = ["lun", "mar", "mer", "gio", "ven", "sab", "dom"];
    const days = [...new Set((weekdays || []).map((d) => (Number(d) + 6) % 7))].sort();
    const inRow = days.length > 2 && days.at(-1) - days[0] === days.length - 1;
    return inRow ? `${names[days[0]]}–${names[days.at(-1)]}` : days.map((d) => names[d]).join(", ");
  }
  function slotList() {
    const list = window.SISMA_PRESETS.map((p) => ({ id: `preset:${p}`, name: p.split(" (")[0], group: "Preset", discovery: { preset: p } }));
    try {
      const plan = JSON.parse(localStorage.getItem("sisma_planner_plan_v1") || "null");
      for (const [id, s] of Object.entries(plan?.slots || {})) {
        if (s?.discovery && Object.keys(s.discovery).length) list.push({ id: `slot:${id}`, name: s.name || "Fascia", group: "Le fasce del tuo Planner", note: `${daysOf(s.weekdays)} ${s.start}–${s.end}${String(s.discovery.genres || "").trim() ? "" : ", tutti i generi"}`, discovery: s.discovery });
      }
    } catch (e) { console.error(e); }
    return list;
  }
  async function renderSlots(slots) {
    const rows = await Promise.all(slots.map(async (s) => {
      const u = await universe(s.discovery), ranges = cleanRanges(u.ranges);
      let { member, total } = count(u.mask, ranges);
      if (u.tier) {
        const { strict } = await (await api("pool", { discovery: withRanges(filtersOf(s.discovery), ranges) })).json();
        member = new Uint8Array(N); for (const i of strict) member[i] = 1; total = strict.length;
      }
      return { ...s, ranges, total, playlists: playlists(member) };
    }));
    const top = Math.max(1, ...rows.map((r) => r.total)), body = $("vzSlots");
    let group = null;
    for (const r of rows) {
      if (r.group !== group) {
        group = r.group;
        const th = el(el(body, "tr", "vz-group"), "th", "", group);
        th.colSpan = 7;
        th.scope = "rowgroup";
        el(th, "span", "", group === "Preset" ? "Solo i limiti: contano tutti i generi e anche i brani poco noti" : "Limiti più generi e popolarità della fascia, quindi meno canzoni");
      }
      const tr = el(body, "tr");
      tr.dataset.id = r.id;
      const name = el(tr, "td"), b = el(name, "button", "", r.name);
      b.type = "button";
      if (r.note) el(name, "small", "", r.note);
      const bar = el(el(tr, "td"), "div", "vz-bar");
      el(bar, "i").style.width = `${(r.total / top) * 70}%`;
      el(bar, "span", "", fmt(r.total));
      el(tr, "td", "", r.playlists ? count50(r.playlists) : "nessuna");
      for (const f of FEATURES.slice(0, 4)) {
        const td = el(tr, "td"), i = el(el(td, "div", "vz-strip"), "i"), [lo, hi] = ends(f, r.ranges);
        i.style.left = `${((lo - f.lo) / (f.hi - f.lo)) * 100}%`;
        i.style.width = `${((hi - lo) / (f.hi - f.lo)) * 100}%`;
        el(td, "span", "vz-range", text(f, r.ranges[f.key]));
      }
      tr.onclick = () => open(r.name, r.discovery, r.id);
      tr.classList.toggle("is-active", r.id === now.id);
    }
  }

  // ---------- one song: in which slots of the calendar it can play ----------
  let findTicket = 0, whereTicket = 0;
  const findNote = $("vzFindNote").textContent;
  async function find() {
    const mine = ++findTicket, q = $("vzFind").value.trim(), box = $("vzFound");
    if (q.length < 2) { box.hidden = true; $("vzFindNote").textContent = $("vzWhere").hidden ? findNote : ""; return; }
    try {
      const list = await (await api(`find?q=${encodeURIComponent(q)}`)).json();
      if (mine !== findTicket) return;
      box.replaceChildren();
      for (const s of list) {
        const b = el(el(box, "li"), "button");
        b.type = "button";
        el(b, "strong", "", s.name);
        el(b, "span", "", `${s.artists}${s.year ? `, ${s.year}` : ""}`);
        b.onclick = () => { findTicket++; box.hidden = true; $("vzFind").value = ""; where(s); };
      }
      box.hidden = !list.length;
      $("vzFindNote").textContent = list.length ? "" : "Nessuna canzone trovata: non è nel catalogo, oppure è tra quelle tolte dai filtri di pulizia.";
    } catch (e) { console.error(e); $("vzFindNote").textContent = "Non riesco a cercare. Controlla che SISMA sia acceso."; }
  }
  $("vzFind").addEventListener("input", debounce(find, 180));
  $("vzFind").addEventListener("keydown", (e) => {
    if (e.key === "Escape") $("vzFound").hidden = true;
    if (e.key === "Enter" && !$("vzFound").hidden) $("vzFound").querySelector("button")?.click();
  });

  // One click to change something about the song, then the slots are read again
  function choice(parent, text, path, body, saved, song) {
    const b = el(parent, "button", "mini-btn", text);
    b.type = "button";
    b.onclick = async () => {
      b.disabled = true;
      try {
        const r = await fetch(`/planner/api/${path}/choose`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        await where(song, saved);
        if (order === "choices") songs();
      } catch (e) { console.error(e); b.disabled = false; $("vzFindNote").textContent = "Non riesco a salvare. Controlla che SISMA sia acceso."; }
    };
    return b;
  }

  // With the star the genre doesn't count any more: other slots
  let shownSong = null;
  document.addEventListener("sisma:stars", (e) => {
    if (shownSong && !$("vzWhere").hidden && e.detail === shownSong.id) where(shownSong);
  });

  async function where(song, saved = "") {
    shownSong = song;
    const mine = ++whereTicket, box = $("vzWhere");
    $("vzFindNote").textContent = "Guardo tutte le fasce…";
    try {
      const { slots, genres, everywhere } = await (await api(`slots_of?track_id=${encodeURIComponent(song.id)}`)).json();
      if (mine !== whereTicket) return;
      box.replaceChildren();
      const head = el(box, "div", "vz-song");
      head.append(SismaCovers.link(song.id));
      const text = el(head, "div", "vz-song-text"), a = el(text, "a", "", song.name);
      a.href = `https://open.spotify.com/track/${encodeURIComponent(song.id)}`; a.target = "_blank"; a.rel = "noopener"; a.title = "Apri su Spotify";
      el(text, "span", "", song.artists);
      el(text, "span", "", `${song.bpm} BPM, energia ${pct(song.energy)}%, mood ${pct(song.valence)}%, danceability ${pct(song.danceability)}%, popolarità ${song.popularity}`);
      el(text, "span", "", genres.join(", ") || "Senza genere");
      const tools = el(head, "div", "vz-song-tools");
      tools.append(SismaStars.button(song.id, song.name));
      const set = (action, scope, undo) => ({ action, scope, undo, track_id: song.id });
      if (everywhere) choice(tools, "Riammettila", "songs", set("exclude", "*", true), "Riammessa.", song);
      else choice(tools, "Non usarla mai", "songs", set("exclude", "*", false), "Esclusa da tutto SISMA.", song);
      if (everywhere) el(box, "p", "vz-out", "L'hai esclusa da tutto SISMA: non esce né in Discovery né nel Planner.");
      const later = " Nel Planner vale da quando rigeneri la fascia o ricarichi il calendario.";
      const kept = new Map(); // genre never wanted -> slots
      for (const s of slots) for (const w of s.why) for (const g of w.genres || []) kept.set(g, (kept.get(g) || 0) + 1);
      if (!everywhere) for (const [g, n] of kept) {
        const line = el(box, "div", "vz-genre");
        el(line, "span", "", `Il genere “${g}” è escluso in ${n} ${n === 1 ? "fascia" : "fasce"}, e con lui tutte le sue canzoni.`);
        choice(line, `Riammetti ${g}`, "genres", { action: "allow", genre: g, scope: "*" }, `“${g}” riammesso in tutto il calendario.${later}`, song);
      }
      const yes = everywhere ? [] : slots.filter((s) => s.fits), near = everywhere ? [] : slots.filter((s) => s.why.length === 1), no = everywhere ? [] : slots.filter((s) => s.why.length > 1);
      const group = (parent, list) => {
        const ul = el(parent, "ul", "vz-where");
        for (const s of list) {
          const b = el(el(ul, "li", s.fits ? "is-in" : ""), "button");
          b.type = "button";
          b.title = "Studia questa fascia";
          el(b, "strong", "", s.rule.name);
          el(b, "span", "", `${daysOf(s.rule.weekdays)} ${s.rule.start}–${s.rule.end}`);
          if (s.hand === "add") el(b, "em", "is-hand", "Aggiunta da te");
          if (s.any_genre) el(b, "em", "is-hand", "Preferita: il genere non conta");
          for (const w of s.why) el(b, "em", "", w.text);
          b.onclick = () => { open(s.rule.name, s.discovery, `calendar:${s.discovery.slot_key}`); $("vzName").scrollIntoView({ behavior: "smooth", block: "center" }); };
          const key = s.discovery.slot_key, li = b.parentNode, name = s.rule.name;
          if (everywhere) continue;
          if (s.hand === "exclude") choice(li, "Rimettila", "songs", set("exclude", key, true), `Rimessa in ${name}.${later}`, song);
          else if (s.hand === "add") choice(li, "Annulla", "songs", set("add", key, true), `Non è più aggiunta a ${name}.${later}`, song);
          else if (s.fits) choice(li, "Togli da qui", "songs", set("exclude", key, false), `Tolta da ${name}.${later}`, song);
          else if (s.can_add) choice(li, "Metti qui", "songs", set("add", key, false), `Aggiunta a ${name}.${later}`, song);
        }
      };
      if (!everywhere) el(box, "h3", "", yes.length ? `Può suonare in ${yes.length} ${yes.length === 1 ? "fascia" : "fasce"} su ${slots.length}` : `Non può suonare in nessuna delle ${slots.length} fasce`);
      if (yes.length) group(box, yes);
      if (near.length) { el(box, "h3", "", "Ci andrebbe quasi: un solo motivo la tiene fuori"); group(box, near); }
      if (no.length) {
        const more = el(box, "details");
        el(more, "summary", "", `Fuori per più motivi (${no.length})`);
        group(more, no);
      }
      box.hidden = false;
      $("vzFindNote").textContent = saved;
      SismaStars.paint(box);
      SismaCovers.watch(box);
    } catch (e) { console.error(e); $("vzFindNote").textContent = "Non riesco a leggere le fasce. Controlla che SISMA sia acceso."; }
  }

  // ---------- start ----------
  const slots = slotList();
  let saved = null;
  try { saved = JSON.parse(sessionStorage.getItem("sisma_visualize") || "null"); } catch { /* start from a preset */ }
  if (saved?.discovery) await open(saved.name || "Selezione", saved.discovery, "id" in saved ? saved.id : "discovery");
  else await open(slots[0].name, slots[0].discovery, slots[0].id);
  ready();
  drawBase();
  new ResizeObserver(debounce(() => { if (now.result) { drawBase(); render(); } }, 80)).observe($("workspace"));
  // A calendar loaded in the Planner has 27 slots: the rest of the page doesn't wait for them.
  const waiting = el(el($("vzSlots"), "tr", "vz-waiting"), "td", "", `Calcolo ${slots.length} fasce…`);
  waiting.colSpan = 7;
  try { await renderSlots(slots); } catch (e) { fail(e); }
  waiting.parentNode.remove();
})();
