// app/static/js/planner.js
// The week as a seismograph: one trace per day, one bar per track.
(() => {
  const START_DAY = "06:00";
  const END_DAY = "24:00";
  const STEP_MIN = 30;
  const COLS = 28; // the 4 weeks a plan can cover
  const LS_PLAN_KEY = "sisma_planner_plan_v1";
  const LS_METRIC_KEY = "sisma_planner_metric";

  const DEFAULT_K = 50;
  const DEFAULT_MAX_PER_ARTIST = 2;
  const DEFAULT_COOLDOWN_DAYS = 2;
  const SLOT_PLAYLIST_SORT_DEFAULT = "rise"; // rise | fall | arc | random
  const TYPICAL_SECONDS = 222; // tracks of plans saved before their length was stored

  const FLOW_TITLES = { rise: "Il ritmo sale", fall: "Il ritmo scende", arc: "Il ritmo sale, poi riposa", random: "Ordine casuale" };

  const $ = (id) => document.getElementById(id);

  // ---------------- State ----------------
  let rows = 0;
  let startDate = null; // Monday of the first week
  let gridState = [];   // [rows][COLS] -> slotId|null
  let slots = {};       // slotId -> slot
  let selected = { slotId: null, dayISO: null };
  let trackId = null;   // selected track of the selected slot
  let week = 0;         // week on screen
  let overview = false; // all 4 weeks
  let metric = "energy"; // height of the wave
  let dragged = null;   // { slotId, col, grab }
  let candidateRows = [];
  let candidateMode = null; // null | "add" | "replace"

  // ---------------- Utils ----------------
  const pad2 = (n) => String(n).padStart(2, "0");

  function timeToMin(t) {
    const [hh, mm] = String(t).split(":").map(x => parseInt(x, 10));
    return hh * 60 + mm;
  }

  function minToTime(m) {
    const hh = Math.floor(m / 60);
    const mm = m % 60;
    return `${pad2(hh)}:${pad2(mm)}`;
  }

  function clampToStep(mins) {
    return Math.round(mins / STEP_MIN) * STEP_MIN;
  }

  function todayStart() {
    const d = new Date();
    d.setHours(0,0,0,0);
    return d;
  }

  function getStartOfWeekMonday(d) {
    const x = new Date(d);
    x.setHours(0,0,0,0);
    const day = x.getDay(); // 0=Dom ... 6=Sab
    const diff = (day === 0) ? -6 : (1 - day);
    x.setDate(x.getDate() + diff);
    return x;
  }

  function fmtLocalISODate(d) {
    return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
  }

  function computeDayISO(c) {
    const d = new Date(startDate);
    d.setDate(startDate.getDate() + c);
    return fmtLocalISODate(d);
  }

  function getSlotTimeKey(slot) {
    return `${slot.start || ""}-${slot.end || ""}`;
  }

  // deterministic seed from string (fast hash)
  function hashSeed(str) {
    let h = 2166136261;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return Math.abs(h);
  }

  function safeText(x, fallback="") {
    const s = (x == null) ? "" : String(x);
    return s.trim() ? s.trim() : fallback;
  }

  function escapeHtml(s) {
    return String(s || "")
      .replaceAll("&","&amp;")
      .replaceAll("<","&lt;")
      .replaceAll(">","&gt;")
      .replaceAll('"',"&quot;")
      .replaceAll("'","&#039;");
  }

  function uniq(arr) {
    const out = [];
    const seen = new Set();
    (arr || []).forEach(v => {
      const k = String(v);
      if (!k || seen.has(k)) return;
      seen.add(k);
      out.push(v);
    });
    return out;
  }

  function normalizeWeekdays(wd) {
    const out = [];
    (wd || []).forEach(x => {
      const n = Number(x);
      if (Number.isFinite(n) && n >= 0 && n <= 6) out.push(n);
    });
    const u = uniq(out);
    return u.length ? u : [1,2,3,4,5];
  }

  function el(tag, className = "", text = null) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  const number = (v) => (v == null || v === "" || !Number.isFinite(Number(v)) ? null : Number(v));
  const percent = (v) => (v == null ? "—" : `${Math.round(v * 100)}%`);
  const seconds = (t) => number(t.seconds) || TYPICAL_SECONDS;
  const dayDate = (c) => new Date(`${computeDayISO(c)}T00:00:00`);
  const dateLabel = (d, options) => d.toLocaleDateString("it-IT", options);
  const capital = (s) => s.charAt(0).toUpperCase() + s.slice(1);
  const clock = (minutes) => minToTime(Math.floor(minutes) % (24 * 60));
  const colorOf = (slot) => (/^#[0-9a-f]{6}$/i.test(slot?.color || "") ? slot.color : "#FFD403");

  // ---------------- Plan ----------------
  function ensureTrackEnabledFlags(slot, dayISO) {
    if (!slot || !dayISO) return [];
    if (!slot.playlistsByDay) slot.playlistsByDay = {};

    const playlist = slot.playlistsByDay[dayISO] || [];
    playlist.forEach((t) => {
      if (typeof t.enabled !== "boolean") t.enabled = true;
    });
    slot.playlistsByDay[dayISO] = playlist;
    return playlist;
  }

  function getEnabledPlaylist(slot, dayISO) {
    const playlist = ensureTrackEnabledFlags(slot, dayISO);
    return playlist.filter(t => t.enabled !== false);
  }

  function ensurePlaylistSortByDay(slot) {
    if (!slot) return {};

    if (
      !slot.playlistSortByDay ||
      typeof slot.playlistSortByDay !== "object" ||
      Array.isArray(slot.playlistSortByDay)
    ) {
      slot.playlistSortByDay = {};
    }

    return slot.playlistSortByDay;
  }

  function normalizePlaylistSortMode(mode, fallback = SLOT_PLAYLIST_SORT_DEFAULT) {
    const now = { bpm_asc: "rise", bpm_desc: "fall" }[mode] || mode; // names of older plans
    return ["rise", "fall", "arc", "random"].includes(now) ? now : fallback;
  }

  function getPlaylistSortMode(slot, dayISO) {
    if (!slot || !dayISO) return SLOT_PLAYLIST_SORT_DEFAULT;

    const byDay = ensurePlaylistSortByDay(slot);
    return normalizePlaylistSortMode(byDay[dayISO], normalizePlaylistSortMode(slot.flow));
  }

  function setPlaylistSortMode(slot, dayISO, mode) {
    if (!slot || !dayISO) return;

    const byDay = ensurePlaylistSortByDay(slot);
    byDay[dayISO] = normalizePlaylistSortMode(mode);
  }

  function save() {
    try {
      const payload = {
        version: 1,
        startDateISO: startDate ? fmtLocalISODate(startDate) : null,
        slots,
        report: {}
      };
      localStorage.setItem(LS_PLAN_KEY, JSON.stringify(payload));
    } catch {}
  }

  function load() {
    try {
      const raw = localStorage.getItem(LS_PLAN_KEY);
      if (!raw) return false;

      const obj = JSON.parse(raw);
      if (!obj || typeof obj !== "object") return false;

      const sd = obj.startDateISO ? new Date(`${obj.startDateISO}T00:00:00`) : null;
      startDate = sd && !Number.isNaN(sd.getTime()) ? sd : null;
      slots = obj.slots || {};

      const older = Object.values(slots).some((s) => s && !s.flow);
      Object.keys(slots).forEach(id => {
        const s = slots[id];
        if (!s) return;
        s.id = s.id || id;
        if (!s.playlistsByDay) s.playlistsByDay = {};
        ensurePlaylistSortByDay(s);
        upgradeSlotOrder(s);
        if (!s.weekdays) s.weekdays = [1,2,3,4,5];
        if (!s.discovery) s.discovery = {};
        if (s.k == null) s.k = DEFAULT_K;
        if (s.max_per_artist == null) s.max_per_artist = DEFAULT_MAX_PER_ARTIST;
        if (s.cooldown_days == null) s.cooldown_days = DEFAULT_COOLDOWN_DAYS;
      });

      if (older) save(); // the Spotify export reads the saved plan
      return true;
    } catch {
      return false;
    }
  }

  function buildSlotId(slot, discovery) {
    const core = {
      name: safeText(slot?.name, "Slot"),
      start: safeText(slot?.start, "10:00"),
      end: safeText(slot?.end, "11:00"),
      weekdays: normalizeWeekdays(slot?.weekdays),
      discovery: discovery || {}
    };
    const h = hashSeed(JSON.stringify(core)).toString(16).slice(0, 10);
    return `slot_${h}`;
  }

  function ensureGridSize() {
    const start = timeToMin(START_DAY);
    const end   = timeToMin(END_DAY);
    rows = Math.floor((end - start) / STEP_MIN);
    if (!startDate) startDate = getStartOfWeekMonday(todayStart());
    gridState = Array.from({ length: rows }, () => Array.from({ length: COLS }, () => null));
  }

  // A single day can be added or taken away by dragging, whatever the weekdays of the slot.
  // Same rule as buildPlannerOccurrences in spotify.js.
  function isSlotOnDay(slot, c) {
    const dayISO = computeDayISO(c);
    if ((slot.hiddenDays || []).includes(dayISO)) return false;
    if ((slot.extraDays || []).includes(dayISO)) return true;
    if (Math.floor(c / 7) + 1 > Math.max(1, Number(slot.weeks) || 1)) return false;
    return normalizeWeekdays(slot.weekdays).includes(new Date(`${dayISO}T00:00:00`).getDay());
  }

  function computeCoverageCellsForSlot(slot) {
    const out = [];
    const startMin = timeToMin(START_DAY);
    const a = Math.max(startMin, clampToStep(timeToMin(slot.start)));
    const b = Math.min(timeToMin(END_DAY), clampToStep(timeToMin(slot.end)));
    if (b <= a) return out;

    const r0 = Math.floor((a - startMin) / STEP_MIN);
    const r1 = Math.ceil((b - startMin) / STEP_MIN) - 1;

    for (let c = 0; c < COLS; c++) {
      if (!isSlotOnDay(slot, c)) continue;
      for (let r = r0; r <= r1; r++) {
        if (r < 0 || r >= rows) continue;
        out.push([r, c]);
      }
    }

    return out;
  }

  function rebuildGridStateFromSlots() {
    ensureGridSize();
    for (const [id, slot] of Object.entries(slots)) {
      if (slot) for (const [r, c] of computeCoverageCellsForSlot(slot)) gridState[r][c] = id;
    }
  }

  function cleanSlotDayOverrides(slot) {
    if (!slot) return;

    slot.extraDays = Array.isArray(slot.extraDays) ? slot.extraDays : [];
    slot.hiddenDays = Array.isArray(slot.hiddenDays) ? slot.hiddenDays : [];

    slot.extraDays = uniq(slot.extraDays).filter(day => !slot.hiddenDays.includes(day));
    slot.hiddenDays = uniq(slot.hiddenDays).filter(day => !slot.extraDays.includes(day));
  }

  function computePlaylistStats(playlist) {
    const items = Array.isArray(playlist) ? playlist : [];
    if (!items.length) {
      return {
        tracks: 0,
        energy: null,
        mood: null,
        danceability: null,
        bpm: null,
        topGenres: []
      };
    }

    const avg = (arr) => arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : null;

    const bpms = items
      .map(x => (x.bpm == null || x.bpm === "" ? NaN : Number(x.bpm)))
      .filter(Number.isFinite);

    const energies = items
      .map(x => Number(x.energy))
      .filter(Number.isFinite);

    const moods = items
      .map(x => Number(x.valence ?? x.mood))
      .filter(Number.isFinite);

    const dances = items
      .map(x => Number(x.danceability))
      .filter(Number.isFinite);

    const genreCount = {};

    items.forEach(x => {
      const raw = safeText(x.genre ?? x.track_genre, "");
      if (!raw) return;

      const genres = raw
        .split(",")
        .map(g => g.trim())
        .filter(Boolean);

      genres.forEach(g => {
        const key = g.toLowerCase();
        genreCount[key] = (genreCount[key] || 0) + 1;
      });
    });

    const topGenres = Object.entries(genreCount)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3)
      .map(([g]) => g);

    return {
      tracks: items.length,
      energy: avg(energies),
      mood: avg(moods),
      danceability: avg(dances),
      bpm: avg(bpms),
      topGenres
    };
  }

  function getAllUsedTrackIds() {
    const used = new Set();

    Object.values(slots).forEach((slot) => {
      const byDay = slot?.playlistsByDay || {};
      Object.values(byDay).forEach((playlist) => {
        (playlist || []).forEach((t) => {
          const id = safeText(t.track_id, "");
          if (id) used.add(id);
        });
      });
    });

    return used;
  }  

  // Same rules as app/services/flow.py
  function orderByFlow(playlist, mode) {
    const arr = [...playlist];
    if (mode === "random") {
      for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [arr[i], arr[j]] = [arr[j], arr[i]];
      }
      return arr;
    }

    const hasBpm = (x) => x?.bpm != null && x.bpm !== "" && Number.isFinite(Number(x.bpm));
    let known = arr.filter(hasBpm).sort((a, b) => Number(a.bpm) - Number(b.bpm));
    if (mode === "fall") known.reverse();
    if (mode === "arc") known = [...known.filter((_, n) => n % 3 !== 1), ...known.filter((_, n) => n % 3 === 1).reverse()];
    const out = [...known, ...arr.filter((x) => !hasBpm(x))];

    const name = (x) => safeText(x?.artist ?? x?.artists, "").trim().toLowerCase();
    for (let i = 1; i < out.length; i++) {
      if (!name(out[i]) || name(out[i]) !== name(out[i - 1])) continue;
      const end = Math.min(i + 6, out.length);
      for (let j = i + 1; j < end; j++) {
        if (name(out[j]) !== name(out[i - 1])) { [out[i], out[j]] = [out[j], out[i]]; break; }
      }
    }
    return out;
  }

  // The stored order is the one shown, played and exported.
  function reorderDay(slot, dayISO) {
    const playlist = slot?.playlistsByDay?.[dayISO];
    if (Array.isArray(playlist)) slot.playlistsByDay[dayISO] = orderByFlow(playlist, getPlaylistSortMode(slot, dayISO));
  }

  // Plans saved before the flow existed kept the tracks in no particular order.
  function upgradeSlotOrder(slot) {
    if (slot.flow) return;
    slot.flow = SLOT_PLAYLIST_SORT_DEFAULT;
    Object.keys(slot.playlistsByDay || {}).forEach((dayISO) => reorderDay(slot, dayISO));
  }

  // ---------------- The week ----------------
  function slotsOfDay(c) {
    const out = [];
    for (let r = 0; r < rows; r++) {
      const slotId = gridState[r][c];
      if (!slotId) continue;
      const first = r;
      while (r + 1 < rows && gridState[r + 1][c] === slotId) r++;
      const from = timeToMin(START_DAY) + first * STEP_MIN;
      out.push({ slotId, slot: slots[slotId], from, to: from + (r - first + 1) * STEP_MIN });
    }
    return out;
  }

  // From 11 like most venues, or from the first slot if it starts earlier
  function firstMinute() {
    const starts = Object.values(slots).map((s) => timeToMin(s.start)).filter(Number.isFinite);
    return Math.max(timeToMin(START_DAY), Math.floor(Math.min(11 * 60, ...starts) / 60) * 60);
  }
  const place = (minute) => ((minute - firstMinute()) / (timeToMin(END_DAY) - firstMinute())) * 100;

  function barHeight(track) {
    const value = metric === "bpm" ? (number(track.bpm) == null ? null : (Number(track.bpm) - 60) / 60) : number(track[metric]);
    return Math.min(1, Math.max(0.06, value ?? 0.4));
  }

  function wavePath(tracks) {
    return tracks.map((t, i) => {
      const x = (((i + 0.5) / tracks.length) * 100).toFixed(2), h = barHeight(t) ** 1.4 * 21;
      return `M${x} ${(24 - h).toFixed(1)}V${(24 + h).toFixed(1)}`;
    }).join("");
  }

  function segment({ slotId, slot, from, to }, c) {
    const dayISO = computeDayISO(c);
    const tracks = getEnabledPlaylist(slot, dayISO);
    const name = safeText(slot.name, "Fascia");
    const isSelected = selected.slotId === slotId && selected.dayISO === dayISO;

    const node = el("div", "seg" + (isSelected ? " is-selected" : ""));
    node.style.cssText = `left:${place(from)}%;width:calc(${place(to) - place(from)}% - 4px)`;
    node.style.setProperty("--slot", colorOf(slot));
    node.title = `${name}, ${slot.start}–${slot.end}, ${tracks.length} brani`;
    node.tabIndex = 0;
    node.setAttribute("role", "button");
    node.setAttribute("aria-pressed", String(isSelected));
    node.setAttribute("aria-label", `${dateLabel(dayDate(c), { weekday: "long", day: "numeric", month: "long" })}: ${node.title}`);
    // "Pranzo · ordini" -> "Ordini": the color already says which meal it is
    node.append(el("span", "seg-name", name.includes(" · ") ? capital(name.split(" · ").pop()) : name));
    node.insertAdjacentHTML("beforeend", `<svg aria-hidden="true" viewBox="0 0 100 48" preserveAspectRatio="none"><path d="${wavePath(tracks)}" vector-effect="non-scaling-stroke"/></svg>`);

    node.addEventListener("click", () => select(slotId, dayISO));
    node.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      e.preventDefault();
      select(slotId, dayISO);
      document.querySelector(".seg.is-selected")?.focus();
    });
    node.draggable = true;
    node.addEventListener("dragstart", (e) => {
      const box = node.getBoundingClientRect();
      dragged = { slotId, col: c, grab: ((e.clientX - box.left) / box.width) * (to - from) };
      e.dataTransfer.effectAllowed = "move";
      e.dataTransfer.setData("text/plain", name);
      node.classList.add("is-dragged");
    });
    node.addEventListener("dragend", () => {
      dragged = null;
      node.classList.remove("is-dragged");
      clearGhost();
    });
    return node;
  }

  function renderWeek() {
    const lanes = $("lanes"), hours = $("hours");
    lanes.replaceChildren();
    hours.replaceChildren();
    for (let m = firstMinute(); m < timeToMin(END_DAY); m += 60) {
      const h = el("span", "", String(m / 60));
      h.style.left = `${place(m)}%`;
      hours.append(h);
    }

    const cols = overview ? [...Array(COLS).keys()] : [...Array(7).keys()].map((d) => week * 7 + d);
    const today = fmtLocalISODate(todayStart());
    for (const c of cols) {
      const d = dayDate(c);
      if (overview && c % 7 === 0) lanes.append(el("div", "week-title", `Settimana ${c / 7 + 1}`));
      const lane = el("div", "lane" + (computeDayISO(c) === today ? " is-today" : ""));
      const head = el("div", "lane-day");
      head.append(el("strong", "", capital(dateLabel(d, { weekday: "short" }))), el("span", "", dateLabel(d, { day: "numeric", month: "short" })));
      const trace = el("div", "trace");
      trace.append(...slotsOfDay(c).map((s) => segment(s, c)));
      trace.addEventListener("dragover", (e) => {
        const drop = planDrop(trace, c, e.clientX);
        if (!drop) return clearGhost();
        showGhost(trace, drop);
        if (drop.allowed) { e.preventDefault(); e.dataTransfer.dropEffect = "move"; }
      });
      trace.addEventListener("dragleave", (e) => { if (!trace.contains(e.relatedTarget)) trace.querySelector(".ghost")?.remove(); });
      trace.addEventListener("drop", (e) => {
        e.preventDefault();
        const drop = planDrop(trace, c, e.clientX), from = dragged;
        clearGhost();
        dragged = null;
        if (!drop?.allowed) return;
        if (drop.retime) changeSlotTime(from.slotId, drop.from);
        else moveOrSwap(from.slotId, from.col, c, drop.swapWith);
      });
      lane.append(head, trace);
      lanes.append(lane);
    }
    $("weekCard").classList.toggle("is-overview", overview);

    const first = dayDate(cols[0]), last = dayDate(cols.at(-1));
    const sameMonth = first.getMonth() === last.getMonth();
    $("viewDateLabel").textContent = `${dateLabel(first, sameMonth ? { day: "numeric" } : { day: "numeric", month: "long" })} – ${dateLabel(last, { day: "numeric", month: "long" })}`;
    $("btnPrevView").disabled = overview || week === 0;
    $("btnNextView").disabled = overview || week === COLS / 7 - 1;

    let count = 0, tracks = 0, length = 0;
    for (const c of cols) for (const { slot } of slotsOfDay(c)) {
      const list = getEnabledPlaylist(slot, computeDayISO(c));
      count++; tracks += list.length; length += list.reduce((sum, t) => sum + seconds(t), 0);
    }
    $("planSummary").textContent = count
      ? `${count} ${count === 1 ? "fascia" : "fasce"}, ${tracks.toLocaleString("it-IT")} brani, ${Math.round(length / 3600)} ore di musica.`
      : "Nessuna fascia in questa settimana.";
  }

  // ---------------- Dragging ----------------
  // Along the same day: a new time, for all the days of the slot.
  // To another day: only that playlist, at the same time.
  function planDrop(trace, c, clientX) {
    const slot = dragged && slots[dragged.slotId];
    if (!slot) return null;
    const start = timeToMin(slot.start), length = timeToMin(slot.end) - start;
    if (c === dragged.col) {
      const box = trace.getBoundingClientRect();
      const minute = firstMinute() + ((clientX - box.left) / box.width) * (timeToMin(END_DAY) - firstMinute()) - dragged.grab;
      const from = Math.min(timeToMin(END_DAY) - length, Math.max(firstMinute(), clampToStep(minute)));
      return from === start ? null : { retime: true, allowed: true, from, to: from + length };
    }
    const there = slotsOfDay(c).filter((s) => s.from < start + length && s.to > start);
    const same = there.length === 1 && getSlotTimeKey(there[0].slot) === getSlotTimeKey(slot);
    return { allowed: !there.length || same, from: start, to: start + length, swapWith: same ? there[0].slotId : null };
  }

  function clearGhost() { document.querySelector(".ghost")?.remove(); }
  function showGhost(trace, drop) {
    clearGhost();
    const ghost = el("div", "ghost" + (drop.allowed ? "" : " is-denied"),
      drop.retime ? `${minToTime(drop.from)}, tutti i giorni` : !drop.allowed ? "Occupato" : drop.swapWith ? "Scambia" : "Sposta qui");
    ghost.style.cssText = `left:${place(drop.from)}%;width:calc(${place(drop.to) - place(drop.from)}% - 4px)`;
    trace.append(ghost);
  }

  function moveOrSwap(slotId, fromCol, toCol, swapWith) {
    const slot = slots[slotId], from = computeDayISO(fromCol), to = computeDayISO(toCol);
    const moving = slot.playlistsByDay[from] || [];
    if (swapWith) {
      const other = slots[swapWith];
      slot.playlistsByDay[from] = other.playlistsByDay[to] || [];
      other.playlistsByDay[to] = moving;
    } else {
      slot.playlistsByDay[to] = moving;
      slot.playlistsByDay[from] = [];
      slot.extraDays = [...(slot.extraDays || []).filter((d) => d !== from), to];
      slot.hiddenDays = [...(slot.hiddenDays || []).filter((d) => d !== to), from];
      cleanSlotDayOverrides(slot);
    }
    selected = { slotId: swapWith || slotId, dayISO: to };
    save();
    render();
  }

  function changeSlotTime(slotId, fromMinute) {
    const slot = slots[slotId];
    const length = timeToMin(slot.end) - timeToMin(slot.start);
    const moved = { ...slot, start: minToTime(fromMinute), end: minToTime(fromMinute + length) };
    const conflicts = findConflictingSlotIds(moved, slotId);
    if (!confirmOverwriteConflicts(conflicts)) return false;
    conflicts.forEach((id) => { delete slots[id]; });
    slots[slotId] = moved;
    save();
    render();
    return true;
  }

  // ---------------- The selected slot ----------------
  const current = () => {
    const slot = slots[selected.slotId];
    return slot && selected.dayISO ? { slot, dayISO: selected.dayISO, tracks: getEnabledPlaylist(slot, selected.dayISO) } : null;
  };

  function select(slotId, dayISO) {
    selected = { slotId, dayISO };
    trackId = null;
    render();
    if (candidateMode) openCandidates("add");
  }

  // Something is always selected: the slot asked for, else the first one on screen
  function ensureSelection() {
    const cols = overview ? [...Array(COLS).keys()] : [...Array(7).keys()].map((d) => week * 7 + d);
    const shown = cols.flatMap((c) => slotsOfDay(c).map((s) => ({ slotId: s.slotId, dayISO: computeDayISO(c) })));
    if (shown.some((s) => s.slotId === selected.slotId && s.dayISO === selected.dayISO)) return;
    const next = shown.find((s) => s.slotId === selected.slotId) || shown[0] || { slotId: null, dayISO: null };
    if (next.slotId !== selected.slotId || next.dayISO !== selected.dayISO) closeCandidates();
    selected = next;
    trackId = null;
  }

  function gauge(label, value, text, limits, format, [lo, hi]) {
    const box = el("div", "gauge"), top = el("div", "gauge-top");
    top.append(el("span", "", label), el("strong", "", text));
    box.append(top);
    const at = (v) => Math.min(100, Math.max(0, ((v - lo) / (hi - lo)) * 100));
    const bar = el("div", "gauge-bar");
    const [a, b] = limits.map(number);
    if (a != null || b != null) {
      const range = el("i", "gauge-range"), from = at(a ?? lo), to = at(b ?? hi);
      range.style.cssText = `left:${from}%;width:${to - from}%`;
      bar.append(range);
    }
    if (value != null) {
      const mark = el("i", "gauge-mark");
      mark.style.left = `${at(value)}%`;
      bar.append(mark);
    }
    box.append(bar, el("small", "", a == null && b == null ? "Nessun limite"
      : a == null ? `Limite: fino a ${format(b)}` : b == null ? `Limite: da ${format(a)}` : `Limiti ${format(a).replace("%", "")}–${format(b)}`));
    return box;
  }

  function renderSlot() {
    const now = current();
    $("slotCard").hidden = !now;
    if (!now) return;
    const { slot, dayISO, tracks } = now, limits = slot.discovery || {};
    const stats = computePlaylistStats(tracks);
    const total = tracks.reduce((sum, t) => sum + seconds(t), 0);
    const start = timeToMin(slot.start), lengthMinutes = timeToMin(slot.end) - start;
    const mode = getPlaylistSortMode(slot, dayISO);
    $("slotCard").style.setProperty("--slot", colorOf(slot));

    $("slotWhen").textContent = `${capital(dateLabel(new Date(`${dayISO}T00:00:00`), { weekday: "long", day: "numeric", month: "long" }))}, ${slot.start}–${slot.end}`;
    $("slotName").textContent = safeText(slot.name, "Fascia");
    const italian = tracks.filter((t) => t.italian).length, missing = Math.round(lengthMinutes - total / 60);
    const measured = tracks.every((t) => number(t.seconds)); // older plans did not keep the length
    $("slotCount").textContent = `${tracks.length} ${tracks.length === 1 ? "brano" : "brani"}, ${measured ? "" : "circa "}${Math.round(total / 60)} minuti`
      + (italian ? `, ${italian} ${italian === 1 ? "italiano" : "italiani"}` : "") + ".";
    $("slotMissing").hidden = !measured || missing < 2;
    $("slotMissing").textContent = `Mancano ${missing} minuti per coprire la fascia.`;
    const inPercent = (v) => String(Math.round(v * 100));
    $("slotGauges").replaceChildren(
      gauge("BPM medi", stats.bpm, stats.bpm == null ? "—" : String(Math.round(stats.bpm)), [limits.tempo_min, limits.tempo_max], (v) => String(Math.round(v)), [55, 135]),
      gauge("Energia", stats.energy, percent(stats.energy), [limits.energy_min, limits.energy_max], (v) => `${inPercent(v)}%`, [0, 1]),
    );
    $("slotMood").textContent = percent(stats.mood);
    $("slotDance").textContent = percent(stats.danceability);
    $("slotGenres").textContent = stats.topGenres.join(", ") || "—";

    $("flowTitle").textContent = FLOW_TITLES[mode];
    $("flowSelect").value = mode;
    if (!tracks.some((t) => t.track_id === trackId)) trackId = tracks[0]?.track_id ?? null;
    renderScore(tracks, total, start);
    renderTrack(tracks);
  }

  function renderScore(tracks, total, start) {
    const bars = $("scoreBars"), list = $("trackList");
    bars.replaceChildren();
    list.replaceChildren();
    const bpms = tracks.map((t) => number(t.bpm)), known = bpms.filter((b) => b != null);
    const lo = Math.min(...known), hi = Math.max(...known);
    let at = 0, line = "";
    tracks.forEach((t, i) => {
      const x = at / total, w = seconds(t) / total;
      if (bpms[i] != null) line += `${line ? "L" : "M"}${((x + w / 2) * 1000).toFixed(1)} ${(hi === lo ? 40 : 68 - ((bpms[i] - lo) / (hi - lo)) * 56).toFixed(1)}`;
      const title = safeText(t.title, "(senza titolo)"), pick = () => { trackId = t.track_id; renderTrack(tracks); };

      const bar = el("span", "bar"); // the list below is its accessible version
      bar.dataset.track = t.track_id;
      bar.style.cssText = `left:${x * 100}%;width:${w * 100}%`;
      bar.title = `${title}, ${safeText(t.artist, "")}, ${bpms[i] == null ? "—" : Math.round(bpms[i])} BPM, energia ${percent(number(t.energy))}`;
      const fill = el("i");
      fill.style.height = `${Math.max(3, (number(t.energy) ?? 0) * 54)}%`;
      bar.append(fill);
      bar.addEventListener("click", pick);
      bars.append(bar);

      const row = el("button", "track-row");
      row.type = "button";
      row.dataset.track = t.track_id;
      const text = el("span", "track-text");
      text.append(el("strong", "", title), el("span", "", safeText(t.artist, "")));
      const mark = el("span", "star-mark");
      mark.dataset.starMark = t.track_id;
      row.append(el("span", "track-at", clock(start + at / 60)), text, mark, el("span", "track-bpm", bpms[i] == null ? "—" : String(Math.round(bpms[i]))));
      row.addEventListener("click", pick);
      list.append(row);
      at += seconds(t);
    });
    $("scoreLine").setAttribute("d", line || "M0 0");
    $("scoreTimes").replaceChildren(...(tracks.length ? [0, 0.5, 1].map((f) => el("span", "", clock(start + (total * f) / 60))) : []));
    if (!tracks.length) list.append(el("p", "empty-note", "Nessun brano per questo giorno."));
  }

  function renderTrack(tracks) {
    document.querySelectorAll("#scoreBars .bar,#trackList .track-row").forEach((n) => {
      const on = n.dataset.track === trackId;
      n.classList.toggle("is-selected", on);
      if (n.tagName === "BUTTON") n.setAttribute("aria-pressed", String(on));
    });
    const t = tracks.find((x) => x.track_id === trackId);
    $("trackNow").hidden = !t;
    $("btnStar").dataset.star = t?.track_id || "";
    SismaStars.paint();
    if (!t) return;
    $("trackTitle").textContent = safeText(t.title, "(senza titolo)");
    $("trackSub").textContent = `${safeText(t.artist, "Artista sconosciuto")}. ${number(t.bpm) == null ? "—" : Math.round(t.bpm)} BPM, energia ${percent(number(t.energy))}, mood ${percent(number(t.valence))}`;
    $("trackSpotify").href = $("trackCover").href = `https://open.spotify.com/track/${encodeURIComponent(t.track_id)}`;
    if (candidateMode === "replace") $("candidatePoolTitle").textContent = `Al posto di “${safeText(t.title, "questo brano")}”`;
    showCover(t.track_id);
  }

  const covers = new Map(); // track id -> image address, or null
  async function showCover(id) {
    const box = $("trackCover"), note = $("trackNote");
    box.replaceChildren(note);
    if (!covers.has(id)) {
      try { covers.set(id, (await (await fetch(`/api/covers?ids=${encodeURIComponent(id)}`)).json())[id] || null); } catch { return; }
    }
    if (id !== trackId || !covers.get(id)) return;
    const img = el("img");
    img.alt = "";
    img.onload = () => { if (id === trackId) box.replaceChildren(img); };
    img.src = covers.get(id);
  }

  function removeTrack() {
    const now = current();
    if (!now) return;
    const at = now.tracks.findIndex((t) => t.track_id === trackId);
    now.slot.playlistsByDay[now.dayISO] = now.slot.playlistsByDay[now.dayISO].filter((t) => t.track_id !== trackId);
    trackId = (now.tracks[at + 1] || now.tracks[at - 1])?.track_id ?? null;
    save();
    render();
  }

  // Never again in this slot, or anywhere: it also leaves the days already planned
  function initExcludeTrack() {
    const dialog = $("songDialog");
    let track = null, slot = null;
    $("btnExcludeTrack").addEventListener("click", () => {
      const now = current();
      track = now?.tracks.find((t) => t.track_id === trackId);
      if (!track) return;
      slot = now.slot;
      $("songTitle").textContent = `Escludere “${safeText(track.title, "questo brano")}”?`;
      $("songSlot").hidden = !slot.discovery?.slot_key; // only the calendar slots remember it
      $("songSlot").textContent = `Solo da ${safeText(slot.name, "questa fascia")}`;
      $("songError").hidden = true;
      dialog.showModal();
    });
    const exclude = async (scope, from) => {
      try { await post("/planner/api/songs/choose", { action: "exclude", track_id: track.track_id, scope }); } catch (e) {
        $("songError").textContent = `Non riuscito: ${e.message}`;
        $("songError").hidden = false;
        return;
      }
      const tracks = current()?.tracks || [], at = tracks.findIndex((t) => t.track_id === track.track_id);
      trackId = (tracks[at + 1] || tracks[at - 1])?.track_id ?? null;
      for (const s of from) for (const day of Object.keys(s.playlistsByDay || {})) s.playlistsByDay[day] = s.playlistsByDay[day].filter((t) => t.track_id !== track.track_id);
      closeCandidates();
      save();
      render();
      dialog.close();
    };
    $("songSlot").addEventListener("click", () => exclude(slot.discovery.slot_key, Object.values(slots).filter((s) => s.discovery?.slot_key === slot.discovery.slot_key)));
    $("songAll").addEventListener("click", () => exclude("*", Object.values(slots)));
    $("songCancel").addEventListener("click", () => dialog.close());
  }

  function deleteSelectedSlot() {
    const slot = slots[selected.slotId];
    if (!slot || !confirm(`Eliminare la fascia “${slot.name}” da tutti i giorni?\n\nL'operazione non si può annullare.`)) return;
    delete slots[selected.slotId];
    closeCandidates();
    save();
    render();
  }

  function initSlotEditor() {
    const dialog = $("slotDialog");
    $("btnEditSlot").addEventListener("click", () => {
      const slot = slots[selected.slotId];
      if (!slot) return;
      const length = timeToMin(slot.end) - timeToMin(slot.start), times = [];
      for (let m = timeToMin(START_DAY); m <= timeToMin(END_DAY) - length; m += STEP_MIN) times.push(minToTime(m));
      if (!times.includes(slot.start)) times.unshift(slot.start);
      $("editStart").replaceChildren(...times.map((t) => new Option(`${t}–${minToTime(timeToMin(t) + length)}`, t)));
      $("editName").value = slot.name;
      $("editColor").value = colorOf(slot);
      $("editStart").value = slot.start;
      dialog.showModal();
    });
    $("editCancel").addEventListener("click", () => dialog.close());
    $("slotForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const slot = slots[selected.slotId];
      slot.name = safeText($("editName").value, slot.name);
      slot.color = $("editColor").value;
      dialog.close();
      if ($("editStart").value !== slot.start) {
        if (changeSlotTime(selected.slotId, timeToMin($("editStart").value))) return;
      }
      save();
      render();
    });
  }

  // ---------------- Another draw for the selected slot ----------------
  async function post(path, body) {
    const resp = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok || !data.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    return data;
  }

  async function regenerateSlot(button) {
    const slotId = selected.slotId, slot = slots[slotId];
    if (!slot || !confirm(`Rigenerare “${slot.name}”?\n\nCambiano tutti i suoi brani, anche quelli scelti a mano, in tutti i giorni.`)) return false;
    const label = button.textContent, busy = {};
    for (const [id, other] of Object.entries(slots)) {
      if (id !== slotId) for (const [day, list] of Object.entries(other.playlistsByDay || {})) (busy[day] ||= []).push(...list.map((t) => t.track_id));
    }
    button.disabled = true;
    button.textContent = "Rigenero…";
    try {
      const { plan } = await post("/planner/api/prepare_plan", {
        discovery: slot.discovery || {}, max_per_artist: slot.max_per_artist || DEFAULT_MAX_PER_ARTIST,
        rule: { name: slot.name, color: slot.color, start: slot.start, end: slot.end, weeks: slot.weeks, weekdays: slot.weekdays },
        window_start_iso: fmtLocalISODate(startDate), exclude_by_day: busy,
        recent: Object.values(slot.playlistsByDay || {}).flat().map((t) => t.track_id),
      });
      const made = Object.values(plan.slots)[0].playlistsByDay;
      for (const day of slot.hiddenDays || []) delete made[day];           // moved elsewhere
      for (const day of slot.extraDays || []) made[day] = slot.playlistsByDay[day] || []; // brought here by hand
      slot.playlistsByDay = made;
      slot.playlistSortByDay = {};
      closeCandidates();
      trackId = null;
      save();
      render();
      return true;
    } catch (e) {
      console.error(e);
      alert(`Non riuscito: ${e.message}. I brani non sono cambiati.`);
      return false;
    } finally {
      button.disabled = false;
      button.textContent = label;
    }
  }

  // ---------------- Genres left out, genres to take away ----------------
  // The choices for the calendar are kept by the server. Those for a slot made in
  // Discovery stay in the slot.
  const slotKey = (slot) => slot.discovery?.slot_key || `${slot.name}|${slot.start}|${normalizeWeekdays(slot.weekdays).join("")}`;

  function initGenres() {
    const dialog = $("genreDialog");
    let mode = "add", scope = "slot", state = { choices: [], calendar: {} }, changed = null, asked = 0;

    const inCalendar = () => slotKey(slots[selected.slotId]) in state.calendar;
    const plural = (n, one, many) => `${n.toLocaleString("it-IT")} ${n === 1 ? one : many}`;

    function keep(data) {
      state = data;
      for (const slot of Object.values(slots)) {
        const now = state.calendar[slotKey(slot)];
        if (now) slot.discovery = { ...slot.discovery, ...now, slot_key: slotKey(slot) };
      }
      save();
    }

    async function choose(action, genre, where, undo = false) {
      const slot = slots[selected.slotId];
      if (where === "slot" && !inCalendar()) {
        const [mine, opposite] = action === "add" ? ["genres", "exclude_genres"] : ["exclude_genres", "genres"];
        const list = (key) => String(slot.discovery?.[key] || "").split(",").map((g) => g.trim()).filter((g) => g && g.toLowerCase() !== genre);
        slot.discovery = { ...slot.discovery, [mine]: [...list(mine), ...(undo ? [] : [genre])].join(",") };
        if (action === "add" && !undo) slot.discovery[opposite] = list(opposite).join(",");
        save();
      } else {
        keep(await post("/planner/api/genres/choose", { action, genre, undo, scope: where === "all" ? "*" : where === "slot" ? slotKey(slot) : where }));
      }
      changed = where === "slot" && changed !== "all" ? "slot" : "all";
      renderChoices();
      $("genreDone").hidden = $("genreApply").hidden = false;
      $("genreDone").textContent = changed === "slot" ? "Scelta salvata. I brani già in scaletta cambiano quando rigeneri la fascia." : "Scelta salvata. I brani già in scaletta cambiano quando ricarichi il calendario.";
      $("genreApply").textContent = changed === "slot" ? "Rigenera la fascia" : "Ricarica il calendario";
    }

    function row(genre, note, examples, label, onClick) {
      const box = el("div", "genre-row"), text = el("div");
      text.append(el("strong", "", genre), el("small", "", note));
      if (examples?.length) text.append(el("small", "", examples.join(", ")));
      const button = el("button", "btn secondary", label);
      button.type = "button";
      button.setAttribute("aria-label", `${label} ${genre}`);
      button.addEventListener("click", async () => {
        button.disabled = true;
        try { await onClick(button); } catch (e) { $("genreStatus").textContent = `Non riuscito: ${e.message}`; }
        button.disabled = false;
      });
      box.append(text, button);
      return box;
    }

    function renderChoices() {
      const where = (s) => (s === "*" ? "tutto il calendario" : s.split("|").slice(0, 2).join(", "));
      $("genreChoicesBox").hidden = !state.choices.length;
      $("genreChoicesTitle").textContent = `Le tue scelte (${state.choices.length})`;
      $("genreChoices").replaceChildren(...state.choices.map((c) =>
        row(c.genre, `${{ add: "Aggiunto", exclude: "Escluso", allow: "Riammesso" }[c.action]}: ${where(c.scope)}`, null, "Annulla", () => choose(c.action, c.genre, c.scope === "*" ? "all" : c.scope, true).then(load))));
    }

    async function load() {
      const slot = slots[selected.slotId], turn = ++asked;
      $("genreScope").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.scope === scope)));
      $("genreList").replaceChildren();
      $("genreStatus").textContent = "Guardo nel catalogo…";
      const body = { scope, discovery: slot.discovery || {}, track_id: trackId };
      let data;
      try { data = await post(`/planner/api/genres/${mode === "add" ? "left_out" : "of_track"}`, body); } catch (e) {
        if (turn === asked) $("genreStatus").textContent = `Non riuscito: ${e.message}`;
        return;
      }
      if (turn !== asked) return;
      const where = scope; // the switch can move before a click
      if (mode === "add") {
        $("genreStatus").textContent = data.total ? `${plural(data.total, "brano noto escluso", "brani noti esclusi")} solo per il genere.` : "Nessun brano noto è rimasto fuori per il genere.";
        $("genreList").append(...data.genres.map((g) => {
          let on = false;
          return row(g.genre, plural(g.count, "brano noto", "brani noti"), g.examples, "Aggiungi", async (button) => {
            await choose("add", g.genre, where, on);
            on = !on;
            button.textContent = on ? "Annulla" : "Aggiungi";
          });
        }));
      } else {
        $("genreStatus").textContent = data.genres.length ? `Oggi ${plural(data.total, "brano adatto", "brani adatti")}. Ogni artista ha più generi: scegli quello di troppo.` : "Questo brano non ha un genere.";
        $("genreList").append(...data.genres.map((g) => {
          let on = false;
          return row(g.genre, `Escludendolo: ${plural(g.count, "brano", "brani")} in meno`, g.examples, "Escludi", async (button) => {
            await choose("exclude", g.genre, where, on);
            on = !on;
            button.textContent = on ? "Annulla" : "Escludi";
          });
        }));
      }
    }

    async function open(which) {
      const now = current();
      if (!now) return;
      const track = now.tracks.find((t) => t.track_id === trackId);
      mode = which;
      scope = "slot";
      changed = null;
      $("genreTitle").textContent = mode === "add" ? "Rimasti fuori" : "Escludi un genere";
      $("genreIntro").textContent = mode === "add"
        ? "Brani noti che rispettano BPM, energia, danceability e mood, ma non hanno un genere tra quelli scelti."
        : `“${safeText(track?.title, "Questo brano")}” di ${safeText(track?.artist, "artista sconosciuto")}.`;
      $("genreScope").querySelector("[data-scope=slot]").textContent = safeText(now.slot.name, "Questa fascia");
      $("genreDone").hidden = $("genreApply").hidden = true;
      dialog.showModal();
      renderChoices();
      try {
        const resp = await fetch("/planner/api/genres");
        keep(await resp.json());
        renderChoices();
      } catch (e) { console.error(e); }
      load();
    }

    // The genres may have changed in the Visualizer, or since the plan was made
    const refresh = async () => {
      try {
        const resp = await fetch("/planner/api/genres");
        if (resp.ok) keep(await resp.json());
      } catch (e) { console.error(e); }
    };
    document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
    refresh();

    $("btnLeftOut").addEventListener("click", () => open("add"));
    $("btnExcludeGenre").addEventListener("click", () => open("exclude"));
    $("btnRegenerate").addEventListener("click", (e) => regenerateSlot(e.currentTarget));
    $("genreScope").addEventListener("click", (e) => {
      const button = e.target.closest("[data-scope]");
      if (!button || button.dataset.scope === scope) return;
      scope = button.dataset.scope;
      load();
    });
    $("genreClose").addEventListener("click", () => dialog.close());
    $("genreApply").addEventListener("click", async (e) => {
      if (changed === "all") { dialog.close(); window.openCalendarDialog(); return; }
      if (await regenerateSlot(e.currentTarget)) dialog.close();
    });
  }

  // ---------------- Candidates: tracks to add or to put in place of another ----------------
  function closeCandidates() {
    candidateMode = null;
    candidateRows = [];
    $("candidatePoolPanel").hidden = true;
  }

  async function openCandidates(mode) {
    const now = current();
    if (!now) return closeCandidates();
    candidateMode = mode;
    candidateRows = [];
    const track = now.tracks.find((t) => t.track_id === trackId);
    $("candidatePoolTitle").textContent = mode === "replace" ? `Al posto di “${safeText(track?.title, "questo brano")}”` : `Aggiungi a ${safeText(now.slot.name, "questa fascia")}`;
    $("candidatePoolPanel").hidden = false;
    $("candidateResultsCount").textContent = "Cerco i brani adatti…";
    $("candidateResultsBody").replaceChildren();
    const asked = `${selected.slotId}|${selected.dayISO}`;
    try {
      const resp = await fetch("/planner/api/candidates", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ slot_id: selected.slotId, day_iso: now.dayISO, discovery: now.slot.discovery || {}, k: 100, exclude_track_ids: [...getAllUsedTrackIds()] }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      if (!candidateMode || asked !== `${selected.slotId}|${selected.dayISO}`) return;
      const limits = now.slot.discovery || {};
      candidateRows = (data.tracks || []).filter((t) => LIMITS.every(([name, key]) => {
        const lo = number(limits[`${name}_min`]), hi = number(limits[`${name}_max`]), v = number(t[key]);
        return (lo == null || (v != null && v >= lo - 0.5 * (key === "bpm"))) && (hi == null || (v != null && v <= hi + 0.5 * (key === "bpm")));
      }));
      renderCandidates();
    } catch (e) {
      console.error(e);
      $("candidateResultsCount").textContent = `Non riesco a cercare i brani: ${e.message}`;
    }
  }

  const LIMITS = [["tempo", "bpm"], ["energy", "energy"], ["danceability", "danceability"], ["valence", "valence"]]; // bpm is rounded
  const FILTERS = [["candidateBpmMin", "candidateBpmMax", "bpm", 1], ["candidateEnergyMin", "candidateEnergyMax", "energy", 100],
    ["candidateMoodMin", "candidateMoodMax", "valence", 100], ["candidateDanceMin", "candidateDanceMax", "danceability", 100]];

  function renderCandidates() {
    if (!candidateMode) return;
    const query = plain($("candidateSearch").value.trim()), sort = $("candidateSort").value;
    const found = candidateRows.filter((t) => {
      if (query && !plain([t.title, t.artist, t.genre].join(" ")).includes(query)) return false;
      return FILTERS.every(([min, max, key, scale]) => {
        const lo = number($(min).value), hi = number($(max).value), v = number(t[key]);
        return (lo == null || (v != null && v * scale >= lo)) && (hi == null || (v != null && v * scale <= hi));
      });
    });
    const down = sort === "match" || sort === "popularity" ? -1 : 1;
    found.sort((a, b) => down * ((number(a[sort]) ?? down * -Infinity) - (number(b[sort]) ?? down * -Infinity)) || 0);
    const shown = found.slice(0, 100), planned = query && !found.length ? plannedTrack(query) : null;
    $("candidateResultsCount").textContent = found.length ? `${found.length} ${found.length === 1 ? "brano" : "brani"} dentro i limiti della fascia${found.length > shown.length ? `. Qui i primi ${shown.length}: cerca per trovare gli altri` : ""}`
      : planned ? `“${planned.title}” è già nel piano: ${planned.where}.`
      : query && candidateRows.length ? "Nessun brano con questi filtri tra quelli che rispettano limiti e generi della fascia."
      : candidateRows.length ? "Nessun brano con questi filtri." : "Nessun altro brano dentro i limiti della fascia.";
    const body = $("candidateResultsBody");
    body.replaceChildren();
    for (const t of shown) {
      const tr = el("tr"), name = el("td", "candidate-name");
      name.append(el("strong", "", safeText(t.title, "—")), el("span", "", safeText(t.artist, "—")));
      const button = el("button", "btn secondary", candidateMode === "replace" ? "Scegli" : "Aggiungi");
      button.type = "button";
      button.setAttribute("aria-label", `${button.textContent} ${safeText(t.title, "")}`);
      button.addEventListener("click", () => useCandidate(t));
      const action = el("td");
      action.className = "candidate-action";
      action.append(SismaStars.button(t.track_id, safeText(t.title, "")), button);
      tr.append(name, el("td", "", number(t.bpm) == null ? "—" : String(Math.round(t.bpm))), el("td", "", percent(number(t.energy))),
        el("td", "", percent(number(t.valence))), el("td", "", percent(number(t.danceability))), el("td", "", number(t.popularity) == null ? "—" : String(Math.round(t.popularity))), el("td", "candidate-genre", safeText(t.genre, "—")), action);
      body.append(tr);
    }
    SismaStars.paint(body);
  }

  // Search without accents, and with either apostrophe
  const plain = (s) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/[’‘`]/g, "'").toLowerCase();

  function plannedTrack(query) {
    for (const slot of Object.values(slots)) {
      for (const [day, list] of Object.entries(slot.playlistsByDay || {})) {
        const t = list.find((x) => plain(`${x.title} ${x.artist}`).includes(query));
        if (t) return { title: safeText(t.title, ""), where: `${slot.name}, ${new Date(`${day}T12:00`).toLocaleDateString("it-IT", { weekday: "long", day: "numeric", month: "long" })}` };
      }
    }
    return null;
  }

  function useCandidate(track) {
    const now = current();
    if (!now) return;
    const list = now.slot.playlistsByDay[now.dayISO] || [], replacing = candidateMode === "replace";
    const at = replacing ? list.findIndex((t) => t.track_id === trackId) : -1;
    const added = { ...track, enabled: true };
    if (at >= 0) list.splice(at, 1, added); else list.push(added);
    now.slot.playlistsByDay[now.dayISO] = list;
    if (getPlaylistSortMode(now.slot, now.dayISO) !== "random") reorderDay(now.slot, now.dayISO);
    candidateRows = candidateRows.filter((t) => t.track_id !== track.track_id);
    trackId = track.track_id;
    save();
    if (replacing) closeCandidates();
    render();
    renderCandidates();
  }

  function initCandidates() {
    $("btnReplaceTrack").addEventListener("click", () => openCandidates("replace"));
    $("btnAddTrack").addEventListener("click", () => openCandidates("add"));
    $("btnCloseCandidates").addEventListener("click", closeCandidates);
    const inputs = ["candidateSearch", "candidateSort", ...FILTERS.flatMap((f) => f.slice(0, 2))];
    inputs.forEach((id) => $(id).addEventListener("input", renderCandidates));
    $("btnResetCandidateFilters").addEventListener("click", () => {
      inputs.forEach((id) => { $(id).value = id === "candidateSort" ? "match" : ""; });
      renderCandidates();
    });
  }

  // ---------------- Export and import ----------------
  function occurrencesInViewForSlot(slot) {
    return Array.from({ length: COLS }, (_, c) => c).filter((c) => isSlotOnDay(slot, c)).map(computeDayISO);
  }

  async function exportTimetableJSON() {
    const slotIds = Object.keys(slots);
    if (!slotIds.length) return;

    const items = [];

    for (const slotId of slotIds) {
      const slot = slots[slotId];
      if (!slot) continue;

      const days = occurrencesInViewForSlot(slot);
      if (!days.length) continue;

      for (const dayISO of days) {
        items.push({
          slot_id: slotId,
          day_iso: dayISO,
          start: slot.start,
          end: slot.end,
          name: slot.name,
          color: slot.color,
          tracks: getEnabledPlaylist(slot, dayISO),
          flow: getPlaylistSortMode(slot, dayISO),
          discovery: slot.discovery || {},
          spotify_playlist_url: null,
        });
      }
    }

    const payload = {
      version: "sisma-planner-export-v1",
      generated_at: new Date().toISOString(),
      window_start: fmtLocalISODate(startDate),
      window_days: COLS,
      items
    };

    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);

    const a = document.createElement("a");
    a.href = url;
    a.download = `sisma_timetable_${fmtLocalISODate(startDate)}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();

    URL.revokeObjectURL(url);
  }

  function csvEscape(value) {
    if (value === null || value === undefined) return "";
    const str = String(value);
    return `"${str.replaceAll('"', '""')}"`;
  }

  function downloadTextFile(filename, content, mimeType = "text/csv;charset=utf-8") {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);

    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();

    a.remove();
    URL.revokeObjectURL(url);
  }

  function exportPlanningCsv() {
    const raw = localStorage.getItem("sisma_planner_spotify_export");

    if (!raw) {
      window.alert("Prima esporta il piano su Spotify.");
      return;
    }

    let created = [];

    try {
      created = JSON.parse(raw);
    } catch {
      window.alert("I dati dell'esportazione sono danneggiati: esporta di nuovo su Spotify.");
      return;
    }

    if (!Array.isArray(created) || !created.length) {
      window.alert("Nessuna playlist Spotify da esportare.");
      return;
    }

    const header = ["Nome", "Link Spotify", "Descrizione", "Orario", "Giorni"];

    const rows = created.map(item => [
      item.spotify_name || item.name || item.slotName || "",
      item.spotify_url || "",
      item.description || "",
      item.start || "",
      item.weekdayLabel || ""
    ].map(csvEscape).join(","));

    const csv = [
      header.map(csvEscape).join(","),
      ...rows
    ].join("\n");

    downloadTextFile(`sisma_planning_spotify_${fmtLocalISODate(startDate)}.csv`, csv);
  }

  function findConflictingSlotIds(candidateSlot, candidateSlotId = null) {
    const conflicts = new Set();
    const cells = computeCoverageCellsForSlot(candidateSlot);

    for (const [r, c] of cells) {
      const existingId = gridState?.[r]?.[c] || null;
      if (!existingId) continue;
      if (candidateSlotId && existingId === candidateSlotId) continue;
      conflicts.add(existingId);
    }

    return Array.from(conflicts);
  }

  function confirmOverwriteConflicts(conflictIds) {
    if (!conflictIds || !conflictIds.length) return true;

    const names = conflictIds
      .map(id => {
        const s = slots[id];
        if (!s) return id;
        return `${s.name} (${s.start}–${s.end})`;
      })
      .join(", ");

    return window.confirm(
      `Questa fascia si sovrappone a: ${names}. Vuoi sostituirle?`
    );
  }

  function normalizeImportedTrack(track) {
    if (!track || typeof track !== "object") return null;

    return {
      ...track,
      title: safeText(track.title ?? track.track_name ?? track.name, ""),
      artist: safeText(track.artist ?? track.artists, ""),
      genre: safeText(track.genre ?? track.track_genre, ""),
      bpm: Number.isFinite(Number(track.bpm)) ? Number(track.bpm) : null,
      energy: Number.isFinite(Number(track.energy)) ? Number(track.energy) : null,
      danceability: Number.isFinite(Number(track.danceability)) ? Number(track.danceability) : null,
      valence: Number.isFinite(Number(track.valence ?? track.mood))
        ? Number(track.valence ?? track.mood)
        : null,
      enabled: typeof track.enabled === "boolean" ? track.enabled : true,
    };
  }

  function inferWeekdaysFromItems(items) {
    const set = new Set();
    (items || []).forEach(item => {
      const dayISO = safeText(item.day_iso, "");
      if (!dayISO) return;
      const d = new Date(`${dayISO}T00:00:00`);
      if (Number.isNaN(d.getTime())) return;
      set.add(d.getDay());
    });
    const out = Array.from(set).sort((a, b) => a - b);
    return out.length ? out : [1, 2, 3, 4, 5];
  }

  function inferWeeksFromItems(items, importedStartDate) {
    if (!items?.length || !importedStartDate) return 2;

    let maxOffset = 0;
    items.forEach(item => {
      const dayISO = safeText(item.day_iso, "");
      if (!dayISO) return;
      const d = new Date(`${dayISO}T00:00:00`);
      if (Number.isNaN(d.getTime())) return;

      const diffDays = Math.floor((d - importedStartDate) / (1000 * 60 * 60 * 24));
      if (diffDays > maxOffset) maxOffset = diffDays;
    });

    return Math.max(1, Math.floor(maxOffset / 7) + 1);
  }

  function buildSlotIdFromImportedItems(slotItems) {
    if (!slotItems?.length) return `slot_${Date.now()}`;

    const first = slotItems[0];
    const core = {
      name: safeText(first.name, "Slot"),
      start: safeText(first.start, "10:00"),
      end: safeText(first.end, "11:00"),
      color: safeText(first.color, "#FFD403"),
      discovery: first.discovery || {},
      days: slotItems.map(x => safeText(x.day_iso, "")).filter(Boolean).sort()
    };

    const h = hashSeed(JSON.stringify(core)).toString(16).slice(0, 10);
    return `slot_${h}`;
  }

  function importPlanFromTimetablePayload(payload) {
    if (!payload || typeof payload !== "object") {
      throw new Error("Il file non è un piano di SISMA.");
    }

    const items = Array.isArray(payload.items) ? payload.items : null;
    if (!items || !items.length) {
      throw new Error("Il file non contiene fasce da importare.");
    }

    const importedStartDateISO = safeText(payload.window_start, "");
    const importedStartDate = importedStartDateISO
      ? new Date(`${importedStartDateISO}T00:00:00`)
      : getStartOfWeekMonday(todayStart());

    if (Number.isNaN(importedStartDate.getTime())) {
      throw new Error("Data di inizio non valida nel JSON.");
    }

    const grouped = {};
    items.forEach(item => {
      const key = [
        safeText(item.slot_id, ""),
        safeText(item.name, ""),
        safeText(item.start, ""),
        safeText(item.end, "")
      ].join("|");

      if (!grouped[key]) grouped[key] = [];
      grouped[key].push(item);
    });

    const importedSlots = {};

    Object.values(grouped).forEach((slotItems) => {
      if (!slotItems.length) return;

      const first = slotItems[0];
      const slotId = safeText(first.slot_id, "") || buildSlotIdFromImportedItems(slotItems);

      const playlistsByDay = {};
      slotItems.forEach(item => {
        const dayISO = safeText(item.day_iso, "");
        if (!dayISO) return;

        const tracks = Array.isArray(item.tracks)
          ? item.tracks.map(normalizeImportedTrack).filter(Boolean)
          : [];

        playlistsByDay[dayISO] = tracks;
      });

      importedSlots[slotId] = {
        id: slotId,
        name: safeText(first.name, "Slot"),
        color: safeText(first.color, "#FFD403"),
        start: safeText(first.start, "10:00"),
        end: safeText(first.end, "11:00"),
        weekdays: inferWeekdaysFromItems(slotItems),
        weeks: inferWeeksFromItems(slotItems, importedStartDate),
        discovery: first.discovery || {},
        playlistsByDay,
        flow: first.flow ? normalizePlaylistSortMode(first.flow) : null,
        playlistSortByDay: Object.fromEntries(slotItems.filter((x) => x.flow && x.day_iso).map((x) => [x.day_iso, x.flow])),
        k: DEFAULT_K,
        max_per_artist: DEFAULT_MAX_PER_ARTIST,
        cooldown_days: DEFAULT_COOLDOWN_DAYS,
      };
    });

    startDate = getStartOfWeekMonday(importedStartDate);
    Object.values(importedSlots).forEach(upgradeSlotOrder);
    slots = importedSlots;
    selected = { slotId: null, dayISO: null };

    save();
    week = 0;
    render();
  }

  async function handleLoadPlanFile(file) {
    if (!file) return;

    const text = await file.text();
    let payload;

    try {
      payload = JSON.parse(text);
    } catch {
      window.alert("Il file scelto non è un JSON valido.");
      return;
    }

    try {
      importPlanFromTimetablePayload(payload);
    } catch (err) {
      console.error(err);
      window.alert(err?.message || "Impossibile caricare il piano da questo file.");
    }
  }

  // ---------------- Calendar of Rules.xlsx, slots from Discovery ----------------
  function initCalendarLoader() {
    const $ = (id) => document.getElementById(id);
    const dialog = $("calendarDialog"), go = $("calendarGo");
    if (!dialog) return;
    let stop = null; // set while the slots are being created

    window.openCalendarDialog = () => {
      const next = getStartOfWeekMonday(todayStart());
      if (next < todayStart()) next.setDate(next.getDate() + 7);
      $("calendarStart").value = fmtLocalISODate(next);
      $("calendarWarning").hidden = !Object.keys(slots).length;
      $("calendarProgress").hidden = true;
      go.disabled = false;
      dialog.showModal();
    };
    $("btnLoadCalendar").addEventListener("click", window.openCalendarDialog);

    const cancel = () => { if (stop) stop.abort(); else dialog.close(); };
    $("calendarCancel").addEventListener("click", cancel);
    dialog.addEventListener("cancel", (e) => { e.preventDefault(); cancel(); });
    dialog.querySelector("form").addEventListener("submit", (e) => e.preventDefault());

    async function getJSON(url, options) {
      const res = await fetch(url, { ...options, signal: stop.signal });
      const data = await res.json().catch(() => ({}));
      if (!res.ok || !data.ok) throw new Error(data.error || `HTTP ${res.status}`);
      return data;
    }

    go.addEventListener("click", async () => {
      const picked = new Date(`${$("calendarStart").value}T00:00:00`);
      if (Number.isNaN(picked.getTime())) return $("calendarStart").reportValidity();
      const monday = getStartOfWeekMonday(picked), weeks = Number($("calendarWeeks").value);
      stop = new AbortController();
      go.disabled = true;
      $("calendarProgress").hidden = false;
      $("calendarStatus").textContent = "Preparo le fasce…";
      try {
        const calendar = (await getJSON("/planner/api/calendar")).slots;
        const made = {}, busy = {}, recent = [...getAllUsedTrackIds()]; // the plan being replaced
        $("calendarBar").max = calendar.length;
        for (const [i, { rule, discovery }] of calendar.entries()) {
          $("calendarBar").value = i;
          $("calendarStatus").textContent = `${i + 1} di ${calendar.length} · ${rule.name}, ${rule.start}`;
          const { plan } = await getJSON("/planner/api/prepare_plan", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              discovery, rule: { ...rule, weeks }, max_per_artist: DEFAULT_MAX_PER_ARTIST,
              window_start_iso: fmtLocalISODate(monday), exclude_by_day: busy, recent,
            }),
          });
          for (const [id, slot] of Object.entries(plan.slots)) {
            made[id] = slot;
            for (const [day, tracks] of Object.entries(slot.playlistsByDay)) (busy[day] ||= []).push(...tracks.map((t) => t.track_id));
          }
        }
        // Only now: until here the current plan is untouched
        slots = made;
        startDate = monday;
        selected = { slotId: null, dayISO: null };
        save();
        week = 0;
        render();
        dialog.close();
        if (!localStorage.getItem(LS_PLAN_KEY)?.includes(Object.keys(made).at(-1))) {
          window.alert("Il browser non ha spazio per ricordare tutto il piano. Usa “Salva JSON” prima di chiudere la pagina.");
        }
      } catch (e) {
        if (e.name === "AbortError") dialog.close();
        else {
          console.error(e);
          $("calendarStatus").textContent = `Non riuscito: ${e.message}. Il piano attuale non è cambiato.`;
          go.disabled = false;
        }
      } finally {
        stop = null;
      }
    });
  }

  function consumePlannerDraftFromSession() {
    const raw = sessionStorage.getItem("sisma_planner_draft");
    if (!raw) return false;

    let draft;
    try {
      draft = JSON.parse(raw);
    } catch (e) {
      console.error("Invalid sisma_planner_draft:", e);
      sessionStorage.removeItem("sisma_planner_draft");
      return false;
    }

    const slotDraft = draft?.slot || {};
    const discoveryDraft = draft?.discovery || {};
    const generationDraft = draft?.generation || {};
    const generatedSlot = draft?.generated_slot || null;
    const generatedStartDateISO = draft?.generated_startDateISO || null;

    if (generatedStartDateISO) {
      const parsed = new Date(`${generatedStartDateISO}T00:00:00`);
      if (!Number.isNaN(parsed.getTime())) {
        startDate = parsed;
      }
    }

    const newSlot =
      generatedSlot && typeof generatedSlot === "object"
        ? {
            ...generatedSlot,
            id: null,
            name: safeText(generatedSlot.name ?? slotDraft.name, "Slot"),
            color: safeText(generatedSlot.color ?? slotDraft.color, "#FFD403"),
            start: safeText(generatedSlot.start ?? slotDraft.start, "10:00"),
            end: safeText(generatedSlot.end ?? slotDraft.end, "11:00"),
            weekdays: normalizeWeekdays(generatedSlot.weekdays ?? slotDraft.weekdays),
            weeks: Math.max(1, Number(generatedSlot.weeks ?? slotDraft.weeks) || 2),

            discovery: generatedSlot.discovery || discoveryDraft || {},

            playlistsByDay:
              generatedSlot.playlistsByDay &&
              typeof generatedSlot.playlistsByDay === "object"
                ? generatedSlot.playlistsByDay
                : {},

            k: Number.isFinite(Number(generatedSlot.k))
              ? Number(generatedSlot.k)
              : (Number.isFinite(Number(generationDraft.k))
                  ? Number(generationDraft.k)
                  : DEFAULT_K),

            max_per_artist: Number.isFinite(Number(generatedSlot.max_per_artist))
              ? Number(generatedSlot.max_per_artist)
              : (Number.isFinite(Number(generationDraft.max_per_artist))
                  ? Number(generationDraft.max_per_artist)
                  : DEFAULT_MAX_PER_ARTIST),

            cooldown_days: Number.isFinite(Number(generatedSlot.cooldown_days))
              ? Number(generatedSlot.cooldown_days)
              : (Number.isFinite(Number(generationDraft.cooldown_days))
                  ? Number(generationDraft.cooldown_days)
                  : DEFAULT_COOLDOWN_DAYS),
          }
        : {
            id: null,
            name: safeText(slotDraft.name, "Slot"),
            color: safeText(slotDraft.color, "#FFD403"),
            start: safeText(slotDraft.start, "10:00"),
            end: safeText(slotDraft.end, "11:00"),
            weekdays: normalizeWeekdays(slotDraft.weekdays),
            weeks: Math.max(1, Number(slotDraft.weeks) || 2),

            discovery: discoveryDraft || {},
            playlistsByDay: {},

            k: Number.isFinite(Number(generationDraft.k))
              ? Number(generationDraft.k)
              : DEFAULT_K,

            max_per_artist: Number.isFinite(Number(generationDraft.max_per_artist))
              ? Number(generationDraft.max_per_artist)
              : DEFAULT_MAX_PER_ARTIST,

            cooldown_days: Number.isFinite(Number(generationDraft.cooldown_days))
              ? Number(generationDraft.cooldown_days)
              : DEFAULT_COOLDOWN_DAYS,
          };

    const slotId = buildSlotId(newSlot, newSlot.discovery || discoveryDraft);
    newSlot.id = slotId;

    rebuildGridStateFromSlots();

    const conflictIds = findConflictingSlotIds(newSlot, slotId);
    if (conflictIds.length) {
      const ok = confirmOverwriteConflicts(conflictIds);
      if (!ok) {
        sessionStorage.removeItem("sisma_planner_draft");
        return false;
      }

      conflictIds.forEach((id) => {
        delete slots[id];
      });

      rebuildGridStateFromSlots();
    }

    slots[slotId] = newSlot;
    save();
    sessionStorage.removeItem("sisma_planner_draft");
    return true;
  }

  // ---------------- Everything on screen ----------------
  function render() {
    rebuildGridStateFromSlots();
    const empty = !Object.keys(slots).length;
    $("emptyWeek").hidden = !empty;
    $("plan").hidden = empty;
    if (empty) return;
    ensureSelection();
    renderWeek();
    renderSlot();
  }

  function initWeekControls() {
    const switches = (box, isOn) => box.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(isOn(b))));
    const showMetric = () => switches($("metricSwitch"), (b) => b.dataset.metric === metric);
    try { metric = ["energy", "bpm", "valence"].find((m) => m === localStorage.getItem(LS_METRIC_KEY)) || metric; } catch { /* default */ }
    showMetric();
    $("metricSwitch").addEventListener("click", (e) => {
      const button = e.target.closest("[data-metric]");
      if (!button) return;
      metric = button.dataset.metric;
      try { localStorage.setItem(LS_METRIC_KEY, metric); } catch { /* not remembered */ }
      showMetric();
      renderWeek();
    });
    $("viewSwitch").addEventListener("click", (e) => {
      const button = e.target.closest("[data-view]");
      if (!button) return;
      overview = button.dataset.view === "overview";
      if (!overview) { // back to the week of the selected day
        const c = [...Array(COLS).keys()].find((i) => computeDayISO(i) === selected.dayISO);
        if (c != null) week = Math.floor(c / 7);
      }
      switches($("viewSwitch"), (b) => (b.dataset.view === "overview") === overview);
      render();
    });
    const go = (step) => {
      const c = [...Array(COLS).keys()].find((i) => computeDayISO(i) === selected.dayISO);
      week = Math.min(COLS / 7 - 1, Math.max(0, week + step));
      if (c != null) { // same day of the new week, if the slot is there
        const next = week * 7 + (c % 7);
        if (slotsOfDay(next).some((s) => s.slotId === selected.slotId)) { selected.dayISO = computeDayISO(next); trackId = null; closeCandidates(); }
      }
      render();
    };
    $("btnPrevView").addEventListener("click", () => go(-1));
    $("btnNextView").addEventListener("click", () => go(1));
  }

  // ---------------- Start ----------------
  load();
  if (!startDate) startDate = getStartOfWeekMonday(todayStart());
  rebuildGridStateFromSlots();
  consumePlannerDraftFromSession();
  { // open on the current week, when the plan covers it
    const c = [...Array(COLS).keys()].find((i) => computeDayISO(i) === fmtLocalISODate(todayStart()));
    if (c != null && Object.values(slots).some((s) => isSlotOnDay(s, c))) week = Math.floor(c / 7);
  }

  initWeekControls();
  initSlotEditor();
  initCandidates();
  initGenres();
  initCalendarLoader();
  render();

  $("btnLoadCalendarEmpty").addEventListener("click", () => window.openCalendarDialog());
  for (const id of ["btnLoadPlan", "btnLoadPlanEmpty"]) $(id).addEventListener("click", () => $("fileLoadPlan").click());
  $("fileLoadPlan").addEventListener("change", async (e) => {
    await handleLoadPlanFile(e.target.files?.[0]);
    e.target.value = ""; // the same file can be chosen again
  });
  $("btnDownloadTimetable").addEventListener("click", exportTimetableJSON);
  $("btnExportPlanning").addEventListener("click", exportPlanningCsv);
  $("btnDeleteSlot").addEventListener("click", deleteSelectedSlot);
  $("btnRemoveTrack").addEventListener("click", removeTrack);
  initExcludeTrack();
  $("btnClearPlan").addEventListener("click", () => {
    if (!confirm("Svuotare tutto il piano?\n\nSe ti serve ancora, annulla e usa prima “Salva JSON”.")) return;
    slots = {};
    closeCandidates();
    localStorage.removeItem(LS_PLAN_KEY);
    render();
  });
  $("flowSelect").addEventListener("change", (e) => {
    const now = current();
    if (!now) return;
    setPlaylistSortMode(now.slot, now.dayISO, e.target.value);
    reorderDay(now.slot, now.dayISO);
    save();
    render();
  });
})();
