(() => {
  // ============================================================
  // SISMA Planner — Beta
  // - grid with fused blocks overlay (contiguous runs merged)
  // - translucent slot colors
  // - scroll-synced header
  // - export timetable JSON + Spotify stub
  // Endpoint: POST /planner/api/generate_batch
  // ============================================================

  const START_DAY = "10:00";
  const END_DAY   = "24:00";
  const STEP_MIN  = 30;
  const COLS = 28; // 4 weeks visible (must match the "Weeks" dropdown cap and planner.css grid sizing)
  const LS_PLAN_KEY = "sisma_planner_plan_v1";

  const DEFAULT_K = 50;
  const DEFAULT_MAX_PER_ARTIST = 2;
  const DEFAULT_COOLDOWN_DAYS = 2;

  const WEEKDAY_IT = ["Dom", "Lun", "Mar", "Mer", "Gio", "Ven", "Sab"];

  // DOM
  const daysHead = document.getElementById("daysHead");
  const timeCol  = document.getElementById("timeCol");
  const daysGrid = document.getElementById("daysGrid");
  const gridScroll = document.getElementById("gridScroll");

  const slotInfo = document.getElementById("slotInfo");
  const slotPeriod = document.getElementById("slotPeriod");
  const slotTimeInfo = document.getElementById("slotTime");
  const slotPlaylistList = document.getElementById("slotPlaylistList");
  const slotList = document.getElementById("slotList");
  const summaryStats = document.getElementById("summaryStats");

  const slotColorEdit = document.getElementById("slotColorEdit");

  const slotTracks = document.getElementById("slotTracks");
  const slotEnergy = document.getElementById("slotEnergy");
  const slotMood   = document.getElementById("slotMood");
  const slotDance  = document.getElementById("slotDance");
  const slotBpm    = document.getElementById("slotBpm");
  
  const btnSortSlotPlaylist = document.getElementById("btnSortSlotPlaylist");
  const slotSortIndicator = document.getElementById("slotSortIndicator");

  const btnLoadPlan = document.getElementById("btnLoadPlan");
  const fileLoadPlan = document.getElementById("fileLoadPlan");
  const btnClearPlan  = document.getElementById("btnClearPlan");
  const btnPrevWindow = document.getElementById("btnPrevWindow");
  const btnNextWindow = document.getElementById("btnNextWindow");
  const windowLabel   = document.getElementById("windowLabel");

  const candidatePoolPanel = document.getElementById("candidatePoolPanel");
  const candidatePoolTitle = document.getElementById("candidatePoolTitle");

  const candidateSearch = document.getElementById("candidateSearch");
  const candidateSort = document.getElementById("candidateSort");
  const candidateBpmMin = document.getElementById("candidateBpmMin");
  const candidateBpmMax = document.getElementById("candidateBpmMax");
  const candidateEnergyMin = document.getElementById("candidateEnergyMin");
  const candidateEnergyMax = document.getElementById("candidateEnergyMax");
  const candidateMoodMin = document.getElementById("candidateMoodMin");
  const candidateMoodMax = document.getElementById("candidateMoodMax");
  const candidateDanceMin = document.getElementById("candidateDanceMin");
  const candidateDanceMax = document.getElementById("candidateDanceMax");

  const candidateResultsBody = document.getElementById("candidateResultsBody");
  const candidateResultsCount = document.getElementById("candidateResultsCount");

  const btnResetCandidateFilters = document.getElementById("btnResetCandidateFilters");
  const btnHideUsedTracks = document.getElementById("btnHideUsedTracks");

  const btnDownloadTimetable = document.getElementById("btnDownloadTimetable");
  const btnExportPlanning = document.getElementById("btnExportPlanning");

  const debugBox = document.getElementById("debugBox");

  // State
  let rows = 0;
  let startDate = null; // Monday of current window
  let gridState = [];   // [rows][COLS] -> slotId|null
  let slots = {};       // slotId -> slot
  let selected = { slotId: null, dayISO: null };
  const SLOT_PLAYLIST_SORT_DEFAULT = "rise"; // rise | fall | arc | random
  window.isSlotEditMode = false;
  let candidateRows = [];
  let hideUsedCandidates = false;
  let draggedSlotRef = null;

  // layers
  let cellsLayer = null;  // .p-cells
  let blocksLayer = null; // .p-blocks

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

  function getWeekdayFromCol(c) {
    const d = new Date(startDate);
    d.setDate(startDate.getDate() + c);
    return d.getDay();
  }

  function getSlotTimeKey(slot) {
    return `${slot.start || ""}-${slot.end || ""}`;
  }

  function getCellStartTimeFromRow(r) {
    return minToTime(timeToMin(START_DAY) + r * STEP_MIN);
  }

  function getSlotRowSpan(slot) {
    if (!slot) return 1;
    const a = timeToMin(slot.start);
    const b = timeToMin(slot.end);
    return Math.max(1, Math.round((b - a) / STEP_MIN));
  }

  function clearCellDropHints() {
    if (!cellsLayer) return;
    cellsLayer
      .querySelectorAll(".cell-drop-allowed, .cell-drop-denied")
      .forEach(cell => {
        cell.classList.remove("cell-drop-allowed", "cell-drop-denied");
      });
  }

  function markCellDropRange(startRow, col, rowSpan, className) {
    if (!cellsLayer) return;

    for (let rr = startRow; rr < startRow + rowSpan; rr++) {
      const cell = cellsLayer.querySelector(
        `.p-cell[data-r="${rr}"][data-c="${col}"]`
      );

      if (cell) cell.classList.add(className);
    }
  }  

  function cleanSlotDayOverrides(slot) {
    if (!slot) return;

    slot.extraDays = Array.isArray(slot.extraDays) ? slot.extraDays : [];
    slot.hiddenDays = Array.isArray(slot.hiddenDays) ? slot.hiddenDays : [];

    slot.extraDays = uniq(slot.extraDays).filter(day => !slot.hiddenDays.includes(day));
    slot.hiddenDays = uniq(slot.hiddenDays).filter(day => !slot.extraDays.includes(day));
  }

  function moveOrSwapSlotOccurrence(fromSlotId, fromCol, toCol, toSlotId = null) {
    if (!fromSlotId || !slots[fromSlotId]) return false;

    const fromSlot = slots[fromSlotId];
    const fromDayISO = computeDayISO(fromCol);
    const toDayISO = computeDayISO(toCol);

    if (fromDayISO === toDayISO && fromSlotId === toSlotId) return false;

    if (!fromSlot.playlistsByDay) fromSlot.playlistsByDay = {};

    const fromPlaylist = fromSlot.playlistsByDay[fromDayISO] || [];

    if (toSlotId && slots[toSlotId]) {
      const targetSlot = slots[toSlotId];

      if (getSlotTimeKey(targetSlot) !== getSlotTimeKey(fromSlot)) {
        return false;
      }

      if (!targetSlot.playlistsByDay) targetSlot.playlistsByDay = {};

      const targetPlaylist = targetSlot.playlistsByDay[toDayISO] || [];

      fromSlot.playlistsByDay[fromDayISO] = targetPlaylist;
      targetSlot.playlistsByDay[toDayISO] = fromPlaylist;

      cleanSlotDayOverrides(fromSlot);
      cleanSlotDayOverrides(targetSlot);

      slots[fromSlotId] = fromSlot;
      slots[toSlotId] = targetSlot;
    } else {
      fromSlot.playlistsByDay[toDayISO] = fromPlaylist;
      fromSlot.playlistsByDay[fromDayISO] = [];


      if (!Array.isArray(fromSlot.extraDays)) fromSlot.extraDays = [];
      if (!Array.isArray(fromSlot.hiddenDays)) fromSlot.hiddenDays = [];

      fromSlot.extraDays = fromSlot.extraDays.filter(day => day !== fromDayISO);
      fromSlot.hiddenDays = fromSlot.hiddenDays.filter(day => day !== toDayISO);

      if (!fromSlot.extraDays.includes(toDayISO)) {
        fromSlot.extraDays.push(toDayISO);
      }

      if (!fromSlot.hiddenDays.includes(fromDayISO)) {
        fromSlot.hiddenDays.push(fromDayISO);
      }

      cleanSlotDayOverrides(fromSlot);



      slots[fromSlotId] = fromSlot;
    }

    selected = {
      slotId: toSlotId || fromSlotId,
      dayISO: toDayISO
    };

    save();
    rebuildEverything();

    const selectedSlot = slots[selected.slotId];
    if (selectedSlot) {
      applySelectedSlotToEditor(selectedSlot, selected.dayISO);
      renderSelectedSlotPlaylist();
    }

    return true;
  }

  // Moves a slot to a different time band: changes start/end for the whole
  // slot (all its day/week occurrences keep their day, just at a new time).
  function changeSlotTimeForSlot(slotId, newStart, newEnd) {
    const slot = slots[slotId];
    if (!slot) return false;
    if (slot.start === newStart && slot.end === newEnd) return false;

    const candidate = { ...slot, start: newStart, end: newEnd };
    const conflictIds = findConflictingSlotIds(candidate, slotId);

    if (conflictIds.length) {
      const ok = confirmOverwriteConflicts(conflictIds);
      if (!ok) return false;
      conflictIds.forEach((id) => { delete slots[id]; });
    }

    slot.start = newStart;
    slot.end = newEnd;
    slots[slotId] = slot;

    save();
    rebuildEverything();

    selected = { slotId, dayISO: selected.dayISO };

    const selectedSlot = slots[selected.slotId];
    if (selectedSlot) {
      applySelectedSlotToEditor(selectedSlot, selected.dayISO);
      renderSelectedSlotPlaylist();
    }

    return true;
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

  function getNextPlaylistSortMode(mode) {
    const current = normalizePlaylistSortMode(mode);

    const modes = ["rise", "fall", "arc", "random"];
    return modes[(modes.indexOf(current) + 1) % modes.length];
  }

  function getSelectedPlaylistSortMode() {
    const slotId = selected?.slotId || null;
    const dayISO = selected?.dayISO || null;

    if (!slotId || !dayISO || !slots[slotId]) {
      return SLOT_PLAYLIST_SORT_DEFAULT;
    }

    return getPlaylistSortMode(slots[slotId], dayISO);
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

  function hexToRgb(hex) {
    const s = String(hex || "").trim();
    const m = s.match(/^#?([0-9a-f]{6})$/i);
    if (!m) return { r: 255, g: 212, b: 3 };
    const n = parseInt(m[1], 16);
    return { r: (n>>16)&255, g: (n>>8)&255, b: n&255 };
  }

  function setDebug(obj) {
    if (!debugBox) return;
    try {
      debugBox.textContent = typeof obj === "string" ? obj : JSON.stringify(obj, null, 2);
    } catch {
      debugBox.textContent = String(obj);
    }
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

  function clearAll() {
    slots = {};
    selected = { slotId: null, dayISO: null };
    localStorage.removeItem(LS_PLAN_KEY);
    rebuildEverything();
    renderSidebarEmpty("Piano svuotato.");
    setDebug("—");
  }




  // ---------------- Draft (Discovery -> Planner) ----------------
  // sessionStorage.setItem("sisma_planner_draft", JSON.stringify({
  //   slot: { name, color, start, end, weekdays:[1..5] },
  //   discovery: { ...payload... },
  //   generation: { k, max_per_artist, cooldown_days }
  // }))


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

  // ---------------- Grid setup ----------------
  function ensureGridSize() {
    const start = timeToMin(START_DAY);
    const end   = timeToMin(END_DAY);
    rows = Math.floor((end - start) / STEP_MIN);
    if (!startDate) startDate = getStartOfWeekMonday(todayStart());
    gridState = Array.from({ length: rows }, () => Array.from({ length: COLS }, () => null));
  }

  function buildHeads() {
    if (!daysHead) return;
    daysHead.innerHTML = "";
    for (let c = 0; c < COLS; c++) {
      const d = new Date(startDate);
      d.setDate(startDate.getDate() + c);
      const el = document.createElement("div");
      el.className = "cal-day-head";
      el.textContent = `${WEEKDAY_IT[d.getDay()]} ${pad2(d.getDate())}/${pad2(d.getMonth()+1)}`;
      if (fmtLocalISODate(d) === fmtLocalISODate(todayStart())) el.classList.add("is-today");
      daysHead.appendChild(el);
    }
  }

  function buildTimeColumn() {
    if (!timeCol) return;
    timeCol.innerHTML = "";
    const start = timeToMin(START_DAY);
    const end   = timeToMin(END_DAY);
    for (let m = start; m < end; m += 60) {
      const row = document.createElement("div");
      row.className = "cal-time-row";
      row.textContent = minToTime(m);
      timeCol.appendChild(row);
    }
  }

  function buildGridDOM() {
    if (!daysGrid) return;

    daysGrid.innerHTML = "";

    // base cells
    cellsLayer = document.createElement("div");
    cellsLayer.className = "p-cells";

    // overlay blocks
    blocksLayer = document.createElement("div");
    blocksLayer.className = "p-blocks";

    // create cells
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < COLS; c++) {
        const cell = document.createElement("div");

        cell.className = "p-cell";
        cell.dataset.r = String(r);
        cell.dataset.c = String(c);

        cell.addEventListener("click", onCellClick);

        cell.addEventListener("dragover", (e) => {
          if (!draggedSlotRef) return;

          clearCellDropHints();

          const targetSlotId = gridState?.[r]?.[c] || null;
          if (targetSlotId) return;

          const draggedSlot = slots[draggedSlotRef.slotId];
          if (!draggedSlot) return;

          const cellStart = getCellStartTimeFromRow(r);
          const sameColumn = (c === draggedSlotRef.col);
          const sameStart = (cellStart === draggedSlot.start);

          // Same column, different time band -> retime the whole slot.
          // Same start time, different column -> swap day occurrence (existing).
          if (sameColumn || sameStart) {
            e.preventDefault();
            e.dataTransfer.dropEffect = "move";
            markCellDropRange(r, c, getSlotRowSpan(draggedSlot), "cell-drop-allowed");
          } else {
            markCellDropRange(r, c, getSlotRowSpan(draggedSlot), "cell-drop-denied");
          }

        });

        cell.addEventListener("dragleave", () => {
          clearCellDropHints();
        });

        cell.addEventListener("drop", (e) => {
          e.preventDefault();

          clearCellDropHints();

          if (!draggedSlotRef) return;

          const targetSlotId = gridState?.[r]?.[c] || null;
          if (targetSlotId) return;

          const draggedSlot = slots[draggedSlotRef.slotId];
          if (!draggedSlot) return;

          const cellStart = getCellStartTimeFromRow(r);
          const sameColumn = (c === draggedSlotRef.col);
          const sameStart = (cellStart === draggedSlot.start);

          if (sameColumn && !sameStart) {
            // Dragged vertically within the same day: change the slot's
            // start/end (all its occurrences move to the new time band).
            const durationMin = timeToMin(draggedSlot.end) - timeToMin(draggedSlot.start);
            const newStartMin = timeToMin(cellStart);
            const newEndMin = newStartMin + durationMin;
            if (newEndMin > timeToMin(END_DAY)) return;

            changeSlotTimeForSlot(draggedSlotRef.slotId, cellStart, minToTime(newEndMin));
            return;
          }

          if (sameStart) {
            moveOrSwapSlotOccurrence(
              draggedSlotRef.slotId,
              draggedSlotRef.col,
              c,
              null
            );
          }
        });

        cellsLayer.appendChild(cell);

      }
    }

    daysGrid.appendChild(cellsLayer);
    daysGrid.appendChild(blocksLayer);
  }

  function computeCoverageCellsForSlot(slot) {
    const out = [];
    const startMin = timeToMin(START_DAY);
    const a = Math.max(startMin, clampToStep(timeToMin(slot.start)));
    const b = Math.min(timeToMin(END_DAY), clampToStep(timeToMin(slot.end)));
    if (b <= a) return out;

    const r0 = Math.floor((a - startMin) / STEP_MIN);
    const r1 = Math.ceil((b - startMin) / STEP_MIN) - 1;

    const weekdays = new Set(normalizeWeekdays(slot.weekdays || [1,2,3,4,5]));
    const weeks = Math.max(1, Number(slot.weeks) || 1);

    for (let c = 0; c < COLS; c++) {
      const weekIndex = Math.floor(c / 7) + 1;
      if (weekIndex > weeks) continue;

      const d = new Date(startDate);
      d.setDate(startDate.getDate() + c);

      const dayISO = computeDayISO(c);
      const extraDays = new Set(slot.extraDays || []);
      const hiddenDays = new Set(slot.hiddenDays || []);

      if (hiddenDays.has(dayISO)) continue;

      if (!weekdays.has(d.getDay()) && !extraDays.has(dayISO)) continue;

      for (let r = r0; r <= r1; r++) {
        if (r < 0 || r >= rows) continue;
        out.push([r, c]);
      }
    }

    return out;
  }

  function rebuildGridStateFromSlots() {
    gridState = Array.from({ length: rows }, () => Array.from({ length: COLS }, () => null));
    const ids = Object.keys(slots);

    for (const id of ids) {
      const slot = slots[id];
      if (!slot) continue;
      const cells = computeCoverageCellsForSlot(slot);
      for (const [r,c] of cells) {
        gridState[r][c] = id;
      }
    }
  }

  // IMPORTANT: fused rendering using overlay blocks
  function renderBlocksOverlay() {
    if (!blocksLayer) return;
    blocksLayer.innerHTML = "";

    const dayW = cssVarPx("--day-col-w", 112);
    const rowH = cssVarPx("--row-h", 26);

    for (let c = 0; c < COLS; c++) {
      let r = 0;
      while (r < rows) {
        const slotId = gridState?.[r]?.[c] || null;
        if (!slotId) { r++; continue; }

        // scan contiguous run
        let r2 = r;
        while (r2 + 1 < rows && (gridState?.[r2 + 1]?.[c] || null) === slotId) {
          r2++;
        }

        const slot = slots[slotId];
        const rgb = hexToRgb(slot?.color);

        const block = document.createElement("div");
        block.className = "p-block";


        const dayISO = computeDayISO(c);

        block.draggable = true;
        block.dataset.slotId = slotId;
        block.dataset.col = String(c);
        block.dataset.timeKey = getSlotTimeKey(slot);

        block.addEventListener("dragstart", (e) => {
          draggedSlotRef = {
            slotId,
            col: c,
            timeKey: getSlotTimeKey(slot)
          };

          e.dataTransfer.effectAllowed = "move";
          e.dataTransfer.setData("text/plain", JSON.stringify(draggedSlotRef));

          block.classList.add("slot-dragging");
        });

        block.addEventListener("dragend", () => {
          draggedSlotRef = null;
          block.classList.remove("slot-dragging");
        });

        block.addEventListener("dragover", (e) => {
          if (!draggedSlotRef) return;

          if (draggedSlotRef.timeKey === getSlotTimeKey(slot)) {
            e.preventDefault();
            e.dataTransfer.dropEffect = "move";
            block.classList.add("slot-drop-allowed");
          } else {
            block.classList.add("slot-drop-denied");
          }
        });

        block.addEventListener("dragleave", () => {
          block.classList.remove("slot-drop-allowed", "slot-drop-denied");
        });

        block.addEventListener("drop", (e) => {
          e.preventDefault();

          block.classList.remove("slot-drop-allowed", "slot-drop-denied");

          if (!draggedSlotRef) return;

          moveOrSwapSlotOccurrence(
            draggedSlotRef.slotId,
            draggedSlotRef.col,
            c,
            slotId
          );
        });

        block.addEventListener("click", (e) => {
          e.stopPropagation();

          selected = { slotId, dayISO };

          repaintAll();

          if (slotPeriod) slotPeriod.textContent = safeText(slot.name, "—");
          if (slotTimeInfo) slotTimeInfo.textContent = `${slot.start}–${slot.end}`;

          ensureTrackEnabledFlags(slot, dayISO);
          applySelectedSlotToEditor(slot, dayISO);
          renderSelectedSlotPlaylist();

          if (window.isSlotEditMode) {
            loadCandidatesForSelectedSlot();
          }
        });


        const left = c * dayW + 6; // inner padding so gridlines remain visible
        const top  = r * rowH + 2;
        const height = (r2 - r + 1) * rowH - 4;
        const width  = dayW - 12;

        block.style.left = `${left}px`;
        block.style.top = `${top}px`;
        block.style.height = `${Math.max(8, height)}px`;
        block.style.width = `${Math.max(20, width)}px`;

        // translucent color
        const alpha = getCssNumber("--slot-alpha", 0.18);
        block.style.background = `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${alpha})`;
        block.style.setProperty("--block-color", `rgb(${rgb.r}, ${rgb.g}, ${rgb.b})`);
        // Presentation only: retain the same slot IDs, dates and drag handlers.
        const label = document.createElement("span");
        label.className = "block-label";
        label.textContent = safeText(slot.name, "Fascia");
        const time = document.createElement("span");
        time.className = "block-time";
        time.textContent = `${slot.start}–${slot.end}`;
        block.append(label, time);
        block.classList.toggle("is-compact", height < 46);
        block.title = `${label.textContent} · ${dayISO} · ${time.textContent}`;
        block.tabIndex = 0;
        block.setAttribute("role", "button");
        block.setAttribute("aria-label", block.title);
        block.addEventListener("keydown", (event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            block.click();
            blocksLayer.querySelector(`.p-block[data-col="${c}"].is-selected`)?.focus();
          }
        });

        // selected highlight (by day + slot)
        if (selected.slotId === slotId && selected.dayISO) {
          if (dayISO === selected.dayISO) block.classList.add("is-selected");
        }

        blocksLayer.appendChild(block);

        r = r2 + 1;
      }
    }
  }

  function cssVarPx(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    const n = Number(String(v).replace("px",""));
    return Number.isFinite(n) ? n : fallback;
  }

  function getCssNumber(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    const n = Number(v);
    return Number.isFinite(n) ? n : fallback;
  }

  function repaintAll() {
    // cells don't carry color anymore: overlay blocks do.
    renderBlocksOverlay();
  }

  function rebuildEverything() {
    if (!startDate) startDate = getStartOfWeekMonday(todayStart());
    ensureGridSize();
    buildHeads();
    buildTimeColumn();
    buildGridDOM();
    rebuildGridStateFromSlots();
    repaintAll();
    renderSidebarSlots();
    renderSummary();
    updateWindowLabel();
    renderCalendarEmpty();
    updateViewDateLabel();
  }

  // ---------------- Sidebar rendering ----------------
  function updateWindowLabel() {
    if (!windowLabel) return;
    const a = fmtLocalISODate(startDate);
    const b = new Date(startDate);
    b.setDate(b.getDate() + (COLS - 1));
    const bb = fmtLocalISODate(b);
    windowLabel.textContent = `${a} → ${bb}`;
  }

  function renderSummary() {
    if (!summaryStats) return;
    const ids = Object.keys(slots);
    const slotCount = ids.length;

    let occurrences = 0;
    for (const id of ids) {
      const s = slots[id];
      if (!s) continue;
      occurrences += occurrencesInViewForSlot(s).length;
    }

    summaryStats.innerHTML = `
      <div><span>Slots</span><span>${slotCount}</span></div>
      <div><span>Occorrenze</span><span>${occurrences}</span></div>
      <div><span>Window</span><span>${COLS} giorni</span></div>
    `;
  }

  function renderSidebarSlots() {
    if (!slotList) return;

    const ids = Object.keys(slots);
    if (!ids.length) {
      slotList.innerHTML = `<div class="hint">Nessuno slot. Aggiungilo dal Discovery.</div>`;
      return;
    }

    slotList.innerHTML = ids.map(id => {
      const s = slots[id];
      const meta = `${s.start}–${s.end}`;
      return `
        <div class="slot-pill" data-slot="${id}">
          <div class="left">
            <span class="dotc" style="background:${s.color}"></span>
            <div>
              <div class="name">${escapeHtml(s.name)}</div>
              <div class="meta">${meta}</div>
            </div>
          </div>
          <div class="meta">#</div>
        </div>
      `;
    }).join("");

    slotList.querySelectorAll(".slot-pill").forEach(el => {
      el.addEventListener("click", () => {
        const id = el.dataset.slot;
        if (!id || !slots[id]) return;
        selected.slotId = id;
        selected.dayISO = null;
        applySelectedSlotToEditor(slots[id], null);
        if (slotPeriod) slotPeriod.textContent = safeText(slots[id].name, "—");
        if (slotTimeInfo) slotTimeInfo.textContent = `${slots[id].start}–${slots[id].end}`;
        repaintAll();
      });
    });
  }

  function renderSidebarEmpty(msg) {
    if (slotPeriod) slotPeriod.textContent = "—";
    if (slotTimeInfo) slotTimeInfo.textContent = msg || "—";
    if (slotPlaylistList) slotPlaylistList.innerHTML = `<div class="hint">Seleziona una fascia per vedere i brani.</div>`;
    [slotTracks, slotEnergy, slotMood, slotDance, slotBpm, document.getElementById("slotDuration")].forEach(el => { if (el) el.textContent = "—"; });
    if (slotGenres) slotGenres.innerHTML = `<li class="hint">—</li>`;
  }

  function applySelectedSlotToEditor(slot, dayISO = null) {
    try {
      if (slotColorEdit) slotColorEdit.value = slot.color || "#FFD403";
    } catch {}

    const duration = document.getElementById("slotDuration");
    if (duration) {
      const minutes = timeToMin(slot.end) - timeToMin(slot.start);
      duration.textContent = `${Math.floor(minutes / 60)} h${minutes % 60 ? ` ${minutes % 60} min` : ""}`;
    }
    const playlist = dayISO ? getEnabledPlaylist(slot, dayISO) : [];
    const stats = computePlaylistStats(playlist);

    if (slotTracks) {
      const italian = playlist.filter((t) => t.italian).length;
      slotTracks.textContent = String(stats.tracks ?? "—") + (italian ? ` · ${italian} ital.` : "");
    }
    if (slotEnergy) slotEnergy.textContent = stats.energy != null ? stats.energy.toFixed(2) : "—";
    if (slotMood)   slotMood.textContent   = stats.mood != null ? stats.mood.toFixed(2) : "—";
    if (slotDance)  slotDance.textContent  = stats.danceability != null ? stats.danceability.toFixed(2) : "—";
    if (slotBpm)    slotBpm.textContent    = stats.bpm != null ? String(Math.round(stats.bpm)) : "—";

    if (slotGenres) {
      if (stats.topGenres.length) {
        slotGenres.innerHTML = stats.topGenres.map(g => `<li>${escapeHtml(g)}</li>`).join("");
      } else {
        slotGenres.innerHTML = `<li class="hint">—</li>`;
      }
    }
  }

  function escapeHtml(s) {
    return String(s || "")
      .replaceAll("&","&amp;")
      .replaceAll("<","&lt;")
      .replaceAll(">","&gt;")
      .replaceAll('"',"&quot;")
      .replaceAll("'","&#039;");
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
      .map(x => Number(x.bpm))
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

  function getTrackIdsForSelectedDay(slot, dayISO) {
    const playlist = ensureTrackEnabledFlags(slot, dayISO);
    return playlist
      .map(t => safeText(t.track_id, ""))
      .filter(Boolean);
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

async function loadCandidatesForSelectedSlot() {
  const slotId = selected?.slotId || null;
  const dayISO = selected?.dayISO || null;

  if (!slotId || !dayISO || !slots[slotId]) {
    candidateRows = [];
    renderCandidateResults();
    return;
  }

  const slot = slots[slotId];
  const discovery = slot.discovery || {};
  const excludeTrackIds = Array.from(getAllUsedTrackIds());

  if (candidatePoolTitle) {
    candidatePoolTitle.textContent = `Candidati per ${safeText(slot.name, "Slot")} • ${dayISO}`;
  }

  try {
    const resp = await fetch("/planner/api/candidates", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        slot_id: slotId,
        day_iso: dayISO,
        discovery,
        k: 100,
        exclude_track_ids: excludeTrackIds
      })
    });

    const data = await resp.json();

    if (!resp.ok || !data?.ok) {
      throw new Error(data?.error || `HTTP ${resp.status}`);
    }

    candidateRows = Array.isArray(data.tracks) ? data.tracks : [];
    setDebug(data.report || {});
    renderCandidateResults();

  } catch (err) {
    console.error("Candidates load failed:", err);
    candidateRows = [];
    renderCandidateResults(`Unable to load candidates: ${err.message}`);
  }
}

  function renderCandidateResults(errorMsg = "") {
    if (!candidateResultsBody || !candidateResultsCount) return;

    const slotId = selected?.slotId || null;
    const dayISO = selected?.dayISO || null;
    const slot = slotId ? slots[slotId] : null;

    if (!slotId || !dayISO || !slot) {
      candidateResultsBody.innerHTML = `
        <tr class="candidate-empty-row">
          <td colspan="9">Nessuna fascia selezionata.</td>
        </tr>
      `;
      candidateResultsCount.textContent = "0 candidati";
      return;
    }

    if (errorMsg) {
      candidateResultsBody.innerHTML = `
        <tr class="candidate-empty-row">
          <td colspan="9">${escapeHtml(errorMsg)}</td>
        </tr>
      `;
      candidateResultsCount.textContent = "0 candidati";
      return;
    }

    const q = safeText(candidateSearch?.value, "").toLowerCase();
    const sortBy = safeText(candidateSort?.value, "match");

    const bpmMin = candidateBpmMin?.value !== "" ? Number(candidateBpmMin.value) : null;
    const bpmMax = candidateBpmMax?.value !== "" ? Number(candidateBpmMax.value) : null;

    const energyMin = candidateEnergyMin?.value !== "" ? Number(candidateEnergyMin.value) : null;
    const energyMax = candidateEnergyMax?.value !== "" ? Number(candidateEnergyMax.value) : null;

    const moodMin = candidateMoodMin?.value !== "" ? Number(candidateMoodMin.value) : null;
    const moodMax = candidateMoodMax?.value !== "" ? Number(candidateMoodMax.value) : null;

    const danceMin = candidateDanceMin?.value !== "" ? Number(candidateDanceMin.value) : null;
    const danceMax = candidateDanceMax?.value !== "" ? Number(candidateDanceMax.value) : null;

    const usedIds = getAllUsedTrackIds();
    const dayTrackIds = new Set(getTrackIdsForSelectedDay(slot, dayISO));

    let rows = [...candidateRows];

    if (hideUsedCandidates) {
      rows = rows.filter((r) => {
        const id = safeText(r.track_id, "");
        return !usedIds.has(id);
      });
    }

    rows = rows.filter((r) => {
      const textBlob = [
        safeText(r.title, ""),
        safeText(r.artist, ""),
        safeText(r.genre, "")
      ].join(" ").toLowerCase();

      if (q && !textBlob.includes(q)) return false;

      const bpm = Number(r.bpm);
      const energy = Number(r.energy);
      const mood = Number(r.valence ?? r.mood);
      const dance = Number(r.danceability);

      if (bpmMin != null && (!Number.isFinite(bpm) || bpm < bpmMin)) return false;
      if (bpmMax != null && (!Number.isFinite(bpm) || bpm > bpmMax)) return false;

      if (energyMin != null && (!Number.isFinite(energy) || energy < energyMin)) return false;
      if (energyMax != null && (!Number.isFinite(energy) || energy > energyMax)) return false;

      if (moodMin != null && (!Number.isFinite(mood) || mood < moodMin)) return false;
      if (moodMax != null && (!Number.isFinite(mood) || mood > moodMax)) return false;

      if (danceMin != null && (!Number.isFinite(dance) || dance < danceMin)) return false;
      if (danceMax != null && (!Number.isFinite(dance) || dance > danceMax)) return false;

      return true;
    });

    rows.sort((a, b) => {
      const av = Number(a[sortBy] ?? (sortBy === "mood" ? a.valence : null));
      const bv = Number(b[sortBy] ?? (sortBy === "mood" ? b.valence : null));

      if (sortBy === "match" || sortBy === "popularity") {
        return (Number.isFinite(bv) ? bv : -Infinity) - (Number.isFinite(av) ? av : -Infinity);
      }

      return (Number.isFinite(av) ? av : Infinity) - (Number.isFinite(bv) ? bv : Infinity);
    });

    if (!rows.length) {
      candidateResultsBody.innerHTML = `
        <tr class="candidate-empty-row">
          <td colspan="9">Nessun candidato con questi filtri.</td>
        </tr>
      `;
      candidateResultsCount.textContent = "0 candidati";
      return;
    }

    candidateResultsBody.innerHTML = rows.map((row) => {
      const id = safeText(row.track_id, "");
      const alreadyInDay = dayTrackIds.has(id);

      return `
        <tr>
          <td>${escapeHtml(safeText(row.title, "—"))}</td>
          <td>${escapeHtml(safeText(row.artist, "—"))}</td>
          <td>${Number.isFinite(Number(row.bpm)) ? Math.round(Number(row.bpm)) : "—"}</td>
          <td>${Number.isFinite(Number(row.match)) ? Math.round(Number(row.match)) : "—"}</td>
          <td>${Number.isFinite(Number(row.energy)) ? Number(row.energy).toFixed(2) : "—"}</td>
          <td>${Number.isFinite(Number(row.valence ?? row.mood)) ? Number(row.valence ?? row.mood).toFixed(2) : "—"}</td>
          <td>${Number.isFinite(Number(row.danceability)) ? Number(row.danceability).toFixed(2) : "—"}</td>
          <td>${escapeHtml(safeText(row.genre, "—"))}</td>
          <td>
            ${
              alreadyInDay
                ? `<span class="hint">Aggiunto</span>`
                : `<button class="candidate-add-btn" type="button" data-track-id="${escapeHtml(id)}">+ Aggiungi</button>`
            }
          </td>
        </tr>
      `;
    }).join("");

    candidateResultsCount.textContent = `${rows.length} candidati`;

    candidateResultsBody.querySelectorAll(".candidate-add-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const trackId = safeText(btn.dataset.trackId, "");
        const picked = candidateRows.find((r) => safeText(r.track_id, "") === trackId);
        if (!picked) return;

        const playlist = ensureTrackEnabledFlags(slot, dayISO);

        if (!playlist.some((t) => safeText(t.track_id, "") === trackId)) {
          playlist.push({
            ...picked,
            enabled: true
          });

          candidateRows = candidateRows.filter((r) => safeText(r.track_id, "") !== trackId);

          slot.playlistsByDay[dayISO] = playlist;
          if (getPlaylistSortMode(slot, dayISO) !== "random") reorderDay(slot, dayISO);
          save();
          applySelectedSlotToEditor(slot, dayISO);
          renderSelectedSlotPlaylist();

          if (window.isSlotEditMode) {
            loadCandidatesForSelectedSlot();
          }

          renderCandidateResults();
        }
      });
    });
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

  function updateSlotSortIndicator() {
    if (!slotSortIndicator) return;

    const mode = getSelectedPlaylistSortMode();

    if (mode === "rise") {
      slotSortIndicator.textContent = "▲";
      slotSortIndicator.title = "BPM crescenti";
      return;
    }

    if (mode === "fall") {
      slotSortIndicator.textContent = "▼";
      slotSortIndicator.title = "BPM decrescenti";
      return;
    }

    if (mode === "arc") {
      slotSortIndicator.textContent = "▲▼";
      slotSortIndicator.title = "I BPM salgono, poi scendono";
      return;
    }

    slotSortIndicator.textContent = "•";
    slotSortIndicator.title = "Ordine casuale";
  }


  function renderSelectedSlotPlaylist() {
    const slotId = selected?.slotId || null;
    const dayISO = selected?.dayISO || null;

    if (!slotId || !dayISO || !slots[slotId]) {
      if (slotPlaylistList) {
        slotPlaylistList.innerHTML = `<div class="hint">—</div>`;
      }
      updateSlotSortIndicator();
      return;
    }

    const slot = slots[slotId];
    const playlist = ensureTrackEnabledFlags(slot, dayISO);

    updateSlotSortIndicator();

    if (!playlist.length) {
      if (slotPlaylistList) {
        slotPlaylistList.innerHTML = `<div class="hint">Nessun brano per questo giorno.</div>`;
      }
      return;
    }

    slotPlaylistList.innerHTML = playlist.map((x, i) => {
      const title = safeText(x.title ?? x.track_name ?? x.name, "(senza titolo)");
      const artist = safeText(x.artist ?? x.artists, "");
      const bpm = (x.bpm != null && x.bpm !== "")
        ? `<span class="muted"> • ${escapeHtml(String(Math.round(Number(x.bpm))))} BPM</span>`
        : "";

      return `
        <div class="pl-item">
          <div class="pl-item-row">
            <button
              type="button"
              class="pl-remove-btn ${window.isSlotEditMode ? "" : "is-hidden"}"
              data-track-index="${i}"
              aria-label="Togli brano"
              title="Togli brano"
            >×</button>

            <span class="pl-item-text">
              ${i + 1}. ${escapeHtml(title)}${artist ? " — " + escapeHtml(artist) : ""}${bpm}
            </span>
          </div>
        </div>
      `;
    }).join("");

    slotPlaylistList.querySelectorAll(".pl-remove-btn").forEach((btn) => {
      btn.addEventListener("click", () => {

        const idx = Number(btn.dataset.trackIndex);
        if (!Number.isInteger(idx) || !playlist[idx]) return;

        const picked = playlist[idx];
        const pickedId = safeText(picked.track_id, "");
        const originalIdx = playlist.findIndex((t) => safeText(t.track_id, "") === pickedId);

        if (originalIdx < 0) return;

        playlist.splice(originalIdx, 1);
        slot.playlistsByDay[dayISO] = playlist;

        save();
        applySelectedSlotToEditor(slot, dayISO);
        renderSelectedSlotPlaylist();
      });
    });
  }

  // ---------------- Click handling ----------------

  function onCellClick(e) {
    const r = parseInt(e.currentTarget.dataset.r, 10);
    const c = parseInt(e.currentTarget.dataset.c, 10);

    const slotId = gridState?.[r]?.[c] || null;
    if (!slotId) {
      selected = { slotId: null, dayISO: null };
      repaintAll();
      renderSidebarEmpty("Nessuna playlist a quest'ora.");
      return;
    }

    const slot = slots[slotId];
    if (!slot) {
      selected = { slotId: null, dayISO: null };
      repaintAll();
      renderSidebarEmpty("Fascia non trovata.");
      return;
    }

    const dayISO = computeDayISO(c);
    selected = { slotId, dayISO };
    repaintAll();

    if (slotPeriod) slotPeriod.textContent = safeText(slot.name, "—");
    if (slotTimeInfo) slotTimeInfo.textContent = `${slot.start}–${slot.end}`;

    ensureTrackEnabledFlags(slot, dayISO);
    applySelectedSlotToEditor(slot, dayISO);
    renderSelectedSlotPlaylist();

    if (window.isSlotEditMode) {
      loadCandidatesForSelectedSlot();
    }
  }


  function deleteSelectedSlot() {
    const slotId = selected.slotId;

    if (!slotId || !slots[slotId]) {
      return;
    }

    const ok = confirm(
      `Eliminare la fascia "${slots[slotId].name}"?\n\nL'operazione non si può annullare.`
    );

    if (!ok) return;

    delete slots[slotId];

    selected = {
      slotId: null,
      dayISO: null
    };

    save();

    rebuildEverything();

    renderSidebarEmpty("Fascia eliminata.");
  }

  // ---------------- Slot editor events ----------------
  function onSlotEditorChange() {
    const slotId = selected.slotId;
    if (!slotId || !slots[slotId]) return;

    const s = slots[slotId];

    if (slotColorEdit) s.color = slotColorEdit.value || s.color;

    slots[slotId] = s;
    save();

    renderSidebarSlots();
    renderSummary();
    repaintAll();
  }

  // ---------------- Window navigation ----------------
  function shiftWindow(days) {
    const d = new Date(startDate);
    d.setDate(d.getDate() + days);
    startDate = d;
    save();
    rebuildEverything();
    renderSidebarEmpty("Changed window. Click a cell.");
  }

  // ---------------- Export / Publish ----------------
  function occurrencesInViewForSlot(slot) {
    const weekdays = new Set(normalizeWeekdays(slot.weekdays || [1,2,3,4,5]));
    const weeks = Math.max(1, Number(slot.weeks) || 1);
    const out = [];

    for (let c = 0; c < COLS; c++) {
      const weekIndex = Math.floor(c / 7) + 1;
      if (weekIndex > weeks) continue;

      const d = new Date(startDate);
      d.setDate(startDate.getDate() + c);

      if (!weekdays.has(d.getDay())) continue;
      out.push(computeDayISO(c));
    }

    return out;
  }

  async function exportTimetableJSON() {
    const slotIds = Object.keys(slots);
    if (!slotIds.length) {
      renderSidebarEmpty("Niente da esportare: aggiungi fasce da Discovery.");
      return;
    }

    setDebug("Preparing JSON export...");

    const items = [];

    for (const slotId of slotIds) {
      const slot = slots[slotId];
      if (!slot) continue;

      const days = occurrencesInViewForSlot(slot);
      if (!days.length) continue;

      // generate missing before export
      const missing = days.filter(d => !(slot.playlistsByDay?.[d]?.length));
      if (missing.length) {
        // opzionale: segnala
        setDebug({ warning: "missing_playlists", slot_id: slotId, days: missing });
      }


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

    if (slotInfo) slotInfo.textContent = `Export ready: ${items.length} occurrencies.`;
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
      throw new Error("JSON not valid.");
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
    rebuildEverything();
    renderSidebarEmpty("Planner caricato dal JSON.");
    setDebug({
      imported_slots: Object.keys(importedSlots).length,
      imported_items: items.length,
      window_start: fmtLocalISODate(startDate)
    });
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


  // ---------------- Calendar of Rules.xlsx ----------------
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
        const made = {}, busy = {};
        $("calendarBar").max = calendar.length;
        for (const [i, { rule, discovery }] of calendar.entries()) {
          $("calendarBar").value = i;
          $("calendarStatus").textContent = `${i + 1} di ${calendar.length} · ${rule.name}, ${rule.start}`;
          const { plan } = await getJSON("/planner/api/prepare_plan", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              discovery, rule: { ...rule, weeks }, max_per_artist: DEFAULT_MAX_PER_ARTIST,
              window_start_iso: fmtLocalISODate(monday), exclude_by_day: busy,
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
        rebuildEverything();
        renderSidebarEmpty("Calendario caricato. Seleziona una fascia.");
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

  function initCandidatePoolEditMode() {
    const btnEdit = document.getElementById("btnEditSlotPlaylist");
    const panel = document.getElementById("candidatePoolPanel");
    const title = document.getElementById("candidatePoolTitle");
    const subtitle = document.getElementById("candidatePoolSubtitle");

    if (!btnEdit || !panel) return;

    btnEdit.addEventListener("click", () => {
      const isHidden = panel.classList.contains("is-hidden");

      if (isHidden) {
        panel.classList.remove("is-hidden");
        window.isSlotEditMode = true;

        if (title) {
          title.textContent = "Seleziona una fascia per esplorare i candidati";
        }

        if (subtitle) {
          subtitle.textContent = "Click a slot in the calendar to inspect candidates and refine the playlist manually.";
        }

        btnEdit.textContent = "Chiudi";
        // The calendar gets shorter: keep the selected block in view.
        requestAnimationFrame(() => {
          const block = document.querySelector(".p-block.is-selected");
          if (block && gridScroll) gridScroll.scrollTop = Math.max(0, block.offsetTop - 30);
        });
      } else {
        panel.classList.add("is-hidden");
        window.isSlotEditMode = false;
        btnEdit.textContent = "Modifica";
      }

      renderSelectedSlotPlaylist();

      if (window.isSlotEditMode) {
        loadCandidatesForSelectedSlot();
      } else {
        candidateRows = [];
        renderCandidateResults();
      }

    });
  }

  function initSlotPlaylistSort() {
    if (!btnSortSlotPlaylist) return;

    updateSlotSortIndicator();

    btnSortSlotPlaylist.addEventListener("click", () => {
      const slotId = selected?.slotId || null;
      const dayISO = selected?.dayISO || null;

      if (!slotId || !dayISO || !slots[slotId]) return;

      const slot = slots[slotId];
      const currentMode = getPlaylistSortMode(slot, dayISO);
      const nextMode = getNextPlaylistSortMode(currentMode);

      setPlaylistSortMode(slot, dayISO, nextMode);
      reorderDay(slot, dayISO);

      save();
      updateSlotSortIndicator();
      renderSelectedSlotPlaylist();
    });
  }


  // ---------------- Scroll sync (header) ----------------
  function bindScrollSync() {
    if (!gridScroll || !daysHead) return;
    gridScroll.addEventListener("scroll", () => {
      // sync header horizontal scroll by translating it
      const x = gridScroll.scrollLeft;
      daysHead.style.transform = `translateX(${-x}px)`;
      if (timeCol) timeCol.style.setProperty("--time-offset", `${-gridScroll.scrollTop}px`);
      updateViewDateLabel();
    }, { passive: true });
  }

  // ---------------- View controls (do not mutate the plan window) ----------------
  let overviewMode = false;
  function updateViewDateLabel() {
    if (!gridScroll || !startDate) return;
    const label = document.getElementById("viewDateLabel");
    const width = cssVarPx("--day-col-w", 118);
    const week = Math.min(3, Math.max(0, Math.floor((gridScroll.scrollLeft + width / 2) / (width * 7))));
    const first = new Date(startDate);
    first.setDate(first.getDate() + (overviewMode ? 0 : week * 7));
    const last = new Date(first);
    last.setDate(last.getDate() + (overviewMode ? 27 : 6));
    if (label) label.textContent = `${first.toLocaleDateString("it-IT", {day:"numeric", month:"short"})} – ${last.toLocaleDateString("it-IT", {day:"numeric", month:"short"})}`;
    const prev = document.getElementById("btnPrevView");
    const next = document.getElementById("btnNextView");
    if (prev) prev.disabled = gridScroll.scrollLeft < 1;
    if (next) next.disabled = gridScroll.scrollLeft >= gridScroll.scrollWidth - gridScroll.clientWidth - 2;
  }
  function fitCalendarView() {
    if (!gridScroll || !gridScroll.clientWidth) return;
    const oldWidth = cssVarPx("--day-col-w", 118);
    const position = gridScroll.scrollLeft / oldWidth;
    const minWidth = overviewMode ? 90 : 92;
    const width = Math.max(minWidth, gridScroll.clientWidth / (overviewMode ? COLS : 7));
    document.documentElement.style.setProperty("--day-col-w", `${width}px`);
    gridScroll.scrollLeft = position * width;
    daysHead.style.transform = `translateX(${-gridScroll.scrollLeft}px)`;
    renderBlocksOverlay();
    updateViewDateLabel();
  }
  function renderCalendarEmpty() {
    if (!gridScroll) return;
    gridScroll.querySelector(".calendar-empty")?.remove();
    if (Object.keys(slots).length) return;
    const box = document.createElement("div");
    box.className = "calendar-empty";
    const title = document.createElement("strong");
    title.textContent = "La tua settimana, da comporre.";
    const description = document.createElement("p");
    description.textContent = "Crea una fascia da Discovery, carica il calendario di Rules.xlsx o importa un piano JSON. Le tue playlist appariranno qui.";
    const link = document.createElement("a");
    link.href = document.querySelector('.sisma-nav-link[href]')?.href || "/";
    link.textContent = "Apri Discovery";
    const load = document.createElement("button");
    load.type = "button";
    load.className = "btn";
    load.textContent = "Carica calendario";
    load.addEventListener("click", () => window.openCalendarDialog?.());
    box.append(title, description, load, link);
    gridScroll.appendChild(box);
  }
  function initCalendarView() {
    const weekButton = document.getElementById("btnWeekView");
    const overviewButton = document.getElementById("btnOverviewView");
    function chooseView(overview) {
      overviewMode = overview;
      [[weekButton,!overview],[overviewButton,overview]].forEach(([button,active]) => {
        if (!button) return;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-pressed", String(active));
      });
      fitCalendarView();
    }
    weekButton?.addEventListener("click", () => chooseView(false));
    overviewButton?.addEventListener("click", () => chooseView(true));
    document.getElementById("btnPrevView")?.addEventListener("click", () => gridScroll.scrollBy({left:-7*cssVarPx("--day-col-w",118),behavior:"auto"}));
    document.getElementById("btnNextView")?.addEventListener("click", () => gridScroll.scrollBy({left:7*cssVarPx("--day-col-w",118),behavior:"auto"}));
    if (typeof ResizeObserver !== "undefined") new ResizeObserver(fitCalendarView).observe(gridScroll);
    else window.addEventListener("resize", fitCalendarView);
    fitCalendarView();
  }

  // ---------------- Init ----------------
  startDate = getStartOfWeekMonday(todayStart());
  ensureGridSize();

  load();

  if (!startDate) startDate = getStartOfWeekMonday(todayStart());

  // import any draft coming from Discovery
  consumePlannerDraftFromSession();

  rebuildEverything();
  bindScrollSync();
  initCandidatePoolEditMode();
  initSlotPlaylistSort();
  initCalendarLoader();
  initCalendarView();

  // events
  if (slotColorEdit) slotColorEdit.addEventListener("input", onSlotEditorChange);

  if (btnDeleteSlot) btnDeleteSlot.addEventListener("click", deleteSelectedSlot);

  if (btnLoadPlan && fileLoadPlan) {
    btnLoadPlan.addEventListener("click", () => fileLoadPlan.click());

    fileLoadPlan.addEventListener("change", async (e) => {
      const file = e.target.files?.[0] || null;
      await handleLoadPlanFile(file);

      // reset value so same file can be selected again later
      e.target.value = "";
    });
  }

  if (btnDownloadTimetable) btnDownloadTimetable.addEventListener("click", exportTimetableJSON);
  // if (btnCommitSpotify) btnCommitSpotify.addEventListener("click", commitSpotifyStub);

  if (btnExportPlanning) {
    btnExportPlanning.disabled = false;
    btnExportPlanning.addEventListener("click", exportPlanningCsv);
  }

  if (btnClearPlan) btnClearPlan.addEventListener("click", clearAll);
  if (btnPrevWindow) btnPrevWindow.addEventListener("click", () => shiftWindow(-7));
  if (btnNextWindow) btnNextWindow.addEventListener("click", () => shiftWindow(+7));

  [
    candidateSearch,
    candidateSort,
    candidateBpmMin,
    candidateBpmMax,
    candidateEnergyMin,
    candidateEnergyMax,
    candidateMoodMin,
    candidateMoodMax,
    candidateDanceMin,
    candidateDanceMax
  ].forEach((el) => {
    if (!el) return;
    el.addEventListener("input", () => renderCandidateResults());
    el.addEventListener("change", () => renderCandidateResults());
  });

  if (btnResetCandidateFilters) {
    btnResetCandidateFilters.addEventListener("click", () => {
      if (candidateSearch) candidateSearch.value = "";
      if (candidateSort) candidateSort.value = "match";

      if (candidateBpmMin) candidateBpmMin.value = "";
      if (candidateBpmMax) candidateBpmMax.value = "";

      if (candidateEnergyMin) candidateEnergyMin.value = "";
      if (candidateEnergyMax) candidateEnergyMax.value = "";

      if (candidateMoodMin) candidateMoodMin.value = "";
      if (candidateMoodMax) candidateMoodMax.value = "";

      if (candidateDanceMin) candidateDanceMin.value = "";
      if (candidateDanceMax) candidateDanceMax.value = "";

      renderCandidateResults();
    });
  }

  if (btnHideUsedTracks) {
    btnHideUsedTracks.addEventListener("click", () => {
      hideUsedCandidates = !hideUsedCandidates;
      btnHideUsedTracks.textContent = hideUsedCandidates ? "Mostra usati" : "Nascondi usati";
      renderCandidateResults();
    });
  }
})();

