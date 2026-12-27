// app/static/js/discovery_to_planner.js
(function () {
  const btn = document.getElementById("btn_add_to_planner");
  const form = document.getElementById("playlist_form");
  if (!btn || !form) return;

  function buildDiscoveryPayloadFromForm(formEl) {
    const fd = new FormData(formEl);
    const obj = {};

    const EXCLUDE_PREFIXES = ["planner_"];
    const EXCLUDE_KEYS = new Set(["csrf_token", "submit", "btn", "btn_reset"]);

    for (const [k, v] of fd.entries()) {
      const key = String(k);
      if (EXCLUDE_KEYS.has(key)) continue;
      if (EXCLUDE_PREFIXES.some((p) => key.startsWith(p))) continue;

      const val = typeof v === "string" ? v.trim() : v;
      if (val === "" || val == null) continue;

      if (obj[key] == null) obj[key] = val;
      else if (Array.isArray(obj[key])) obj[key].push(val);
      else obj[key] = [obj[key], val];
    }

    return obj;
  }

  function getSelectedWeekdaysFromHidden() {
    const h = document.getElementById("planner_weekdays");
    const raw = h ? String(h.value || "") : "";

    const arr = raw
      .split(",")
      .map((x) => parseInt(x.trim(), 10))
      .filter((x) => Number.isFinite(x) && x >= 0 && x <= 6);

    return arr.length ? arr : [1, 2, 3, 4, 5];
  }

  // Tracks already playing each day in the other slots of the saved plan. A slot
  // at the same hours will be replaced, so its tracks are free again.
  function busyTracksByDay(start, end) {
    const out = {};
    let plan = null;
    try { plan = JSON.parse(localStorage.getItem("sisma_planner_plan_v1") || "null"); } catch { return out; }
    const close = end === "00:00" ? "24:00" : end;
    for (const slot of Object.values(plan?.slots || {})) {
      if (!slot || (slot.start < close && slot.end > start)) continue;
      for (const [day, tracks] of Object.entries(slot.playlistsByDay || {})) {
        (out[day] ||= []).push(...(tracks || []).filter((t) => t.enabled !== false).map((t) => t.track_id).filter(Boolean));
      }
    }
    return out;
  }

  // The slots about to be replaced: their tracks are used only if the others are over
  function replacedTracks(start, end) {
    try {
      const plan = JSON.parse(localStorage.getItem("sisma_planner_plan_v1") || "null");
      const close = end === "00:00" ? "24:00" : end;
      return Object.values(plan?.slots || {}).filter((s) => s && s.start < close && s.end > start)
        .flatMap((s) => Object.values(s.playlistsByDay || {}).flat()).map((t) => t?.track_id).filter(Boolean);
    } catch { return []; }
  }

  function setBusy(on) {
    btn.disabled = on;
    btn.textContent = on ? "Creo le playlist…" : "Aggiungi al Planner";
    const loader = document.getElementById("loading-screen");
    if (loader) {
      if (on) document.getElementById("loadingText").textContent = "Compongo la settimana";
      loader.classList.toggle("is-hidden", !on);
      loader.setAttribute("aria-hidden", String(!on));
    }
  }

  function showError(message) {
    const errBox = document.getElementById("planner_error");
    if (errBox) {
      errBox.style.display = "block";
      errBox.textContent = `Errore: ${message}`;
    } else {
      alert(`Errore del Planner: ${message}`);
    }
  }

  async function sendToPlanner() {
    setBusy(true);

    try {
      const name =
        (document.getElementById("planner_slot_name")?.value || "").trim() ||
        "Slot";

      const color =
        (document.getElementById("planner_color")?.value || "#77dd77").trim();

      const start =
        (document.getElementById("planner_start")?.value || "10:00").trim();

      const end =
        (document.getElementById("planner_end")?.value || "11:00").trim();

      const weeks =
        parseInt(document.getElementById("planner_weeks")?.value || "2", 10) || 2;

      const windowStartISO =
        (document.getElementById("planner_window_start")?.value || "").trim();

      const weekdays = getSelectedWeekdaysFromHidden();
      const discovery = buildDiscoveryPayloadFromForm(form);
      const italian = document.getElementById("planner_italian")?.value;
      if (italian) discovery.italian_share = Number(italian) / 100;

      const payload = {
        discovery,
        rule: {
          name,
          color,
          start,
          end,
          weeks,
          weekdays,
        },
        k: 50,
        max_per_artist: 2,
        cooldown_days: 2,
        window_start_iso: windowStartISO || null,
        exclude_by_day: busyTracksByDay(start, end),
        recent: replacedTracks(start, end),
      };

      const res = await fetch("/planner/api/prepare_plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = await res.json().catch(() => ({}));
      if (!res.ok || !data.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }

      const generatedPlan =
        data.plan && typeof data.plan === "object" ? data.plan : null;

      if (!generatedPlan || !generatedPlan.slots || typeof generatedPlan.slots !== "object") {
        throw new Error("Planner payload invalido: slots mancanti.");
      }

      const slotEntries = Object.entries(generatedPlan.slots);
      if (!slotEntries.length) {
        throw new Error("Nessuno slot generato dal planner.");
      }

      const [, generatedSlot] = slotEntries[0];

      sessionStorage.setItem(
        "sisma_planner_draft",
        JSON.stringify({
          slot: {
            name,
            color,
            start,
            end,
            weeks,
            weekdays,
            window_start_iso: windowStartISO || null,
          },
          discovery,
          generation: {
            k: 50,
            max_per_artist: 2,
            cooldown_days: 2,
          },
          generated_slot: generatedSlot,
          generated_startDateISO: generatedPlan.startDateISO || null,
        })
      );

      window.location.href = "/planner/";
    } catch (e) {
      console.error(e);
      setBusy(false);
      showError(e.message || String(e));
    }
  }

  btn.addEventListener("click", (e) => {
    e.preventDefault();
    sendToPlanner();
  });
})();