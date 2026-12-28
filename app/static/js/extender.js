// app/static/js/extender.js
(function () {
  // Spotify redirects to 127.0.0.1, and localStorage (session, PKCE) is per host.
  if (window.location.hostname === "localhost") {
    window.location.hostname = "127.0.0.1";
    return;
  }

  const $ = (id) => document.getElementById(id);
  const status = $("extStatus");

  let jobId = null;
  let tracks = [];
  let busy = false;

  // ---------- helpers ----------
  function escapeHtml(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
    ));
  }

  const splitList = (raw) => String(raw || "").split(",").map((s) => s.trim()).filter(Boolean);
  const show = (el, visible) => el.classList.toggle("is-hidden", !visible);

  function setStatus(text, kind) {
    status.textContent = text || "";
    status.className = "extender-status" + (kind ? ` extender-status-${kind}` : "");
  }

  async function api(path, body) {
    const res = await fetch(`/extender/api/${path}`, body === undefined ? {} : {
      method: "POST",
      ...(body instanceof FormData ? { body } : {
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || !data.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function runJob(path, body) {
    const { job_id } = await api(path, body);
    for (;;) {
      await new Promise((r) => setTimeout(r, 700));
      const job = await api(`jobs/${job_id}`);
      if (job.status === "error") throw new Error(job.error);
      if (job.status === "done") return { id: job_id, preview: job.preview };
      setStatus(job.progress || "In corso…");
    }
  }

  // Runs one action at a time, with buttons disabled and errors shown.
  async function guarded(fn) {
    if (busy) return;
    busy = true;
    const buttons = [...document.querySelectorAll(".extender-btn")];
    buttons.forEach((b) => { b.disabled = true; });
    try {
      await fn();
    } catch (e) {
      console.error(e);
      setStatus(`Errore: ${e.message || e}`, "error");
    } finally {
      busy = false;
      buttons.forEach((b) => { b.disabled = false; });
      updateSelection();
    }
  }

  // ---------- sources ----------
  document.querySelectorAll("[data-source]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-source]").forEach((b) => {
        b.classList.toggle("is-active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      });
      document.querySelectorAll("[data-panel]").forEach((p) => show(p, p.dataset.panel === btn.dataset.source));
      if (btn.dataset.source === "spotify") loadPlaylists();
    });
  });

  async function search(path, body) {
    await guarded(async () => {
      show($("extResults"), false);
      jobId = null;
      setStatus("Avvio la ricerca…");
      const job = await runJob(path, body);
      jobId = job.id;
      renderPreview(job.preview);
      setStatus("Ricerca completata: controlla le tracce e aggiungile.", "ok");
    });
  }

  $("extCatalogForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const f = Object.fromEntries(new FormData(e.target));
    search("preview/catalog", { ...f, genres: splitList(f.genres), artists: splitList(f.artists) });
  });

  $("extSlotForm").addEventListener("submit", (e) => {
    e.preventDefault();
    search("preview/slot", Object.fromEntries(new FormData(e.target)));
  });

  function showSlotLimits() {
    const { ranges } = window.SISMA_SLOTS.find((p) => p.id === $("extSlot").value);
    const pct = ([a, b]) => `${Math.round(a * 100)}–${Math.round(b * 100)}%`;
    $("extSlotLimits").textContent = `Limiti: ${ranges.tempo.join("–")} BPM · energia ${pct(ranges.energy)} · danceability ${pct(ranges.danceability)} · mood ${pct(ranges.valence)}. L'anno è quello della prima uscita. La ricerca può richiedere un minuto.`;
  }
  $("extSlot").addEventListener("change", showSlotLimits);
  showSlotLimits();

  $("extCsvForm").addEventListener("submit", (e) => {
    e.preventDefault();
    search("preview/csv", new FormData(e.target));
  });

  function loadPlaylists() {
    const token = window.sismaSpotify.getReadToken();
    show($("extSpotifyConnect"), !token);
    show($("extSpotifyBox"), !!token);
    if (!token || $("extPlaylists").childElementCount) return;

    guarded(async () => {
      setStatus("Leggo le tue playlist…");
      const { playlists } = await api("playlists", { token });
      $("extPlaylists").innerHTML = playlists.map((p) => `
        <label>
          <input type="checkbox" value="${escapeHtml(p.id)}" />
          <span>${escapeHtml(p.name)}
            <small>${p.total == null ? "" : `${escapeHtml(p.total)} tracce`}${p.mine ? "" : ` · di ${escapeHtml(p.owner)}`}</small>
          </span>
        </label>`).join("") || "<p>Nessuna playlist trovata.</p>";
      setStatus("");
    });
  }

  $("extSpotifyConnect").addEventListener("click", () => guarded(async () => {
    sessionStorage.setItem("sisma_return_url", `${window.location.origin}/extender/#spotify`);
    await window.sismaSpotify.login();
  }));

  $("extPlaylistsToggle").addEventListener("click", () => {
    const boxes = [...$("extPlaylists").querySelectorAll("input")];
    const all = boxes.every((b) => b.checked);
    boxes.forEach((b) => { b.checked = !all; });
  });

  $("extSpotifyFetch").addEventListener("click", () => {
    const token = window.sismaSpotify.getReadToken();
    if (!token) {
      loadPlaylists();
      setStatus("Sessione Spotify scaduta: ricollega l'account.", "error");
      return;
    }
    const playlists = [...$("extPlaylists").querySelectorAll("input:checked")].map((b) => b.value);
    const url = $("extPlaylistUrl").value.trim();
    if (url) playlists.push(url);
    search("preview/spotify", { token, playlists, use_reccobeats: $("extUseReccobeats").checked });
  });

  // ---------- preview ----------
  function manualGenres() {
    const out = {};
    $("extArtistsBody").querySelectorAll("input").forEach((i) => {
      const genres = splitList(i.value);
      if (genres.length) out[i.dataset.artist] = genres;
    });
    return out;
  }

  function renderPreview(p) {
    tracks = p.tracks;
    const s = p.summary;
    const lines = [];
    if (s.read != null) lines.push(`Lette <strong>${s.read}</strong> tracce, ${s.present} già nel dataset`);
    lines.push(`<strong>${s.new}</strong> tracce nuove`);
    if (s.in_dataset != null) lines.push(`oggi SISMA ne ha ${s.in_dataset.toLocaleString("it")} adatte a questa ricerca`);
    if (s.duplicates) lines.push(`${s.duplicates} doppioni esclusi (stesso brano e artista, altra edizione)`);
    if (s.missing) lines.push(`${s.missing} escluse perché senza audio features`);
    if (s.reccobeats) lines.push(`${s.reccobeats} con features di ReccoBeats`);
    if (s.warning) lines.push(`<span class="extender-badge extender-badge-warn">${escapeHtml(s.warning)}</span>`);
    if (s.playlists_failed) lines.push(`<span class="extender-badge extender-badge-warn">${s.playlists_failed} playlist non leggibili</span>`);
    $("extSummary").innerHTML = lines.join(" · ");

    $("extTracksBody").innerHTML = tracks.map((t, i) => `
      <tr data-i="${i}">
        <td class="col-check"><input type="checkbox" aria-label="Seleziona ${escapeHtml(t.name)}" ${t.genres.length && !t.speech ? "checked" : ""} /></td>
        <td>${escapeHtml(t.name)}${t.speech ? ' <span class="extender-badge extender-badge-warn">parlato</span>' : ""}${t.features_source === "reccobeats" ? ' <span class="extender-badge extender-badge-info" title="Audio features stimate da ReccoBeats, non da Spotify">ReccoBeats</span>' : ""}</td>
        <td>${escapeHtml(t.artists.join(", "))}</td>
        <td data-genres></td>
        <td>${escapeHtml(t.release_date)}</td>
        <td>${t.popularity}</td><td>${t.tempo}</td><td>${t.energy}</td><td>${t.valence}</td>
      </tr>`).join("") || `<tr class="extender-empty-row"><td colspan="9">Nessuna traccia nuova.</td></tr>`;

    $("extArtistsBody").innerHTML = p.artists_without_genres.map((a) => `
      <tr><td>${escapeHtml(a.name)}</td>
      <td><input type="text" class="extender-genre-input" data-artist="${escapeHtml(a.id)}" aria-label="Generi di ${escapeHtml(a.name)}" /></td></tr>`).join("");
    show($("extArtistsBlock"), p.artists_without_genres.length > 0);

    $("extMissing").innerHTML = p.missing.map((m) => `<li>${escapeHtml(m.artists.join(", "))} – ${escapeHtml(m.name)}</li>`).join("");
    show($("extMissingBlock"), p.missing.length > 0);

    refreshGenres();
    show($("extResults"), true);
  }

  // Tracks without genres stay disabled until one of their artists gets one.
  function refreshGenres() {
    const manual = manualGenres();
    $("extTracksBody").querySelectorAll("tr[data-i]").forEach((tr) => {
      const t = tracks[tr.dataset.i];
      const genres = t.genres.length ? t.genres : t.id_artists.flatMap((a) => manual[a] || []);
      const cb = tr.querySelector("input");
      if (!genres.length) cb.checked = false;
      else if (cb.disabled && !t.speech) cb.checked = true;
      cb.disabled = !genres.length;
      tr.classList.toggle("is-blocked", !genres.length);
      tr.querySelector("[data-genres]").textContent = genres.join(", ") || "nessun genere";
    });
    updateSelection();
  }

  const selectedRows = () => [...$("extTracksBody").querySelectorAll("tr[data-i]")].filter((tr) => tr.querySelector("input").checked);

  function updateSelection() {
    const n = selectedRows().length;
    $("extSelected").textContent = n;
    $("extTotal").textContent = tracks.length;
    $("extApply").disabled = busy || !jobId || !n;
  }

  $("extArtistsBody").addEventListener("change", refreshGenres);
  $("extTracksBody").addEventListener("change", updateSelection);
  document.querySelectorAll("[data-select]").forEach((btn) => btn.addEventListener("click", () => {
    $("extTracksBody").querySelectorAll("input:not(:disabled)").forEach((cb) => { cb.checked = btn.dataset.select === "all"; });
    updateSelection();
  }));

  $("extApply").addEventListener("click", () => guarded(async () => {
    const data = await api("apply", {
      job_id: jobId,
      track_ids: selectedRows().map((tr) => tracks[tr.dataset.i].id),
      genres: manualGenres(),
    });
    jobId = null;
    show($("extResults"), false);
    const n = data.batch.tracks;
    await refresh(data, n === 1 ? "Aggiunta 1 traccia: è già in uso in Discovery, Visualizer e Planner." : `Aggiunte ${n} tracce: sono già in uso in Discovery, Visualizer e Planner.`);
  }));

  // ---------- batches ----------
  // After a change the dataset reloads by itself; the button stays only if that fails.
  async function refresh(data, done) {
    renderBatches(data);
    if (data.needs_reload) {
      show($("extReload"), false);
      try {
        await runJob("reload", {});
        renderBatches(await api("batches"));
      } catch (e) {
        show($("extReload"), true);
        throw new Error(`modifica salvata, ma il dataset non si è ricaricato (${e.message}). Premi "Ricarica il dataset".`);
      }
    }
    setStatus(done, "ok");
  }

  function renderBatches(data) {
    const it = (n) => n.toLocaleString("it-IT", { useGrouping: "always" });
    $("extDatasetCount").textContent = it(data.dataset_tracks);
    show($("extReload"), data.needs_reload);
    show($("extClean"), !!data.clean);
    if (data.clean) $("extClean").textContent = `Dataset pulito: ${it(data.clean.tracks)} brani, aggiornato il ${new Date(data.clean.created_at).toLocaleString("it-IT", { dateStyle: "short", timeStyle: "short" })}.`;
    $("extBatches").innerHTML = data.batches.length ? `
      <div class="extender-table-wrap"><table class="extender-table">
        <thead><tr><th>Data</th><th>Nome</th><th>Tracce</th><th>Stato</th><th></th></tr></thead>
        <tbody>${data.batches.map((b) => `
          <tr class="${b.active ? "" : "is-blocked"}" data-batch="${escapeHtml(b.id)}" data-name="${escapeHtml(b.name || b.source)}" data-tracks="${b.tracks}">
            <td>${escapeHtml(b.created_at.replace("T", " "))}</td>
            <td>${escapeHtml(b.name || b.source)}</td>
            <td>${it(b.tracks)}</td>
            <td>${b.active ? "Attiva" : "Disattivata"}</td>
            <td><div class="extender-actions">
              ${data.clean ? '<button class="link extender-btn" type="button" data-do="merge">Unisci al dataset pulito</button>' : ""}
              <button class="link extender-btn" type="button" data-do="rename">Rinomina</button>
              <button class="link extender-btn" type="button" data-do="${b.active ? "off" : "on"}">${b.active ? "Disattiva" : "Riattiva"}</button>
              <button class="link extender-btn is-danger" type="button" data-do="delete">Elimina</button>
            </div></td>
          </tr>`).join("")}</tbody>
      </table></div>` : `<p class="extender-hint">${data.clean ? "Nessuna estensione in attesa: è già tutto nel dataset pulito." : "Ancora nessuna estensione."}</p>`;
  }

  $("extBatches").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-do]");
    if (!btn || busy) return;
    const { batch, name, tracks: count } = btn.closest("tr").dataset, action = btn.dataset.do;
    if (action === "rename") {
      const typed = prompt("Nuovo nome dell'estensione:", name);
      if (typed === null || !typed.trim() || typed.trim() === name) return;
      guarded(async () => { renderBatches(await api(`batches/${batch}`, { name: typed })); setStatus("Estensione rinominata.", "ok"); });
    } else if (action === "delete") {
      if (!confirm(`Eliminare per sempre "${name}" (${count} tracce)?\nNon si può annullare. Per toglierla solo per ora, usa "Disattiva".`)) return;
      guarded(async () => {
        await refresh(await api(`batches/${batch}/delete`, {}), "Estensione eliminata.");
      });
    } else if (action === "merge") {
      guarded(async () => {
        setStatus("Unisco l'estensione al dataset pulito…");
        await runJob(`batches/${batch}/merge`, {});
        renderBatches(await api("batches"));
        setStatus(`"${name}" è nel dataset pulito, già in uso in Discovery e Planner.`, "ok");
      });
    } else {
      guarded(async () => refresh(await api(`batches/${batch}`, { active: action === "on" }), action === "on" ? "Estensione riattivata." : "Estensione disattivata."));
    }
  });

  $("extReload").addEventListener("click", () => guarded(async () => {
    await runJob("reload", {});
    renderBatches(await api("batches"));
    setStatus("Dataset ricaricato: Discovery e Planner usano già i nuovi dati.", "ok");
  }));

  // ---------- init ----------
  updateSelection();
  api("batches").then(renderBatches).catch((e) => setStatus(`Errore: ${e.message}`, "error"));
  if (window.location.hash === "#spotify") document.querySelector('[data-source="spotify"]').click();
})();
