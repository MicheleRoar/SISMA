// app/static/js/favorites.js
// The stars of the favourite tracks, the same on every page. Any button with
// data-star="<track id>" works by itself; data-star-mark elements only show the star.
window.SismaStars = (() => {
  "use strict";
  const PATH = "M12 3.2l2.7 5.6 6.1.8-4.5 4.3 1.1 6.1L12 17.1 6.6 20l1.1-6.1L3.2 9.6l6.1-.8z";
  let ids = new Set();

  function paint(root = document) {
    for (const b of root.querySelectorAll("[data-star]")) {
      const on = ids.has(b.dataset.star), label = `${on ? "Togli dai" : "Aggiungi ai"} preferiti`;
      if (!b.querySelector("svg")) b.insertAdjacentHTML("afterbegin", `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${PATH}"/></svg>`);
      b.setAttribute("aria-pressed", String(on));
      b.title = label;
      if (!b.dataset.starText) b.setAttribute("aria-label", b.dataset.starName ? `${label}: ${b.dataset.starName}` : label);
    }
    for (const m of root.querySelectorAll("[data-star-mark]")) {
      const on = ids.has(m.dataset.starMark);
      m.hidden = !on;
      if (on && !m.firstChild) m.innerHTML = `<svg viewBox="0 0 24 24" role="img" aria-label="Preferito"><path d="${PATH}"/></svg>`;
    }
  }

  function button(id, name) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "star";
    b.dataset.star = id;
    b.dataset.starName = name;
    return b;
  }

  async function load() {
    const r = await fetch("/api/favorites");
    if (r.ok) ids = new Set((await r.json()).ids);
    paint();
  }

  document.addEventListener("click", async (e) => {
    const b = e.target.closest("[data-star]");
    if (!b?.dataset.star) return;
    const id = b.dataset.star, on = !ids.has(id);
    on ? ids.add(id) : ids.delete(id);
    paint();
    try {
      const r = await fetch("/api/favorites", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ track_id: id, starred: on }) });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      document.dispatchEvent(new CustomEvent("sisma:stars", { detail: id }));
    } catch (error) {
      console.error(error);
      on ? ids.delete(id) : ids.add(id);
      paint();
      alert("Non riesco a salvare il preferito: controlla che SISMA sia acceso.");
    }
  });
  // Another page may have changed them
  document.addEventListener("visibilitychange", () => { if (!document.hidden) load().catch(console.error); });
  load().catch(console.error);
  return { paint, button };
})();
