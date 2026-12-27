// app/static/js/covers.js
// Album covers from Spotify, asked only for the links that come into view.
// Until one arrives, or without network, the link shows a note.
window.SismaCovers = (() => {
  "use strict";
  const NOTE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M9 18V5l11-2v13"/><circle cx="6.5" cy="18" r="2.5"/><circle cx="17.5" cy="16" r="2.5"/></svg>';
  const known = new Map(); // track id -> image address
  const waiting = new Map(); // track id -> its links on the page
  let timer = 0;

  function show(link, url) {
    const img = document.createElement("img");
    img.alt = "";
    img.onload = () => link.replaceChildren(img); // otherwise the note stays
    img.src = url;
  }

  async function load() {
    timer = 0;
    const batch = new Map([...waiting].slice(0, 12));
    batch.forEach((_, id) => waiting.delete(id));
    if (waiting.size) timer = setTimeout(load, 50);
    const ids = [...batch.keys()].filter((id) => batch.get(id).some((a) => a.isConnected)); // the list may have changed meanwhile
    if (!ids.length) return;
    try {
      const found = await (await fetch(`/api/covers?ids=${ids.join(",")}`)).json();
      for (const [id, url] of Object.entries(found)) {
        known.set(id, url);
        batch.get(id)?.forEach((a) => show(a, url));
      }
    } catch { /* the note stays */ }
  }

  const seen = new IntersectionObserver((entries) => {
    for (const { isIntersecting, target } of entries) {
      if (!isIntersecting) continue;
      seen.unobserve(target);
      const id = target.dataset.cover;
      if (known.has(id)) { show(target, known.get(id)); continue; }
      waiting.set(id, [...(waiting.get(id) || []), target]);
    }
    if (waiting.size && !timer) timer = setTimeout(load, 60);
  }, { rootMargin: "200px" });

  const watch = (root) => root.querySelectorAll("[data-cover]").forEach((a) => seen.observe(a));

  // The title beside it is the same link: this one stays out of the tab order
  function link(id) {
    const a = document.createElement("a");
    a.className = "cover";
    a.dataset.cover = id;
    a.href = `https://open.spotify.com/track/${encodeURIComponent(id)}`;
    a.target = "_blank";
    a.rel = "noopener";
    a.title = "Apri su Spotify";
    a.tabIndex = -1;
    a.setAttribute("aria-hidden", "true");
    a.innerHTML = NOTE;
    return a;
  }
  return { watch, link };
})();
