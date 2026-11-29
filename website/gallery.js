(() => {
  "use strict";
  const collection = window.SCALE_GALLERY;
  const grid = document.querySelector("#gallery-grid");
  if (!collection || !grid) return;
  const $ = (selector) => document.querySelector(selector);
  const reviewMode = document.body.dataset.review === "true";
  const storageKey = "scale-gallery-review-v1";
  let reviews = {};
  let storageAvailable = true;
  try { reviews = JSON.parse(localStorage.getItem(storageKey) || "{}"); }
  catch { storageAvailable = false; }
  if (!reviews || Array.isArray(reviews) || typeof reviews !== "object") reviews = {};
  let filtered = [];
  let limit = 12;
  let current = null;
  let opener = null;
  const dialog = $("#gallery-dialog");
  const taskLabels = { BRCA: "BRCA · Breast", COAD: "COAD · Colorectal", HNSCC: "HNSCC · HPV status", KIRC: "KIRC · Kidney", LUAD: "LUAD · Lung", LUNG: "Lung subtype", PRAD: "PRAD · Prostate" };
  function element(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = text;
    return el;
  }
  function saveReview() {
    if (!current) return;
    const existing = reviews[current.id] || {};
    reviews[current.id] = { ...existing, note: $("#review-note").value, updatedAt: new Date().toISOString() };
    try { localStorage.setItem(storageKey, JSON.stringify(reviews)); }
    catch { storageAvailable = false; }
    if ($("#review-storage-note") && !storageAvailable) $("#review-storage-note").textContent = "Browser storage is unavailable. Export your choices before closing this tab.";
    updateReviewCount();
  }
  function updateReviewCount() {
    if (!$("#review-summary")) return;
    const valid = collection.examples.map((item) => reviews[item.id] || {});
    const count = (vote) => valid.filter((item) => item.vote === vote).length;
    $("#review-summary").textContent = `${count("keep")} keep · ${count("maybe")} maybe · ${count("skip")} skip`;
  }
  const tasks = [...new Set(collection.examples.map((item) => item.task))].sort();
  tasks.forEach((task) => {
    const option = element("option", "", taskLabels[task] || task);
    option.value = task;
    $("#gallery-task").append(option);
  });
  function render() {
    const task = $("#gallery-task").value;
    const scope = $("#gallery-scope").value;
    const voteFilter = $("#review-filter")?.value || "all";
    filtered = collection.examples.filter((item) => (task === "all" || item.task === task) && (scope === "all" || item.scope === scope) && (voteFilter === "all" || (voteFilter === "unreviewed" ? !reviews[item.id]?.vote : reviews[item.id]?.vote === voteFilter)));
    grid.replaceChildren();
    filtered.slice(0, limit).forEach((item) => {
      const card = element("button", "gallery-card");
      card.type = "button";
      card.dataset.exampleId = item.id;
      card.setAttribute("aria-label", `Inspect ${item.id}: ${item.task}, ${item.title}`);
      const picture = element("div", "gallery-card-picture");
      const image = element("img");
      image.src = item.thumbnail; image.alt = `${item.task}: original tissue on the left, saved counterfactual on the right`;
      image.loading = "lazy"; image.width = 640; image.height = 320;
      picture.append(image);
      const content = element("div", "gallery-card-content");
      const meta = element("div", "gallery-card-meta");
      meta.append(element("span", "", item.task), element("span", "", item.scope === "whole-slide" ? "Whole-slide preview" : "Edited region"));
      content.append(meta, element("h3", "", item.title), element("p", "gallery-card-slide", item.displaySlide));
      const evidence = item.score ? `${item.score.scope} · ${item.score.label}: ${(item.score.source * 100).toFixed(1)}% → ${(item.score.edited * 100).toFixed(1)}%` : "Qualitative example · inspect morphology";
      content.append(element("p", "gallery-card-score", evidence));
      const footer = element("div", "gallery-card-footer");
      footer.append(element("span", "", item.id), element("span", "", reviewMode && reviews[item.id]?.vote ? `Your choice: ${reviews[item.id].vote}` : "Inspect pair"));
      content.append(footer); card.append(picture, content);
      card.addEventListener("click", () => { opener = card; openExample(item); });
      grid.append(card);
    });
    $("#gallery-count").textContent = `${filtered.length} ${filtered.length === 1 ? "example" : "examples"}${filtered.length > limit ? ` · showing ${Math.min(limit, filtered.length)}` : ""}`;
    $("#gallery-more").hidden = filtered.length <= limit;
    if (!filtered.length) grid.append(element("p", "gallery-empty", "No examples match these filters."));
    updateReviewCount();
  }
  ["#gallery-task", "#gallery-scope", "#review-filter"].forEach((selector) => $(selector)?.addEventListener("change", () => { limit = 12; render(); }));
  $("#gallery-more").addEventListener("click", () => { limit += 12; render(); });
  function openExample(item) {
    current = item;
    $("#gallery-dialog-meta").textContent = `${item.task} · ${item.scope === "whole-slide" ? "Whole-slide image" : "Region image"}`;
    $("#gallery-dialog-title").textContent = item.title;
    $("#gallery-dialog-id").textContent = `${item.id} · ${item.displaySlide}`;
    $("#gallery-dialog-description").textContent = item.description;
    $("#gallery-before").src = item.original;
    $("#gallery-before").alt = `Original ${item.task} tissue for ${item.id}`;
    $("#gallery-after").src = item.counterfactual;
    $("#gallery-after").alt = `Saved ${item.task} counterfactual for ${item.id}`;
    $("#gallery-comparison").style.aspectRatio = `${item.dimensions[0]} / ${item.dimensions[1]}`;
    $("#gallery-source-link").href = item.original;
    $("#gallery-edited-link").href = item.counterfactual;
    $("#gallery-range").value = "50";
    updateSplit();
    $("#gallery-dialog-score").replaceChildren();
    $("#gallery-dialog-score").hidden = !item.score;
    if (item.score) {
      $("#gallery-dialog-score").append(element("p", "", `${item.score.scope} · ${item.score.label}`), element("strong", "", `${(item.score.source * 100).toFixed(2)}% → ${(item.score.edited * 100).toFixed(2)}%`), element("p", "", item.score.note));
    }
    const facts = [["Image scope", item.scope === "whole-slide" ? "Saved whole-slide preview" : "Saved edited region"], ["Saved source image", `${item.dimensions[0].toLocaleString()} × ${item.dimensions[1].toLocaleString()} px`], ["Selected cells", String(item.selectedCellCount)], ["Classifier evidence", item.score ? item.score.scope : "Not attached to this view"]];
    if (item.scope === "whole-slide") facts.push(["Whole-slide canvas", `${item.fullCanvasDimensions[0].toLocaleString()} × ${item.fullCanvasDimensions[1].toLocaleString()} px`]);
    if (item.budget) facts.push(["Recorded budget", item.budget]);
    $("#gallery-dialog-facts").replaceChildren();
    facts.forEach(([key, value]) => { const row = element("div"); row.append(element("dt", "", key), element("dd", "", value)); $("#gallery-dialog-facts").append(row); });
    $("#gallery-dialog-evidence").textContent = item.evidenceNote;
    const position = filtered.findIndex((candidate) => candidate.id === item.id);
    $("#gallery-position").textContent = `${position + 1} / ${filtered.length}`;
    $("#gallery-previous").disabled = position <= 0;
    $("#gallery-next").disabled = position >= filtered.length - 1;
    $("#gallery-votes").hidden = !reviewMode;
    $("#review-note").value = reviews[item.id]?.note || "";
    updateVoteButtons();
    if (!dialog.open) dialog.showModal();
  }
  function updateSplit() {
    const value = $("#gallery-range").value;
    $("#gallery-comparison").style.setProperty("--split", `${value}%`);
    $("#gallery-range").setAttribute("aria-valuetext", `${value}% original image revealed`);
  }
  $("#gallery-range").addEventListener("input", updateSplit);
  $("#gallery-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (event) => { if (event.target === dialog) { const bounds = dialog.getBoundingClientRect(); if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close(); } });
  dialog.addEventListener("close", () => {
    const openerId = opener?.dataset.exampleId;
    if (reviewMode) render();
    const restored = openerId ? document.querySelector(`[data-example-id="${CSS.escape(openerId)}"]`) : null;
    (restored || $("#gallery-task")).focus();
  });
  function move(offset) {
    const index = filtered.findIndex((candidate) => candidate.id === current.id);
    if (filtered[index + offset]) openExample(filtered[index + offset]);
  }
  $("#gallery-previous").addEventListener("click", () => move(-1));
  $("#gallery-next").addEventListener("click", () => move(1));
  function updateVoteButtons() {
    document.querySelectorAll("[data-vote]").forEach((button) => button.setAttribute("aria-pressed", String(reviews[current?.id]?.vote === button.dataset.vote)));
  }
  document.querySelectorAll("[data-vote]").forEach((button) => button.addEventListener("click", () => {
    if (!current) return;
    const vote = button.dataset.vote;
    reviews[current.id] = { ...reviews[current.id], vote: reviews[current.id]?.vote === vote ? "" : vote };
    saveReview(); updateVoteButtons();
  }));
  $("#review-note").addEventListener("input", saveReview);
  $("#export-review")?.addEventListener("click", () => {
    const output = { collection: collection.version, exportedAt: new Date().toISOString(), examples: collection.examples.filter((item) => reviews[item.id]?.vote || reviews[item.id]?.note).map((item) => ({ id: item.id, task: item.task, direction: item.direction, scope: item.scope, slide: item.slide, ...reviews[item.id] })) };
    const url = URL.createObjectURL(new Blob([JSON.stringify(output, null, 2)], { type: "application/json" }));
    const link = element("a"); link.href = url; link.download = "scale-example-review.json"; document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  render();
})();
