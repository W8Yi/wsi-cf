(() => {
  "use strict";
  const $ = (selector) => document.querySelector(selector);
  const config = window.SCALE_CONFIG || {};
  const data = window.SCALE_SHOWCASE;
  const svgNS = "http://www.w3.org/2000/svg";

  // Keep configuration text as text, and restrict configured links to HTTP(S).
  function safeUrl(value) {
    try {
      const url = new URL(value);
      return ["https:", "http:"].includes(url.protocol) ? url.href : null;
    } catch { return null; }
  }
  const repoUrl = safeUrl(config.repositoryUrl);
  if (repoUrl) document.querySelectorAll("[data-repo-link]").forEach((a) => { a.href = repoUrl; });
  if (safeUrl(config.paperUrl)) {
    $("#paper-link").href = safeUrl(config.paperUrl);
    $("#paper-link").hidden = false;
  }
  if (config.authors?.length) {
    config.authors.forEach((author, i) => {
      if (i) $("#authors").append(document.createTextNode(" · "));
      const node = document.createElement(safeUrl(author.url) ? "a" : "span");
      node.textContent = author.name;
      if (node.tagName === "A") node.href = safeUrl(author.url);
      $("#authors").append(node);
    });
    $("#authors").hidden = false;
    const affiliations = [...new Set(config.authors.map((a) => a.affiliation).filter(Boolean))];
    if (affiliations.length) {
      $("#affiliations").textContent = affiliations.join(" · ");
      $("#affiliations").hidden = false;
    }
  }
  if (config.citation) $("#citation-text").textContent = config.citation;

  const menuButton = $(".menu-toggle");
  const nav = $("#primary-nav");
  function closeMenu() {
    nav.classList.remove("open");
    menuButton.setAttribute("aria-expanded", "false");
    menuButton.setAttribute("aria-label", "Open navigation");
  }
  menuButton.addEventListener("click", () => {
    const open = menuButton.getAttribute("aria-expanded") !== "true";
    nav.classList.toggle("open", open);
    menuButton.setAttribute("aria-expanded", String(open));
    menuButton.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
  });
  nav.querySelectorAll("a").forEach((a) => a.addEventListener("click", closeMenu));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && menuButton.getAttribute("aria-expanded") === "true") {
      closeMenu(); menuButton.focus();
    }
  });
  document.addEventListener("click", (e) => { if (!$(".site-header").contains(e.target)) closeMenu(); });
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          nav.querySelectorAll('a[href^="#"]').forEach((a) => {
            if (a.hash === `#${entry.target.id}`) a.setAttribute("aria-current", "location");
            else a.removeAttribute("aria-current");
          });
        }
      });
    }, { rootMargin: "-15% 0px -55% 0px" });
    document.querySelectorAll("main section[id]").forEach((section) => observer.observe(section));
  }

  $("#hero-range").addEventListener("input", (e) => {
    $(".hero-tissue").style.setProperty("--hero-split", `${e.target.value}%`);
    e.target.setAttribute("aria-valuetext", `${e.target.value}% original image revealed`);
  });
  const range = $("#comparison-range");
  function updateSplit() {
    $("#comparison").style.setProperty("--split", `${range.value}%`);
    range.setAttribute("aria-valuetext", `${range.value}% original image revealed`);
  }
  range.addEventListener("input", updateSplit);
  $("#reset-comparison").addEventListener("click", () => {
    range.value = "50"; updateSplit();
    $("#show-selection").checked = false;
    $("#selection-overlay").hidden = true;
  });
  $("#show-selection").addEventListener("change", (e) => { $("#selection-overlay").hidden = !e.target.checked; });
  updateSplit();

  if (data) {
    let activeCase = "hpv";
    function setCase(name) {
      const item = data.cases[name];
      if (!item) return;
      activeCase = name;
      document.querySelectorAll("[data-case]").forEach((button) => {
        button.classList.toggle("active", button.dataset.case === name);
        button.setAttribute("aria-pressed", String(button.dataset.case === name));
      });
      $("#compare-before").src = item.source;
      $("#compare-after").src = item.counterfactual;
      $("#compare-before").alt = item.sourceAlt;
      $("#compare-after").alt = item.counterfactualAlt;
      $("#case-title").textContent = item.title;
      $("#case-description").textContent = item.description;
      $("#selection-fact").textContent = `${item.selectedCells.length} of 64`;
      $("#intervention-fact").textContent = item.direction;
      $("#case-caveat").textContent = item.caveat;
      $("#case-source").href = item.provenanceUrl;
      $("#case-metrics").hidden = !item.scores;
      if (item.scores) {
        [["original", item.scores.sourceHpvPositive], ["edited", item.scores.counterfactualHpvPositive]].forEach(([label, probability]) => {
          $(`#${label}-score`).replaceChildren(document.createTextNode((probability * 100).toFixed(1)), Object.assign(document.createElement("span"), { textContent: "%" }));
          $(`#${label}-bar`).style.width = `${probability * 100}%`;
        });
      }
      const overlay = $("#selection-overlay");
      overlay.replaceChildren();
      const selected = new Set(item.selectedCells.map(([x, y]) => `${x},${y}`));
      for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) {
        const cell = document.createElement("span");
        cell.className = `selection-cell${selected.has(`${x},${y}`) ? " selected" : ""}`;
        overlay.append(cell);
      }
      range.value = "50"; updateSplit();
      $("#case-announcement").textContent = `${item.title}. ${item.scores ? "Regional classifier scores shown." : "Qualitative example; classifier scores are not reported for this view."}`;
    }
    document.querySelectorAll("[data-case]").forEach((button) => button.addEventListener("click", () => setCase(button.dataset.case)));
    setCase(activeCase);

    const stages = data.stages;
    let stage = 0;
    let timer = null;
    const pointNodes = [];
    const positions = stages.map((s, i) => [22 + i * (378 / (stages.length - 1)), 118 - s.probHpvPositive * 100]);
    $("#trajectory-line").setAttribute("points", positions.map((p) => p.join(",")).join(" "));
    positions.forEach(([cx, cy], i) => {
      const dot = document.createElementNS(svgNS, "circle");
      dot.setAttribute("cx", cx); dot.setAttribute("cy", cy); dot.setAttribute("r", "4");
      dot.setAttribute("class", "trajectory-dot");
      const title = document.createElementNS(svgNS, "title");
      title.textContent = `Step ${i}: ${(stages[i].probHpvPositive * 100).toFixed(1)}% HPV-positive probability`;
      dot.append(title); $("#trajectory-points").append(dot); pointNodes.push(dot);
    });
    function setStage(index) {
      stage = Math.max(0, Math.min(stages.length - 1, index));
      $("#stage-image").src = stages[stage].image;
      $("#stage-image").alt = stage === 0 ? "Original HNSCC region before progressive generation" : `Saved tissue canvas after ${stage} progressive generation ${stage === 1 ? "window" : "windows"}`;
      $("#stage-range").value = stage;
      $("#stage-output").value = `${stage} / 7`;
      $("#stage-count").textContent = `${stage === 0 ? "Source" : "Window " + stage} · ${stage} / 7`;
      $("#stage-score").replaceChildren(document.createTextNode((stages[stage].probHpvPositive * 100).toFixed(1)), Object.assign(document.createElement("span"), { textContent: "%" }));
      pointNodes.forEach((dot, i) => {
        dot.classList.toggle("active", i === stage);
        dot.setAttribute("r", i === stage ? "6" : "4");
      });
    }
    function stopPlayback() {
      if (timer) clearInterval(timer);
      timer = null;
      $("#play-stages").setAttribute("aria-pressed", "false");
      $("#play-label").textContent = "Play steps";
      $("#play-icon").setAttribute("d", "m7 4 9 6-9 6Z");
    }
    $("#stage-range").addEventListener("input", (e) => { stopPlayback(); setStage(Number(e.target.value)); });
    $("#play-stages").addEventListener("click", () => {
      if (timer) { stopPlayback(); return; }
      if (stage === stages.length - 1) setStage(0);
      // Preload only after a visitor explicitly starts the sequence.
      stages.forEach((s) => { const img = new Image(); img.src = s.image; });
      $("#play-stages").setAttribute("aria-pressed", "true");
      $("#play-label").textContent = "Pause";
      $("#play-icon").setAttribute("d", "M5 4h4v12H5Zm7 0h4v12h-4Z");
      timer = setInterval(() => {
        setStage(stage + 1);
        if (stage === stages.length - 1) stopPlayback();
      }, 1400);
    });
    document.addEventListener("visibilitychange", () => { if (document.hidden) stopPlayback(); });
    setStage(0);
  }

  $("#concept-toggle").addEventListener("change", (e) => {
    $("#slide-context-image").src = e.target.checked ? "./assets/concept-overlay.webp" : "./assets/whole-slide.webp";
    $("#slide-context-image").alt = e.target.checked ? "Saved spatial map of SAE concepts over a lung cancer whole-slide thumbnail" : "H&E whole-slide thumbnail from a saved lung cancer concept visualization";
  });
  $("#copy-citation").addEventListener("click", async () => {
    try {
      if (!navigator.clipboard?.writeText) throw new Error("Clipboard unavailable");
      await navigator.clipboard.writeText($("#citation-text").textContent);
      $("#copy-citation").textContent = "Citation copied";
      $("#copy-status").textContent = "Repository citation copied to clipboard.";
      setTimeout(() => { $("#copy-citation").textContent = "Copy repository citation"; }, 2500);
    } catch {
      $(".citation-details").open = true;
      const selection = window.getSelection();
      const citationRange = document.createRange();
      citationRange.selectNodeContents($("#citation-text"));
      selection.removeAllRanges(); selection.addRange(citationRange);
      $("#copy-status").textContent = "Citation selected. Press Control+C or Command+C to copy.";
      $("#copy-citation").textContent = "Citation selected — copy below";
    }
  });
})();
