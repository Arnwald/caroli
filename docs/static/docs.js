// caroli documentation (as LinFIR's and Huygens's): theme menu, mobile sidebar, "On this page" highlight, search,
// image zoom, formulas (KaTeX, loaded only on pages that have some) and printing.
(function () {
  "use strict";
  var doc = document.documentElement;
  var body = document.body;
  var root = (body.dataset.root || "").replace(/\/?$/, "/");
  var $ = function (s, el) { return (el || document).querySelector(s); };
  var $$ = function (s, el) { return Array.prototype.slice.call((el || document).querySelectorAll(s)); };
  // What this script says, in the page's language: the templates write it on <body> (data-…,
  // from config.toml's translations); the English here only stands for a page without them.
  var say = function (key, fallback) { return body.dataset[key] || fallback; };

  // ---------- Theme: system (default), light or dark ----------
  var THEME_KEY = "caroli-docs-theme";
  var themeBtn = $(".theme-btn");
  var themeMenu = $(".theme-menu");

  // The pictures (the `shot` component): a <picture> whose dark <source> follows the system's
  // scheme; a theme chosen in the menu, or paper, takes its pictures whatever the system's.
  var SYSTEM_DARK = "(prefers-color-scheme: dark)";
  function pictures(theme) {
    var media = theme === "dark" ? "all" : theme === "light" ? "not all" : SYSTEM_DARK;
    $$("picture source[data-dark]").forEach(function (s) {
      if (s.media !== media) s.media = media;
    });
  }

  function applyTheme(choice) {
    doc.dataset.themeChoice = choice;
    if (choice === "auto") delete doc.dataset.theme; else doc.dataset.theme = choice;
    pictures(choice);
    $$("[data-theme-set]").forEach(function (b) {
      b.setAttribute("aria-checked", String(b.dataset.themeSet === choice));
    });
    try {
      if (choice === "auto") localStorage.removeItem(THEME_KEY); else localStorage.setItem(THEME_KEY, choice);
    } catch (e) { /* private mode: the choice lasts for this page only */ }
  }
  pictures(doc.dataset.themeChoice || "auto");

  function closeThemeMenu() {
    if (!themeMenu) return;
    themeMenu.hidden = true;
    themeBtn.setAttribute("aria-expanded", "false");
  }

  if (themeBtn && themeMenu) {
    $$("[data-theme-set]").forEach(function (b) {
      b.setAttribute("aria-checked", String(b.dataset.themeSet === (doc.dataset.themeChoice || "auto")));
      b.addEventListener("click", function () { applyTheme(b.dataset.themeSet); closeThemeMenu(); themeBtn.focus(); });
    });
    themeBtn.addEventListener("click", function (e) {
      e.stopPropagation();
      var open = themeMenu.hidden;
      themeMenu.hidden = !open;
      themeBtn.setAttribute("aria-expanded", String(open));
      if (open) $("[aria-checked=true]", themeMenu).focus();
    });
    document.addEventListener("click", function (e) { if (!e.target.closest(".theme")) closeThemeMenu(); });
  }

  // ---------- Sidebar as a drawer on small screens ----------
  var navBtn = $(".nav-btn");
  var scrim = $(".scrim");
  var sidebar = $("#sidebar");

  function setNav(open) {
    body.classList.toggle("nav-open", open);
    if (navBtn) navBtn.setAttribute("aria-expanded", String(open));
    if (scrim) scrim.hidden = !open;
  }
  if (navBtn) navBtn.addEventListener("click", function () { setNav(!body.classList.contains("nav-open")); });
  if (scrim) scrim.addEventListener("click", function () { setNav(false); });
  if (sidebar) {
    sidebar.addEventListener("click", function (e) { if (e.target.closest("a")) setNav(false); });
    // Keep the current page visible in a long sidebar
    var cur = $("[aria-current=page]", sidebar);
    if (cur) {
      var r = cur.getBoundingClientRect(), s = sidebar.getBoundingClientRect();
      if (r.bottom > s.bottom - 40) sidebar.scrollTop += r.top - s.top - s.height / 3;
    }
  }
  addEventListener("pageshow", function () { setNav(false); });

  // ---------- "On this page": highlight the section being read ----------
  var tocLinks = $$(".toc a, .toc-inline a");
  if (tocLinks.length) {
    var ids = [];
    tocLinks.forEach(function (a) {
      var id = decodeURIComponent(a.getAttribute("href").slice(1));
      if (ids.indexOf(id) < 0) ids.push(id);
    });
    // In page order (the fold-out list, h2 only, comes first in the DOM)
    var heads = ids.map(function (id) { return document.getElementById(id); }).filter(Boolean)
      .sort(function (a, b) { return a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1; });
    var toc = $(".toc");
    var current = null;
    var ticking = false;
    var update = function () {
      ticking = false;
      var line = parseFloat(getComputedStyle(doc).getPropertyValue("--header-h")) + 90;
      var found = null;
      for (var i = 0; i < heads.length; i++) {
        if (heads[i].getBoundingClientRect().top <= line) found = heads[i]; else break;
      }
      // At the very bottom, the last sections can never reach the line: take the last one.
      if (innerHeight + scrollY >= doc.scrollHeight - 4 && heads.length) found = heads[heads.length - 1];
      var id = found ? found.id : null;
      if (id === current) return;
      current = id;
      tocLinks.forEach(function (a) {
        var on = id !== null && a.getAttribute("href") === "#" + id;
        a.classList.toggle("is-current", on);
        if (on && toc && toc.contains(a) && toc.scrollHeight > toc.clientHeight) {
          var ar = a.getBoundingClientRect(), tr = toc.getBoundingClientRect();
          if (ar.top < tr.top + 40 || ar.bottom > tr.bottom - 40) toc.scrollTop += ar.top - tr.top - tr.height / 2;
        }
      });
    };
    addEventListener("scroll", function () { if (!ticking) { ticking = true; requestAnimationFrame(update); } }, { passive: true });
    addEventListener("resize", update);
    update();
    $$(".toc-inline a").forEach(function (a) { a.addEventListener("click", function () { $(".toc-inline").open = false; }); });
  }

  // ---------- Toolbar screenshots: magnifier under the pointer ----------
  // A tap fires mousemove too: the magnifier is for a mouse only (touch screens scroll the strip, see docs.css).
  $$(".toolbar-image-zoom").forEach(function (box) {
    var SCALE = 3;
    box.addEventListener("pointermove", function (e) {
      if (e.pointerType !== "mouse") return;
      var r = box.getBoundingClientRect();
      var origin = ((e.clientX - r.left) / r.width * 100) + "% " + ((e.clientY - r.top) / r.height * 100) + "%";
      $$("img", box).forEach(function (img) { img.style.transformOrigin = origin; img.style.transform = "scale(" + SCALE + ")"; });
    });
    box.addEventListener("pointerleave", function () {
      $$("img", box).forEach(function (img) { img.style.transform = ""; });
    });
  });

  // ---------- Click on a screenshot: view it as large as the window allows ----------
  var viewer = null;
  function closeViewer() { if (viewer) { viewer.remove(); viewer = null; } }
  document.addEventListener("click", function (e) {
    var img = e.target.closest(".shot img");
    if (!img || img.closest(".toolbar-image-zoom") || body.classList.contains("print-all")) return;
    viewer = document.createElement("div");
    viewer.className = "viewer";
    viewer.setAttribute("role", "dialog");
    viewer.setAttribute("aria-label", img.alt || say("image", "Image"));
    var big = document.createElement("img");
    big.src = img.currentSrc || img.src;
    big.alt = img.alt;
    viewer.appendChild(big);
    viewer.addEventListener("click", closeViewer);
    body.appendChild(viewer);
  });

  // ---------- Formulas ----------
  var mathDone = Promise.resolve();
  var content = $(".doc-body") ? $$(".doc-body") : [];
  if (content.some(function (el) { return /\\\(|\\\[|\$\$/.test(el.textContent); })) {
    mathDone = new Promise(function (resolve) {
      var css = document.createElement("link");
      css.rel = "stylesheet";
      css.href = root + "katex/katex.min.css";
      document.head.appendChild(css);
      var load = function (src, next) {
        var s = document.createElement("script");
        s.src = root + src;
        s.onload = next;
        s.onerror = resolve;
        document.head.appendChild(s);
      };
      load("katex/katex.min.js", function () {
        load("katex/auto-render.min.js", function () {
          content.forEach(function (el) {
            window.renderMathInElement(el, {
              delimiters: [
                { left: "$$", right: "$$", display: true },
                { left: "\\[", right: "\\]", display: true },
                { left: "\\(", right: "\\)", display: false }
              ],
              throwOnError: false
            });
          });
          resolve();
        });
      });
    });
  }

  // ---------- Printing ----------
  // <details> blocks are opened for printing, then closed again. Paper gets the light pictures
  // (loaded now: a lazy one below the fold would print blank), the screen its theme's again after.
  var reopened = [];
  addEventListener("beforeprint", function () {
    reopened = $$(".doc-body details:not([open])");
    reopened.forEach(function (d) { d.open = true; });
    pictures("light");
    $$(".shot img").forEach(function (img) { img.loading = "eager"; });
  });
  addEventListener("afterprint", function () {
    reopened.forEach(function (d) { d.open = false; });
    reopened = [];
    pictures(doc.dataset.themeChoice || "auto");
  });

  if (body.classList.contains("print-all")) {
    // Load every light picture now (lazy images below the fold would print blank), then print.
    pictures("light");
    var imgs = $$(".doc-body img");
    var loaded = imgs.map(function (img) {
      img.loading = "eager";
      return img.complete ? Promise.resolve() : new Promise(function (ok) { img.onload = img.onerror = ok; });
    });
    var timeout = new Promise(function (ok) { setTimeout(ok, 15000); });
    Promise.race([Promise.all(loaded.concat([mathDone])), timeout]).then(function () {
      setTimeout(function () { window.print(); }, 200);
    });
    return;
  }

  // ---------- Search ----------
  // The index is built in the browser from the print page (the whole documentation on one page):
  // one entry per heading, so a result opens the page at the right section. Each language has its
  // own print page, which the header's print button links to: the search reads the pages of the
  // language being read.
  var input = $("#search");
  var results = $("#search-results");
  var searchBtn = $(".search-btn");
  if (!input || !results) return;

  var index = null;
  var loading = null;
  var selected = -1;
  var printUrl = $(".print-btn") ? $(".print-btn").getAttribute("href") : root + "print/";

  function fold(s) {
    return s.toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "");
  }

  function loadIndex() {
    if (loading) return loading;
    loading = fetch(printUrl).then(function (r) { return r.text(); }).then(function (html) {
      var dom = new DOMParser().parseFromString(html, "text/html");
      // textContent glues block elements together ("item</li><li>Next" -> "itemNext"): add spaces.
      $$("p, li, td, th, dt, dd, br, pre, blockquote, summary", dom).forEach(function (el) { el.append(" "); });
      var entries = [];
      $$("article.print-page", dom).forEach(function (art) {
        var url = art.dataset.url, page = art.dataset.title, part = art.dataset.part || "";
        var cur = { url: url, page: page, part: part, head: "", id: "", text: [] };
        var push = function () {
          var text = cur.text.join(" ").replace(/\s+/g, " ").trim();
          if (text || cur.head) entries.push({ url: cur.url, page: cur.page, part: cur.part, head: cur.head, id: cur.id, text: text, ftext: fold(text), fhead: fold(cur.head), fpage: fold(cur.page) });
        };
        var walk = function (node) {
          Array.prototype.forEach.call(node.children, function (el) {
            if (/^H[2-4]$/.test(el.tagName) && el.id) {
              push();
              cur = { url: url, page: page, part: part, head: el.textContent.trim(), id: el.id, text: [] };
            } else if (el.tagName === "DIV" && !el.className.match(/shot/)) {
              walk(el);
            } else if (!/^(IMG|SCRIPT|STYLE)$/.test(el.tagName)) {
              cur.text.push(el.textContent);
            }
          });
        };
        var bodyEl = $(".doc-body", art);
        if (bodyEl) walk(bodyEl);
        push();
      });
      index = entries;
      return entries;
    });
    return loading;
  }

  function escapeHtml(s) {
    return s.replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; });
  }

  // Highlight the query terms in `s` (positions found on the folded copy, same length for Latin text).
  function mark(s, terms) {
    var f = fold(s);
    if (f.length !== s.length) return escapeHtml(s);
    var ranges = [];
    terms.forEach(function (t) {
      var i = 0;
      while ((i = f.indexOf(t, i)) >= 0) { ranges.push([i, i + t.length]); i += t.length; }
    });
    ranges.sort(function (a, b) { return a[0] - b[0]; });
    var out = "", pos = 0;
    ranges.forEach(function (r) {
      if (r[0] < pos) return;
      out += escapeHtml(s.slice(pos, r[0])) + "<mark>" + escapeHtml(s.slice(r[0], r[1])) + "</mark>";
      pos = r[1];
    });
    return out + escapeHtml(s.slice(pos));
  }

  function snippet(e, terms) {
    var at = -1;
    for (var i = 0; i < terms.length && at < 0; i++) at = e.ftext.indexOf(terms[i]);
    if (at < 0) return e.text.slice(0, 150) + (e.text.length > 150 ? "…" : "");
    var start = Math.max(0, at - 60);
    var end = Math.min(e.text.length, at + 110);
    if (start > 0) { var sp = e.text.indexOf(" ", start); if (sp > 0 && sp < at) start = sp + 1; }
    return (start > 0 ? "…" : "") + e.text.slice(start, end) + (end < e.text.length ? "…" : "");
  }

  function wordStart(hay, t) {
    var i = hay.indexOf(t);
    while (i >= 0) {
      if (i === 0 || /[^a-z0-9]/.test(hay[i - 1])) return true;
      i = hay.indexOf(t, i + 1);
    }
    return false;
  }

  function search(q) {
    var terms = fold(q).split(/\s+/).filter(Boolean);
    if (!terms.length) return [];
    var hits = [];
    index.forEach(function (e) {
      var score = 0;
      for (var i = 0; i < terms.length; i++) {
        var t = terms[i];
        var inHead = e.fhead.indexOf(t) >= 0, inPage = e.fpage.indexOf(t) >= 0, inText = e.ftext.indexOf(t) >= 0;
        if (!inHead && !inPage && !inText) return; // every term must match
        if (inHead) score += wordStart(e.fhead, t) ? 12 : 6;
        if (inPage) score += wordStart(e.fpage, t) ? 6 : 3;
        if (inText) {
          score += wordStart(e.ftext, t) ? 2 : 1;
          score += Math.min(4, e.ftext.split(t).length - 1) * 0.5;
        }
      }
      if (e.fhead === terms.join(" ") || e.fpage === terms.join(" ")) score += 20;
      hits.push({ e: e, score: score });
    });
    hits.sort(function (a, b) { return b.score - a.score; });
    return hits.slice(0, 30);
  }

  function render() {
    var q = input.value.trim();
    selected = -1;
    if (!q) { hideResults(); return; }
    var hits = search(q);
    var terms = fold(q).split(/\s+/).filter(Boolean);
    if (!hits.length) {
      // The query is put in after the sentence is escaped, as text, never as HTML.
      results.innerHTML = "<p>" + escapeHtml(say("searchNone", "No results for “$query”.")).split("$query").join(escapeHtml(q)) + "</p>";
    } else {
      results.innerHTML = "<ul>" + hits.map(function (h, i) {
        var e = h.e;
        var href = e.url + (e.id ? "#" + e.id : "");
        var where = (e.part ? escapeHtml(e.part) + " › " : "") + escapeHtml(e.page);
        var title = e.head ? mark(e.head, terms) : mark(e.page, terms);
        return '<li><a href="' + escapeHtml(href) + '" id="sr-' + i + '" role="option">' +
          (e.head ? '<span class="sr-page">' + where + "</span>" : (e.part ? '<span class="sr-page">' + escapeHtml(e.part) + "</span>" : "")) +
          '<span class="sr-title">' + title + "</span>" +
          '<span class="sr-text">' + mark(snippet(e, terms), terms) + "</span></a></li>";
      }).join("") + "</ul>";
      results.querySelector("ul").setAttribute("role", "listbox");
    }
    results.hidden = false;
    input.setAttribute("aria-expanded", "true");
  }

  function hideResults() {
    results.hidden = true;
    results.innerHTML = "";
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
  }

  function run() {
    if (index) { render(); return; }
    if (!input.value.trim()) return;
    results.innerHTML = "<p>" + escapeHtml(say("searchLoading", "Loading…")) + "</p>";
    results.hidden = false;
    loadIndex().then(render, function () {
      results.innerHTML = "<p>" + escapeHtml(say("searchUnavailable", "Search is not available right now.")) + "</p>";
      loading = null;
    });
  }

  function select(n) {
    var items = $$("a", results);
    if (!items.length) return;
    selected = (n + items.length) % items.length;
    items.forEach(function (a, i) { a.setAttribute("aria-selected", String(i === selected)); });
    items[selected].scrollIntoView({ block: "nearest" });
    input.setAttribute("aria-activedescendant", items[selected].id);
  }

  function openSearch() {
    body.classList.add("search-open");
    input.focus();
    input.select();
    loadIndex();
  }
  function closeSearch() {
    hideResults();
    body.classList.remove("search-open");
    input.blur();
  }

  input.addEventListener("focus", function () { loadIndex(); if (input.value.trim()) run(); });
  input.addEventListener("input", run);
  input.addEventListener("keydown", function (e) {
    if (e.key === "ArrowDown") { e.preventDefault(); select(selected + 1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); select(selected - 1); }
    else if (e.key === "Enter") {
      var items = $$("a", results);
      var a = items[selected >= 0 ? selected : 0];
      if (a) { e.preventDefault(); a.click(); }
    } else if (e.key === "Escape") { e.preventDefault(); closeSearch(); }
  });
  results.addEventListener("click", function (e) { if (e.target.closest("a")) { closeSearch(); input.value = ""; } });
  if (searchBtn) searchBtn.addEventListener("click", function (e) {
    e.stopPropagation();
    if (body.classList.contains("search-open")) closeSearch(); else openSearch();
  });
  document.addEventListener("click", function (e) {
    if (!e.target.closest(".search") && !e.target.closest(".search-btn")) {
      hideResults();
      body.classList.remove("search-open");
    }
  });

  // Keyboard: "/" or "s" opens the search, Escape closes menus, the image viewer and the drawer.
  document.addEventListener("keydown", function (e) {
    var typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName) || document.activeElement.isContentEditable;
    if (!typing && !e.ctrlKey && !e.metaKey && !e.altKey && (e.key === "/" || e.key === "s" || e.key === "S")) {
      e.preventDefault();
      openSearch();
    } else if (e.key === "Escape") {
      closeViewer();
      closeThemeMenu();
      setNav(false);
    }
  });
})();
