// Copyright (C) 2026 Luca Palmieri
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of sif. See COPYING for the full license text.

// The version switcher of the documentation site, and the banner on the
// preview and on older releases. One copy at the site root serves every
// folder, so a release built before it existed gets it too: update_site.py
// adds it to each page. What it lists is versions.json, next to it.

(function () {
  "use strict";

  var script = document.currentScript;
  if (!script) return;
  var marker = "/_versions/switcher.js";
  var src = new URL(script.src, location.href);
  var at = src.pathname.lastIndexOf(marker);
  if (at < 0) return;
  var root = src.pathname.slice(0, at + 1); // "/sif/"

  var path = location.pathname;
  if (path.indexOf(root) !== 0) return;
  var rest = path.slice(root.length);
  var slash = rest.indexOf("/");
  if (slash < 0) return;
  var current = rest.slice(0, slash);
  var page = rest.slice(slash + 1); // the page within the folder

  function el(tag, attrs, text) {
    var e = document.createElement(tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text) e.textContent = text;
    return e;
  }

  function addStyle() {
    var css =
      "#sif-versions{position:relative;margin:0 auto 0 .75rem;" +
      "font-size:.8rem;line-height:1.4;font-weight:500}" +
      "#sif-versions.floating{position:fixed;right:1rem;bottom:1rem;z-index:1000;margin:0}" +
      "#sif-versions button{display:flex;align-items:center;gap:.4rem;cursor:pointer;" +
      "font:inherit;color:var(--sy-c-text,#334155);" +
      "background:var(--sy-c-background,#fff);" +
      "border:1px solid var(--sy-c-border,#d5dae2);border-radius:999px;" +
      "padding:.2rem .6rem .2rem .75rem;transition:border-color .15s,color .15s}" +
      "#sif-versions button:hover,#sif-versions button[aria-expanded=true]{" +
      "color:var(--accent-11,#8145b5);border-color:var(--accent-8,#be93e4)}" +
      "#sif-versions :focus-visible{outline:2px solid var(--accent-8,#be93e4);" +
      "outline-offset:2px}" +
      "#sif-versions svg{width:.75em;height:.75em;transition:transform .15s}" +
      "#sif-versions [aria-expanded=true] svg{transform:rotate(180deg)}" +
      "#sif-versions ul{position:absolute;left:0;top:calc(100% + .4rem);z-index:30;" +
      "min-width:11rem;margin:0;padding:.3rem;list-style:none;" +
      "background:var(--sy-c-background,#fff);" +
      "border:1px solid var(--sy-c-border,#d5dae2);border-radius:10px;" +
      "box-shadow:0 8px 28px rgb(0 0 0/.16)}" +
      "#sif-versions.floating ul{left:auto;right:0;top:auto;bottom:calc(100% + .4rem)}" +
      "#sif-versions ul[hidden]{display:none}" +
      "#sif-versions li{margin:0}" +
      "#sif-versions a{display:flex;justify-content:space-between;align-items:center;" +
      "gap:1rem;padding:.4rem .6rem;border-radius:7px;text-decoration:none;" +
      "color:var(--sy-c-text,#334155)}" +
      "#sif-versions a:hover{background:var(--accent-a3,#f7edfe)}" +
      "#sif-versions a[aria-current]{color:var(--accent-11,#8145b5);font-weight:650}" +
      "#sif-versions small{font-size:.68rem;font-weight:500;padding:.05rem .45rem;" +
      "border-radius:999px;background:var(--accent-a3,#f7edfe);" +
      "color:var(--accent-11,#8145b5)}" +
      "@media print{#sif-versions{display:none}}" +
      "#sif-banner{font:14px/1.5 system-ui,sans-serif;padding:.5rem 1rem;" +
      "text-align:center;background:#fff3cd;color:#664d03;" +
      "border-bottom:1px solid #e9d8a6}" +
      "#sif-banner a{color:inherit;font-weight:600}";
    document.head.appendChild(el("style", {}, css));
  }

  // The same page in another folder, or its front page where that page does
  // not exist there.
  function go(folder) {
    var same = root + folder + "/" + page;
    var front = root + folder + "/";
    fetch(same, { method: "HEAD" })
      .then(function (r) {
        location.href = (r.ok ? same : front) + location.hash;
      })
      .catch(function () { location.href = front; });
  }

  function banner(data) {
    var text = null;
    if (current === "preview") {
      text = "This is a preview of the next release, built from the main " +
        "branch; it may describe features not yet on PyPI. ";
    } else if (current !== data.latest) {
      text = "This is the documentation of an older release, " + current + ". ";
    }
    if (!text || data.latest === current) return;
    var b = el("div", { id: "sif-banner", role: "note" }, text);
    var a = el("a", { href: root + data.latest + "/" + page },
      "Go to the latest release (" + data.latest + ")");
    a.addEventListener("click", function (e) {
      e.preventDefault();
      go(data.latest);
    });
    if (data.latest !== "preview") b.appendChild(a);
    document.body.insertBefore(b, document.body.firstChild);
  }

  // A button in the header, beside the site's name, that opens the list; in
  // the corner of the window on a page with no such header.
  function switcher(data) {
    var box = el("div", { id: "sif-versions" });
    var button = el("button", {
      type: "button",
      "aria-label": "Documentation version: " + current,
      "aria-expanded": "false",
      "aria-controls": "sif-versions-list"
    });
    button.appendChild(el("span", {}, current));
    button.insertAdjacentHTML("beforeend",
      '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" ' +
      'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" ' +
      'aria-hidden="true"><path d="M3 6l5 5 5-5"/></svg>');
    var list = el("ul", { id: "sif-versions-list", hidden: "" });

    function show(open) {
      list.hidden = !open;
      button.setAttribute("aria-expanded", String(open));
    }

    var versions = data.versions.slice();
    if (!versions.some(function (v) { return v.name === current; }))
      versions.unshift({ name: current, label: current });
    versions.forEach(function (v) {
      // "v0.6 (latest)": the name, and the rest as a badge
      var parts = /^(.*?)(?: \((.*)\))?$/.exec(v.label);
      var a = el("a", { href: root + v.name + "/" + page }, parts[1]);
      if (parts[2]) a.appendChild(el("small", {}, parts[2]));
      if (v.name === current) a.setAttribute("aria-current", "true");
      a.addEventListener("click", function (e) {
        if (e.metaKey || e.ctrlKey || e.shiftKey) return;
        e.preventDefault();
        show(false);
        if (v.name !== current) go(v.name);
      });
      var li = el("li", {});
      li.appendChild(a);
      list.appendChild(li);
    });

    button.addEventListener("click", function () { show(list.hidden); });
    document.addEventListener("click", function (e) {
      if (!box.contains(e.target)) show(false);
    });
    box.addEventListener("focusout", function (e) {
      if (e.relatedTarget && !box.contains(e.relatedTarget)) show(false);
    });
    box.addEventListener("keydown", function (e) {
      if (e.key === "Escape") {
        show(false);
        button.focus();
      } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        show(true);
        var links = Array.prototype.slice.call(list.querySelectorAll("a"));
        var i = links.indexOf(document.activeElement);
        var step = e.key === "ArrowDown" ? 1 : -1;
        if (i < 0) i = step > 0 ? -1 : 0;
        links[(i + step + links.length) % links.length].focus();
      }
    });

    box.appendChild(button);
    box.appendChild(list);
    var brand = document.querySelector(".sy-head-brand");
    if (brand) {
      brand.insertAdjacentElement("afterend", box);
    } else {
      box.className = "floating";
      document.body.appendChild(box);
    }
  }

  function start() {
    fetch(root + "versions.json", { cache: "no-cache" })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (data) {
        if (!data || !data.versions) return;
        addStyle();
        banner(data);
        switcher(data);
      })
      .catch(function () {});
  }

  if (document.readyState === "loading")
    document.addEventListener("DOMContentLoaded", start);
  else start();
})();
