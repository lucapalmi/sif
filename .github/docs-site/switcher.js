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
      "#sif-versions{position:fixed;right:1rem;bottom:1rem;z-index:1000;" +
      "font:13px/1.4 system-ui,sans-serif;background:rgba(40,44,52,.92);" +
      "color:#fff;border-radius:6px;padding:.35rem .6rem;" +
      "box-shadow:0 2px 8px rgba(0,0,0,.25)}" +
      "#sif-versions select{margin-left:.4rem;font:inherit;border-radius:4px;" +
      "border:0;padding:.1rem .3rem}" +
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

  function switcher(data) {
    var box = el("div", { id: "sif-versions" }, "Version");
    var select = el("select", { "aria-label": "Documentation version" });
    var listed = false;
    data.versions.forEach(function (v) {
      var o = el("option", { value: v.name }, v.label);
      if (v.name === current) {
        o.selected = true;
        listed = true;
      }
      select.appendChild(o);
    });
    if (!listed) {
      var o = el("option", { value: current }, current);
      o.selected = true;
      select.insertBefore(o, select.firstChild);
    }
    select.addEventListener("change", function () { go(select.value); });
    box.appendChild(select);
    document.body.appendChild(box);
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
