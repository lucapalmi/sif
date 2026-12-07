// A footnote opens in a small box next to its marker: hover or focus shows it,
// a click keeps it open. Without scripts the markers stay ordinary links to the
// foot of the page.
(function () {
  "use strict";

  var box = null;
  var owner = null;
  var pinned = false;
  var timer = null;

  function close() {
    clearTimeout(timer);
    if (box) box.remove();
    box = owner = null;
    pinned = false;
  }

  // Delayed, so the pointer can travel from the marker into the box.
  function closeSoon() {
    clearTimeout(timer);
    if (!pinned) timer = setTimeout(close, 250);
  }

  function open(marker) {
    clearTimeout(timer);
    if (owner === marker) return;
    close();

    var id = decodeURIComponent(marker.hash.slice(1));
    var note = document.getElementById(id);
    if (!note) return;

    box = document.createElement("div");
    box.className = "yue fn-popover";
    box.setAttribute("role", "tooltip");
    note.querySelectorAll(":scope > p").forEach(function (p) {
      var copy = p.cloneNode(true);
      copy.querySelectorAll("[id]").forEach(function (el) {
        el.removeAttribute("id");
      });
      box.appendChild(copy);
    });
    box.addEventListener("mouseenter", function () { clearTimeout(timer); });
    box.addEventListener("mouseleave", closeSoon);
    document.body.appendChild(box);
    owner = marker;

    // Under the marker, centred on it, and kept inside the window.
    var at = marker.getBoundingClientRect();
    var width = box.offsetWidth;
    var room = document.documentElement.clientWidth;
    var left = at.left + at.width / 2 - width / 2;
    left = Math.max(8, Math.min(left, room - width - 8));
    box.style.left = left + window.scrollX + "px";
    box.style.top = at.bottom + window.scrollY + 8 + "px";
  }

  document.querySelectorAll("a.footnote-reference").forEach(function (marker) {
    marker.addEventListener("mouseenter", function () { open(marker); });
    marker.addEventListener("mouseleave", closeSoon);
    marker.addEventListener("focus", function () { open(marker); });
    marker.addEventListener("click", function (event) {
      event.preventDefault();
      if (owner === marker && pinned) {
        close();
      } else {
        open(marker);
        pinned = true;
      }
    });
  });

  document.addEventListener("click", function (event) {
    if (box && !box.contains(event.target) &&
        !event.target.closest("a.footnote-reference")) {
      close();
    }
  });
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") close();
  });
  window.addEventListener("resize", close);
})();
