(function () {
  var KEY = "ip-theme";
  var root = document.documentElement;
  var mq = window.matchMedia("(prefers-color-scheme: dark)");
  var pref = "auto";
  try {
    var v = localStorage.getItem(KEY);
    if (v === "light" || v === "dark") pref = v;
  } catch {
    // Storage unavailable; fall back to system preference.
  }
  var dark = pref === "dark" || (pref === "auto" && mq.matches);
  root.setAttribute("data-theme", dark ? "dark" : "light");
  root.setAttribute("data-theme-pref", pref);
  var meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", dark ? "#281f1b" : "#fff9eb");
})();
