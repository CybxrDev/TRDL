// TRDL dashboard client glue. No inline scripts (CSP script-src 'self').
// Adds the per-server CSRF token to every HTMX request (double submit with the cookie).
(function () {
  "use strict";
  function csrfToken() {
    var m = document.querySelector('meta[name="csrf-token"]');
    return m ? m.getAttribute("content") : "";
  }
  document.addEventListener("htmx:configRequest", function (evt) {
    evt.detail.headers["X-CSRF-Token"] = csrfToken();
  });
})();
