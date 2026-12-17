# Vendored static files

Served from this directory only; no CDN is used at runtime.

| file | upstream | version | sha256 |
|---|---|---|---|
| `htmx.min.js` | https://unpkg.com/htmx.org@2.0.4/dist/htmx.min.js (identical bytes on cdn.jsdelivr.net) | 2.0.4 | `e209dda5c8235479f3166defc7750e1dbcd5a5c1808b7792fc2e6733768fb447` |

License: htmx is BSD Zero-Clause (0BSD).

Configuration (see `templates/base.html` `htmx-config` meta): `includeIndicatorStyles=false`
(CSP `style-src 'self'` forbids injected styles; indicator CSS lives in `app.css`),
`allowEval=false`, `allowScriptTags=false`, `selfRequestsOnly=true`.

To update: download the new `dist/htmx.min.js`, verify its sha256 against a second mirror,
replace the file, and update this table (the test suite checks the hash).
