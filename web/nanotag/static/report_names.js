// NanoTag additions to a clustering HTML report, added to the page as NanoTag serves it (the report file on
// disk is not changed):
//   * friendly cluster names, per (K, cluster), with up to 4 lines: "C0 (Full)" + "Narrow" below it.
//     ✎ edits line 1 (typing \n there sets several lines at once), ✎² edits line 2;
//   * cluster colors, per (K, cluster): the 🎨 Reassign colors panel (palette, any color, reset);
//   * names and colors are shown in the K Breakdown and Explore tables, the legends and points of both
//     interactive 3D plots, and the figures the server redraws (K Selection, Feature Relationships,
//     Sankey, the per-K pies). The page that is printed / saved as PDF is this same page;
//   * "Explore other K": X/Y/Z axis choices and point details like the Report tab's 3D Explorer, and a
//     full report at the K shown there (made by the server, with its own downloads);
//   * an event panel beside both 3D plots: hovering a point previews its event (the signal around it with
//     its landmarks, as tagged), clicking keeps it there; the run's feature values, ◀ ▶ through the
//     cluster's events, and "View in Tagger" (the read-only cluster view, /cluster-view/). With "Show graph"
//     unticked hovering does nothing and a click shows the details without the graph. While "Show graph" is
//     on, the previews of all the run's events are downloaded in the background (and kept by the browser),
//     so hovering is instant. A point is kept only on a real click: plotly's 3D plots report a "click" as
//     soon as the button goes down near a point, also when that is the start of a rotation. Tooltips show
//     the values on the three chosen axes.
//     "Show radar" adds a radar plot of every feature of the event, as its rank among all the run's events,
//     with its cluster's median ranks for comparison. "Show histograms" (0.1.35, off by default) adds under it
//     one histogram per feature (duration, OSC, ...): of the cluster of the hovered (Live preview) or kept
//     (clicked) event, with the event marked, over the shape of all the run's events; otherwise of all the
//     run's events. 0.1.37: 48 bins, a y axis, and a "Feature histograms" section at the end of the Report
//     tab and of Explore other K (all events, then each cluster), printed and in Download HTML unless its
//     Show box is unticked;
//   * the 3D plots keep rotating: the print snapshot of the 3D Explorer is drawn from the live plot only
//     when printing (no hidden copy of the plot per change), plots are not updated in the middle of a
//     drag, and the Explore tab's plot is sized when that tab is first shown.
(function () {
  var R = window.NANOTAG_REPORT;
  if (!R) return;
  var names = R.names || {}, colors = R.colors || {}, figs = R.figs || {};
  var VK = R.final_k;                         // the K this report page is drawn at
  var URLS = R.urls || {};
  // an exported copy (report_export.py): no server, so everything comes from R.data and nothing is edited
  var EXPORT = !!R.export, DATA = R.data || {};
  var PAL = (R.palette && R.palette.length) ? R.palette : ['#E31A1C', '#1F4FE0', '#158000', '#8E24AA', '#000000',
    '#FF7F00', '#E619D6', '#8B4513', '#D4A600', '#39B300'];
  var CHOICES = PAL.concat(['#00A6A6', '#7F7F7F']);
  var MAXL = R.max_line || 60;

  var css = document.createElement('style');
  css.textContent =
    '.nt-edit{border:0;background:none;cursor:pointer;color:#9ca3af;font-size:12px;padding:0 0 0 6px;line-height:1}' +
    '.nt-edit:hover{color:#2563eb}.nt-edit sup{font-size:8px;margin-left:1px}' +
    '.nt-name-input{font:inherit;font-size:12px;width:130px;padding:1px 5px;border:1px solid #2563eb;border-radius:5px}' +
    '.nt-line{font-size:12px;color:#374151;line-height:1.3}' +
    '.nt-dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;vertical-align:middle;' +
    'box-shadow:0 0 0 1px rgba(0,0,0,.15)}' +
    '.nt-tool{font-size:13px;padding:5px 11px;border-radius:7px;border:1px solid #dde3f0;background:#fff;cursor:pointer;' +
    'color:#111827;text-decoration:none;display:inline-block}.nt-tool:hover{border-color:#2563eb;color:#2563eb}' +
    '.nt-toolbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:4px 0 10px}' +
    '.nt-banner{background:#eff6ff;border:1px solid #bfdbfe;border-radius:8px;padding:10px 14px;font-size:13.5px;' +
    'margin:10px 0 4px;color:#1e3a8a}.nt-banner a{color:#1d4ed8}' +
    '.nt-panel{position:absolute;z-index:50;background:#fff;border:1px solid #cbd5e1;border-radius:10px;' +
    'box-shadow:0 10px 30px rgba(0,0,0,.15);padding:12px 14px;font-size:13px;max-width:560px}' +
    '.nt-panel h3{margin:0 0 8px;font-size:14px}.nt-row{display:flex;align-items:center;gap:6px;margin:6px 0;flex-wrap:wrap}' +
    '.nt-row .nt-lab{min-width:120px;white-space:pre-line}' +
    '.nt-chip{width:18px;height:18px;border-radius:4px;border:1px solid rgba(0,0,0,.2);cursor:pointer;padding:0}' +
    '.nt-chip.on{outline:2px solid #111827;outline-offset:1px}' +
    '.nt-panel input[type=color]{width:26px;height:22px;padding:0;border:1px solid #cbd5e1;border-radius:4px;cursor:pointer}' +
    '.nt-link{background:none;border:0;color:#2563eb;cursor:pointer;font-size:12px;padding:0 4px}' +
    '.nt-axes{margin:0 0 10px}.nt-axes label{font-weight:600;margin:0 6px 0 14px}.nt-axes label:first-child{margin-left:0}' +
    '.nt-note{font-size:12.5px;color:#4b5563;margin:4px 0}' +
    '#nt-print-3d{display:none;width:100%;height:auto}' +
    'h1{font-size:30px !important;margin-bottom:6px !important}' +
    '.meta.nt-sample{font-size:21px !important;color:#111827 !important;font-weight:600;margin:2px 0 8px !important}' +
    '.meta.nt-sample b{color:#475569;font-weight:600}' +
    // clustering.py's own CSS shows its print-only snapshot image on screen too (img.report-fig wins over
    // .print-only); the snapshot is only for printing
    '@media screen{#explorer3d-print-img{display:none !important}}' +
    '.nt-ev-wrap{display:flex;align-items:flex-start;gap:10px}.nt-ev-wrap>.nt-ev-plot{flex:1 1 auto;min-width:0}' +
    '.nt-ev-panel{flex:0 0 300px;font-size:12px;color:#111827;border-left:1px solid #e5e7eb;padding-left:10px}' +
    '.nt-ev-panel label{font-weight:600;font-size:13px;cursor:pointer}' +
    '.nt-ev-canvas{width:290px;height:250px;display:block;margin:6px 0;border:1px solid #e5e7eb;border-radius:6px}' +
    '.nt-ev-info{background:#f8fafc;border:1px solid #e5e7eb;border-radius:6px;padding:6px 8px;line-height:1.45;' +
    'font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11.5px;white-space:pre-wrap;word-break:break-word}' +
    '.nt-ev-info b{font-family:-apple-system,Segoe UI,Arial,sans-serif;font-size:12.5px}' +
    '.nt-ev-warn{color:#92400e;background:#fffbeb;border:1px solid #fde68a;border-radius:6px;padding:4px 6px;margin-top:6px}' +
    '.nt-ev-nav{display:flex;align-items:center;gap:6px;margin:6px 0}.nt-ev-nav button{padding:2px 9px;cursor:pointer}' +
    '.nt-ev-view{margin-top:4px}.nt-ev-view.off{opacity:.45;pointer-events:none}' +
    '.nt-med h2 .nt-med-toggle{font-size:13px;font-weight:500;margin-left:14px;cursor:pointer;color:#374151}' +
    '.nt-med-overlay{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin:8px 0 14px}' +
    '.nt-med-legend{font-size:12.5px;line-height:1.7}.nt-med-n{color:#6b7280;font-size:11.5px}' +
    '.nt-med-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(305px,1fr));gap:14px}' +
    '.nt-med-card{border:1px solid #e5e7eb;border-radius:8px;padding:8px;break-inside:avoid;page-break-inside:avoid}' +
    '.nt-med-title{font-weight:600;font-size:13px;margin-bottom:4px}' +
    '.nt-med-card canvas{display:block;margin:4px 0;border:1px solid #f1f5f9;border-radius:6px}' +
    '.nt-med-table{border-collapse:collapse;font-size:11.5px;width:100%;margin:4px 0}' +
    '.nt-med-table th,.nt-med-table td{border-bottom:1px solid #f1f5f9;padding:2px 4px;text-align:left}' +
    '.nt-med-table td:last-child,.nt-med-table th:last-child{text-align:right;font-variant-numeric:tabular-nums}' +
    '.nt-med-all-box{margin-top:2px}' +
    '.nt-med-qc{margin:2px 0 8px}.nt-med-qcl{font-weight:400;font-size:11.5px;margin-left:6px;white-space:nowrap}' +
    '@media print{.nt-med-qc,.nt-med-qcl{display:none !important}}' +
    '.nt-med-exh{font-size:11.5px;color:#374151;margin-top:6px}' +
    '.nt-ev-tip{color:#6b7280;font-size:12.5px;text-align:center;margin:4px 0 2px}' +
    '.nt-ev-panel label.nt-ev-ll{display:block;margin-bottom:4px}' +
    '.nt-export{margin-left:8px;font-size:13px;padding:6px 12px}' +
    '.nt-ev-radar{width:290px;height:270px;display:block;margin:6px 0;border:1px solid #e5e7eb;border-radius:6px}' +
    '.nt-ev-panel label.nt-ev-rl{display:block;margin-top:2px}' +
    '.nt-ev-panel label.nt-ev-hl{display:block;margin-top:2px}' +
    '.nt-ev-hist{width:290px;display:block;margin:6px 0;border:1px solid #e5e7eb;border-radius:6px}' +
    '.nt-hs-row{border:1px solid #e5e7eb;border-radius:8px;padding:6px 8px;margin:8px 0;break-inside:avoid;page-break-inside:avoid}' +
    '.nt-hs-title{font-weight:600;font-size:13px;margin:0 0 4px}.nt-hs-title .nt-med-n{font-weight:400;color:#6b7280}' +
    '.nt-hs-plots{display:flex;flex-wrap:wrap;gap:6px}.nt-hs-plots canvas{display:block;border:1px solid #f1f5f9;border-radius:6px}' +
    '@media print{.nt-hs-off,.nt-hs-toggle{display:none !important}}' +
    // 0.1.39: print the colors as shown (cluster dots, the K Breakdown's recommended / lowest-BIC columns,
    // histogram bars) even with the print dialog's "Background graphics" unticked; the long sections may
    // split between their rows / cards (the report's own print style keeps every .card on one page, which
    // left blank pages before a section taller than a page)
    '@media print{body,body *{-webkit-print-color-adjust:exact !important;print-color-adjust:exact !important;color-adjust:exact !important}' +
    '.nt-hs-body.card,.nt-med-body.card{break-inside:auto !important;page-break-inside:auto !important}' +
    '.nt-hs>h2,.nt-med>h2{break-after:avoid;page-break-after:avoid}' +
    '.nt-hs-plots{display:block !important}.nt-hs-plots canvas{display:inline-block !important;width:48.5% !important;' +
    'height:auto !important;margin:0 1% 4px 0;vertical-align:top}}' +
    '.nt-exp-head{font-size:24px;font-weight:700;color:#0f172a;margin:2px 0 4px;line-height:1.25}' +
    '.nt-exp-head .l{font-size:13px;font-weight:600;color:#64748b;text-transform:uppercase;letter-spacing:.04em;display:block}' +
    '.nt-exp-head .o{font-size:13px;font-weight:400;color:#475569}' +
    '.nt-src h2 label{font-size:13px;font-weight:400;margin-left:12px;color:#374151;cursor:pointer}' +
    '.nt-src-body{font-size:13.5px;line-height:1.55}' +
    '.nt-src-body table{border-collapse:collapse;margin-top:4px;font-size:12.5px}' +
    '.nt-src-body th,.nt-src-body td{padding:2px 10px 2px 0;text-align:left;border-bottom:1px solid #f1f5f9;vertical-align:top}' +
    '.nt-src-body th{color:#64748b;font-weight:500}.nt-src-body td.n{text-align:right;font-variant-numeric:tabular-nums}' +
    '.nt-src-body .about{color:#475569}' +
    '@media print{.nt-src-off,.nt-src-toggle{display:none !important}}' +
    '@media print{.nt-med-off,.nt-med-toggle{display:none !important}.nt-edit,.nt-tool,.nt-toolbar,.nt-banner,.nt-panel,.nt-ev-panel,.nt-ev-tip{display:none !important}' +
    '#nt-print-3d.nt-ready{display:block !important}#explorer3d-print-img.nt-hide{display:none !important}}';
  document.head.appendChild(css);

  // ---------------------------------------------------------------- names and colors
  function nameOf(k, c) { return (names[String(k)] || {})[String(c)] || ''; }
  function linesOf(k, c) { var n = nameOf(k, c); return n ? n.split('\n') : []; }
  function head(k, c) { var l = linesOf(k, c); return 'C' + c + (l[0] ? ' (' + l[0] + ')' : ''); }
  function extra(k, c) { return linesOf(k, c).slice(1).filter(function (x) { return x; }); }
  function label(k, c) { return [head(k, c)].concat(extra(k, c)).join('\n'); }
  // the same rule as the server (report_views.palette_from): clusters given a color get it; every other
  // cluster keeps its default color unless a cluster took that color, then it gets the first unused default
  function paletteFor(k) {
    var custom = colors[String(k)] || {}, n = PAL.length, pal = [], taken = {}, i;
    for (i = 0; i < n; i++) pal.push(null);
    Object.keys(custom).forEach(function (c) { if (+c < n) { pal[+c] = custom[c].toUpperCase(); taken[pal[+c]] = 1; } });
    for (i = 0; i < n; i++) {
      if (pal[i] === null && !taken[PAL[i].toUpperCase()]) { pal[i] = PAL[i]; taken[PAL[i].toUpperCase()] = 1; }
    }
    var spare = PAL.filter(function (x) { return !taken[x.toUpperCase()]; });
    for (i = 0; i < n; i++) if (pal[i] === null) pal[i] = spare.length ? spare.shift() : PAL[i];
    return pal;
  }
  function colorOf(k, c) { var p = paletteFor(k); return p[c % p.length]; }
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }

  function post(url, body) {
    body.view_k = VK;
    return fetch(url, {method: 'POST', credentials: 'same-origin', headers: {'Content-Type': 'application/json'},
                       body: JSON.stringify(body)})
      .then(function (r) {
        if (!r.ok) {
          if (r.status === 401) throw new Error('Please sign in to NanoTag again.');
          return r.json().then(function (d) { throw new Error(d.error || ('HTTP ' + r.status)); },
                               function () { throw new Error('HTTP ' + r.status); });
        }
        return r.json();
      }).then(function (d) { names = d.names || {}; colors = d.colors || {}; figs = d.figs || {}; drawAll(); return d; });
  }
  function saveName(k, c, full) {
    return post(URLS.names || ('/api/cluster/' + R.run_id + '/names'), {k: k, cluster: c, name: full})
      .catch(function (e) { drawAll(); window.alert('The name was not saved. ' + e.message); });
  }
  function saveColor(k, c, color, reset) {
    var body = reset ? {k: k, reset: true} : {k: k, cluster: c, color: color || ''};
    return post(URLS.colors || ('/api/cluster/' + R.run_id + '/colors'), body)
      .catch(function (e) { drawAll(); window.alert('The color was not saved. ' + e.message); });
  }

  // ---------------------------------------------------------------- a cluster cell: dot, name, ✎, ✎²
  // `tail` is text after the name (" · 35.2%"); line 2 and further lines go below.
  function drawNameCell(td, k, c, tail) {
    td.textContent = '';
    var dot = document.createElement('span');
    dot.className = 'nt-dot'; dot.style.background = colorOf(k, c);
    td.appendChild(dot);
    td.appendChild(document.createTextNode(head(k, c) + (tail || '')));
    if (!EXPORT) {
      td.appendChild(pencil(td, k, c, 1, tail));
      td.appendChild(pencil(td, k, c, 2, tail));
    }
    extra(k, c).forEach(function (line) {
      var d = document.createElement('div'); d.className = 'nt-line'; d.textContent = line; td.appendChild(d);
    });
  }
  function editing(td) { var i = td.querySelector('input.nt-name-input'); return !!(i && !i.disabled); }
  function pencil(td, k, c, which, tail) {
    var b = document.createElement('button');
    b.type = 'button'; b.className = 'nt-edit';
    b.innerHTML = which === 1 ? '✎' : '✎<sup>2</sup>';
    b.title = which === 1
      ? 'Name cluster C' + c + ' at K=' + k + ' (line 1). Type \\n to start a new line.'
      : 'Line 2 of the name of cluster C' + c + ' at K=' + k;
    b.onclick = function () { editName(td, k, c, which, tail); };
    return b;
  }
  function editName(td, k, c, which, tail) {
    var lines = linesOf(k, c), done = false;
    td.textContent = 'C' + c + (which === 2 ? ' line 2: ' : ' ');
    var inp = document.createElement('input');
    inp.className = 'nt-name-input';
    inp.maxLength = which === 1 ? 4 * (MAXL + 2) : MAXL;
    inp.value = which === 1 ? (lines[0] || '') : (lines[1] || '');
    inp.placeholder = which === 1 ? 'name, e.g. Full' : 'second line';
    td.appendChild(inp);
    inp.focus(); inp.select();
    function finish(save) {
      if (done) return;
      done = true;
      inp.disabled = true;                    // finished: the cell may be redrawn
      var v = inp.value, cur = linesOf(k, c), next;
      if (!save) { drawAll(); return; }
      if (which === 1) {
        // a typed \n sets the whole name; otherwise only line 1 changes and the other lines stay
        next = /\\n/.test(v) ? v : [v].concat(cur.slice(1)).join('\n');
      } else {
        v = v.replace(/\\n/g, ' ');
        var l = cur.slice();
        while (l.length < 2) l.push('');
        l[1] = v;
        next = l.join('\n');
      }
      if (next.replace(/\s+/g, ' ').trim() === nameOf(k, c).replace(/\s+/g, ' ').trim()) { drawAll(); return; }
      saveName(k, c, next);
    }
    inp.onkeydown = function (e) {
      if (e.key === 'Enter') { e.preventDefault(); finish(true); }
      else if (e.key === 'Escape') { finish(false); }
    };
    inp.onblur = function () { finish(true); };
  }

  // ---- K Breakdown: one column per K, each cell "C0 · 45.0%"
  function kbreakCells() {
    var out = [], t = document.querySelector('table.kbreak-table');
    if (!t) return out;
    var ks = Array.prototype.map.call(t.querySelectorAll('thead th'), function (th) {
      var m = /K\s*=\s*(\d+)/.exec(th.textContent); return m ? parseInt(m[1], 10) : null;
    });
    Array.prototype.forEach.call(t.querySelectorAll('tbody tr'), function (tr) {
      Array.prototype.forEach.call(tr.children, function (td, i) {
        if (ks[i] == null) return;
        if (td.dataset.ntC === undefined) {
          var m = /^\s*C(\d+)\s*·\s*(.*\S)\s*$/.exec(td.textContent);
          if (!m) return;
          td.dataset.ntC = m[1]; td.dataset.ntK = ks[i]; td.dataset.ntRest = m[2];
        }
        out.push(td);
      });
    });
    return out;
  }
  function drawKbreak() {
    kbreakCells().forEach(function (td) {
      if (editing(td)) return;
      drawNameCell(td, +td.dataset.ntK, +td.dataset.ntC, ' · ' + td.dataset.ntRest);
    });
  }

  // ---- "Explore other K" table: first column is the cluster ("C0"), rebuilt whenever K is changed
  function exploreK() { var s = document.getElementById('k-select'); return s ? parseInt(s.value, 10) : null; }
  function drawExplore() {
    var tb = document.querySelector('#k-summary-table tbody'), k = exploreK();
    if (!tb || k == null) return;
    Array.prototype.forEach.call(tb.rows, function (tr) {
      var td = tr.cells[0];
      if (!td) return;
      if (td.dataset.ntC === undefined) {
        var m = /^\s*C(\d+)\s*$/.exec(td.textContent);
        if (!m) return;
        td.dataset.ntC = m[1];
      }
      if (editing(td)) return;
      td.style.whiteSpace = 'nowrap';
      drawNameCell(td, k, +td.dataset.ntC, '');
    });
    var b = document.getElementById('nt-report-k');
    if (b) {
      if (k === VK) { b.style.display = 'none'; }
      else {
        b.style.display = '';
        b.textContent = (R.chosen && k === R.recommended_k) ? '📄 Report at the recommended K = ' + k
                                                             : '📄 Full report at K = ' + k;
        b.href = (k === R.recommended_k) ? URLS.report : (URLS.report_k + k);
      }
    }
  }

  // ---------------------------------------------------------------- figures redrawn by the server (PNG)
  function figImg(title) {
    var hs = document.querySelectorAll('#tab-report h2');
    for (var i = 0; i < hs.length; i++) {
      if (hs[i].textContent.trim() === title) {
        var card = hs[i].nextElementSibling;
        return card ? card.querySelector('img.report-fig') : null;
      }
    }
    return null;
  }
  function setImg(img, b64) {
    if (!img) return;
    if (img.dataset.ntOrig === undefined) img.dataset.ntOrig = img.getAttribute('src') || '';
    var src = b64 ? 'data:image/png;base64,' + b64 : img.dataset.ntOrig;
    if (img.getAttribute('src') !== src) img.src = src;
  }
  var PIES0 = null;
  function drawFigs() {
    setImg(figImg('K Selection'), figs.ksel);
    setImg(figImg('Feature Relationships'), figs.pairs);
    setImg(figImg('Sankey Plot'), figs.sankey);
    var note = document.getElementById('nt-fig-note'), ks = figImg('K Selection');
    if (!note && ks) {
      note = document.createElement('div'); note.id = 'nt-fig-note'; note.className = 'legend-note';
      ks.parentNode.appendChild(note);
    }
    var sk = (figs.skipped || []);
    if (note) {
      note.textContent = sk.indexOf('ksel') >= 0
        ? 'The cluster names and colors could not be drawn into this figure (the run’s BIC curve is no longer available); it keeps C0, C1, …' : '';
    }
    var snote = document.getElementById('nt-sankey-note'), sImg = figImg('Sankey Plot');
    if (!snote && sImg) {
      snote = document.createElement('div'); snote.id = 'nt-sankey-note'; snote.className = 'legend-note';
      sImg.parentNode.appendChild(snote);
    }
    if (snote) {
      snote.textContent = sk.indexOf('sankey') >= 0
        ? 'The Sankey plot could not be drawn in the custom colors for this run; it keeps the default colors.'
        : (figs.sankey ? 'Colors follow each cluster’s lineage from K = ' + VK + ' (the colors chosen at that K).' : '');
    }
    try {
      if (typeof K_PIES === 'object' && K_PIES) {
        if (!PIES0) { PIES0 = {}; Object.keys(K_PIES).forEach(function (k) { PIES0[k] = K_PIES[k]; }); }
        Object.keys(PIES0).forEach(function (k) { K_PIES[k] = (figs.pies || {})[k] || PIES0[k]; });
        var sel = document.getElementById('k-select'), img = document.getElementById('k-pie-img');
        if (sel && img && K_PIES[sel.value]) {
          var src = 'data:image/png;base64,' + K_PIES[sel.value];
          if (img.getAttribute('src') !== src) img.src = src;
        }
      }
    } catch (e) {}
  }

  // ---------------------------------------------------------------- the interactive 3D plots
  // Plots are not changed while a mouse button is held on one of them (in the middle of a rotation);
  // the change is made when the button is released.
  var pressed = false, pending = false, downAt = null, moved = 0;
  document.addEventListener('pointerdown', function (e) {
    if (e.target && e.target.closest && e.target.closest('.js-plotly-plot')) {
      pressed = true; downAt = [e.clientX, e.clientY]; moved = 0;
    }
  }, true);
  document.addEventListener('pointermove', function (e) {
    if (pressed && downAt) moved = Math.max(moved, Math.abs(e.clientX - downAt[0]) + Math.abs(e.clientY - downAt[1]));
  }, true);
  function release(e) {
    if (!pressed) return;
    pressed = false;
    if (e && e.type === 'pointerup' && downAt) {
      moved = Math.max(moved, Math.abs(e.clientX - downAt[0]) + Math.abs(e.clientY - downAt[1]));
    }
    var click = moved < 5;
    downAt = null;
    // a point is kept only after the button is up again without moving (see the panel's plotly_click)
    Object.keys(evPanels).forEach(function (k) {
      var st = evPanels[k], t = st.pendingClick;
      st.pendingClick = null;
      if (t && click) setTimeout(function () { pinTo(st, t); }, 0);
    });
    if (pending) { pending = false; setTimeout(drawPlots, 0); }
    Object.keys(evPanels).forEach(function (k) {
      var st = evPanels[k];
      if (st.ringLater) { var r = st.ringLater; setTimeout(function () { ring(st, r.t); }, 0); }
    });
  }
  document.addEventListener('pointerup', release, true);
  document.addEventListener('pointercancel', release, true);
  window.addEventListener('blur', release);

  function traceInfo(gd, kOf) {
    if (!gd._ntOrig) {
      gd._ntOrig = gd.data.map(function (t) {
        return {name: String(t.name || ''), color: (t.marker && typeof t.marker.color === 'string') ? t.marker.color : null};
      });
    }
    return gd._ntOrig.map(function (o, i) {
      var m = /^C(\d+)\b(.*)$/.exec(o.name), k = kOf(i);
      return {c: m ? +m[1] : null, rest: m ? m[2] : '', k: k, orig: o};
    });
  }
  function plotNames(id, kOf) {
    var gd = document.getElementById(id);
    if (!gd || !gd.data || !window.Plotly) return false;
    var info = traceInfo(gd, kOf), changed = false;
    var nm = [], col = [];
    info.forEach(function (t, i) {
      var n = t.orig.name, cc = t.orig.color;
      if (t.c != null && t.k != null) {
        n = esc(head(t.k, t.c)) + t.rest + extra(t.k, t.c).map(function (x) { return '<br>' + esc(x); }).join('');
        cc = colorOf(t.k, t.c);
      }
      if (n !== gd.data[i].name) changed = true;
      if (cc && gd.data[i].marker && gd.data[i].marker.color !== cc) changed = true;
      nm.push(n); col.push(cc || (gd.data[i].marker || {}).color);
    });
    if (changed) window.Plotly.restyle(gd, {name: nm, 'marker.color': col});
    return changed;
  }
  // tooltips: the values of the point on the three axes shown, nothing else
  function axisTips(id, xf, yf, zf) {
    var gd = document.getElementById(id);
    if (!gd || !gd.data || !window.Plotly || !xf) return;
    var f = function (n) { return String(n).replace(/[%{}<>]/g, ''); };
    var tpl = f(xf) + ' %{x:.4g} · ' + f(yf) + ' %{y:.4g} · ' + f(zf) + ' %{z:.4g}<extra></extra>';
    if (gd.data.every(function (t) { return t.hovertemplate === tpl; })) return;
    window.Plotly.restyle(gd, {hovertemplate: tpl});
  }
  function explorerTips() {
    var x = document.getElementById('axis-x-select'), y = document.getElementById('axis-y-select'),
        z = document.getElementById('axis-z-select');
    var ia = (typeof INITIAL_AXES_3D === 'object' && INITIAL_AXES_3D) || {};
    axisTips('explorer3d', (x && x.value) || ia.x, (y && y.value) || ia.y, (z && z.value) || ia.z);
  }
  function exploreTips() {
    var x = document.getElementById('nt-ex-x'), y = document.getElementById('nt-ex-y'), z = document.getElementById('nt-ex-z');
    var ia = (typeof INITIAL_AXES_3D === 'object' && INITIAL_AXES_3D) || {};
    axisTips('exploreK3d', (x && x.value) || ia.x, (y && y.value) || ia.y, (z && z.value) || ia.z);
  }
  function drawPlots() {
    if (pressed) { pending = true; return; }
    try {
      explorerTips(); exploreTips();
      plotNames('explorer3d', function () { return VK; });
      plotNames('exploreK3d', function (i) { return (typeof TRACE_K === 'object' && TRACE_K) ? TRACE_K[i] : null; });
    } catch (e) {}
  }

  // ---- print / PDF snapshot of the 3D Explorer, drawn from the live plot itself
  // (clustering.py's page made a hidden copy of the WebGL plot with Plotly.toImage after every change; each
  // copy needs another WebGL context, and browsers allow only a few, so the live plots could stop rotating.)
  var vendorRefresh = window.refreshExplorer3DPrintImage;
  function drawPrintCanvas() {
    var gd = document.getElementById('explorer3d'), cv = document.getElementById('nt-print-3d');
    var img = document.getElementById('explorer3d-print-img');
    if (!gd || !cv || !gd._fullLayout || !gd._fullLayout.scene || !gd._fullLayout.scene._scene) return false;
    try {
      var scene = gd._fullLayout.scene._scene, glc = scene.glplot.canvas;
      var r0 = gd.getBoundingClientRect(), W = Math.max(600, r0.width), H = Math.max(400, r0.height), s = 2;
      cv.width = W * s; cv.height = H * s;
      var ctx = cv.getContext('2d');
      ctx.setTransform(s, 0, 0, s, 0, 0);
      ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, W, H);
      scene.glplot.redraw();
      var rc = glc.getBoundingClientRect();
      ctx.drawImage(glc, rc.left - r0.left, rc.top - r0.top, rc.width, rc.height);
      var leg = gd.querySelector('.legend'), info = traceInfo(gd, function () { return VK; });
      if (leg) {
        var rl = leg.getBoundingClientRect(), y = rl.top - r0.top + 14, x = rl.left - r0.left + 6;
        ctx.font = '12px "Open Sans", Arial, sans-serif'; ctx.textBaseline = 'middle';
        gd.data.forEach(function (t, i) {
          if (t.visible === false) return;
          var lines = String(t.name || '').split('<br>').map(function (x) {
            return x.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
          });
          ctx.fillStyle = (t.marker && t.marker.color) || '#444';
          ctx.beginPath(); ctx.arc(x + 5, y, 4, 0, 2 * Math.PI); ctx.fill();
          ctx.fillStyle = '#2a3f5f';
          lines.forEach(function (l, j) { ctx.fillText(l, x + 16, y + j * 15); });
          y += 19 + (lines.length - 1) * 15;
        });
      }
      cv.classList.add('nt-ready');
      if (img) img.classList.add('nt-hide');
      return true;
    } catch (e) {
      return false;
    }
  }
  function snapshot() {
    if (drawPrintCanvas()) return Promise.resolve();
    return typeof vendorRefresh === 'function' ? Promise.resolve(vendorRefresh()) : Promise.resolve();
  }
  (function setupPrint() {
    var img = document.getElementById('explorer3d-print-img');
    if (!img) return;
    var cv = document.createElement('canvas');
    cv.id = 'nt-print-3d'; cv.className = 'report-fig';
    img.parentNode.insertBefore(cv, img.nextSibling);
    // clustering.py's page calls this after loading and after every axis change: now only on printing
    window.refreshExplorer3DPrintImage = function () { return Promise.resolve(); };
    window.saveAsPdf = function () { snapshot().then(function () { window.print(); }); };
    window.addEventListener('beforeprint', function () { drawPrintCanvas(); });
  })();

  // ---------------------------------------------------------------- Explore other K: axes, details, size
  var EX = null, exLoading = false, exIdx = {};
  function exploreTools() {
    var sel = document.getElementById('k-select');
    if (!sel || document.getElementById('nt-explore-tools')) return;
    var bar = document.createElement('span');
    bar.id = 'nt-explore-tools';
    bar.style.marginLeft = '14px';
    var cb = document.createElement('button');
    cb.type = 'button'; cb.className = 'nt-tool'; cb.textContent = '🎨 Reassign colors';
    cb.onclick = function (e) { e.stopPropagation(); colorPanel(cb, exploreK()); };
    var a = document.createElement('a');
    a.id = 'nt-report-k'; a.className = 'nt-tool'; a.target = '_blank'; a.style.marginLeft = '8px';
    a.title = 'The whole report (K Selection, Sankey, K Breakdown, figures, 3D Explorer, PDF) and its downloads, ' +
      'drawn at this K. Made the first time it is opened (a few seconds).';
    if (!EXPORT) { bar.appendChild(cb); bar.appendChild(a); sel.parentNode.appendChild(bar); }
    var gd = document.getElementById('exploreK3d');
    if (gd && typeof FEATURES_3D === 'object' && FEATURES_3D.length) {
      var ax = document.createElement('div');
      ax.className = 'nt-axes'; ax.id = 'nt-explore-axes';
      ['x', 'y', 'z'].forEach(function (a2) {
        var l = document.createElement('label'); l.textContent = a2.toUpperCase() + ':';
        var s = document.createElement('select'); s.className = 'axis-select'; s.id = 'nt-ex-' + a2; s.disabled = true;
        FEATURES_3D.forEach(function (f) {
          var o = document.createElement('option'); o.value = f; o.textContent = (FEATURE_LABELS_3D || {})[f] || f;
          if (f === (INITIAL_AXES_3D || {})[a2]) o.selected = true;
          s.appendChild(o);
        });
        s.onchange = applyExploreAxes;
        ax.appendChild(l); ax.appendChild(s);
      });
      var n = document.createElement('span'); n.id = 'nt-ex-note'; n.className = 'nt-note'; n.style.marginLeft = '14px';
      ax.appendChild(n);
      var wrap = gd.parentNode;               // plotly's own <div> around the plot and its script
      wrap.parentNode.insertBefore(ax, wrap);
    }
  }
  function loadExplore() {
    if (EX || exLoading || !document.getElementById('nt-explore-axes')) return;
    exLoading = true;
    var note = document.getElementById('nt-ex-note');
    if (note) note.textContent = 'Loading the events for the axis choices…';
    (EXPORT ? (DATA.explore ? Promise.resolve(DATA.explore) : Promise.reject(new Error('not in this copy')))
            : fetch(URLS.explore || ('/api/cluster/' + R.run_id + '/explore'), {credentials: 'same-origin'})
      .then(function (r) { return r.json().then(function (d) { if (!r.ok) throw new Error(d.error || 'HTTP ' + r.status); return d; }); }))
      .then(function (d) {
        var gd = document.getElementById('exploreK3d');
        // the plot's points must be exactly these events, cluster by cluster, at every K
        var ok = gd && gd.data && gd.data.every(function (t, i) {
          var k = TRACE_K[i], m = /^C(\d+)/.exec((gd._ntOrig ? gd._ntOrig[i].name : t.name) || '');
          if (!m || !d.labels[String(k)]) return false;
          var n = 0, L = d.labels[String(k)], c = +m[1];
          for (var j = 0; j < L.length; j++) if (L[j] === c) n++;
          return n === arrLen(t.x);
        });
        if (!ok) throw new Error('the plot and the saved events do not match');
        EX = d;
        ['x', 'y', 'z'].forEach(function (a) { var s = document.getElementById('nt-ex-' + a); if (s) s.disabled = false; });
        if (note) note.textContent = '';
        applyExploreAxes();
        hsSecs.forEach(function (x) { if (!x.drawn) drawHsec(x); });     // the clusters at other K are here now
      })
      .catch(function (e) {
        if (note) note.textContent = 'Axis choices are not available for this run (' + e.message + ').';
      })
      .finally(function () { exLoading = false; });
  }
  function arrLen(v) {        // plotly figures from Python carry arrays as {dtype: 'f8', bdata: base64}
    if (!v) return 0;
    if (typeof v.length === 'number') return v.length;
    if (v.bdata && v.dtype) {
      var size = parseInt(String(v.dtype).replace(/[^0-9]/g, ''), 10) || 8;
      try { return atob(v.bdata).length / size; } catch (e) { return -1; }
    }
    return -1;
  }
  function idxOf(k, c) {
    var key = k + ':' + c;
    if (!exIdx[key]) {
      var L = EX.labels[String(k)], out = [];
      for (var j = 0; j < L.length; j++) if (L[j] === c) out.push(j);
      exIdx[key] = out;
    }
    return exIdx[key];
  }
  function fmt(v) { return (v === null || v === undefined) ? '-' : String(parseFloat(Number(v).toPrecision(4))); }
  function applyExploreAxes() {
    var gd = document.getElementById('exploreK3d');
    if (!EX || !gd || !gd.data || !window.Plotly) return;
    if (pressed) { pending = true; return; }
    var xf = document.getElementById('nt-ex-x').value, yf = document.getElementById('nt-ex-y').value,
        zf = document.getElementById('nt-ex-z').value;
    var xs = [], ys = [], zs = [];
    gd.data.forEach(function (t, i) {
      var m = /^C(\d+)/.exec(gd._ntOrig ? gd._ntOrig[i].name : t.name), idx = idxOf(TRACE_K[i], +m[1]);
      xs.push(idx.map(function (j) { return EX.X[xf][j]; }));
      ys.push(idx.map(function (j) { return EX.X[yf][j]; }));
      zs.push(idx.map(function (j) { return EX.X[zf][j]; }));
    });
    window.Plotly.restyle(gd, {x: xs, y: ys, z: zs});
    exploreTips();
    var up = {}, L = EX.feature_labels || {};
    [['x', xf], ['y', yf], ['z', zf]].forEach(function (p) {
      var r = (p[1] === 'duration' && EX.duration_range) ? EX.duration_range : null;
      up['scene.' + p[0] + 'axis.title.text'] = L[p[1]] || p[1];
      up['scene.' + p[0] + 'axis.autorange'] = !r;
      if (r) up['scene.' + p[0] + 'axis.range'] = r;
    });
    window.Plotly.relayout(gd, up);
  }
  var exploreSized = false;
  function onExploreShown() {
    var gd = document.getElementById('exploreK3d');
    // the plot was drawn while its tab was hidden, so it took a default width; fit it to the page now
    var sized = Promise.resolve();
    if (gd && window.Plotly && window.Plotly.Plots && !exploreSized) {
      exploreSized = true;
      try { sized = Promise.resolve(window.Plotly.Plots.resize(gd)).catch(function () {}); } catch (e) {}
    }
    sized.then(loadExplore);
  }

  // ---------------------------------------------------------------- event panel beside the 3D plots
  var SHOW_KEY = 'nanotag-show-graph', showGraph = true, RADAR_KEY = 'nanotag-show-radar', showRadar = true;
  var HIST_KEY = 'nanotag-show-hist', showHist = false;
  try { showHist = window.localStorage.getItem(HIST_KEY) === '1'; } catch (e) {}
  try { showGraph = window.localStorage.getItem(SHOW_KEY) !== '0'; } catch (e) {}
  try { showRadar = window.localStorage.getItem(RADAR_KEY) !== '0'; } catch (e) {}
  var evCache = {}, evPanels = {};
  function kOfTrace(id, i) {
    return id === 'explorer3d' ? VK : ((typeof TRACE_K === 'object' && TRACE_K) ? TRACE_K[i] : null);
  }
  function clusterOfTrace(gd, i) {
    var m = /^C(\d+)/.exec((gd._ntOrig ? gd._ntOrig[i].name : gd.data[i].name) || '');
    return m ? +m[1] : null;
  }
  function setupEventPanel(id) {
    var gd = document.getElementById(id);
    if (!gd || !gd.on || evPanels[id]) return;
    var host = gd.parentNode, wrap = document.createElement('div');
    wrap.className = 'nt-ev-wrap';
    host.parentNode.insertBefore(wrap, host);
    var col = document.createElement('div');             // the plot, and under it how to keep an event
    col.className = 'nt-ev-plot';
    wrap.appendChild(col);
    col.appendChild(host);
    var tip = document.createElement('div');
    tip.className = 'nt-ev-tip';
    tip.textContent = 'Click a point to keep its event in the panel; \u25C0 \u25B6 then step through its cluster.';
    col.appendChild(tip);
    var P = document.createElement('div');
    P.className = 'nt-ev-panel';
    P.innerHTML = '<label class="nt-ev-ll" title="Ticked: the panel follows the mouse. Clicking a point unticks it ' +
      'and keeps that event; tick it again (or press Esc) to follow the mouse again."><input type="checkbox" ' +
      'class="nt-ev-live"> Live preview</label>' +
      '<label><input type="checkbox" class="nt-ev-show"> Show graph</label>' +
      '<canvas class="nt-ev-canvas"></canvas>' +
      '<label class="nt-ev-rl" title="Every feature of the event as its rank among all events of the run ' +
      '(centre = lowest, edge = highest); dashed: the median ranks of its cluster"><input type="checkbox" ' +
      'class="nt-ev-radar-show"> Show radar</label><canvas class="nt-ev-radar"></canvas>' +
      '<label class="nt-ev-hl" title="One histogram per feature. With a point under the mouse (Live preview) or ' +
      'clicked: its cluster\u2019s events, the event marked, over the shape of all the run\u2019s events (grey). ' +
      'Otherwise: all the run\u2019s events."><input type="checkbox" class="nt-ev-hist-show"> Show histograms</label>' +
      '<canvas class="nt-ev-hist"></canvas>' +
      '<div class="nt-ev-info"></div><div class="nt-ev-extra"></div>' +
      '<div class="nt-ev-nav" style="display:none"><button type="button" class="nt-ev-prev">◀</button>' +
      '<span class="nt-ev-pos"></span><button type="button" class="nt-ev-next">▶</button></div>' +
      (EXPORT ? '' : '<a class="nt-tool nt-ev-view off" target="_blank">View in Tagger</a>');
    wrap.appendChild(P);
    var st = evPanels[id] = {id: id, gd: gd, P: P, pin: null, cur: null, timer: null, ctl: null, ring: null, live: true};
    var lv = P.querySelector('.nt-ev-live');
    lv.checked = true;
    lv.onchange = function () {
      if (lv.checked) { st.live = true; pinTo(st, null); return; }
      st.live = false;                                   // unticked by hand: keep the event shown now, if any
      if (st.cur && !st.pin) pinTo(st, st.cur); else renderPanel(st);
    };
    var cb = P.querySelector('.nt-ev-show');
    cb.checked = showGraph;
    cb.onchange = function () {
      showGraph = cb.checked;
      try { window.localStorage.setItem(SHOW_KEY, showGraph ? '1' : '0'); } catch (e) {}
      if (showGraph) prefetch();
      Object.keys(evPanels).forEach(function (k) {
        evPanels[k].P.querySelector('.nt-ev-show').checked = showGraph;
        renderPanel(evPanels[k]);
      });
    };
    var rb = P.querySelector('.nt-ev-radar-show');
    rb.checked = showRadar;
    rb.onchange = function () {
      showRadar = rb.checked;
      try { window.localStorage.setItem(RADAR_KEY, showRadar ? '1' : '0'); } catch (e) {}
      Object.keys(evPanels).forEach(function (k) {
        evPanels[k].P.querySelector('.nt-ev-radar-show').checked = showRadar;
        renderPanel(evPanels[k]);
      });
    };
    var hb = P.querySelector('.nt-ev-hist-show');
    hb.checked = showHist;
    hb.onchange = function () {
      showHist = hb.checked;
      try { window.localStorage.setItem(HIST_KEY, showHist ? '1' : '0'); } catch (e) {}
      Object.keys(evPanels).forEach(function (k) {
        evPanels[k].P.querySelector('.nt-ev-hist-show').checked = showHist;
        renderPanel(evPanels[k]);
      });
    };
    P.querySelector('.nt-ev-prev').onclick = function () { step(st, -1); };
    P.querySelector('.nt-ev-next').onclick = function () { step(st, 1); };
    gd.on('plotly_hover', function (d) {
      if (st.live && !st.pin && d && d.points && d.points.length) {     // the histograms follow the mouse
        var hp = d.points[0], hc = clusterOfTrace(gd, hp.curveNumber);
        if (hc != null) {
          st.hoverT = {k: kOfTrace(id, hp.curveNumber), c: hc, j: hp.pointNumber, trace: hp.curveNumber};
          if (showHist) drawHistograms(st, histTarget(st));
        }
      }
      if (!showGraph || !st.live || st.pin || !d || !d.points || !d.points.length) return;
      var p = d.points[0];
      var c = clusterOfTrace(gd, p.curveNumber);
      if (c == null) return;
      clearTimeout(st.timer);
      var t = {k: kOfTrace(id, p.curveNumber), c: c, j: p.pointNumber, trace: p.curveNumber};
      if (localData(t)) { show(st, t); return; }           // cached: at once
      st.timer = setTimeout(function () { show(st, t); }, 120);
    });
    gd.on('plotly_unhover', function () {
      st.hoverT = null;
      if (showHist) drawHistograms(st, histTarget(st));
    });
    gd.on('plotly_click', function (d) {
      if (!d || !d.points || !d.points.length) return;
      var p = d.points[0], c = clusterOfTrace(gd, p.curveNumber);
      if (c == null) return;
      clearTimeout(st.timer);
      var t = {k: kOfTrace(id, p.curveNumber), c: c, j: p.pointNumber, trace: p.curveNumber};
      // plotly reports this while the button is still down (also at the start of a rotation): keep the
      // point only once the button is up without having moved (release() above); not from a mouse = at once
      if (pressed) st.pendingClick = t; else pinTo(st, t);
    });
    renderPanel(st);
    try { window.Plotly.Plots.resize(gd); } catch (e) {}
    // the plot follows its column (window resized, side tools opened): it never runs under the panel
    if (window.ResizeObserver) {
      var rt = null;
      new ResizeObserver(function () {
        clearTimeout(rt);
        rt = setTimeout(function () {
          if (!host.offsetWidth || !gd._fullLayout || pressed) return;
          if (Math.abs(gd._fullLayout.width - host.clientWidth) > 2) {
            try { Promise.resolve(window.Plotly.Plots.resize(gd)).catch(function () {}); } catch (e) {}
          }
        }, 120);
      }).observe(host);
    }
  }
  document.addEventListener('keydown', function (e) {
    if (e.key !== 'Escape') return;
    Object.keys(evPanels).forEach(function (k) {
      var st = evPanels[k];
      st.hoverT = null;
      if (st.pin || !st.live) { st.live = true; pinTo(st, null); }
    });
  });
  function keyOf(t) { return t.k + ':' + t.c + ':' + t.j; }

  // ---- previews of every event of the run, downloaded in the background while "Show graph" is on
  var PV = {man: null, manP: null, items: {}, parts: {}, inflight: {}, pos: {}, med: {}, running: false};
  if (EXPORT && DATA.manifest) PV.man = DATA.manifest;
  function labelsFor(k) {
    if (PV.man && k === PV.man.vk) return PV.man.labels_vk;
    if (EX && EX.labels && EX.labels[String(k)]) return EX.labels[String(k)];
    if (EXPORT && DATA.explore && DATA.explore.labels[String(k)]) return DATA.explore.labels[String(k)];
    return null;
  }
  function posOf(k, c) {                       // the events of cluster c at K, in the order of its trace
    var key = k + ':' + c;
    if (!PV.pos[key]) {
      var L = labelsFor(k);
      if (!L) return null;
      var out = [];
      for (var i = 0; i < L.length; i++) if (L[i] === c) out.push(i);
      PV.pos[key] = out;
    }
    return PV.pos[key];
  }
  function pointIndex(t) { var p = posOf(t.k, t.c); return (p && t.j < p.length) ? p[t.j] : null; }
  function clusterMedian(k, c) {
    var key = k + ':' + c;
    if (!PV.med[key]) {
      var pos = posOf(k, c), F = PV.man.features.length, out = [];
      for (var f = 0; f < F; f++) {
        var v = pos.map(function (i) { return PV.man.ranks[i][f]; }).filter(function (x) { return x !== null; })
                   .sort(function (a, b) { return a - b; });
        out.push(v.length ? (v.length % 2 ? v[(v.length - 1) / 2] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2) : null);
      }
      PV.med[key] = out;
    }
    return PV.med[key];
  }
  function expandTrace(tr) {
    if (!tr) return null;
    return {t0: tr.t0, t1: tr.t1, a: tr.a, b: tr.b, channels: tr.channels.map(function (ch) {
      var n = ch.q.length, dx = n > 1 ? (ch.x1 - ch.x0) / (n - 1) : 0, sp = (ch.hi - ch.lo) || 0;
      return {role: ch.role, name: ch.name, units: ch.units, marks: ch.marks,
              t: ch.q.map(function (q, j) { return ch.x0 + j * dx; }),
              y: ch.q.map(function (q) { return q < 0 ? null : ch.lo + q / 999 * sp; })};
    })};
  }
  function localData(t) {
    if (!PV.man) return null;
    var pos = posOf(t.k, t.c);
    if (!pos || t.j >= pos.length) return null;
    var i = pos[t.j], it = PV.items[i];
    if (!it) return null;
    if (!it._trace && it.trace) it._trace = expandTrace(it.trace);
    return {k: t.k, cluster: t.c, j: t.j, n_in_cluster: pos.length, file: it.file, row: it.row, set: it.set,
            features: it.features, event: it.event, status: it.status, trace: it._trace || null,
            radar: {features: PV.man.features, labels: PV.man.feature_labels, event: PV.man.ranks[i],
                    cluster_median: clusterMedian(t.k, t.c)},
            viewer: (!EXPORT && it.event && it.status !== 'deleted')
              ? '/cluster-view/?run=' + R.run_id + '&k=' + t.k + '&ev=' + it.event.id + '&vk=' + VK : null};
  }
  function loadManifest() {
    if (EXPORT) {
      if (!PV.manP) PV.manP = DATA.manifest ? Promise.resolve(PV.man = DATA.manifest)
                                            : Promise.reject(new Error(DATA.previews_note || 'no previews'));
      return PV.manP;
    }
    if (!PV.manP) {
      PV.manP = fetch((URLS.previews || ('/api/cluster/' + R.run_id + '/previews')) + '?vk=' + VK,
                      {credentials: 'same-origin'})
        .then(function (r) { return r.json().then(function (d) { if (!r.ok) throw new Error(d.error || 'HTTP ' + r.status); return d; }); })
        .then(function (m) { PV.man = m; return m; })
        .catch(function (e) { PV.manP = null; throw e; });
    }
    return PV.manP;
  }
  // an exported copy carries every preview in one gzipped block: unpacked once, on first use
  function unpack() {
    if (!PV.unpackP) {
      PV.unpackP = new Promise(function (ok, fail) {
        if (!DATA.previews) throw new Error(DATA.previews_note || 'The event previews are not in this copy.');
        if (!window.DecompressionStream) throw new Error('This browser is too old to show the event previews.');
        var bin = atob(DATA.previews), u = new Uint8Array(bin.length);
        for (var i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
        var stream = new Blob([u]).stream().pipeThrough(new window.DecompressionStream('gzip'));
        new Response(stream).text().then(function (t) {
          JSON.parse(t).forEach(function (it) { PV.items[it.i] = it; });
          PV.parts[0] = true;
          ok();
        }, fail);
      }).catch(function (e) { PV.unpackErr = e.message; throw e; });
    }
    return PV.unpackP;
  }
  function fetchPart(p) {
    if (PV.parts[p]) return Promise.resolve();
    if (EXPORT) return unpack();
    if (PV.inflight[p]) return PV.inflight[p];
    var url = (URLS.previews || ('/api/cluster/' + R.run_id + '/previews')) + '/' + PV.man.stamp + '/' + p;
    PV.inflight[p] = fetch(url, {credentials: 'same-origin'})      // the browser keeps these (address = state)
      .then(function (r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
      .then(function (d) { d.items.forEach(function (it) { PV.items[it.i] = it; }); PV.parts[p] = true; })
      .finally(function () { delete PV.inflight[p]; });
    return PV.inflight[p];
  }
  function prefetch() {
    if (PV.running || !showGraph) return;
    PV.running = true;
    if (EXPORT) {
      loadManifest().then(unpack).then(function () { PV.running = false; }, function () { PV.running = false; });
      return;
    }
    loadManifest().then(function (m) {
      var p = 0;
      (function next() {
        if (!showGraph || p >= m.parts) { PV.running = false; return; }
        var q = p++;
        fetchPart(q).then(function () { setTimeout(next, 30); }, function () { setTimeout(next, 500); });
      })();
    }, function () { PV.running = false; });
  }
  function show(st, t) {
    st.cur = t;
    var key = keyOf(t);
    var loc = localData(t);
    if (loc) { evCache[key] = loc; renderPanel(st); return; }
    if (evCache[key] && !evCache[key].error) { renderPanel(st); return; }
    var pi = pointIndex(t);
    if (pi != null && PV.man) {                       // its preview file is not here yet: fetch that one first
      renderPanel(st, true);
      fetchPart(Math.floor(pi / PV.man.part_size)).then(function () {
        var d = localData(t);
        if (d) { evCache[key] = d; if (st.cur && keyOf(st.cur) === key) renderPanel(st); }
        else showRemote(st, t, key);
      }, function () { showRemote(st, t, key); });
      return;
    }
    showRemote(st, t, key);
  }
  function showRemote(st, t, key) {
    if (EXPORT) {
      evCache[key] = {error: PV.unpackErr || DATA.previews_note || 'This event is not in this copy of the report.'};
      if (st.cur && keyOf(st.cur) === key) renderPanel(st);
      return;
    }
    if (st.ctl) { try { st.ctl.abort(); } catch (e) {} }
    st.ctl = window.AbortController ? new AbortController() : null;
    renderPanel(st, true);
    var url = (URLS.point || ('/api/cluster/' + R.run_id + '/point')) + '?k=' + t.k + '&c=' + t.c + '&j=' + t.j +
              '&vk=' + VK;
    fetch(url, {credentials: 'same-origin', signal: st.ctl ? st.ctl.signal : undefined})
      .then(function (r) { return r.json().then(function (d) { if (!r.ok) throw new Error(d.error || 'HTTP ' + r.status); return d; }); })
      .then(function (d) { evCache[key] = d; if (st.cur && keyOf(st.cur) === key) renderPanel(st); })
      .catch(function (e) {
        if (e && e.name === 'AbortError') return;
        evCache[key] = {error: e.message};
        if (st.cur && keyOf(st.cur) === key) renderPanel(st);
      });
  }
  function pinTo(st, t) {
    ring(st, t);
    st.pin = t;
    if (t) st.live = false;                              // a kept event: the panel stops following the mouse
    if (t) show(st, t); else renderPanel(st);
  }
  function step(st, dir) {
    var t = st.pin || st.cur;
    if (!t) return;
    var d = evCache[keyOf(t)] || localData(t), n = d && d.n_in_cluster;
    if (!n) return;
    pinTo(st, {k: t.k, c: t.c, j: ((t.j + dir) % n + n) % n, trace: t.trace});
  }
  // the kept point is drawn as a ring (bigger, open marker) on its own trace
  function ring(st, t) {
    var gd = st.gd;
    if (!window.Plotly || !gd.data) return;
    if (pressed) { st.ringLater = {t: t}; return; }   // never change the plot in the middle of a drag
    st.ringLater = null;
    var old = st.ring;
    if (old && (!t || old.trace !== t.trace)) {
      try { window.Plotly.restyle(gd, {'marker.size': old.size, 'marker.symbol': 'circle'}, [old.trace]); } catch (e) {}
      st.ring = null;
    }
    if (!t || t.trace == null || !gd.data[t.trace]) return;
    var tr = gd.data[t.trace], n = arrLen(tr.x);
    if (n <= 0 || t.j >= n) return;
    var base = (st.ring && st.ring.trace === t.trace) ? st.ring.size
             : (typeof (tr.marker || {}).size === 'number' ? tr.marker.size : 4);
    var sizes = [], syms = [];
    for (var i = 0; i < n; i++) { sizes.push(i === t.j ? base * 3 : base); syms.push(i === t.j ? 'circle-open' : 'circle'); }
    try { window.Plotly.restyle(gd, {'marker.size': [sizes], 'marker.symbol': [syms]}, [t.trace]); } catch (e) {}
    st.ring = {trace: t.trace, size: base};
  }
  function renderPanel(st, loading) {
    var P = st.P, t = st.pin || st.cur, d = t ? evCache[keyOf(t)] : null;
    var cv = P.querySelector('.nt-ev-canvas'), info = P.querySelector('.nt-ev-info'),
        extra = P.querySelector('.nt-ev-extra'), nav = P.querySelector('.nt-ev-nav'),
        view = P.querySelector('.nt-ev-view') || document.createElement('a');
    P.querySelector('.nt-ev-live').checked = st.live;
    drawHistograms(st, histTarget(st));
    var drawGraph = showGraph && t, rc = P.querySelector('.nt-ev-radar'), drawRadar = showRadar && t;
    cv.style.display = drawGraph ? 'block' : 'none';
    rc.style.display = drawRadar ? 'block' : 'none';
    P.querySelector('.nt-ev-rl').style.display = t ? 'block' : 'none';
    info.style.display = t ? 'block' : 'none';
    nav.style.display = st.pin ? 'flex' : 'none';
    if (!st.pin) P.querySelector('.nt-ev-pos').textContent = '';
    extra.innerHTML = '';
    if (!t) { view.classList.add('off'); view.removeAttribute('href'); return; }
    if (!d) {
      info.textContent = loading ? 'Loading…' : '';
      if (drawGraph) clearCanvas(cv);
      if (drawRadar) clearCanvas(rc, 270);
      return;
    }
    if (d.error) {
      info.textContent = d.error;
      if (drawGraph) clearCanvas(cv);
      if (drawRadar) clearCanvas(rc, 270);
      return;
    }
    var lines = '<b><span class="nt-dot" style="background:' + colorOf(d.k, d.cluster) + '"></span>' +
      esc(label(d.k, d.cluster)).replace(/\n/g, '<br>') + '</b>  (K = ' + d.k + ')\n' +
      esc(d.file) + ', row ' + d.row + '\n' +
      (d.event ? 'event ' + d.event.event_no + ' · ' + esc(d.event.file_name) + '\n' : '') +
      Object.keys(d.features).map(function (f) { return esc(f) + ': ' + fmt(d.features[f]); }).join('\n');
    info.innerHTML = lines;
    var warn = {changed: 'This event was edited after the clustering run: the graph shows it as it is now, ' +
                         'the numbers are the ones that were clustered.',
                deleted: 'This event was deleted after the clustering run.',
                missing: 'This event could not be found in its annotation set any more.'}[d.status];
    if (warn) extra.innerHTML = '<div class="nt-ev-warn">' + warn + '</div>';
    if (st.pin) P.querySelector('.nt-ev-pos').textContent = (d.j + 1) + ' of ' + d.n_in_cluster + ' in ' + head(d.k, d.cluster);
    if (d.viewer) { view.href = d.viewer; view.classList.remove('off'); }
    else { view.classList.add('off'); view.removeAttribute('href'); }
    if (drawGraph) drawEvent(cv, d);
    if (drawRadar) drawRadarPlot(rc, d);
  }
  function clearCanvas(cv, hgt) {
    var ctx = cv.getContext('2d'), r = window.devicePixelRatio || 1, H = hgt || 250;
    cv.width = 290 * r; cv.height = H * r;
    ctx.setTransform(r, 0, 0, r, 0, 0);
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, 290, H);
  }
  // every feature of the event as its rank among all events of the run (centre = lowest, edge = highest),
  // filled in the cluster's color; dashed: the median ranks of the cluster's events
  function drawRadarPlot(cv, d) {
    clearCanvas(cv, 270);
    var ctx = cv.getContext('2d'), rd = d.radar;
    if (!rd || !rd.features || !rd.features.length) {
      ctx.fillStyle = '#6b7280'; ctx.font = '12px sans-serif'; ctx.fillText('No feature values for a radar.', 10, 24);
      return;
    }
    var n = rd.features.length, cx = 145, cy = 134, R0 = 72;
    var ang = function (i) { return -Math.PI / 2 + 2 * Math.PI * i / n; };
    var P = function (i, v) { return [cx + Math.cos(ang(i)) * R0 * v, cy + Math.sin(ang(i)) * R0 * v]; };
    ctx.strokeStyle = '#e5e7eb'; ctx.lineWidth = 1;
    [0.25, 0.5, 0.75, 1].forEach(function (q) {
      ctx.beginPath();
      for (var i = 0; i <= n; i++) { var p = P(i % n, q); if (i) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); }
      ctx.stroke();
    });
    ctx.fillStyle = '#374151'; ctx.font = '10px sans-serif'; ctx.textBaseline = 'middle';
    for (var i = 0; i < n; i++) {
      var e = P(i, 1);
      ctx.strokeStyle = '#e5e7eb'; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(e[0], e[1]); ctx.stroke();
      var lp = P(i, 1.12), c = Math.cos(ang(i)), txt = String(rd.features[i]).slice(0, 14);
      var w = ctx.measureText(txt).width;
      // keep every label inside the canvas
      var x0 = Math.abs(c) < 0.25 ? lp[0] - w / 2 : (c > 0 ? lp[0] : lp[0] - w);
      x0 = Math.max(3, Math.min(290 - 3 - w, x0));
      ctx.textAlign = 'left';
      ctx.fillText(txt, x0, lp[1]);
    }
    function poly(vals, fill, stroke, dash) {
      var pts = [];
      vals.forEach(function (v, i) { if (v !== null && v !== undefined) pts.push(P(i, v)); });
      if (!pts.length) return;
      ctx.setLineDash(dash || []);
      ctx.beginPath();
      pts.forEach(function (p, i) { if (i) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); });
      ctx.closePath();
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.setLineDash([]);
      if (!dash) pts.forEach(function (p) { ctx.fillStyle = stroke; ctx.beginPath(); ctx.arc(p[0], p[1], 2.5, 0, 2 * Math.PI); ctx.fill(); });
    }
    var col = colorOf(d.k, d.cluster), h = col.replace('#', '');
    var fill = 'rgba(' + parseInt(h.slice(0, 2), 16) + ',' + parseInt(h.slice(2, 4), 16) + ',' + parseInt(h.slice(4, 6), 16) + ',0.25)';
    poly(rd.cluster_median, null, '#6b7280', [4, 3]);
    poly(rd.event, fill, col);
    ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.font = '9.5px sans-serif';
    ctx.fillStyle = col; ctx.fillRect(8, 252, 10, 8);
    ctx.fillStyle = '#374151'; ctx.fillText('this event', 22, 259);
    ctx.strokeStyle = '#6b7280'; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(80, 256); ctx.lineTo(96, 256);
    ctx.stroke(); ctx.setLineDash([]);
    var x = 100, lab = 'cluster median of ';
    ctx.fillText(lab, x, 259);
    x += ctx.measureText(lab).width + 1;
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x + 4, 255.5, 3.5, 0, 2 * Math.PI); ctx.fill();
    x += 11;
    var name = head(d.k, d.cluster), room = 286 - x;
    if (ctx.measureText(name).width > room) {
      while (name.length > 2 && ctx.measureText(name + '\u2026').width > room) name = name.slice(0, -1);
      name += '\u2026';
    }
    ctx.fillStyle = '#374151'; ctx.fillText(name, x, 259);
    ctx.fillStyle = '#6b7280'; ctx.fillText('rank among the run\u2019s events: centre lowest, edge highest', 8, 12);
  }
  // ---- histograms of every feature (0.1.35; 0.1.37: 48 bins, y axis, Live preview, report section). Bins
  // are the same everywhere: HB over the 1st-99th percentile of all the run's values, values beyond go in
  // the end bins. Heights are shares of each group's own events, so a cluster and all events compare.
  var HB = 48;
  function histTarget(st) { return st.pin || (st.live ? st.hoverT : null) || null; }
  function histBins() {
    if (PV.hbins) return PV.hbins;
    var V = PV.man.values, F = PV.man.features.length, out = [];
    for (var f = 0; f < F; f++) {
      var v = [];
      for (var i = 0; i < V.length; i++) { var x = V[i][f]; if (x !== null && x !== undefined && isFinite(x)) v.push(x); }
      v.sort(function (a, b) { return a - b; });
      var q = function (p) { return v.length ? v[Math.min(v.length - 1, Math.max(0, Math.round(p * (v.length - 1))))] : 0; };
      var lo = q(0.01), hi = q(0.99);
      if (!(hi > lo)) { lo = v.length ? v[0] : 0; hi = v.length ? v[v.length - 1] : 1; }
      if (!(hi > lo)) { lo -= 0.5; hi += 0.5; }
      out.push({lo: lo, hi: hi});
    }
    return (PV.hbins = out);
  }
  function allIdx() {
    if (!PV.allIdx) { PV.allIdx = []; for (var i = 0; i < PV.man.values.length; i++) PV.allIdx.push(i); }
    return PV.allIdx;
  }
  function binOf(b, x) { return Math.max(0, Math.min(HB - 1, Math.floor((x - b.lo) / (b.hi - b.lo) * HB))); }
  function shares(f, idx) {
    var b = histBins()[f], V = PV.man.values, c = [], n = 0;
    for (var k = 0; k < HB; k++) c.push(0);
    for (var j = 0; j < idx.length; j++) {
      var x = V[idx[j]][f];
      if (x === null || x === undefined || !isFinite(x)) continue;
      c[binOf(b, x)]++; n++;
    }
    return c.map(function (x) { return n ? x / n : 0; });
  }
  function rgbOf(col) {
    var h = String(col).replace('#', '');
    return h.length === 6 ? [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)] : [100, 116, 139];
  }
  function pctTxt(x) { var p = 100 * x; return (p >= 10 ? p.toFixed(0) : p.toFixed(1)) + '%'; }
  // one histogram in the box (x, y, w, h): title on top, y axis "% of events" on the left, the value range
  // under it. fa: all events' shares; fc: the cluster's (or null); col: its color; pv: the event's value
  function histPlot(ctx, x, y, w, h, f, fa, fc, col, pv) {
    var b = histBins()[f], lab = String((PV.man.feature_labels || PV.man.features)[f] || PV.man.features[f]);
    var L = 34, T = 14, Bm = 12, X0 = x + L, W = w - L - 4, top = y + T + 6, bh = h - T - 6 - Bm, base = top + bh;
    var mx = Math.max.apply(null, fa.concat(fc || [])) || 1, BW = W / HB, rgb = rgbOf(col);
    ctx.textBaseline = 'alphabetic'; ctx.textAlign = 'left';
    ctx.font = '10.5px sans-serif'; ctx.fillStyle = '#374151';
    var tl = lab + (pv !== null && pv !== undefined ? ':  ' + fmt(pv) : '');
    while (tl.length > 4 && ctx.measureText(tl).width > w - 4) tl = tl.slice(0, -2) + '…';
    ctx.fillText(tl, x + 2, y + 11);
    for (var k = 0; k < HB; k++) {
      var hh = fa[k] / mx * bh;
      ctx.fillStyle = fc ? '#e5e7eb' : 'rgba(' + rgb.join(',') + ',0.75)';
      ctx.fillRect(X0 + k * BW + 0.25, base - hh, Math.max(0.5, BW - 0.5), hh);
    }
    if (fc) for (k = 0; k < HB; k++) {
      var hc = fc[k] / mx * bh;
      ctx.fillStyle = 'rgba(' + rgb.join(',') + ',0.62)';
      ctx.fillRect(X0 + k * BW + 0.75, base - hc, Math.max(0.5, BW - 1.5), hc);
    }
    ctx.strokeStyle = '#9ca3af'; ctx.lineWidth = 1;                // axes
    ctx.beginPath(); ctx.moveTo(X0 - 0.5, top); ctx.lineTo(X0 - 0.5, base + 0.5); ctx.lineTo(X0 + W, base + 0.5); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(X0 - 3, top + 0.5); ctx.lineTo(X0, top + 0.5); ctx.stroke();
    ctx.font = '9px sans-serif'; ctx.fillStyle = '#6b7280';
    ctx.textAlign = 'right'; ctx.fillText(pctTxt(mx), X0 - 4, top + 7); ctx.fillText('0', X0 - 4, base + 1);
    ctx.save(); ctx.translate(x + 8, top + bh / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center';
    ctx.fillText('% of events', 0, 0); ctx.restore();
    ctx.textAlign = 'left'; ctx.fillText(fmt(b.lo), X0, base + 11);
    var hs = fmt(b.hi); ctx.fillText(hs, X0 + W - ctx.measureText(hs).width, base + 11);
    if (pv !== null && pv !== undefined && isFinite(pv)) {        // the event: a line and a triangle on top
      var xr = (pv - b.lo) / (b.hi - b.lo), xp = X0 + Math.max(0, Math.min(1, xr)) * W;
      ctx.strokeStyle = '#111827'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(xp, top - 1); ctx.lineTo(xp, base); ctx.stroke();
      ctx.fillStyle = '#111827'; ctx.beginPath();
      ctx.moveTo(xp - 4, top - 6); ctx.lineTo(xp + 4, top - 6); ctx.lineTo(xp, top); ctx.closePath(); ctx.fill();
      if (xr < 0 || xr > 1) { ctx.font = '9px sans-serif'; ctx.fillText(xr < 0 ? '← beyond' : 'beyond →', xr < 0 ? xp + 5 : xp - 48, top + 8); }
    }
  }
  var HROW = 92, HTOP = 30;
  function drawHistograms(st, t) {
    var P = st.P, cv = P.querySelector('.nt-ev-hist');
    if (!showHist) { cv.style.display = 'none'; return; }
    cv.style.display = 'block';
    var r = window.devicePixelRatio || 1, ctx = cv.getContext('2d');
    function msg(text) {
      cv.width = 290 * r; cv.height = 40 * r; cv.style.height = '40px';
      ctx.setTransform(r, 0, 0, r, 0, 0);
      ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, 290, 40);
      ctx.fillStyle = '#6b7280'; ctx.font = '12px sans-serif'; ctx.textBaseline = 'alphabetic'; ctx.fillText(text, 8, 24);
    }
    if (!PV.man) {
      msg('Loading the run’s feature values…');
      loadManifest().then(function () { Object.keys(evPanels).forEach(function (k) { renderPanel(evPanels[k]); }); },
                          function (e) { msg('No feature values: ' + (e && e.message || 'not available')); });
      return;
    }
    if (!PV.man.values) { msg('No feature values for histograms in this report.'); return; }
    var V = PV.man.values, F = PV.man.features.length, all = allIdx();
    var pos = t ? posOf(t.k, t.c) : null, pi = (t && pos) ? pointIndex(t) : null;
    var col = pos ? colorOf(t.k, t.c) : '#64748b';
    cv.setAttribute('data-shows', pos ? 'C' + t.c + ' K' + t.k : 'all');
    var H = HTOP + F * HROW + 4;
    cv.width = 290 * r; cv.height = H * r; cv.style.height = H + 'px';
    ctx.setTransform(r, 0, 0, r, 0, 0);
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, 290, H);
    ctx.textBaseline = 'alphabetic'; ctx.textAlign = 'left';
    ctx.font = 'bold 11px sans-serif'; ctx.fillStyle = '#111827';
    var title = pos ? head(t.k, t.c) + ' (K = ' + t.k + '): ' + pos.length + ' events' : 'All ' + V.length + ' events of the run';
    while (title.length > 4 && ctx.measureText(title).width > 280) title = title.slice(0, -2) + '…';
    ctx.fillText(title, 6, 13);
    ctx.font = '9.5px sans-serif'; ctx.fillStyle = '#6b7280';
    ctx.fillText(pos ? 'bars: the cluster · grey: all events · line: this event'
                     : 'point at or click a point for its cluster', 6, 25);
    for (var f = 0; f < F; f++) {
      histPlot(ctx, 4, HTOP + f * HROW, 284, HROW - 4, f, shares(f, all), pos ? shares(f, pos) : null, col,
               (pi != null && V[pi]) ? V[pi][f] : null);
    }
  }
  // ---- "Feature histograms" section (0.1.37): at the end of the Report tab (the report's K) and of Explore
  // other K (the K chosen there): all events, then each cluster. Show off hides it, leaves it out of the PDF
  // and of Download HTML.
  var HSEC_KEY = 'nanotag-show-hist-section', showHsec = true, hsSecs = [];
  try { showHsec = window.localStorage.getItem(HSEC_KEY) !== '0'; } catch (e) {}
  function histSection(tab, kOf) {
    var host = document.getElementById(tab);
    if (!host || (EXPORT && (R.hists === false || !DATA.manifest))) return;
    var sec = document.createElement('div');
    sec.className = 'nt-hs';
    sec.innerHTML = '<h2>Feature histograms<label class="nt-hs-toggle nt-med-toggle" title="Untick to hide this section; it is ' +
      'then also left out of Save as PDF' + (EXPORT ? '.' : ' and of Download HTML.') + '"><input type="checkbox" class="nt-hs-show"> ' +
      'Show</label></h2><div class="card nt-hs-body"></div>';
    host.appendChild(sec);
    var st = {sec: sec, body: sec.querySelector('.nt-hs-body'), kOf: kOf, drawn: null};
    var cb = sec.querySelector('.nt-hs-show');
    cb.checked = showHsec;
    cb.onchange = function () {
      showHsec = cb.checked;
      try { window.localStorage.setItem(HSEC_KEY, showHsec ? '1' : '0'); } catch (e) {}
      hsSecs.forEach(function (x) { x.sec.querySelector('.nt-hs-show').checked = showHsec; drawHsec(x); });
      exportHref();
    };
    hsSecs.push(st);
    drawHsec(st);
  }
  function drawHsec(st) {
    st.sec.classList.toggle('nt-hs-off', !showHsec);
    st.body.style.display = showHsec ? '' : 'none';
    if (!showHsec) return;
    var k = st.kOf();
    if (k == null) return;
    var want = k + '|' + JSON.stringify(names[String(k)] || {}) + '|' + paletteFor(k).join();
    if (st.drawn === want) return;
    st.drawn = want;
    st.body.innerHTML = '<div class="nt-note">Loading the run’s feature values…</div>';
    loadManifest().then(function () {
      if (st.drawn !== want) return;
      var L = labelsFor(k);
      if (!PV.man.values || !L) {
        st.drawn = null;
        st.body.innerHTML = '<div class="nt-note">' + (PV.man.values ? 'The clusters at K = ' + k + ' are not loaded yet.'
                                                                      : 'No feature values for histograms in this report.') + '</div>';
        return;
      }
      fillHsec(st, k, L);
    }, function (e) {
      st.drawn = null;
      st.body.innerHTML = '<div class="nt-note">Not available: ' + esc(e.message || '') + '</div>';
    });
  }
  function fillHsec(st, k, L) {
    var F = PV.man.features.length, all = allIdx(), n = all.length, B = st.body, W = 340, H = 170;
    B.innerHTML = '<div class="nt-note">K = ' + k + '. One histogram per feature, ' + HB + ' bins over the 1st–99th ' +
      'percentile of all ' + n + ' events (values beyond are counted in the end bins). Heights are the share of ' +
      'each group’s own events; grey behind a cluster: all events.</div>';
    var fa = [];
    for (var f = 0; f < F; f++) fa.push(shares(f, all));
    var groups = [{c: null, idx: all}];
    for (var c = 0; c < k; c++) groups.push({c: c, idx: posOf(k, c) || []});
    groups.forEach(function (g) {
      var row = document.createElement('div'); row.className = 'nt-hs-row';
      row.dataset.c = g.c == null ? 'all' : String(g.c);
      var t = document.createElement('div'); t.className = 'nt-hs-title';
      t.innerHTML = g.c == null ? 'All events <span class="nt-med-n">(n=' + n + ')</span>'
        : '<span class="nt-dot" style="background:' + colorOf(k, g.c) + '"></span>' + esc(label(k, g.c)).replace(/\n/g, ' · ') +
          ' <span class="nt-med-n">(n=' + g.idx.length + ', ' + (n ? (100 * g.idx.length / n).toFixed(1) : 0) + '%)</span>';
      row.appendChild(t);
      var plots = document.createElement('div'); plots.className = 'nt-hs-plots';
      for (var f = 0; f < F; f++) {
        var cv = document.createElement('canvas'), r = window.devicePixelRatio || 1;
        cv.width = W * r; cv.height = H * r; cv.style.width = W + 'px'; cv.style.height = H + 'px';
        var ctx = cv.getContext('2d'); ctx.setTransform(r, 0, 0, r, 0, 0);
        ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
        histPlot(ctx, 2, 2, W - 4, H - 4, f, fa[f], g.c == null ? null : shares(f, g.idx),
                 g.c == null ? '#64748b' : colorOf(k, g.c), null);
        plots.appendChild(cv);
      }
      row.appendChild(plots);
      B.appendChild(row);
    });
  }
  // the event as tagged: one row per channel (optical, optical ref, electrical), its span shaded in the
  // cluster's color, the landmarks as dots (O1-O3, R1-R3, E1-E4)
  function wrapText(ctx, text, x, y, w, lh) {
    var line = '';
    text.split(' ').forEach(function (word) {
      var t = line ? line + ' ' + word : word;
      if (ctx.measureText(t).width > w && line) { ctx.fillText(line, x, y); y += lh; line = word; } else line = t;
    });
    if (line) ctx.fillText(line, x, y);
  }
  function drawEvent(cv, d) {
    clearCanvas(cv);
    var ctx = cv.getContext('2d'), W = 290, H = 250, L = 40, Rm = 6, T = 6, B = 18;
    var tr = d.trace;
    if (!tr || !tr.channels || !tr.channels.length) {
      ctx.fillStyle = '#6b7280'; ctx.font = '12px sans-serif';
      if (EXPORT && DATA.previews_note && (d.status === 'ok' || d.status === 'changed')) {
        wrapText(ctx, DATA.previews_note, 10, 24, 270, 16);
        return;
      }
      ctx.fillText(d.status === 'ok' || d.status === 'changed' ? 'No signal available for this event.'
                                                                 : 'No graph: see the note below.', 10, 24);
      return;
    }
    var n = tr.channels.length, gap = 6, h = (H - T - B - gap * (n - 1)) / n;
    var X = function (t) { return L + (t - tr.t0) / Math.max(tr.t1 - tr.t0, 1e-9) * (W - L - Rm); };
    var col = colorOf(d.k, d.cluster), h6 = col.replace('#', '');
    var band = 'rgba(' + parseInt(h6.slice(0, 2), 16) + ',' + parseInt(h6.slice(2, 4), 16) + ',' +
               parseInt(h6.slice(4, 6), 16) + ',0.18)';
    var MC = {O: '#e11d48', R: '#16a34a', E: '#db2777'};
    tr.channels.forEach(function (ch, i) {
      var top = T + i * (h + gap), ys = ch.y.filter(function (v) { return v !== null; });
      ch.marks.forEach(function (m) { if (m.v !== null) ys.push(m.v); });
      if (!ys.length) return;
      var lo = Math.min.apply(null, ys), hi = Math.max.apply(null, ys), pad = (hi - lo) * 0.08 || 1;
      lo -= pad; hi += pad;
      var Y = function (v) { return top + h - (v - lo) / (hi - lo) * h; };
      ctx.fillStyle = band; ctx.fillRect(X(tr.a), top, Math.max(1, X(tr.b) - X(tr.a)), h);
      ctx.strokeStyle = '#e5e7eb'; ctx.lineWidth = 1; ctx.strokeRect(L, top, W - L - Rm, h);
      ctx.strokeStyle = '#1f3a8a'; ctx.lineWidth = 1; ctx.beginPath();
      var started = false;
      for (var j = 0; j < ch.t.length; j++) {
        var v = ch.y[j];
        if (v === null) { started = false; continue; }
        if (!started) { ctx.moveTo(X(ch.t[j]), Y(v)); started = true; } else ctx.lineTo(X(ch.t[j]), Y(v));
      }
      ctx.stroke();
      ch.marks.forEach(function (m) {
        if (m.v === null) return;
        ctx.fillStyle = MC[m.label[0]] || '#111'; ctx.beginPath(); ctx.arc(X(m.t), Y(m.v), 3, 0, 2 * Math.PI); ctx.fill();
        ctx.fillStyle = '#374151'; ctx.font = '9px sans-serif'; ctx.fillText(m.label, X(m.t) + 3, Y(m.v) - 3);
      });
      ctx.fillStyle = '#475569'; ctx.font = '9px sans-serif';
      ctx.save(); ctx.translate(10, top + h / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center';
      ctx.fillText(String(ch.name).slice(0, 14), 0, 0); ctx.restore();
      ctx.textAlign = 'right';
      ctx.fillText(fmt(hi - pad), L - 3, top + 8); ctx.fillText(fmt(lo + pad), L - 3, top + h - 2);
      ctx.textAlign = 'left';
    });
    ctx.fillStyle = '#475569'; ctx.font = '9px sans-serif';
    ctx.fillText(fmt(tr.t0) + ' s', L, H - 5);
    ctx.textAlign = 'right'; ctx.fillText(fmt(tr.t1) + ' s', W - Rm, H - 5); ctx.textAlign = 'left';
  }
  // back from the cluster view: #explore-K<k> opens the Explore tab at that K
  function openFromHash() {
    var m = /^#explore-K(\d+)$/.exec(window.location.hash || '');
    if (!m || typeof window.showReportTab !== 'function') return;
    var sel = document.getElementById('k-select');
    if (sel) { sel.value = m[1]; if (typeof window.updateExploreK === 'function') window.updateExploreK(); }
    window.showReportTab('explore');
  }

  // ---------------------------------------------------------------- Cluster median properties
  // At the end of the Report tab (at the report's K) and of Explore other K (at the K chosen there): an
  // overlay radar of every cluster's median ranks, then per cluster its median radar, its median feature
  // values and its most typical event (closest to the median ranks). "Show" off hides the section, leaves
  // it out of the PDF and of Download HTML.
  var MED_KEY = 'nanotag-show-medians', showMed = true, MED = {}, medSecs = [];
  var ALL_KEY = 'nanotag-medians-all', showAll = false;   // a second radar per card: every event, thin lines
  try { showMed = window.localStorage.getItem(MED_KEY) !== '0'; } catch (e) {}
  try { showAll = window.localStorage.getItem(ALL_KEY) === '1'; } catch (e) {}
  function loadMedians(k) {
    if (EXPORT) {
      var d = DATA.medians && DATA.medians[String(k)];
      return d ? Promise.resolve(d) : Promise.reject(new Error('not in this copy of the report'));
    }
    if (!MED[k]) {
      MED[k] = fetch((URLS.medians || ('/api/cluster/' + R.run_id + '/medians')) + '?k=' + k, {credentials: 'same-origin'})
        .then(function (r) { return r.json().then(function (d) { if (!r.ok) throw new Error(d.error || 'HTTP ' + r.status); return d; }); })
        .catch(function (e) { delete MED[k]; throw e; });
    }
    return MED[k];
  }
  function rgbaOf(col, a) {
    var h = String(col).replace('#', '');
    return 'rgba(' + parseInt(h.slice(0, 2), 16) + ',' + parseInt(h.slice(2, 4), 16) + ',' + parseInt(h.slice(4, 6), 16) + ',' + a + ')';
  }
  // a radar of ranks 0..1 on a W x H canvas; series: [{vals, color, fill}]
  function radarOn(cv, W, H, feats, series) {
    var ctx = cv.getContext('2d'), r = window.devicePixelRatio || 1;
    cv.width = W * r; cv.height = H * r; cv.style.width = W + 'px'; cv.style.height = H + 'px';
    ctx.setTransform(r, 0, 0, r, 0, 0);
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
    var n = feats.length;
    if (!n) return;
    var cx = W / 2, cy = H / 2 + 4, R0 = Math.min(W, H) / 2 - 46;
    var ang = function (i) { return -Math.PI / 2 + 2 * Math.PI * i / n; };
    var P = function (i, v) { return [cx + Math.cos(ang(i)) * R0 * v, cy + Math.sin(ang(i)) * R0 * v]; };
    ctx.strokeStyle = '#e5e7eb'; ctx.lineWidth = 1;
    [0.25, 0.5, 0.75, 1].forEach(function (q) {
      ctx.beginPath();
      for (var i = 0; i <= n; i++) { var p = P(i % n, q); if (i) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); }
      ctx.stroke();
    });
    ctx.fillStyle = '#374151'; ctx.font = '10px sans-serif'; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    for (var i = 0; i < n; i++) {
      var e = P(i, 1);
      ctx.strokeStyle = '#e5e7eb'; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(e[0], e[1]); ctx.stroke();
      var lp = P(i, 1.12), c = Math.cos(ang(i)), txt = String(feats[i]).slice(0, 14), w = ctx.measureText(txt).width;
      var x0 = Math.abs(c) < 0.25 ? lp[0] - w / 2 : (c > 0 ? lp[0] : lp[0] - w);
      ctx.fillText(txt, Math.max(3, Math.min(W - 3 - w, x0)), lp[1]);
    }
    series.forEach(function (s) {
      var pts = [];
      (s.vals || []).forEach(function (v, i) { if (v !== null && v !== undefined) pts.push(P(i, v)); });
      if (!pts.length) return;
      ctx.beginPath();
      pts.forEach(function (p, j) { if (j) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); });
      ctx.closePath();
      if (s.fill) { ctx.fillStyle = rgbaOf(s.color, 0.22); ctx.fill(); }
      ctx.setLineDash(s.dash || []);
      ctx.strokeStyle = s.alpha ? rgbaOf(s.color, s.alpha) : s.color;
      ctx.lineWidth = s.width || (s.fill ? 1.6 : 2); ctx.stroke();
      ctx.setLineDash([]);
      if (s.width) return;                                // thin lines: no points
      pts.forEach(function (p) { ctx.fillStyle = s.color; ctx.beginPath(); ctx.arc(p[0], p[1], 2.3, 0, 2 * Math.PI); ctx.fill(); });
    });
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = '#6b7280'; ctx.font = '9.5px sans-serif';
    ctx.fillText(series.title || 'median rank among the run’s events: centre lowest, edge highest', 6, 12);
  }
  function medSection(tab, kOf, where) {
    var host = document.getElementById(tab);
    if (!host || (EXPORT && !DATA.medians)) return;
    var sec = document.createElement('div');
    sec.className = 'nt-med'; sec.dataset.where = where;
    var h = document.createElement('h2');
    h.appendChild(document.createTextNode('Cluster median properties'));
    var lab = document.createElement('label');
    lab.className = 'nt-med-toggle';
    lab.title = 'Untick to hide this section; it is then also left out of Save as PDF' + (EXPORT ? '.' : ' and of Download HTML.');
    lab.innerHTML = '<input type="checkbox" class="nt-med-show"> Show';
    h.appendChild(lab);
    var lab2 = document.createElement('label');
    lab2.className = 'nt-med-toggle';
    lab2.title = 'Adds a second radar to each card with every event of the cluster as a thin line, to spot outliers.';
    lab2.innerHTML = '<input type="checkbox" class="nt-med-all"> Show all events';
    h.appendChild(lab2);
    var body = document.createElement('div');
    body.className = 'card nt-med-body';
    sec.appendChild(h); sec.appendChild(body);
    host.appendChild(sec);
    var st = {sec: sec, body: body, kOf: kOf, drawn: null};
    var cb = lab.querySelector('input');
    cb.checked = showMed;
    cb.onchange = function () {
      showMed = cb.checked;
      try { window.localStorage.setItem(MED_KEY, showMed ? '1' : '0'); } catch (e) {}
      medSecs.forEach(function (x) { x.sec.querySelector('.nt-med-show').checked = showMed; drawMed(x); });
      exportHref();
    };
    var ab = lab2.querySelector('input');
    ab.checked = showAll; ab.disabled = !showMed;
    ab.onchange = function () {
      showAll = ab.checked;
      try { window.localStorage.setItem(ALL_KEY, showAll ? '1' : '0'); } catch (e) {}
      medSecs.forEach(function (x) { x.sec.querySelector('.nt-med-all').checked = showAll; drawMed(x); });
    };
    medSecs.push(st);
    drawMed(st);
  }
  function drawMed(st) {
    st.sec.classList.toggle('nt-med-off', !showMed);
    st.body.style.display = showMed ? '' : 'none';
    st.sec.querySelector('.nt-med-all').disabled = !showMed;
    if (!showMed) return;
    var k = st.kOf();
    if (k == null) return;
    var want = k + '|' + JSON.stringify(names[String(k)] || {}) + '|' + paletteFor(k).join() + '|' + showAll;
    if (st.drawn === want) return;
    st.drawn = want;
    st.body.innerHTML = '<div class="nt-note">Loading the clusters at K = ' + k + '…</div>';
    loadMedians(k).then(function (d) {
      if (st.drawn !== want) return;
      fillMed(st, d);
      if (showAll) {
        loadManifest().then(function (m) { if (st.drawn === want) fillAll(st, d, m); },
          function (e) { if (st.drawn === want) fillAll(st, d, null, e.message); });
      }
    }, function (e) {
      st.drawn = null;
      st.body.innerHTML = '<div class="nt-note">Not available: ' + esc(e.message) + '</div>';
    });
  }
  function fmtV(v) { return (v === null || v === undefined) ? '-' : String(parseFloat(Number(v).toPrecision(4))); }
  function qcUrl(k, c) {
    if (EXPORT || !URLS.qc || !R.qc_set) return null;
    return URLS.qc + '?set=' + R.qc_set + '&run=' + R.run_id + '&k=' + k + (c == null ? '' : '&cluster=' + c);
  }
  function fillMed(st, d) {
    var k = d.k, B = st.body;
    B.innerHTML = '';
    var qa = qcUrl(k, null);
    if (qa) {
      var q = document.createElement('div'); q.className = 'nt-med-qc';
      q.innerHTML = '<a class="nt-tool" target="_blank" href="' + qa + '" title="Open quality control on this run\u2019s events: ' +
        'flagged ones first, then the events farthest from their cluster\u2019s median">🔍 Send to QC: all clusters at K = ' + k + '</a>';
      B.appendChild(q);
    }
    var note = document.createElement('div'); note.className = 'nt-note';
    note.textContent = 'K = ' + k + '. Each radar shows the median rank of every feature among all ' + d.n +
      ' events of the run (centre lowest, edge highest). The example under it is the cluster’s most typical ' +
      'event: the one whose ranks are closest to the cluster’s median ranks.';
    B.appendChild(note);
    // all clusters in one radar
    var ov = document.createElement('div'); ov.className = 'nt-med-overlay';
    var cv = document.createElement('canvas'); ov.appendChild(cv);
    var leg = document.createElement('div'); leg.className = 'nt-med-legend';
    d.clusters.forEach(function (c) {
      var row = document.createElement('div');
      row.innerHTML = '<span class="nt-dot" style="background:' + colorOf(k, c.c) + '"></span>' +
        esc(label(k, c.c)).replace(/\n/g, '<br>') + ' <span class="nt-med-n">(n=' + c.n + ', ' + c.pct + '%)</span>';
      leg.appendChild(row);
    });
    ov.appendChild(leg);
    B.appendChild(ov);
    radarOn(cv, 420, 360, d.features, d.clusters.map(function (c) { return {vals: c.rank, color: colorOf(k, c.c), fill: false}; }));
    var grid = document.createElement('div'); grid.className = 'nt-med-grid';
    d.clusters.forEach(function (c) {
      var card = document.createElement('div'); card.className = 'nt-med-card';
      var t = document.createElement('div'); t.className = 'nt-med-title';
      t.innerHTML = '<span class="nt-dot" style="background:' + colorOf(k, c.c) + '"></span>' +
        esc(label(k, c.c)).replace(/\n/g, '<br>') + ' <span class="nt-med-n">n=' + c.n + ' (' + c.pct + '%)</span>';
      var qc = qcUrl(k, c.c);
      if (qc) t.innerHTML += ' <a class="nt-med-qcl" target="_blank" href="' + qc + '" title="Open quality control on this cluster: ' +
        'flagged events first, then the ones farthest from its median">🔍 Send to QC</a>';
      card.appendChild(t);
      var rc = document.createElement('canvas'); card.appendChild(rc);
      radarOn(rc, 290, 250, d.features, [{vals: c.rank, color: colorOf(k, c.c), fill: true}]);
      if (showAll) {
        var ac = document.createElement('div'); ac.className = 'nt-med-all-box'; ac.dataset.c = c.c;
        ac.innerHTML = '<div class="nt-note">Loading the events…</div>';
        card.appendChild(ac);
      }
      var tb = document.createElement('table'); tb.className = 'nt-med-table';
      tb.innerHTML = '<tr><th>feature</th><th>median</th></tr>' + d.features.map(function (f, i) {
        return '<tr><td>' + esc(d.feature_labels[i] || f) + '</td><td>' + fmtV(c.value[i]) + '</td></tr>';
      }).join('');
      card.appendChild(tb);
      var ex = document.createElement('div'); ex.className = 'nt-med-ex';
      if (c.example && c.example.trace) {
        var h = document.createElement('div'); h.className = 'nt-med-exh';
        h.textContent = 'Most typical event: event ' + c.example.event.event_no + ' · ' + c.example.event.file_name;
        ex.appendChild(h);
        var ec = document.createElement('canvas'); ec.className = 'nt-ev-canvas'; ex.appendChild(ec);
        drawEvent(ec, {trace: expandTrace(c.example.trace), status: 'ok', k: k, cluster: c.c});
      } else {
        ex.innerHTML = '<div class="nt-note">No example event available' + (c.n ? '' : ' (empty cluster)') + '.</div>';
      }
      card.appendChild(ex);
      grid.appendChild(card);
    });
    B.appendChild(grid);
  }
  // "Show all events": every event of the cluster as a thin line over its median (dashed), to spot outliers
  function fillAll(st, d, man, err) {
    var k = d.k;
    Array.prototype.forEach.call(st.body.querySelectorAll('.nt-med-all-box'), function (box) {
      var c = d.clusters[+box.dataset.c];
      box.innerHTML = '';
      if (!man || !man.ranks || !c.members) {
        box.innerHTML = '<div class="nt-note">All events: not available' + (err ? ' (' + esc(err) + ')' : '') + '.</div>';
        return;
      }
      var cv = document.createElement('canvas'); box.appendChild(cv);
      var col = colorOf(k, c.c), alpha = c.n > 500 ? 0.12 : (c.n > 100 ? 0.22 : 0.4);
      var series = c.members.map(function (i) { return {vals: man.ranks[i], color: col, width: 0.6, alpha: alpha}; });
      series.push({vals: c.rank, color: '#111827', width: 1.4, dash: [4, 3]});
      series.title = 'all ' + c.n + ' events (thin lines); dashed: the median';
      radarOn(cv, 290, 250, d.features, series);
    });
  }
  function exportHref() {
    var a = document.getElementById('nt-export-btn'), q = [];
    if (!showMed) q.push('medians=0');
    if (!showHsec) q.push('hists=0');
    if (!showSrc) q.push('source=0');
    if (a && URLS.export) a.href = URLS.export + (q.length ? '?' + q.join('&') : '');
  }

  // ---------------------------------------------------------------- experiment and data source (0.1.30)
  // The experiment's name under the report's title, and a "Data source" section first in the Report tab:
  // the annotation sets the run clustered (what made each: algorithm and checkpoint, QC corrections of,
  // clone of), the ABF files, each with its number of events in this run. "Show" off hides the section and
  // leaves it out of Save as PDF and Download HTML (the experiment's name stays).
  var SRC_KEY = 'nanotag-show-source', showSrc = true;
  try { showSrc = window.localStorage.getItem(SRC_KEY) !== '0'; } catch (e) {}
  function escH(x) { return String(x == null ? '' : x).replace(/[&<>"]/g, function (c) { return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]; }); }
  function experimentHead() {
    var src = R.source || {}, name = src.experiment || R.experiment;
    var h1 = document.querySelector('h1');
    if (!name || !h1 || document.querySelector('.nt-exp-head')) return;
    var d = document.createElement('div');
    d.className = 'nt-exp-head';
    d.innerHTML = '<span class="l">Experiment</span>' + escH(name) +
      (src.other_experiments && src.other_experiments.length ? ' <span class="o">and ' + src.other_experiments.map(escH).join(', ') + '</span>' : '');
    h1.parentNode.insertBefore(d, h1.nextSibling);
  }
  function sourceSection() {
    var src = R.source, host = document.getElementById('tab-report');
    if (!src || !host) return;
    var sec = document.createElement('div');
    sec.className = 'nt-src';
    var many = src.sets.length > 1;
    var h = '<h2>Data source<label class="nt-src-toggle" title="Untick to hide this section; it is then also left out of Save as PDF' +
      (EXPORT ? '.' : ' and of Download HTML.') + '"><input type="checkbox" class="nt-src-show"> Show</label></h2>' +
      '<div class="card nt-src-body"><div><b>Annotation set' + (many ? 's' : '') + '</b> (' + src.n + ' events clustered)</div><ul style="margin:2px 0 6px 18px;padding:0">' +
      src.sets.map(function (x) {
        return '<li><b>' + escH(x.name) + '</b>' + (x.about ? ' <span class="about">(' + escH(x.about) + ')</span>' : '') +
          ' · ' + x.n + ' events' + (x.experiment && x.experiment !== src.experiment ? ' · experiment ' + escH(x.experiment) : '') + '</li>';
      }).join('') + '</ul>' +
      (src.conditions && src.conditions.length ? '<div>Conditions clustered: <b>' + src.conditions.map(escH).join(', ') + '</b></div>' : '') +
      '<div style="margin-top:4px"><b>Files</b> (' + src.files.length + ')</div><table><tr><th>ABF file</th><th>Condition</th><th>Events</th>' +
      (many ? '<th>Set</th>' : '') + '</tr>' +
      src.files.map(function (f) {
        return '<tr><td>' + escH(f.file) + '</td><td>' + escH(f.condition || '') + '</td><td class="n">' + f.n + '</td>' +
          (many ? '<td>' + f.sets.map(escH).join(', ') + '</td>' : '') + '</tr>';
      }).join('') + '</table></div>';
    sec.innerHTML = h;
    host.insertBefore(sec, host.firstChild);
    var cb = sec.querySelector('.nt-src-show'), body = sec.querySelector('.nt-src-body');
    function apply() { sec.classList.toggle('nt-src-off', !showSrc); body.style.display = showSrc ? '' : 'none'; }
    cb.checked = showSrc;
    cb.onchange = function () {
      showSrc = cb.checked;
      try { window.localStorage.setItem(SRC_KEY, showSrc ? '1' : '0'); } catch (e) {}
      apply(); exportHref();
    };
    apply();
  }
  function setupMedians() {
    medSection('tab-report', function () { return VK; }, 'report');
    medSection('tab-explore', exploreK, 'explore');
    histSection('tab-report', function () { return VK; });
    histSection('tab-explore', exploreK);
    exportHref();
  }

  // ---------------------------------------------------------------- 🎨 Reassign colors
  var panel = null;
  function closePanel() { if (panel) { panel.remove(); panel = null; } }
  document.addEventListener('click', function (e) {
    if (panel && !panel.contains(e.target)) closePanel();
  });
  document.addEventListener('keydown', function (e) { if (e.key === 'Escape') closePanel(); });
  function colorPanel(anchor, k) {
    closePanel();
    if (k == null) return;
    panel = document.createElement('div');
    panel.className = 'nt-panel';
    panel.onclick = function (e) { e.stopPropagation(); };
    document.body.appendChild(panel);
    var r = anchor.getBoundingClientRect();
    panel.style.left = Math.max(8, Math.min(r.left + window.scrollX, window.scrollX + document.documentElement.clientWidth - 580)) + 'px';
    panel.style.top = (r.bottom + window.scrollY + 6) + 'px';
    fillPanel(k);
  }
  function fillPanel(k) {
    if (!panel) return;
    panel.textContent = '';
    var h = document.createElement('h3'); h.textContent = 'Cluster colors at K = ' + k;
    panel.appendChild(h);
    var n = document.createElement('div'); n.className = 'nt-note';
    n.textContent = 'Click a color for each cluster (or pick any color with the last box). Saved at once, for everyone.';
    panel.appendChild(n);
    for (var c = 0; c < k; c++) (function (c) {
      var row = document.createElement('div'); row.className = 'nt-row';
      var lab = document.createElement('span'); lab.className = 'nt-lab';
      var dot = document.createElement('span'); dot.className = 'nt-dot'; dot.style.background = colorOf(k, c);
      lab.appendChild(dot); lab.appendChild(document.createTextNode(label(k, c)));
      row.appendChild(lab);
      var cur = colorOf(k, c).toUpperCase();
      CHOICES.forEach(function (col) {
        var b = document.createElement('button');
        b.type = 'button'; b.className = 'nt-chip' + (col.toUpperCase() === cur ? ' on' : '');
        b.style.background = col; b.title = col;
        b.onclick = function () { pick(k, c, col); };
        row.appendChild(b);
      });
      var any = document.createElement('input');
      any.type = 'color'; any.value = cur.toLowerCase(); any.title = 'Any color';
      any.onchange = function () { pick(k, c, any.value); };
      row.appendChild(any);
      if ((colors[String(k)] || {})[String(c)]) {
        var d = document.createElement('button');
        d.type = 'button'; d.className = 'nt-link'; d.textContent = 'default';
        d.onclick = function () { pick(k, c, ''); };
        row.appendChild(d);
      }
      panel.appendChild(row);
    })(c);
    var foot = document.createElement('div'); foot.className = 'nt-row'; foot.style.marginTop = '10px';
    var rs = document.createElement('button'); rs.type = 'button'; rs.className = 'nt-tool'; rs.textContent = 'Reset all to defaults';
    rs.onclick = function () { setBusy(); saveColor(k, null, null, true).then(function () { fillPanel(k); }); };
    var cl = document.createElement('button'); cl.type = 'button'; cl.className = 'nt-tool'; cl.textContent = 'Close';
    cl.onclick = closePanel;
    var st = document.createElement('span'); st.id = 'nt-panel-status'; st.className = 'nt-note';
    foot.appendChild(rs); foot.appendChild(cl); foot.appendChild(st);
    panel.appendChild(foot);
  }
  function setBusy() { var s = document.getElementById('nt-panel-status'); if (s) s.textContent = 'saving…'; }
  function pick(k, c, col) {
    setBusy();
    saveColor(k, c, col).then(function () { fillPanel(k); });
  }
  function reportTools() {
    var t = document.querySelector('table.kbreak-table');
    if (!t || document.getElementById('nt-kb-tools')) return;
    var bar = document.createElement('div'); bar.className = 'nt-toolbar'; bar.id = 'nt-kb-tools';
    var cb = document.createElement('button');
    cb.type = 'button'; cb.className = 'nt-tool'; cb.textContent = '🎨 Reassign colors (K = ' + VK + ')';
    cb.title = 'Colors of the clusters at K = ' + VK + ', used everywhere in this report. Colors at another K: Explore other K.';
    cb.onclick = function (e) { e.stopPropagation(); colorPanel(cb, VK); };
    bar.appendChild(cb);
    var tip = document.createElement('span'); tip.className = 'nt-note';
    tip.textContent = '✎ names a cluster (type \\n for a new line), ✎² sets its second line.';
    bar.appendChild(tip);
    t.parentNode.insertBefore(bar, t);
  }
  function chosenBanner() {
    if (!R.chosen || document.getElementById('nt-chosen-banner')) return;
    var b = document.createElement('div'); b.className = 'nt-banner'; b.id = 'nt-chosen-banner';
    if (EXPORT) b.innerHTML = 'This report is drawn at the <b>chosen K = ' + VK + '</b>. The sequential bootstrap LRT ' +
      'recommended K = ' + R.recommended_k + '.';
    else b.innerHTML = 'This report is drawn at your <b>chosen K = ' + VK + '</b>. The sequential bootstrap LRT recommended ' +
      '<a href="' + esc(URLS.report) + '">K = ' + R.recommended_k + '</a>. Results at K = ' + VK + ': ' +
      '<a href="' + esc(URLS.zip) + '">all outputs (ZIP)</a> · <a href="' + esc(URLS.labels) + '">labels CSV</a>.';
    var nav = document.querySelector('.tabs-nav');
    if (nav) nav.parentNode.insertBefore(b, nav);
  }

  function exportButton() {
    var pdf = document.getElementById('save-pdf-btn');
    if (EXPORT || !URLS.export || !pdf || document.getElementById('nt-export-btn')) return;
    var a = document.createElement('a');
    a.id = 'nt-export-btn'; a.className = 'nt-tool nt-export'; a.href = URLS.export;
    a.textContent = '⬇ Download HTML';
    a.title = 'This report at K = ' + VK + ' as one HTML file to send to people without a NanoTag account: ' +
      '3D plots, Explore other K, event previews and radar work offline. Leaves out renaming, colors and View in Tagger.';
    a.onclick = function () {
      var t = a.textContent;
      a.textContent = '⬇ Preparing…';
      setTimeout(function () { a.textContent = t; }, 8000);
    };
    pdf.parentNode.insertBefore(a, pdf.nextSibling);
  }
  function drawAll() {
    drawKbreak(); drawExplore(); drawFigs(); drawPlots();
    medSecs.forEach(drawMed);
    hsSecs.forEach(drawHsec);
    Object.keys(evPanels).forEach(function (k) { renderPanel(evPanels[k]); });
  }

  var origK = window.updateExploreK;
  if (typeof origK === 'function') {
    window.updateExploreK = function () {
      var r = origK.apply(this, arguments);
      drawExplore();
      medSecs.forEach(drawMed);
      hsSecs.forEach(drawHsec);
      var ek = evPanels.exploreK3d;
      if (ek && (ek.pin || !ek.live)) { ek.live = true; pinTo(ek, null); }
      return r;
    };
  }
  var origTab = window.showReportTab;
  if (typeof origTab === 'function') {
    window.showReportTab = function (name) {
      var r = origTab.apply(this, arguments);
      closePanel();
      if (name === 'explore') setTimeout(onExploreShown, 0);
      return r;
    };
  }
  var origAxis = window.updateAxis3D;
  if (typeof origAxis === 'function') {
    window.updateAxis3D = function () { var r = origAxis.apply(this, arguments); explorerTips(); return r; };
  }
  function markSample() {
    Array.prototype.forEach.call(document.querySelectorAll('.meta'), function (m) {
      if (/^\s*Sample:/.test(m.textContent)) m.classList.add('nt-sample');
    });
  }
  function start() {
    markSample();
    experimentHead(); sourceSection();
    if (!EXPORT) reportTools();
    exploreTools(); chosenBanner(); exportButton(); setupMedians();
    setupEventPanel('explorer3d'); setupEventPanel('exploreK3d');
    drawAll(); openFromHash();
    if (showGraph) setTimeout(prefetch, 300);
  }
  if (document.readyState === 'loading') {
    // after the report's own DOMContentLoaded handler has filled the Explore table
    window.addEventListener('DOMContentLoaded', function () { setTimeout(start, 0); });
  } else { start(); }
})();
