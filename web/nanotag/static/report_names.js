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
//   * the 3D plots keep rotating: the print snapshot of the 3D Explorer is drawn from the live plot only
//     when printing (no hidden copy of the plot per change), plots are not updated in the middle of a
//     drag, and the Explore tab's plot is sized when that tab is first shown.
(function () {
  var R = window.NANOTAG_REPORT;
  if (!R) return;
  var names = R.names || {}, colors = R.colors || {}, figs = R.figs || {};
  var VK = R.final_k;                         // the K this report page is drawn at
  var URLS = R.urls || {};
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
    '@media print{.nt-edit,.nt-tool,.nt-toolbar,.nt-banner,.nt-panel{display:none !important}' +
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
    td.appendChild(pencil(td, k, c, 1, tail));
    td.appendChild(pencil(td, k, c, 2, tail));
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
  var pressed = false, pending = false;
  document.addEventListener('pointerdown', function (e) {
    if (e.target && e.target.closest && e.target.closest('.js-plotly-plot')) pressed = true;
  }, true);
  function release() { if (pressed) { pressed = false; if (pending) { pending = false; drawPlots(); } } }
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
  function drawPlots() {
    if (pressed) { pending = true; return; }
    try {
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
    bar.appendChild(cb); bar.appendChild(a);
    sel.parentNode.appendChild(bar);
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
    fetch(URLS.explore || ('/api/cluster/' + R.run_id + '/explore'), {credentials: 'same-origin'})
      .then(function (r) { return r.json().then(function (d) { if (!r.ok) throw new Error(d.error || 'HTTP ' + r.status); return d; }); })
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
    var xs = [], ys = [], zs = [], tx = [];
    gd.data.forEach(function (t, i) {
      var m = /^C(\d+)/.exec(gd._ntOrig ? gd._ntOrig[i].name : t.name), idx = idxOf(TRACE_K[i], +m[1]);
      xs.push(idx.map(function (j) { return EX.X[xf][j]; }));
      ys.push(idx.map(function (j) { return EX.X[yf][j]; }));
      zs.push(idx.map(function (j) { return EX.X[zf][j]; }));
      tx.push(idx.map(function (j) {
        return esc(EX.files[EX.file_of[j]]) + ', row ' + EX.row[j] + EX.features.map(function (f) {
          return '<br>' + esc(f) + ': ' + fmt(EX.X[f][j]);
        }).join('');
      }));
    });
    window.Plotly.restyle(gd, {x: xs, y: ys, z: zs, text: tx, hoverinfo: 'text'});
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
    b.innerHTML = 'This report is drawn at your <b>chosen K = ' + VK + '</b>. The sequential bootstrap LRT recommended ' +
      '<a href="' + esc(URLS.report) + '">K = ' + R.recommended_k + '</a>. Results at K = ' + VK + ': ' +
      '<a href="' + esc(URLS.zip) + '">all outputs (ZIP)</a> · <a href="' + esc(URLS.labels) + '">labels CSV</a>.';
    var nav = document.querySelector('.tabs-nav');
    if (nav) nav.parentNode.insertBefore(b, nav);
  }

  function drawAll() { drawKbreak(); drawExplore(); drawFigs(); drawPlots(); }

  var origK = window.updateExploreK;
  if (typeof origK === 'function') {
    window.updateExploreK = function () { var r = origK.apply(this, arguments); drawExplore(); return r; };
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
  function start() { reportTools(); exploreTools(); chosenBanner(); drawAll(); }
  if (document.readyState === 'loading') {
    // after the report's own DOMContentLoaded handler has filled the Explore table
    window.addEventListener('DOMContentLoaded', function () { setTimeout(start, 0); });
  } else { start(); }
})();
