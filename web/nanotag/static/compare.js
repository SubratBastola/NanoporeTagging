/* NanoTag: Compare outputs (/compare). Annotation sets against a reference set (statistics per landmark and
   feature, events listed by disagreement, one event drawn per channel with every set's points), and two
   clustering runs (cross table, Sankey, agreement, cluster medians side by side). Read-only. */
(function () {
  'use strict';
  var B = window.NANOTAG_CMP || {}, U = B.urls || {}, Q = B.q || {};
  var REFC = '#191919', COLS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17'];
  var SEQ = ['#ffffff', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#0f4a96'];
  var LMF = {O1: 'event_start', O2: 'event_plateau', O3: 'event_end', E1: 'entry_base_t', E2: 'entry_peak_t',
             E3: 'exit_peak_t', E4: 'exit_base_t'};
  var OPTL = ['O1', 'O2', 'O3'], ELL = ['E1', 'E2', 'E3', 'E4'];
  function $(id) { return document.getElementById(id); }
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"]/g, function (c) { return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]; });
  }
  function qs(o) { return Object.keys(o).filter(function (k) { return o[k] != null && o[k] !== ''; })
    .map(function (k) { return k + '=' + encodeURIComponent(o[k]); }).join('&'); }
  function api(url) {
    return fetch(url, {credentials: 'same-origin'}).then(function (r) {
      return r.json().then(function (d) { if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status)); return d; });
    });
  }
  function f1(v, d) { return v == null || !isFinite(v) ? '–' : Number(v).toFixed(d == null ? 1 : d); }
  function sig(v) { return v == null || !isFinite(v) ? '–' : String(parseFloat(Number(v).toPrecision(4))); }
  function ms(v) {            // a time difference in ms -> "310 ms" / "4.2 ms" / "1.24 s"
    if (v == null || !isFinite(v)) return '–';
    var a = Math.abs(v);
    if (a >= 1000) return (v / 1000).toFixed(2) + ' s';
    return (a >= 10 ? String(Math.round(v)) : v.toFixed(1)) + ' ms';
  }
  function colorOf(i) { return i === 0 ? REFC : COLS[(i - 1) % COLS.length]; }
  function chip(c) { return '<span class="chip" style="background:' + c + '"></span>'; }

  // ---------------------------------------------------------------- tabs
  function tab(t) {
    $('t-sets').classList.toggle('on', t === 'sets'); $('t-runs').classList.toggle('on', t === 'runs');
    $('p-sets').style.display = t === 'sets' ? '' : 'none'; $('p-runs').style.display = t === 'runs' ? '' : 'none';
    MODE = t;
  }
  var MODE = Q.mode === 'runs' ? 'runs' : 'sets';
  $('t-sets').onclick = function () { tab('sets'); };
  $('t-runs').onclick = function () { tab('runs'); };

  // ---------------------------------------------------------------- annotation sets: controls
  var SETS = B.sets || [];
  function setById(id) { return SETS.find(function (s) { return s.id === id; }); }
  function specLabel(spec) {
    var p = String(spec).split(':'), s = setById(+p[0]);
    if (!s) return spec;
    return s.name + (p[1] === 'before' ? ' (before QC edits)' : '');
  }
  function entries(expId) {      // [{spec, label, group, s}] for the lists, the chosen experiment first
    var out = [];
    var order = SETS.slice().sort(function (a, b) {
      var ka = a.exp_id === expId ? 0 : 1, kb = b.exp_id === expId ? 0 : 1;
      return ka - kb || a.exp.localeCompare(b.exp) || a.id - b.id;
    });
    order.forEach(function (s) {
      if (expId && s.exp_id !== expId && !$('c-all').checked) return;
      var meta = (s.algo ? s.algo + ' · ' : '') + s.n + ' events' + (s.qc_of ? ' · QC corrections' : '');
      out.push({spec: String(s.id), label: s.name + ' — ' + meta, group: s.exp, s: s});
      if (s.qc) out.push({spec: s.id + ':before', label: s.name + ' (before QC edits)', group: s.exp, s: s});
    });
    return out;
  }
  function fillSetControls() {
    var exp = +$('c-exp').value || null, cur = $('c-ref').value, checked = selected();
    var es = entries(exp), groups = {}, gl = [];
    es.forEach(function (e) { if (!groups[e.group]) { groups[e.group] = []; gl.push(e.group); } groups[e.group].push(e); });
    $('c-ref').innerHTML = gl.map(function (g) {
      return '<optgroup label="' + esc(g) + '">' + groups[g].map(function (e) {
        return '<option value="' + e.spec + '">' + esc(e.label) + '</option>'; }).join('') + '</optgroup>';
    }).join('');
    if (cur && es.some(function (e) { return e.spec === cur; })) $('c-ref').value = cur;
    $('c-sets').innerHTML = gl.map(function (g) {
      return '<div class="g">' + esc(g) + '</div>' + groups[g].map(function (e) {
        var qcb = e.spec.endsWith(':before') ? '' : e.s.corrected_id ?
          '<a href="#" class="qcb" data-qc="' + e.s.id + '" data-corr="' + e.s.corrected_id + '" title="Compare this set with its QC corrections">What changed in QC</a>' :
          e.s.qc ? '<a href="#" class="qcb" data-qc="' + e.s.id + '" title="Compare this set before its QC edits with the set now">What changed in QC</a>' : '';
        return '<label><input type="checkbox" value="' + e.spec + '"' + (checked.indexOf(e.spec) >= 0 ? ' checked' : '') + '> ' +
          esc(e.label) + '</label>' + (qcb ? '<div style="margin:-2px 0 2px 22px">' + qcb + '</div>' : '');
      }).join('');
    }).join('') || '<span class="muted2">No annotation sets.</span>';
    Array.prototype.forEach.call(document.querySelectorAll('#c-sets a[data-qc]'), function (a) {
      a.onclick = function (ev) { ev.preventDefault(); whatChanged(+a.dataset.qc, a.dataset.corr ? +a.dataset.corr : null); };
    });
    Array.prototype.forEach.call(document.querySelectorAll('#c-sets input'), function (c) {
      c.onchange = function () { if (selected().length > 6) { c.checked = false; } };
    });
  }
  function selected() {
    return Array.prototype.map.call(document.querySelectorAll('#c-sets input:checked'), function (c) { return c.value; });
  }
  function whatChanged(sid, corr) {
    // with a QC_corrected_ set: the set against its corrections; else the set before its QC edits against now
    $('c-ref').value = corr ? String(sid) : sid + ':before';
    var want = String(corr || sid);
    Array.prototype.forEach.call(document.querySelectorAll('#c-sets input'), function (c) { c.checked = c.value === want; });
    runSets();
  }
  (function initSetControls() {
    var ex = $('c-exp');
    ex.innerHTML = '<option value="">all experiments</option>' + (B.exps || []).map(function (e) {
      return '<option value="' + e.id + '">' + esc(e.name) + '</option>'; }).join('');
    if (Q.exp) ex.value = Q.exp;
    var all = document.createElement('label');
    all.className = 'small'; all.style.display = 'block'; all.style.marginTop = '3px';
    all.innerHTML = '<input type="checkbox" id="c-all"> list sets of other experiments too';
    ex.parentNode.appendChild(all);
    ex.onchange = fillSetControls; $('c-all').onchange = fillSetControls;
    fillSetControls();
    if (Q.ref) $('c-ref').value = Q.ref;
    if (Q.sets) {
      var want = Q.sets.split(',');
      Array.prototype.forEach.call(document.querySelectorAll('#c-sets input'), function (c) { c.checked = want.indexOf(c.value) >= 0; });
    }
    $('c-go').onclick = function () { CELL = null; runSets(); };
  })();

  // ---------------------------------------------------------------- annotation sets: results
  var RES = null, CUR = -1, CELL = Q.cell || null, EV = null;
  function runSets() {
    var ref = $('c-ref').value, sets = selected().filter(function (x) { return x !== ref; });
    if (!ref || !sets.length) { $('c-out').innerHTML = '<p class="muted2">Pick a reference and at least one set to compare with it.</p>'; return; }
    var p = {ref: ref, sets: sets.join(','), cell: CELL};
    $('c-out').innerHTML = '<p class="muted2">Comparing…</p>';
    $('c-csv').style.display = ''; $('c-csv').href = U.csv + '?' + qs(p);
    try { history.replaceState(null, '', U.page + '?' + qs({mode: 'sets', exp: $('c-exp').value, ref: ref, sets: sets.join(','), cell: CELL})); } catch (e) {}
    api(U.sets + '?' + qs(p)).then(function (d) { RES = d; drawSets(); }, function (e) {
      $('c-out').innerHTML = '<p style="color:#b91c1c">Could not compare: ' + esc(e.message) + '</p>';
    });
  }
  function histSvg(h, total) {
    var W = 120, H = 22, n = h.length, mx = Math.max.apply(null, h.concat([1])), bw = W / n, out = '';
    h.forEach(function (c, i) {
      var hh = c ? Math.max(1.5, c / mx * (H - 2)) : 0;
      var lo = RES.hist_edges[i], hi = RES.hist_edges[i + 1];
      var lab = (i === 0 ? '< ' + hi : i === n - 1 ? '> ' + lo : lo + ' to ' + hi) + ' ms: ' + c;
      out += '<rect x="' + (i * bw + 1).toFixed(1) + '" y="' + (H - hh).toFixed(1) + '" width="' + (bw - 2).toFixed(1) + '" height="' +
        hh.toFixed(1) + '" rx="1" fill="' + (i === (n >> 1) ? '#9ca3af' : '#338ced') + '"><title>' + lab + '</title></rect>';
    });
    return '<svg width="' + W + '" height="' + H + '" role="img" aria-label="histogram of differences">' + out +
      '<line x1="' + (W / 2) + '" x2="' + (W / 2) + '" y1="0" y2="' + H + '" stroke="#d1d5db" stroke-dasharray="2 2"/></svg>';
  }
  function drawSets() {
    var d = RES, h = '';
    h += '<div class="cmp-sum"><span class="s">' + chip(REFC) + '<b>Reference:</b> ' + esc(d.ref.name) + ' · ' + d.ref.n + ' events' +
      (CELL ? ' (the events of one clustering cell)' : '') + '</span>';
    d.sets.forEach(function (s, i) {
      h += '<br><span class="s">' + chip(colorOf(i + 1)) + '<b>' + esc(s.name) + '</b> · found ' + s.matched + ' of ' + d.ref.n +
        (s.missing ? ' · <span style="color:#b91c1c">' + s.missing + ' not found</span>' : '') +
        (s.extra ? ' · ' + s.extra + ' extra (no reference event)' : '') +
        (s.review ? ' · ' + s.review + ' review required' : '') + (s.suppressed ? ' · ' + s.suppressed + ' suppressed' : '') + '</span>';
    });
    h += '</div><div class="cmp-blocks">';
    d.sets.forEach(function (s, i) {
      h += '<div><div style="font-size:13px;font-weight:600">' + chip(colorOf(i + 1)) + esc(s.name) + ' <span class="muted2" style="font-weight:400">minus reference</span></div>' +
        '<table class="cmp-t"><tr><th>point</th><th title="Share of the reference events that have this point, for which this set has it too">found</th>' +
        '<th>median |Δ|</th><th>90 % |Δ|</th><th title="Median difference: positive = later than the reference">median Δ</th>' +
        '<th>≤ 5 ms</th><th>≤ 10 ms</th><th>≤ 20 ms</th><th title="Points that differ by more than ' + d.changed_ms + ' ms">moved</th><th title="Histogram of the differences; bins at ±0.5, 2, 5, 10, 20, 50 ms, the middle bar (gray) is within ±0.5 ms">Δ −50 … +50 ms</th></tr>' +
        s.landmarks.map(function (l) {
          return '<tr><td>' + l.lab + '</td><td>' + (l.found_pct == null ? '–' : l.found_pct + ' %') + '</td><td>' + ms(l.med_abs) + '</td><td>' +
            ms(l.p90_abs) + '</td><td>' + (l.bias > 0 ? '+' : '') + ms(l.bias) + '</td><td>' + (l.n ? l.w5 + ' %' : '–') + '</td><td>' +
            (l.n ? l.w10 + ' %' : '–') + '</td><td>' + (l.n ? l.w20 + ' %' : '–') + '</td><td>' + (l.n ? l.changed + ' of ' + l.n : '–') + '</td><td>' +
            (l.n ? histSvg(l.hist) : '') + '</td></tr>';
        }).join('') + '</table>' +
        '<table class="cmp-t"><tr><th>feature</th><th>events</th><th>median Δ</th><th>median |Δ|</th></tr>' +
        s.features.map(function (f) {
          var u = f.unit ? ' ' + f.unit : '';
          return '<tr><td>' + esc(f.lab) + '</td><td>' + f.n + '</td><td>' + (f.med_d > 0 ? '+' : '') + sig(f.med_d) + u + '</td><td>' + sig(f.med_abs) + u + '</td></tr>';
        }).join('') + '</table></div>';
    });
    h += '</div>';
    h += '<div class="cmp-split"><div class="cmp-rows" id="c-rows"></div><div class="cmp-view"><div class="cmp-vhead" id="c-vhead"></div>' +
      '<div class="cmp-plot" id="c-plot"><canvas id="c-cv"></canvas></div><div class="cmp-times" id="c-times"></div></div></div>';
    h += '<div class="cmp-note">Events with the largest difference first (not found, or a point only one side has, at the top). ' +
      'Click one, or use ↑ ↓. Wheel zooms the plot, drag pans, double-click shows the whole event.</div>';
    $('c-out').innerHTML = h;
    $('c-rows').innerHTML = rowsTable(d.rows.length, false);
    Array.prototype.forEach.call(document.querySelectorAll('#c-rows tr[data-k]'), function (tr) {
      tr.onclick = function () { openRow(+tr.dataset.k); };
    });
    $('c-pdf-l').style.display = '';
    setupPlot();
    var start = 0;
    if (Q.focus) { var f = d.rows.findIndex(function (r) { return String(r.ref.id) === String(Q.focus); }); if (f >= 0) start = f; Q.focus = null; }
    if (d.rows.length) openRow(start);
  }
  function rowsTable(limit, full) {     // full: the whole file name (PDF)
    var d = RES;
    var t = '<table' + (full ? ' class="cmp-t"' : '') + '><tr><th>event</th>' + d.sets.map(function (s, i) {
      return '<th title="' + esc(s.name) + ': the largest difference over the points both have">' + chip(colorOf(i + 1)) +
        (full ? esc(s.name) + ': ' : '') + 'max |Δ|</th>'; }).join('') + '</tr>';
    d.rows.slice(0, limit).forEach(function (r, k) {
      t += '<tr data-k="' + k + '"><td title="' + esc(r.ref.file) + '">' + esc(r.ref.event_no) + ' · ' + esc(full ? r.ref.file : shortFile(r.ref.file)) + (r.ref.deleted ? ' (deleted)' : '') + '</td>' +
        r.cells.map(function (c) {
          if (!c) return '<td class="nf">not found</td>';
          var miss = c.only_one && c.only_one.length ? '<span class="nf" title="points only one of the two has: ' + c.only_one.join(', ') + '">' +
            (c.only_one.length > 2 ? c.only_one.length + ' pts' : c.only_one.join(' ')) + ' on one side</span>' : '';
          return '<td title="' + (c.worst ? 'largest difference: ' + c.worst : '') + '">' +
            (c.max_ms == null ? miss : ms(c.max_ms) + (miss ? ' · ' + miss : '')) + '</td>';
        }).join('') + '</tr>';
    });
    return t + '</table>';
  }
  function shortFile(f) { f = String(f || ''); var m = f.match(/^\d{4}_\d\d_\d\d_(\d{4})/); return m ? m[1] + f.slice(m[0].length, m[0].length + 14) : f.slice(0, 22); }
  function openRow(k) {
    if (!RES || k < 0 || k >= RES.rows.length) return;
    CUR = k;
    Array.prototype.forEach.call(document.querySelectorAll('#c-rows tr.cur'), function (x) { x.classList.remove('cur'); });
    var tr = document.querySelector('#c-rows tr[data-k="' + k + '"]');
    if (tr) { tr.classList.add('cur'); tr.scrollIntoView({block: 'nearest'}); }
    var r = RES.rows[k], specs = [RES.ref.spec].concat(RES.sets.map(function (s) { return s.spec; }));
    var ids = [r.ref.id].concat(r.cells.map(function (c) { return c ? c.id : ''; }));
    $('c-vhead').innerHTML = '<b>Event ' + esc(r.ref.event_no) + '</b> · ' + esc(r.ref.file) + ' <span class="muted2">(' + (k + 1) + ' of ' + RES.rows.length + ')</span>' +
      '<span style="margin-left:auto">' + [RES.ref.name].concat(RES.sets.map(function (s) { return s.name; })).map(function (n, i) {
        return '<span style="margin-left:10px;white-space:nowrap">' + chip(colorOf(i)) + esc(n) + '</span>'; }).join('') + '</span>';
    api(U.event + '?' + qs({specs: specs.join(','), ids: ids.join(',')})).then(function (d) {
      if (CUR !== k) return;
      EV = {events: d.events, tr: d.trace, full: d.trace ? [d.trace.t0, d.trace.t1] : null, rec: d.rec, range: null};
      drawEvent(); times();
    }, function (e) { $('c-times').innerHTML = '<p style="color:#b91c1c;padding:6px">' + esc(e.message) + '</p>'; });
  }
  function times() {
    var evs = EV.events, ref = evs[0];
    var h = '<table class="cmp-t"><tr><th>point</th>' + evs.map(function (e, i) {
      return '<th>' + chip(colorOf(i)) + (i ? 'time · Δ' : 'reference (s)') + '</th>'; }).join('') + '</tr>';
    OPTL.concat(ELL).forEach(function (lab) {
      var f = LMF[lab], t0 = ref && ref.times[f];
      h += '<tr><td>' + lab + '</td>' + evs.map(function (e, i) {
        if (!e) return '<td class="muted2">not found</td>';
        var t = e.times[f];
        if (t == null) return '<td class="muted2">–</td>';
        if (!i) return '<td>' + t.toFixed(4) + '</td>';
        return '<td>' + t.toFixed(4) + ' · ' + (t0 == null ? '–' : ((t - t0) > 0 ? '+' : '') + ms((t - t0) * 1000)) + '</td>';
      }).join('') + '</tr>';
    });
    [['duration', 'duration (s)'], ['OSC', 'OSC (%)'], ['RefOSC', 'RefOSC (%)'], ['entry spike', 'entry spike'], ['exit spike', 'exit spike']].forEach(function (m) {
      h += '<tr><td>' + m[1] + '</td>' + evs.map(function (e) { return '<td>' + (e ? sig(e.derived[m[0]]) : '–') + '</td>'; }).join('') + '</tr>';
    });
    h += '<tr><td>status</td>' + evs.map(function (e) {
      return '<td class="muted2">' + (!e ? '' : [e.review_required ? 'review required' : '', e.suppressed ? 'suppressed' : '', e.deleted ? 'deleted' : '']
        .filter(Boolean).join(', ')) + '</td>'; }).join('') + '</tr>';
    $('c-times').innerHTML = h + '</table>';
  }
  // ---- the event plot: one panel per channel, every set's points in its color
  var drag = null;
  function setupPlot() {
    var cv = $('c-cv');
    if (!cv || cv.dataset.ready) return;
    cv.dataset.ready = '1';
    cv.addEventListener('wheel', function (ev) {
      if (!EV || !EV.tr) return;
      ev.preventDefault();
      var G = geo(), t = G.T2(pos(ev)[0]), f = ev.deltaY > 0 ? 1.25 : 0.8;
      var a = t - (t - G.t0) * f, b = t + (G.t1 - t) * f;
      if (b - a < 1e-4) return;
      EV.tr.t0 = a; EV.tr.t1 = b; EV.range = [a, b]; drawEvent();
      clearTimeout(EV.zt); EV.zt = setTimeout(fetchRange, 250);
    }, {passive: false});
    cv.addEventListener('mousedown', function (ev) { if (EV && EV.tr) { drag = {x: pos(ev)[0], t0: EV.tr.t0, t1: EV.tr.t1}; cv.style.cursor = 'grabbing'; } });
    window.addEventListener('mousemove', function (ev) {
      if (!drag || !EV) return;
      var G = geo(), dt = (pos(ev)[0] - drag.x) / (G.R - G.L) * (drag.t1 - drag.t0);
      EV.tr.t0 = drag.t0 - dt; EV.tr.t1 = drag.t1 - dt; EV.range = [EV.tr.t0, EV.tr.t1]; drawEvent();
    });
    window.addEventListener('mouseup', function () { if (drag) { drag = null; $('c-cv').style.cursor = 'grab'; fetchRange(); } });
    cv.addEventListener('dblclick', function () { if (EV && EV.full) { EV.range = null; EV.tr.t0 = EV.full[0]; EV.tr.t1 = EV.full[1]; fetchRange(true); } });
    new ResizeObserver(function () { if (EV) drawEvent(); }).observe($('c-plot'));
  }
  function fetchRange(full) {
    if (!EV || !EV.rec) return;
    var rg = full ? EV.full : EV.range;
    if (!rg) return;
    api(U.trace + '?' + qs({rec: EV.rec, t0: rg[0], t1: rg[1]})).then(function (d) {
      if (!EV || !d.trace) return;
      if (!full && EV.range !== rg) return;
      EV.tr = d.trace; drawEvent();
    }, function () {});
  }
  function pos(ev) { var b = $('c-cv').getBoundingClientRect(); return [ev.clientX - b.left, ev.clientY - b.top]; }
  function geo(W, H) {
    var cv = $('c-cv'), tr = EV && EV.tr;
    if (W == null) { W = cv.clientWidth; H = cv.clientHeight; }
    var chs = tr ? tr.channels : [], L = 64, Rm = 12, T = 8, Bm = 24, gap = 8, n = Math.max(chs.length, 1);
    var hh = (H - T - Bm - gap * (n - 1)) / n, t0 = tr ? tr.t0 : 0, t1 = tr ? tr.t1 : 1;
    return {W: W, H: H, L: L, R: W - Rm, T: T, hh: hh, gap: gap, n: n, chs: chs, t0: t0, t1: t1,
            X: function (t) { return L + (t - t0) / (t1 - t0) * (W - Rm - L); },
            T2: function (x) { return t0 + (x - L) / (W - Rm - L) * (t1 - t0); },
            top: function (k) { return T + k * (hh + gap); }};
  }
  function drawEvent(target, W, H, scale) {
    var cv = target || $('c-cv'), r = scale || window.devicePixelRatio || 1;
    if (!cv || !EV) return;
    var G = target ? geo(W, H) : geo();
    cv.width = G.W * r; cv.height = G.H * r;
    var ctx = cv.getContext('2d'); ctx.setTransform(r, 0, 0, r, 0, 0);
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, G.W, G.H);
    if (!EV.tr) { ctx.fillStyle = '#6b7280'; ctx.font = '13px sans-serif'; ctx.fillText('The signal of this event cannot be shown.', 20, 30); return; }
    ctx.save(); ctx.beginPath(); ctx.rect(G.L, 0, G.R - G.L, G.H); ctx.clip();
    G.chs.forEach(function (ch, k) {
      var top = G.top(k), ys = ch.y.filter(function (v) { return v != null; });
      var lo = Math.min.apply(null, ys.length ? ys : [0]), hi = Math.max.apply(null, ys.length ? ys : [1]), pad = (hi - lo) * 0.06 || 1;
      ch._lo = lo - pad; ch._hi = hi + pad;
      var Y = function (v) { return top + G.hh - (v - ch._lo) / (ch._hi - ch._lo) * G.hh; };
      ctx.strokeStyle = '#e5e7eb'; ctx.lineWidth = 1; ctx.strokeRect(G.L, top, G.R - G.L, G.hh);
      ctx.strokeStyle = '#6b7f99'; ctx.lineWidth = 1; ctx.beginPath();
      var pen = false;
      for (var i = 0; i < ch.t.length; i++) {
        if (ch.y[i] == null) { pen = false; continue; }
        var x = G.X(ch.t[i]), y = Y(ch.y[i]);
        if (pen) ctx.lineTo(x, y); else { ctx.moveTo(x, y); pen = true; }
      }
      ctx.stroke();
      var labs = ch.role === 'elec' ? ELL : OPTL;
      EV.events.forEach(function (e, si) {
        if (!e) return;
        var col = colorOf(si);
        labs.forEach(function (lab) {
          var t = e.times[LMF[lab]];
          if (t == null) return;
          var x = G.X(t), txt = ch.role === 'optref' ? lab.replace('O', 'R') : lab;
          ctx.strokeStyle = col; ctx.lineWidth = si === 0 ? 2 : 1.6; ctx.setLineDash(si === 0 ? [] : [6, 3]);
          ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + G.hh); ctx.stroke(); ctx.setLineDash([]);
          ctx.font = '11px sans-serif';
          var w = ctx.measureText(txt).width + 6, ly = top + 2 + si * 15;
          ctx.fillStyle = '#fff'; ctx.fillRect(x - w / 2, ly, w, 13);
          ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.strokeRect(x - w / 2, ly, w, 13);
          ctx.fillStyle = '#191919'; ctx.fillText(txt, x - w / 2 + 3, ly + 10);
        });
      });
    });
    ctx.restore();
    ctx.fillStyle = '#374151'; ctx.font = '11px sans-serif';
    G.chs.forEach(function (ch, k) {
      var top = G.top(k);
      ctx.save(); ctx.translate(12, top + G.hh / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center';
      ctx.fillText(ch.name + (ch.units ? ' [' + ch.units + ']' : ''), 0, 0); ctx.restore();
      ctx.textAlign = 'right'; ctx.fillText(sig(ch._hi), G.L - 4, top + 10); ctx.fillText(sig(ch._lo), G.L - 4, top + G.hh - 2);
      ctx.textAlign = 'left';
    });
    ctx.fillText(G.t0.toFixed(4) + ' s', G.L, G.H - 7);
    ctx.textAlign = 'right'; ctx.fillText(G.t1.toFixed(4) + ' s', G.R, G.H - 7); ctx.textAlign = 'left';
  }
  document.addEventListener('keydown', function (ev) {
    if (MODE !== 'sets' || !RES) return;
    var tag = ev.target && ev.target.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if (ev.key === 'ArrowDown' || ev.key === 'ArrowRight') { openRow(CUR + 1); ev.preventDefault(); }
    else if (ev.key === 'ArrowUp' || ev.key === 'ArrowLeft') { openRow(CUR - 1); ev.preventDefault(); }
  });

  // ---------------------------------------------------------------- clustering runs
  var RUNS = B.runs || [], RR = null;
  function runById(id) { return RUNS.find(function (r) { return r.id === id; }); }
  (function initRuns() {
    var opts = RUNS.map(function (r) { return '<option value="' + r.id + '">' + esc(r.exp + ' / ' + r.name) + ' (K = ' + r.k + ')</option>'; }).join('');
    $('r-a').innerHTML = opts; $('r-b').innerHTML = opts;
    if (Q.a) $('r-a').value = Q.a;
    if (Q.b) $('r-b').value = Q.b; else if (RUNS.length > 1) $('r-b').selectedIndex = 1;
    function ks(sel, run, want) {
      var r = runById(+run.value), list = [];
      for (var k = 2; k <= Math.max(10, r ? r.k : 2); k++) list.push(k);
      sel.innerHTML = list.map(function (k) { return '<option value="' + k + '">' + k + (r && k === r.k ? ' (recommended)' : '') + '</option>'; }).join('');
      sel.value = want || (r ? r.k : 2);
    }
    ks($('r-ka'), $('r-a'), Q.ka); ks($('r-kb'), $('r-b'), Q.kb);
    $('r-a').onchange = function () { ks($('r-ka'), $('r-a')); };
    $('r-b').onchange = function () { ks($('r-kb'), $('r-b')); };
    $('r-go').onclick = runRuns;
    if (!RUNS.length) $('r-out').innerHTML = '<p class="muted2">No finished clustering runs yet.</p>';
  })();
  function runRuns() {
    var p = {a: $('r-a').value, b: $('r-b').value, ka: $('r-ka').value, kb: $('r-kb').value};
    if (!p.a || !p.b) return;
    try { history.replaceState(null, '', U.page + '?' + qs(Object.assign({mode: 'runs'}, p))); } catch (e) {}
    $('r-out').innerHTML = '<p class="muted2">Comparing…</p>';
    api(U.runs + '?' + qs(p)).then(function (d) { RR = d; drawRuns(); }, function (e) {
      $('r-out').innerHTML = '<p style="color:#b91c1c">Could not compare: ' + esc(e.message) + '</p>';
    });
  }
  function cname(side, c) { var d = RR[side]; return d.display && d.display[c] ? d.display[c].split('\n')[0] : 'C' + c; }
  function ccol(side, c) { var d = RR[side]; return d.colors && d.colors[c] || '#9ca3af'; }
  function drawRuns() {
    var d = RR, a = d.a, b = d.b, h = '';
    h += '<div class="cmp-sum"><b>A</b> ' + esc(a.name) + ' at K = ' + a.k + ' (' + a.n + ' events, <a href="' + esc(a.report) + '" target="_blank">report</a>) · ' +
      '<b>B</b> ' + esc(b.name) + ' at K = ' + b.k + ' (' + b.n + ' events, <a href="' + esc(b.report) + '" target="_blank">report</a>)<br>' +
      '<b>' + d.paired + '</b> events in both runs' + (d.same_events ? ' (the same events)' : ' (matched by file and window)') +
      ' · ' + d.only_a.reduce(function (x, y) { return x + y; }, 0) + ' only in A · ' + d.only_b.reduce(function (x, y) { return x + y; }, 0) + ' only in B' +
      '<br>Adjusted Rand index <b>' + (d.ari == null ? '–' : d.ari.toFixed(3)) + '</b> (1 = the same grouping, 0 = no better than chance) · ' +
      '<b>' + (d.agree == null ? '–' : d.agree + ' %') + '</b> of the paired events in corresponding clusters (each A cluster paired with one B cluster)</div>';
    var corr = {};
    d.assign.forEach(function (x) { corr[x[0] + ':' + x[1]] = 1; });
    h += '<h3 style="margin:10px 0 2px;font-size:15px">Events per cluster pair (rows A, columns B)</h3>' +
      '<div class="cmp-note">Shade: share of the row’s paired events. A ring marks the corresponding pairs. Click a cell to list its events.</div>' +
      '<table class="cmp-t heat"><tr><th>A \\ B</th>';
    for (var j = 0; j < b.k; j++) h += '<th style="text-align:center">' + chip(ccol('b', j)) + esc(cname('b', j)) + '</th>';
    h += '<th style="text-align:center">only in A</th><th>A total</th></tr>';
    d.table.forEach(function (row, i) {
      var tot = row.reduce(function (x, y) { return x + y; }, 0);
      h += '<tr><td>' + chip(ccol('a', i)) + esc(cname('a', i)) + '</td>';
      row.forEach(function (v, j) {
        var sh = tot ? v / tot : 0, lvl = v ? Math.min(SEQ.length - 1, 1 + Math.floor(sh * (SEQ.length - 1.01))) : 0;
        var dark = lvl >= 4;
        h += '<td class="c" data-ca="' + i + '" data-cb="' + j + '" title="' + esc(cname('a', i) + ' → ' + cname('b', j)) + ': ' + v + ' events (' + Math.round(100 * sh) + ' % of the row)" ' +
          'style="background:' + SEQ[lvl] + ';color:' + (dark ? '#fff' : '#191919') + (corr[i + ':' + j] ? '" data-corr="1' : '') + '">' +
          v + '<span class="sub">' + (v ? Math.round(100 * sh) + ' %' : '') + '</span></td>';
      });
      h += '<td class="c" data-ca="' + i + '" data-cb="" title="events of this A cluster that B did not cluster">' + d.only_a[i] + '</td><td>' + (tot + d.only_a[i]) + '</td></tr>';
    });
    h += '<tr><td>only in B</td>' + d.only_b.map(function (v, j) { return '<td class="c" data-ca="" data-cb="' + j + '" title="events of this B cluster that A did not cluster">' + v + '</td>'; }).join('') + '<td></td><td></td></tr>';
    h += '<tr><td>B total</td>' + d.only_b.map(function (v, j) {
      return '<td style="text-align:center">' + (d.table.reduce(function (x, row) { return x + row[j]; }, 0) + v) + '</td>'; }).join('') + '<td></td><td></td></tr></table>';
    h += '<div id="r-cell"></div>';
    if (U.plotly) h += '<h3 style="margin:14px 0 2px;font-size:15px">How the paired events move from A’s clusters to B’s</h3><div id="cmp-sankey"></div>';
    h += '<h3 style="margin:14px 0 2px;font-size:15px">Cluster medians</h3><div class="cmp-blocks">' + medTable('a') + medTable('b') + '</div>';
    $('r-out').innerHTML = h;
    Array.prototype.forEach.call(document.querySelectorAll('.heat td.c'), function (td) {
      td.onclick = function () {
        Array.prototype.forEach.call(document.querySelectorAll('.heat td.cur'), function (x) { x.classList.remove('cur'); });
        td.classList.add('cur'); cell(td.dataset.ca, td.dataset.cb);
      };
    });
    if (U.plotly) sankey();
    $('r-pdf').style.display = '';
    // the K lists: the values each run kept
    [['r-ka', a], ['r-kb', b]].forEach(function (x) {
      var sel = $(x[0]), side = x[1];
      if (!side.ks || !side.ks.length) return;
      sel.innerHTML = side.ks.map(function (k) { return '<option value="' + k + '">' + k + (k === side.final_k ? ' (recommended)' : '') + '</option>'; }).join('');
      sel.value = side.k;
    });
  }
  function medTable(side) {
    var d = RR[side], m = d.medians;
    if (!m) return '<div class="muted2">' + side.toUpperCase() + ': medians not available.</div>';
    return '<div><div style="font-size:13px;font-weight:600">' + side.toUpperCase() + ' · ' + esc(d.name) + ' at K = ' + d.k + '</div><table class="cmp-t"><tr><th>cluster</th><th>events</th>' +
      m.labels.map(function (l) { return '<th>' + esc(l) + '</th>'; }).join('') + '</tr>' +
      m.clusters.map(function (c) {
        return '<tr><td>' + chip(ccol(side, c.c)) + esc(cname(side, c.c)) + '</td><td>' + c.n + ' (' + c.pct + ' %)</td>' +
          c.value.map(function (v) { return '<td>' + sig(v) + '</td>'; }).join('') + '</tr>';
      }).join('') + '</table></div>';
  }
  function sankey() {
    function go() {
      var d = RR, a = d.a, b = d.b, src = [], dst = [], val = [], lab = [];
      d.table.forEach(function (row, i) { row.forEach(function (v, j) { if (v) { src.push(i); dst.push(a.k + j); val.push(v); lab.push(cname('a', i) + ' → ' + cname('b', j)); } }); });
      var labels = [], colors = [];
      for (var i = 0; i < a.k; i++) { labels.push('A ' + cname('a', i)); colors.push(ccol('a', i)); }
      for (var j = 0; j < b.k; j++) { labels.push('B ' + cname('b', j)); colors.push(ccol('b', j)); }
      window.Plotly.newPlot('cmp-sankey', [{type: 'sankey', arrangement: 'snap',
        node: {label: labels, color: colors, pad: 14, thickness: 14, line: {color: '#ffffff', width: 2}},
        link: {source: src, target: dst, value: val, label: lab, color: src.map(function (s) { return hexA(colors[s], 0.35); })}}],
        {margin: {l: 10, r: 10, t: 10, b: 10}, font: {size: 12, color: '#191919'}, paper_bgcolor: '#fff'},
        {displayModeBar: false, responsive: true});
    }
    if (window.Plotly) return go();
    var s = document.createElement('script'); s.src = U.plotly; s.onload = go; document.head.appendChild(s);
  }
  function hexA(h, a) {
    var m = /^#?([0-9a-f]{6})$/i.exec(h || '');
    if (!m) return 'rgba(156,163,175,' + a + ')';
    var n = parseInt(m[1], 16);
    return 'rgba(' + (n >> 16) + ',' + ((n >> 8) & 255) + ',' + (n & 255) + ',' + a + ')';
  }
  function cell(ca, cb) {
    var p = {a: RR.a.id, b: RR.b.id, ka: RR.a.k, kb: RR.b.k, ca: ca, cb: cb};
    $('r-cell').innerHTML = '<p class="muted2">Loading…</p>';
    api(U.cell + '?' + qs(p)).then(function (d) {
      var title = (ca !== '' ? cname('a', +ca) : 'not in A') + ' → ' + (cb !== '' ? cname('b', +cb) : 'not in B');
      var sa = d.events.length ? d.events[0].set_a : null, sb = d.events.length ? d.events[0].set_b : null;
      var same = d.events.every(function (e) { return e.set_a === sa && e.set_b === sb; });
      var link = '';
      if (ca !== '' && cb !== '' && sa && sb && sa !== sb && same) {
        var url = U.page + '?' + qs({mode: 'sets', ref: sa, sets: sb, cell: [RR.a.id, RR.b.id, RR.a.k, RR.b.k, ca, cb].join(':')});
        link = ' <a class="btn small" href="' + url + '">Compare their landmarks (A’s set against B’s)</a>';
      }
      $('r-cell').innerHTML = '<h3 style="margin:10px 0 2px;font-size:14px">' + esc(title) + ': ' + d.n + ' events' + link + '</h3>' +
        '<div style="max-height:220px;overflow:auto;border:1px solid #e5e7eb;border-radius:6px;display:inline-block">' +
        '<table class="cmp-t" style="margin:0"><tr><th>file</th><th>event</th></tr>' + d.events.map(function (e) {
          return '<tr><td>' + esc(e.file) + '</td><td>' + esc(e.event_no) + '</td></tr>'; }).join('') + '</table></div>' +
        (d.n > d.events.length ? '<div class="cmp-note">First ' + d.events.length + ' shown.</div>' : '');
    }, function (e) { $('r-cell').innerHTML = '<p style="color:#b91c1c">' + esc(e.message) + '</p>'; });
  }

  // ---------------------------------------------------------------- Save as PDF (the browser's print to PDF)
  // A print-only copy of what is on screen: the selections, the statistics and tables with their colors, the
  // selected event drawn at print resolution and the Sankey as a picture. Colors are kept in print
  // (print-color-adjust: exact in compare.html).
  var CM = document.querySelector('.cmp');
  function stamp() {
    var d = new Date(), pad = function (n) { return (n < 10 ? '0' : '') + n; };
    return d.getFullYear() + '-' + pad(d.getMonth() + 1) + '-' + pad(d.getDate()) + ' ' + pad(d.getHours()) + ':' + pad(d.getMinutes());
  }
  function imgOf(src, cls) {
    return new Promise(function (ok) {
      var im = new Image(); im.className = cls || ''; im.onload = function () { ok(im); }; im.onerror = function () { ok(null); }; im.src = src;
    });
  }
  function eventPicture() {
    if (!EV || !EV.tr) return Promise.resolve(null);
    var W = 1000, H = 130 * EV.tr.channels.length + 40, cv = document.createElement('canvas');
    cv.width = W * 2; cv.height = H * 2;
    drawEvent(cv, W, H, 2);
    return imgOf(cv.toDataURL('image/png'), 'cmp-pimg');
  }
  function sankeyPicture() {
    var gd = $('cmp-sankey');
    if (!gd || !window.Plotly || !gd.data) return Promise.resolve(null);
    return window.Plotly.toImage(gd, {format: 'png', width: 1000, height: 440, scale: 2})
      .then(function (u) { return imgOf(u, 'cmp-pimg'); }, function () { return null; });
  }
  function printBox() {
    var box = $('cmp-print');
    if (!box) { box = document.createElement('div'); box.id = 'cmp-print'; CM.appendChild(box); }
    box.innerHTML = '';
    return box;
  }
  function head(box, title, lines) {
    var h = document.createElement('div');
    h.className = 'cmp-phead';
    h.innerHTML = '<div class="t">' + esc(title) + '</div>' + lines.map(function (l) { return '<div>' + l + '</div>'; }).join('') +
      '<div class="m">' + esc(stamp()) + ' · ' + esc(CM.dataset.user || '') + ' · NanoTag ' + esc(CM.dataset.version || '') + '</div>';
    box.appendChild(h);
  }
  function section(box, title, html, cls) {
    var s = document.createElement('div');
    s.className = 'cmp-psec' + (cls ? ' ' + cls : '');
    s.innerHTML = (title ? '<h3>' + esc(title) + '</h3>' : '') + (html || '');
    box.appendChild(s);
    return s;
  }
  function printNow(title) {
    var old = document.title;
    document.title = title.replace(/[\\/:*?"<>|]+/g, '_').slice(0, 120);
    var back = function () { document.title = old; window.removeEventListener('afterprint', back); };
    window.addEventListener('afterprint', back);
    window.print();
    setTimeout(back, 1500);      // browsers that don't send afterprint
  }
  function pdfSets() {
    if (!RES) return Promise.resolve();
    var d = RES, box = printBox(), lim = $('c-pdf-n').value, n = lim === 'all' ? d.rows.length : +lim;
    head(box, 'Compare outputs · annotation sets', [
      chip(REFC) + '<b>Reference:</b> ' + esc(d.ref.name) + ' (' + d.ref.n + ' events' + (CELL ? ', the events of one clustering cell' : '') + ')',
      '<b>Compared:</b> ' + d.sets.map(function (s, i) { return chip(colorOf(i + 1)) + esc(s.name); }).join(' · '),
      '<span class="m">Matched by ABF file and window overlap (IoU ≥ ' + d.min_iou + '); differences are the set minus the reference; ' +
        '“moved” = more than ' + d.changed_ms + ' ms.</span>']);
    var sum = document.querySelector('#c-out .cmp-sum'), blocks = document.querySelector('#c-out .cmp-blocks');
    if (sum) section(box, 'Summary', sum.outerHTML);
    if (blocks) section(box, 'Differences per point and feature', blocks.outerHTML);
    return eventPicture().then(function (im) {
      if (CUR >= 0 && EV) {
        var r = d.rows[CUR], s = section(box, 'Event ' + r.ref.event_no + ' · ' + r.ref.file, '', 'cmp-pev');
        var leg = document.createElement('div');
        leg.className = 'cmp-sum';
        leg.innerHTML = [d.ref.name].concat(d.sets.map(function (x) { return x.name; })).map(function (nm, i) {
          return '<span class="s">' + chip(colorOf(i)) + esc(nm) + (i ? ' (dashed)' : ' (solid)') + '</span>'; }).join('');
        s.appendChild(leg);
        var row = document.createElement('div');
        row.className = 'cmp-pevrow';
        if (im) row.appendChild(im);
        row.insertAdjacentHTML('beforeend', '<div class="cmp-pevt">' + $('c-times').innerHTML + '</div>');
        s.appendChild(row);
      }
      if (n > 0) section(box, 'Events, largest difference first' + (n < d.rows.length ? ' (first ' + n + ' of ' + d.rows.length + ')' : ' (' + d.rows.length + ')'),
                         rowsTable(n, true), 'cmp-prows');
      printNow('Compare ' + d.ref.name + ' vs ' + d.sets.map(function (x) { return x.name; }).join(', '));
    });
  }
  function pdfRuns() {
    if (!RR) return Promise.resolve();
    var d = RR, box = printBox();
    head(box, 'Compare outputs · clustering runs', [
      '<b>Run A:</b> ' + esc(d.a.name) + ' at K = ' + d.a.k + ' (' + d.a.n + ' events)',
      '<b>Run B:</b> ' + esc(d.b.name) + ' at K = ' + d.b.k + ' (' + d.b.n + ' events)']);
    var out = $('r-out'), sum = out.querySelector('.cmp-sum'), heat = out.querySelector('table.heat'), cellBox = $('r-cell');
    if (sum) section(box, 'Agreement', sum.outerHTML);
    if (heat) section(box, 'Events per cluster pair (rows A, columns B)', '<div class="m">Shade: share of the row’s paired events. ' +
      'Outlined: the corresponding pairs.</div>' + heat.outerHTML, 'cmp-pheat');
    if (cellBox && cellBox.textContent.trim()) section(box, '', cellBox.innerHTML, 'cmp-pcell');
    return sankeyPicture().then(function (im) {
      if (im) { var s = section(box, 'How the paired events move from A’s clusters to B’s', '', 'cmp-pfig'); s.appendChild(im); }
      var med = out.querySelectorAll('.cmp-blocks');
      if (med.length) section(box, 'Cluster medians', med[med.length - 1].outerHTML);
      printNow('Compare ' + d.a.name + ' K' + d.a.k + ' vs ' + d.b.name + ' K' + d.b.k);
    });
  }
  $('c-pdf').onclick = function () { pdfSets(); };
  $('r-pdf').onclick = function () { pdfRuns(); };

  // for tests: the current results
  window.__nanotagCMP = {sets: function () { return RES; }, runs: function () { return RR; }, row: function () { return CUR; },
                         event: function () { return EV && EV.events; }, pdfSets: pdfSets, pdfRuns: pdfRuns};
  tab(MODE);
  if (MODE === 'sets' && Q.ref && Q.sets) runSets();
  if (MODE === 'runs' && Q.a && Q.b) runRuns();
})();
