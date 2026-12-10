/* NanoTag quality control page (/experiments/<id>/qc): an album of every event of a set, suspicious ones
   first, and a quick editor for one event. Saving goes through the same server code as the Tagger
   (qc.py -> annotations.update_event). Everything works with the mouse and with the keyboard. */
(function () {
  'use strict';
  var B = window.NANOTAG_QC || {};
  var U = B.urls || {};
  var CAN = !!B.can_edit;
  var LIST = [], VIEW = [], RUN = null, THUMBS = {}, SHOWN = 0, CHUNK = 120, focusIdx = 0;
  var F = {show: B.show || 'all', file: '', cluster: ''};
  // album picture sizes (width, height); the choice is remembered by the browser
  var SIZES = [[170, 110], [230, 150], [320, 205], [440, 280], [600, 380]], SZ = 1, THUMB_PTS = 400;
  try {
    var sv = window.localStorage.getItem('nanotag-qc-size');
    if (sv !== null && +sv >= 0 && +sv < SIZES.length) SZ = +sv;
  } catch (e) {}
  // display options, on by default and remembered by the browser: time between points (editor),
  // original positions of points moved in QC ("ghosts", editor and album)
  var PREF = {gaps: true, ghost: true};
  ['gaps', 'ghost'].forEach(function (k) {
    try { var v = window.localStorage.getItem('nanotag-qc-' + k); if (v !== null) PREF[k] = v === '1'; } catch (e) {}
  });
  function setPref(k, v) {
    PREF[k] = !!v;
    try { window.localStorage.setItem('nanotag-qc-' + k, v ? '1' : '0'); } catch (e) {}
    Array.prototype.forEach.call(document.querySelectorAll('input[data-pref="' + k + '"]'), function (c) { c.checked = PREF[k]; });
    if (k === 'ghost') redrawThumbs();
    if (ED) { side(); draw(); }
  }
  function prefBox(k, label, title) {
    return '<label class="qc-pref" title="' + title + '"><input type="checkbox" data-pref="' + k + '"' + (PREF[k] ? ' checked' : '') +
      '> ' + label + '</label>';
  }
  document.addEventListener('change', function (ev) {
    var k = ev.target && ev.target.dataset && ev.target.dataset.pref;
    if (k) setPref(k, ev.target.checked);
  });
  function fmtGap(dt) {        // 0.310 -> "310 ms", 0.0042 -> "4.2 ms", 1.237 -> "1.24 s"
    if (dt == null || !isFinite(dt)) return '–';
    var a = Math.abs(dt);
    if (a >= 1) return dt.toFixed(2) + ' s';
    var ms = dt * 1000;
    return (Math.abs(ms) >= 10 ? String(Math.round(ms)) : ms.toFixed(1)) + ' ms';
  }
  function fmtAt(at) {
    if (!at) return '';
    var d = new Date(at * 1000);
    return d.toLocaleDateString([], {year: 'numeric', month: 'short', day: 'numeric'}) + ' ' +
      d.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'});
  }
  function editorsTitle(eds) {
    return 'Saved in QC by: ' + (eds || []).slice().reverse().map(function (x) { return x.user + ' (' + fmtAt(x.at) + ')'; }).join(', ');
  }
  function modHtml(by, eds, cls) {
    if (!by) return '';
    var many = eds && eds.length > 1;
    return '<div class="' + cls + '" title="' + esc(editorsTitle(eds)) + '">modified by <b>' + esc(by) + '</b>' +
      (many ? ' <span class="qc-i" aria-label="' + esc(editorsTitle(eds)) + '">i</span>' : '') + '</div>';
  }
  var LAB = {event_start: 'O1', event_plateau: 'O2', event_end: 'O3', entry_base_t: 'E1', entry_peak_t: 'E2',
             exit_peak_t: 'E3', exit_base_t: 'E4', window_start: 'W', window_end: 'W'};
  var OPTF = ['event_start', 'event_plateau', 'event_end'], ELF = ['entry_base_t', 'entry_peak_t', 'exit_peak_t', 'exit_base_t'];
  var KEYF = OPTF.concat(ELF);                                  // keys 1..7
  var COL = {O: '#e11d48', R: '#16a34a', E: '#7c3aed', W: '#64748b'};
  var MEAS = [['duration', 'duration (s)'], ['OSC', 'OSC (%)'], ['RefOSC', 'RefOSC (%)'],
              ['entry spike', 'entry spike'], ['exit spike', 'exit spike']];

  function $(id) { return document.getElementById(id); }
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"]/g, function (c) { return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]; });
  }
  function fmt(v) { return v == null || !isFinite(v) ? '–' : String(parseFloat(Number(v).toPrecision(4))); }
  function fmtT(v) { return v == null || !isFinite(v) ? '–' : Number(v).toFixed(4); }
  function api(url, body) {
    var o = {credentials: 'same-origin', headers: {}};
    if (body !== undefined) { o.method = 'POST'; o.headers['Content-Type'] = 'application/json'; o.body = JSON.stringify(body); }
    return fetch(url, o).then(function (r) {
      return r.json().then(function (d) {
        // QC actions go to QC_corrected_<name> (0.1.28): when an action has just made it, or this page shows
        // a set whose corrected set already exists, reopen QC there (on the same event)
        if (d && d.moved && body !== undefined) { reopenMoved(d.moved, r.ok, d.error); return new Promise(function () {}); }
        if (!r.ok) { var e = new Error(d.error || ('HTTP ' + r.status)); e.data = d; e.status = r.status; throw e; }
        return d;
      });
    });
  }
  function reopenMoved(m, applied, err) {
    var t = applied ? 'Saved to ' + m.name + ' (the QC corrections of this set; the set itself stays as it is). Opening it…'
                    : (err || 'Opening ' + m.name + '…');
    try { msg(t); } catch (e) {}
    var p = $('qc-prog'); if (p) p.textContent = t;
    var q = {set: m.set_id, open: m.event_id, show: F.show};
    if (B.run) { q.run = B.run.id; if (B.k) q.k = B.k; }
    if (ED) ED.dirty = false;
    setTimeout(function () { window.location.replace(U.page + '?' + qs(q)); }, applied ? 700 : 1400);
  }
  function qs(o) { return Object.keys(o).filter(function (k) { return o[k] != null && o[k] !== ''; })
    .map(function (k) { return k + '=' + encodeURIComponent(o[k]); }).join('&'); }

  // ---------------------------------------------------------------- top bar
  function bar() {
    var b = $('qc-bar');
    $('qc-rules').textContent = 'Flags: ' + (B.rules || '');
    var h = '<label>Set <select id="qc-set">' + (B.sets || []).map(function (s) {
      return '<option value="' + s.id + '"' + (s.id === B.set.id ? ' selected' : '') + '>' + esc(s.name) + ' (id ' + s.id + ', ' + s.n + ')</option>';
    }).join('') + '</select></label>';
    h += '<label title="Order by each event’s distance from its cluster median in a clustering run (after the flags)">' +
      'Clustering run <select id="qc-run"><option value="">none</option>' + (B.runs || []).map(function (r) {
        return '<option value="' + r.id + '"' + (B.run && B.run.id === r.id ? ' selected' : '') + '>' + esc(r.name) + ' (K = ' + r.k + ')</option>';
      }).join('') + '</select></label>';
    h += '<label id="qc-cl-l" style="display:none">Cluster <select id="qc-cl"></select></label>';
    h += '<label>Show <select id="qc-show">' + [['all', 'all events'], ['flagged', 'red flags and warnings'], ['red', 'red flags'],
      ['review', 'review required'],
      ['warn', 'warnings'], ['unreviewed', 'not reviewed'], ['reviewed', 'reviewed'], ['suppressed', 'suppressed'],
      ['marked', 'marked'], ['modified', 'modified in QC']].map(function (o) { return '<option value="' + o[0] + '">' + o[1] + '</option>'; }).join('') + '</select></label>';
    h += '<label>File <select id="qc-file"><option value="">all files</option></select></label>';
    h += '<span class="qc-size" title="Picture size (keys - and + while no event is open)">Pictures ' +
      '<button id="qc-smaller" type="button" aria-label="smaller pictures">−</button>' +
      '<span id="qc-szl"></span><button id="qc-larger" type="button" aria-label="larger pictures">+</button></span>';
    h += prefBox('ghost', 'Original positions', 'Points moved in QC: show where they were before, dashed (pictures and editor)');
    h += '<button id="qc-resort" type="button" title="Sort again by the current flags (after fixing events)">↻ Re-sort</button>';
    if (B.urls.fix) h += '<a class="btn" href="' + B.urls.fix + '" title="Run Fix on every event of this set (or guess traps without NN from its windows); the result is a new set">🔧 Fix traps…</a>';
    b.innerHTML = h;
    $('qc-set').onchange = function () { go({set: this.value}); };
    $('qc-run').onchange = function () { go({set: B.set.id, run: this.value || null}); };
    $('qc-show').value = F.show;
    if ($('qc-show').value !== F.show) { F.show = 'all'; $('qc-show').value = 'all'; }
    $('qc-show').onchange = function () { F.show = this.value; apply(); };
    $('qc-file').onchange = function () { F.file = this.value; apply(); };
    $('qc-cl').onchange = function () { F.cluster = this.value; apply(); };
    $('qc-resort').onclick = function () { load(); };
    $('qc-smaller').onclick = function () { setSize(SZ - 1); };
    $('qc-larger').onclick = function () { setSize(SZ + 1); };
    setSize(SZ, true);
  }
  function setSize(k, first) {
    SZ = Math.max(0, Math.min(SIZES.length - 1, k));
    try { window.localStorage.setItem('nanotag-qc-size', String(SZ)); } catch (e) {}
    var W = SIZES[SZ][0], H = SIZES[SZ][1];
    $('qc-szl').textContent = ['XS', 'S', 'M', 'L', 'XL'][SZ];
    $('qc-smaller').disabled = SZ === 0; $('qc-larger').disabled = SZ === SIZES.length - 1;
    $('qc-grid').style.gridTemplateColumns = 'repeat(auto-fill,minmax(' + (W + 14) + 'px,1fr))';
    if (first) return;
    Array.prototype.forEach.call(document.querySelectorAll('.qc-card canvas'), function (cv) {
      var id = cv.parentNode.dataset.id;
      sizeCanvas(cv);
      if (THUMBS[id]) drawThumb(cv, THUMBS[id]);
    });
    observe();
  }
  function sizeCanvas(cv) {
    cv.style.width = SIZES[SZ][0] + 'px'; cv.style.height = SIZES[SZ][1] + 'px';
  }
  function go(p) { window.location.href = U.page + '?' + qs(p); }

  // ---------------------------------------------------------------- the album
  function load() {
    $('qc-prog').textContent = 'Loading…';
    var p = {};
    if (B.run) { p.run = B.run.id; if (B.k) p.k = B.k; }
    return api(U.events + (Object.keys(p).length ? '?' + qs(p) : '')).then(function (d) {
      LIST = d.events; RUN = d.run; CAN = d.can_edit;
      var files = {};
      LIST.forEach(function (e) { files[e.file] = 1; });
      var fs = $('qc-file'), cur = F.file;
      fs.innerHTML = '<option value="">all files</option>' + Object.keys(files).sort().map(function (f) {
        return '<option' + (f === cur ? ' selected' : '') + '>' + esc(f) + '</option>'; }).join('');
      if (RUN) {
        $('qc-cl-l').style.display = '';
        if (B.cluster != null && F.cluster === '') F.cluster = String(B.cluster);
        $('qc-cl').innerHTML = '<option value="">all clusters</option>' + RUN.display.map(function (n, c) {
          return '<option value="' + c + '"' + (String(c) === F.cluster ? ' selected' : '') + '>' + esc(n.split('\n')[0]) + '</option>'; }).join('');
      }
      apply();
    }, function (e) { $('qc-prog').textContent = 'Could not load the events: ' + e.message; });
  }
  function passes(e) {
    if (F.file && e.file !== F.file) return false;
    if (F.cluster !== '' && RUN && String(e.cluster) !== F.cluster) return false;
    switch (F.show) {
      case 'flagged': return e.red + e.warn + (e.review || 0) > 0;
      case 'review': return !!e.review;
      case 'red': return e.red > 0;
      case 'warn': return e.warn > 0;
      case 'unreviewed': return !e.reviewed;
      case 'reviewed': return e.reviewed;
      case 'suppressed': return !!e.suppressed;
      case 'marked': return !!e.marked;
      case 'modified': return !!e.modified;
    }
    return true;
  }
  function apply() {
    VIEW = LIST.filter(passes);
    $('qc-grid').innerHTML = '';
    SHOWN = 0; focusIdx = 0;
    more();
    progress();
    if (B.open) {                    // reopened on an event (after an action moved to the corrected set)
      var i = VIEW.findIndex(function (e) { return e.id === B.open; });
      if (i < 0) { F.show = 'all'; $('qc-show').value = 'all'; VIEW = LIST.filter(passes); i = VIEW.findIndex(function (e) { return e.id === B.open; }); }
      B.open = null;
      if (i >= 0) openEditor(i);
    }
  }
  function progress() {
    var n = LIST.length, rev = 0, red = 0, warn = 0, sup = 0, mk = 0, mod = 0, rq = 0;
    LIST.forEach(function (e) { rev += e.reviewed ? 1 : 0; red += e.red ? 1 : 0; warn += (!e.red && !e.review && e.warn) ? 1 : 0;
      rq += e.review ? 1 : 0;
      sup += e.suppressed ? 1 : 0; mk += e.marked ? 1 : 0; mod += e.modified ? 1 : 0; });
    $('qc-prog').innerHTML = '<b>' + rev + '</b> of ' + n + ' reviewed · <b class="red">' + red + '</b> with red flags · ' +
      (rq ? '<b class="review">' + rq + '</b> review required (left out of clustering) · ' : '') + '<b class="warn">' +
      warn + '</b> with warnings only · ' + sup + ' suppressed (left out of clustering) · ' + mk + ' marked · ' + mod + ' modified in QC' +
      (VIEW.length !== n ? ' · showing ' + VIEW.length : '') +
      (RUN ? ' · ordered by distance from the cluster median in <i>' + esc(RUN.name) + '</i> at K = ' + RUN.k +
             ' (<a href="' + esc(RUN.report) + '" target="_blank">report</a>)' : '') +
      (CAN ? '' : ' · <b>read-only</b>' + (B.qc && B.qc.view_orig ? '' : ' (locked set)'));
  }
  (function corrNote() {             // which set QC works on (0.1.28)
    var q = B.qc, el = $('qc-corr');
    if (!q || !el) return;
    var link = function (id, txt, orig) { return '<a href="' + U.page + '?' + qs({set: id, orig: orig ? 1 : null}) + '">' + esc(txt) + '</a>'; };
    if (q.view_orig && q.corrected) el.innerHTML = 'You are looking at <b>' + esc(B.set.name) + '</b> as it is, read-only. Its QC corrections are in ' +
      link(q.corrected.id, q.corrected.name) + '.';
    else if (q.corrected_of) el.innerHTML = 'The QC corrections of <b>' + esc(q.corrected_of.name) + '</b>, shared by everyone who checks it. ' +
      (q.corrected_of.id ? esc(q.corrected_of.name) + ' itself stays as it was (' + link(q.corrected_of.id, 'view it', true) + ').' : '');
    else if (q.will_be) el.innerHTML = 'Your first change here (a moved point, suppress, mark, delete, confirm or reviewed) starts <b>' +
      esc(q.will_be) + '</b>, a copy of this set that holds its QC corrections; <b>' + esc(B.set.name) + '</b> stays as it is.';
    el.style.display = el.innerHTML ? '' : 'none';
  })();
  function more() {
    var g = $('qc-grid'), end = Math.min(VIEW.length, SHOWN + CHUNK);
    for (var i = SHOWN; i < end; i++) g.appendChild(card(VIEW[i], i));
    SHOWN = end;
    $('qc-more').textContent = SHOWN < VIEW.length ? 'Scroll for more (' + (VIEW.length - SHOWN) + ' left)' :
      (VIEW.length ? '' : 'No events match.');
    observe();
  }
  function card(e, i) {
    var c = document.createElement('div');
    c.className = 'qc-card'; c.dataset.i = i; c.dataset.id = e.id; c.tabIndex = 0;
    fillCard(c, e);
    c.onclick = function () { openEditor(+c.dataset.i); };
    c.onkeydown = function (ev) { if (ev.key === 'Enter') { ev.preventDefault(); openEditor(+c.dataset.i); } };
    return c;
  }
  function fillCard(c, e) {
    c.classList.toggle('red', e.red > 0);
    c.classList.toggle('review', !e.red && (e.review || 0) > 0);
    c.classList.toggle('warn', !e.red && !e.review && e.warn > 0);
    c.classList.toggle('sup', !!e.suppressed);
    var fl = e.flags[0];
    var cl = RUN && e.cluster != null ? '<span class="qc-dot" style="background:' + RUN.colors[e.cluster] + '"></span>' +
      esc(RUN.display[e.cluster].split('\n')[0]) + (e.dist != null ? ' · ' + fmt(e.dist) : '') + ' · ' : '';
    c.classList.toggle('mod', !!e.modified);
    c.innerHTML = modHtml(e.modified ? e.modified_by : null, e.editors, 'qc-mod') + '<div class="h">' + cl + 'event ' + esc(e.event_no) + ' · ' + esc(e.file) + '</div>' +
      '<canvas></canvas>' +
      '<div class="f ' + (fl ? fl.level : '') + '" title="' + esc(e.flags.map(function (f) { return f.text; }).join('; ')) + '">' +
      (fl ? esc(fl.text) + (e.flags.length > 1 ? ' (+' + (e.flags.length - 1) + ')' : '') : 'no flags') + '</div>' +
      '<div class="qc-badges">' + (e.suppressed ? '<span class="qc-b sup">suppressed</span>' : '') +
      (e.marked ? '<span class="qc-b mark" title="' + esc(e.mark_note || '') + '">marked</span>' : '') +
      (e.reviewed ? '<span class="qc-b rev">✓</span>' : '') + '</div>';
    sizeCanvas(c.querySelector('canvas'));
    if (THUMBS[e.id]) drawThumb(c.querySelector('canvas'), THUMBS[e.id]);
  }
  var io = null, want = {}, wantT = null;
  function observe() {
    if (!io) {
      io = new IntersectionObserver(function (ents) {
        ents.forEach(function (en) {
          if (!en.isIntersecting) return;
          var id = +en.target.dataset.id;
          if (en.target.id === 'qc-more') { if (SHOWN < VIEW.length) more(); return; }
          if (!THUMBS[id]) { want[id] = 1; if (!wantT) wantT = setTimeout(fetchThumbs, 80); }
          io.unobserve(en.target);
        });
      }, {rootMargin: '400px'});
      io.observe($('qc-more'));
    }
    var h = window.innerHeight + 400;
    Array.prototype.forEach.call(document.querySelectorAll('.qc-card:not([data-o])'), function (c) {
      c.dataset.o = 1;
      if (THUMBS[c.dataset.id]) return;
      var r = c.getBoundingClientRect();
      if (r.top < h && r.bottom > -400 && !THUMBS[c.dataset.id]) {
        want[c.dataset.id] = 1;                 // on screen now: no need to wait for the observer
        if (!wantT) wantT = setTimeout(fetchThumbs, 30);
      } else io.observe(c);
    });
    io.unobserve($('qc-more')); io.observe($('qc-more'));
  }
  function fetchThumbs() {
    wantT = null;
    var ids = Object.keys(want).slice(0, 40);
    ids.forEach(function (id) { delete want[id]; });
    if (!ids.length) return;
    api(U.thumbs + '?pts=' + THUMB_PTS + '&ids=' + ids.join(',')).then(function (d) {
      Object.keys(d).forEach(function (id) {
        THUMBS[id] = d[id];
        var c = document.querySelector('.qc-card[data-id="' + id + '"] canvas');
        if (c) drawThumb(c, d[id]);
      });
      if (Object.keys(want).length) wantT = setTimeout(fetchThumbs, 10);
    }, function () { if (Object.keys(want).length) wantT = setTimeout(fetchThumbs, 1000); });
  }
  function expand(tr) {
    var n = tr.q.length, t = [], y = [];
    for (var i = 0; i < n; i++) {
      t.push(tr.x0 + (tr.x1 - tr.x0) * (n > 1 ? i / (n - 1) : 0));
      y.push(tr.q[i] < 0 ? null : tr.lo + (tr.hi - tr.lo) * tr.q[i] / 999);
    }
    return {t: t, y: y};
  }
  function drawThumb(cv, d) {
    var ctx = cv.getContext('2d'), W = SIZES[SZ][0], H = SIZES[SZ][1], r = window.devicePixelRatio || 1;
    cv.width = W * r; cv.height = H * r; ctx.setTransform(r, 0, 0, r, 0, 0);
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
    if (!d || !d.trace) { ctx.fillStyle = '#9ca3af'; ctx.font = '11px sans-serif'; ctx.fillText('no signal', 8, 20); return; }
    var tr = d.trace, chs = tr.channels, h = H / Math.max(chs.length, 1), X = function (t) { return (t - tr.t0) / (tr.t1 - tr.t0) * W; };
    var tm = d.times || {};
    if (tm.window_start != null && tm.window_end != null) {
      ctx.fillStyle = 'rgba(37,99,235,0.07)'; ctx.fillRect(X(tm.window_start), 0, X(tm.window_end) - X(tm.window_start), H);
    }
    chs.forEach(function (ch, k) {
      var s = expand(ch), top = k * h + 3, hh = h - 6, lo = ch.lo, hi = ch.hi, Y = function (v) { return top + hh - (v - lo) / ((hi - lo) || 1) * hh; };
      ctx.strokeStyle = '#334e9c'; ctx.lineWidth = 0.8; ctx.beginPath();
      var pen = false;
      for (var i = 0; i < s.t.length; i++) {
        if (s.y[i] == null) { pen = false; continue; }
        if (pen) ctx.lineTo(X(s.t[i]), Y(s.y[i])); else { ctx.moveTo(X(s.t[i]), Y(s.y[i])); pen = true; }
      }
      ctx.stroke();
      var fs = ch.role === 'elec' ? ELF : OPTF, col = ch.role === 'elec' ? COL.E : (ch.role === 'opt' ? COL.O : COL.R);
      if (PREF.ghost && d.orig) {
        fs.forEach(function (f) {
          if (d.orig[f] == null) return;
          ctx.strokeStyle = col; ctx.globalAlpha = 0.45; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
          ctx.beginPath(); ctx.moveTo(X(d.orig[f]), top); ctx.lineTo(X(d.orig[f]), top + hh); ctx.stroke();
          ctx.setLineDash([]); ctx.globalAlpha = 1;
        });
      }
      fs.forEach(function (f) {
        if (tm[f] == null) return;
        ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(tm[f]), top); ctx.lineTo(X(tm[f]), top + hh); ctx.stroke();
      });
    });
  }
  function redrawThumbs() {
    Array.prototype.forEach.call(document.querySelectorAll('.qc-card canvas'), function (cv) {
      var id = cv.parentNode.dataset.id;
      if (THUMBS[id]) drawThumb(cv, THUMBS[id]);
    });
  }
  function updateItem(ev) {
    var e = LIST.find(function (x) { return x.id === ev.id; });
    if (!e) return;
    e.flags = ev.flags; e.red = ev.flags.filter(function (f) { return f.level === 'red'; }).length;
    e.warn = ev.flags.filter(function (f) { return f.level === 'warn'; }).length;
    e.review = ev.flags.filter(function (f) { return f.level === 'review'; }).length;
    e.suppressed = ev.suppressed; e.suppress_reason = ev.suppress_reason; e.marked = ev.marked; e.mark_note = ev.mark_note;
    e.reviewed = ev.reviewed; e.version = ev.version;
    if (ev.qc !== undefined) {
      var q = ev.qc && ev.qc.modified ? ev.qc : null;
      e.modified = !!q; e.modified_by = q ? q.by : null; e.editors = q ? q.editors : null;
      if (THUMBS[e.id]) THUMBS[e.id].orig = q ? q.original : null;
    }
    if (THUMBS[e.id]) THUMBS[e.id].times = ev.times;
    var c = document.querySelector('.qc-card[data-id="' + e.id + '"]');
    if (c) fillCard(c, e);
    progress();
  }

  // ---------------------------------------------------------------- the quick editor
  var ED = null;        // {i, e (detail), snap, times, tr, range, dirty, saved, sel, drag, armed, busy}
  // the editor's data of the events around the open one, fetched ahead so Previous / Next are instant
  var CACHE = {}, INFL = {}, NEAR = 10, FAR = 40, MAXC = 400;
  function cached(id) { return CACHE[id]; }
  function prefetch(i) {
    var want = [];
    for (var d = 1; d <= FAR; d++) {
      [i + d, i - d].forEach(function (j) {
        var e = VIEW[j];
        if (e && !CACHE[e.id] && !INFL[e.id]) want.push({id: e.id, d: d});
      });
    }
    var near = want.filter(function (w) { return w.d <= NEAR; }), far = want.filter(function (w) { return w.d > NEAR; });
    batch(near.map(function (w) { return w.id; })).then(function () {
      if (ED && ED.i === i) batch(far.map(function (w) { return w.id; }));    // then, quietly, further out
    });
    trim(i);
  }
  function batch(ids) {
    var groups = [];
    for (var k = 0; k < ids.length; k += 10) groups.push(ids.slice(k, k + 10));
    return Promise.all(groups.map(function (g) {
      g.forEach(function (id) { INFL[id] = 1; });
      return api(U.details + '?ids=' + g.join(',')).then(function (d) {
        Object.keys(d).forEach(function (id) { CACHE[id] = d[id]; });
      }, function () {}).then(function () { g.forEach(function (id) { delete INFL[id]; }); });
    }));
  }
  function trim(i) {
    var keys = Object.keys(CACHE);
    if (keys.length <= MAXC) return;
    var pos = {};
    VIEW.forEach(function (e, j) { pos[e.id] = j; });
    keys.sort(function (a, b) { return Math.abs((pos[b] != null ? pos[b] : 1e9) - i) - Math.abs((pos[a] != null ? pos[a] : 1e9) - i); });
    keys.slice(0, keys.length - MAXC).forEach(function (k) { delete CACHE[k]; });
  }
  function edHtml() {
    var box = $('qc-ed');
    box.innerHTML = '<div class="qc-ebox" role="dialog" aria-label="Quick editor">' +
      '<div class="qc-ehead"><span class="t" id="qe-title"></span><span id="qe-mod"></span><span id="qe-cl"></span><span class="pos" id="qe-pos"></span></div>' +
      '<div class="qc-emain"><div class="qc-plot" id="qe-plot"><canvas id="qe-cv"></canvas></div>' +
      '<div class="qc-side"><div class="qc-view">' + prefBox('gaps', 'Time between points', 'Brackets with the time between O1, O2, O3 and between E1…E4, and O1→O3, E1→E4') +
      prefBox('ghost', 'Original positions', 'Points moved in QC: where they were before, dashed') + '</div>' +
      '<div id="qe-flags"></div><h4>Measures</h4><table id="qe-meas"></table>' +
      '<div id="qe-chg"></div>' +
      '<h4>Status</h4><div id="qe-status"></div>' +
      '<input class="qc-note" id="qe-note" placeholder="note for Mark (what needs fixing)" maxlength="500">' +
      '<div class="qc-keys"><b>Mouse:</b> drag a point (O1–O3, E1–E4) or a window edge; drag elsewhere to pan; wheel to zoom; ' +
      'double-click to see the whole event again.<br><b>Keys:</b> <kbd>1</kbd>–<kbd>7</kbd> pick O1…E4, <kbd>8</kbd>/<kbd>9</kbd> window start/end, ' +
      '<kbd>,</kbd><kbd>.</kbd> move it (<kbd>Shift</kbd> ×10), <kbd>Enter</kbd> save, <kbd>→</kbd> or <kbd>N</kbd> next, <kbd>←</kbd> or <kbd>P</kbd> previous, <kbd>Z</kbd> revert, ' +
      '<kbd>O</kbd> fix optical, <kbd>H</kbd> fix O2 (highest point), <kbd>E</kbd> fix electrical, <kbd>F</kbd> fix all, ' +
      '<kbd>S</kbd> suppress / un-suppress, <kbd>M</kbd> mark, <kbd>Del</kbd> delete (twice), <kbd>T</kbd> open in Tagger, <kbd>Esc</kbd> close.</div>' +
      '</div></div>' +
      '<div class="qc-msg" id="qe-msg"></div>' +
      '<div class="qc-ebtns">' +
      '<button id="qe-prev" title="Previous event (← or P); saves first">◀ Previous</button>' +
      '<button id="qe-save" title="Save the moved points (Enter)">Save</button>' +
      '<button id="qe-revert" title="Back to how this event was when you opened it (Z)">Revert</button>' +
      '<span class="qc-fix"><button id="qe-fix-opt" title="Guess O1, O2, O3 from the optical signal (O). Moves the points; Save keeps them, Revert undoes">Fix optical</button>' +
      '<button id="qe-fix-o2" title="Put O2 at the highest point of the optical signal between O1 and O3 (H). Moves it; Save keeps it, Revert undoes">Fix O2</button>' +
      '<button id="qe-fix-elec" title="Guess E1–E4 from O1 and O3 (E). Moves the points; Save keeps them, Revert undoes">Fix electrical</button>' +
      '<button id="qe-fix-all" title="Fix optical, then Fix electrical (F). Moves the points; Save keeps them, Revert undoes">Fix all</button></span>' +
      '<button id="qe-next" title="Next event (→ or N); saves first">Next ▶</button>' +
      '<label class="small" title="Previous and Next save your changes first"><input type="checkbox" id="qe-autosave" checked> save on Previous / Next</label>' +
      '<span class="sp"></span>' +
      '<button id="qe-sup" title="Leave this event out of clustering, or put it back (S)">Suppress</button>' +
      '<button id="qe-mark" title="Mark it as needing a proper fix, with the note on the right (M)">Mark</button>' +
      '<button id="qe-del" class="danger" title="Delete the event (Del, twice)">Delete</button>' +
      '<a id="qe-tagger" class="btn" target="_blank" title="Open this event in the Tagger (T)">Open in Tagger</a>' +
      '<button id="qe-close" title="Close (Esc)">Close</button></div></div>';
    $('qe-prev').onclick = function () { step(-1); };
    $('qe-next').onclick = function () { step(1); };
    $('qe-save').onclick = function () { save(); };
    $('qe-revert').onclick = function () { revert(); };
    $('qe-fix-opt').onclick = function () { fix('optical'); };
    $('qe-fix-o2').onclick = function () { fix('o2'); };
    $('qe-fix-elec').onclick = function () { fix('electrical'); };
    $('qe-fix-all').onclick = function () { fix('all'); };
    $('qe-sup').onclick = function () { toggleSup(); };
    $('qe-mark').onclick = function () { toggleMark(); };
    $('qe-del').onclick = function () { del(); };
    $('qe-close').onclick = function () { closeEditor(); };
    box.onclick = function (ev) { if (ev.target === box) closeEditor(); };
    var cv = $('qe-cv');
    cv.addEventListener('mousedown', down);
    window.addEventListener('mousemove', move);
    window.addEventListener('mouseup', up);
    cv.addEventListener('wheel', wheel, {passive: false});
    cv.addEventListener('dblclick', function () { if (ED) { ED.range = null; fetchRange(); } });
    new ResizeObserver(function () { if (ED) draw(); }).observe($('qe-plot'));
  }
  function msg(t, err) { var m = $('qe-msg'); m.textContent = t || ''; m.className = 'qc-msg' + (err ? ' err' : ''); }
  function openEditor(i) {
    if (!$('qe-cv')) edHtml();
    $('qc-ed').classList.add('on');
    loadEvent(i);
  }
  function closeEditor() {
    if (ED && ED.dirty && !confirmLeave()) return;
    $('qc-ed').classList.remove('on');
    var c = ED && document.querySelector('.qc-card[data-id="' + ED.e.id + '"]');
    ED = null;
    if (c) c.focus();
  }
  function confirmLeave() { msg('There are unsaved changes: Save, Revert, or close again to drop them.', true);
    if (ED.warned) return true; ED.warned = true; return false; }
  function loadEvent(i) {
    var e0 = VIEW[i];
    if (!e0) return;
    while (SHOWN <= i) more();
    Array.prototype.forEach.call(document.querySelectorAll('.qc-card.cur'), function (c) { c.classList.remove('cur'); });
    var c = document.querySelector('.qc-card[data-id="' + e0.id + '"]');
    if (c) { c.classList.add('cur'); c.scrollIntoView({block: 'nearest'}); }
    ED = {i: i, loading: true, e: null};
    $('qe-title').textContent = 'Event ' + e0.event_no + ' · ' + e0.file;
    $('qe-pos').textContent = (i + 1) + ' of ' + VIEW.length;
    $('qe-cl').innerHTML = RUN && e0.cluster != null ? '<span class="qc-dot" style="background:' + RUN.colors[e0.cluster] + '"></span>' +
      esc(RUN.display[e0.cluster].replace('\n', ' ')) + (e0.dist != null ? ' · distance from its median ' + fmt(e0.dist) : '') : '';
    msg('Loading…');
    var hit = cached(e0.id);
    (hit ? Promise.resolve(hit) : api(U.event + e0.id).then(function (d) { CACHE[e0.id] = d; return d; })).then(function (d) {
      if (!ED || ED.i !== i) return;
      d = {event: d.event, tagger: d.tagger, trace: d.trace ? Object.assign({}, d.trace) : null};   // the editor zooms its own copy
      ED = {i: i, e: d.event, snap: JSON.parse(JSON.stringify(d.event)), times: Object.assign({}, d.event.times),
            tr: d.trace, full: d.trace, fullRange: d.trace ? [d.trace.t0, d.trace.t1] : null, range: null, dirty: false, saved: false, sel: null, drag: null, armed: false,
            meas: d.event.derived, flags: d.event.flags, tagger: d.tagger};
      $('qe-tagger').href = d.tagger;
      $('qe-note').value = d.event.mark_note || '';
      msg(d.trace ? '' : 'The signal of this event cannot be shown (recording not ready).', !d.trace);
      side(); buttons(); draw();
      prefetch(i);
    }, function (e) { msg('Could not load the event: ' + e.message, true); });
    if (hit) return;
    prefetch(i);
  }
  function remember(ev) { if (CACHE[ev.id]) CACHE[ev.id].event = ev; }
  function side() {
    var fl = ED.flags || [];
    $('qe-flags').innerHTML = fl.length ? fl.map(function (f) { return '<div class="qc-flag ' + f.level + '">' + esc(f.text) + '</div>'; }).join('')
      : '<div class="qc-flag ok">no flags</div>';
    $('qe-meas').innerHTML = MEAS.map(function (m) { return '<tr><td>' + m[1] + '</td><td>' + fmt((ED.meas || {})[m[0]]) + '</td></tr>'; }).join('') +
      KEYF.map(function (f) { return '<tr><td>' + LAB[f] + ' time (s)</td><td>' + fmtT(ED.times[f]) + '</td></tr>'; }).join('');
    var e = ED.e;
    $('qe-status').innerHTML = (e.suppressed ? '<div class="qc-flag warn">Suppressed: left out of clustering' +
        (e.suppress_reason ? ' (' + esc(e.suppress_reason) + ')' : '') + '</div>' : '<div>In clustering.</div>') +
      (e.marked ? '<div class="qc-flag" style="background:#ede9fe;color:#5b21b6">Marked' + (e.mark_note ? ': ' + esc(e.mark_note) : '') + '</div>' : '') +
      (e.reviewed ? '<div class="small muted">Reviewed.</div>' : '') +
      '<div class="small muted">Last change by ' + esc(e.updated_by || '?') + '.</div>';
    var q = e.qc && e.qc.modified ? e.qc : null;
    $('qe-mod').innerHTML = q ? modHtml(q.by, q.editors, 'qc-mod big') : '';
    $('qe-chg').innerHTML = q ? '<h4>Changed in QC</h4><table class="qc-chg"><tr><th></th><th>before</th><th>now</th><th>Δ</th><th>by</th></tr>' +
      q.changes.map(function (c) {
        return '<tr title="' + esc(c.by ? 'saved by ' + c.by + ' ' + fmtAt(c.at) : 'changed outside QC (Tagger) after the QC edits') + '"><td>' +
          esc(c.label) + '</td><td>' + fmtT(c.from) + '</td><td>' + fmtT(c.to) + '</td><td>' +
          (c.d_ms == null ? '–' : (c.d_ms > 0 ? '+' : '') + fmtGap(c.d_ms / 1000)) + '</td><td>' + esc(c.by || 'Tagger') + '</td></tr>';
      }).join('') + '</table>' +
      (q.editors.length > 1 ? '<div class="small muted">' + esc(editorsTitle(q.editors)) + '</div>' : '') : '';
  }
  function buttons() {
    var ro = !CAN || !ED || !ED.e;
    ['qe-save', 'qe-revert', 'qe-sup', 'qe-mark', 'qe-del', 'qe-fix-opt', 'qe-fix-o2', 'qe-fix-elec', 'qe-fix-all'].forEach(function (id) { $(id).disabled = ro; });
    if (ED && ED.e && !ED.tr) ['qe-fix-opt', 'qe-fix-o2', 'qe-fix-elec', 'qe-fix-all'].forEach(function (id) { $(id).disabled = true; });
    if (!ED || !ED.e) return;
    var confirm = !ED.dirty && !!ED.e.review_required;     // nothing moved: Save confirms NN2's guesses
    $('qe-save').classList.toggle('dirty', !!ED.dirty || confirm);
    $('qe-save').disabled = ro || !(ED.dirty || confirm);
    $('qe-save').textContent = confirm ? 'Confirm' : 'Save';
    $('qe-save').title = confirm ? 'The algorithm was unsure about this event: confirm its points as they are (Enter). ' +
      'It then counts in clustering.' : 'Save the moved points (Enter)';
    $('qe-sup').textContent = ED.e.suppressed ? 'Un-suppress' : 'Suppress';
    $('qe-mark').textContent = ED.e.marked ? 'Unmark' : 'Mark';
    $('qe-del').textContent = ED.armed ? 'Click again to delete' : 'Delete';
    $('qe-del').classList.toggle('armed', !!ED.armed);
    $('qe-prev').disabled = ED.i <= 0;
    $('qe-next').disabled = ED.i >= VIEW.length - 1;
  }
  // geometry of the plot
  function geo() {
    var cv = $('qe-cv'), W = cv.clientWidth, H = cv.clientHeight, tr = ED.tr;
    var chs = tr ? tr.channels : [], L = 64, Rm = 12, T = 8, Bm = 26, gap = 8, n = Math.max(chs.length, 1);
    var hh = (H - T - Bm - gap * (n - 1)) / n;
    var t0 = tr ? tr.t0 : 0, t1 = tr ? tr.t1 : 1;
    return {W: W, H: H, L: L, R: W - Rm, T: T, hh: hh, gap: gap, n: n, chs: chs, t0: t0, t1: t1,
            X: function (t) { return L + (t - t0) / (t1 - t0) * (W - Rm - L); },
            T2: function (x) { return t0 + (x - L) / (W - Rm - L) * (t1 - t0); },
            top: function (k) { return T + k * (hh + gap); }};
  }
  function chField(role) { return role === 'elec' ? ELF : OPTF; }
  function draw() {
    var cv = $('qe-cv'), r = window.devicePixelRatio || 1;
    if (!ED) return;
    var G = geo();
    cv.width = G.W * r; cv.height = G.H * r;
    var ctx = cv.getContext('2d'); ctx.setTransform(r, 0, 0, r, 0, 0);
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, G.W, G.H);
    if (!ED.tr) return;
    var tm = ED.times;
    if (tm.window_start != null && tm.window_end != null) {
      ctx.fillStyle = 'rgba(37,99,235,0.07)';
      ctx.fillRect(G.X(tm.window_start), G.T, G.X(tm.window_end) - G.X(tm.window_start), G.H - G.T - 26);
    }
    ctx.save(); ctx.beginPath(); ctx.rect(G.L, 0, G.R - G.L, G.H); ctx.clip();
    G.chs.forEach(function (ch, k) {
      var top = G.top(k), ys = ch.y.filter(function (v) { return v != null; });
      var lo = Math.min.apply(null, ys.length ? ys : [0]), hi = Math.max.apply(null, ys.length ? ys : [1]), pad = (hi - lo) * 0.06 || 1;
      ch._lo = lo - pad; ch._hi = hi + pad;
      var Y = function (v) { return top + G.hh - (v - ch._lo) / (ch._hi - ch._lo) * G.hh; };
      ch._Y = Y;
      ctx.strokeStyle = '#e5e7eb'; ctx.strokeRect(G.L, top, G.R - G.L, G.hh);
      ctx.strokeStyle = '#334e9c'; ctx.lineWidth = 1; ctx.beginPath();
      var pen = false;
      for (var i = 0; i < ch.t.length; i++) {
        if (ch.y[i] == null) { pen = false; continue; }
        var x = G.X(ch.t[i]), y = Y(ch.y[i]);
        if (pen) ctx.lineTo(x, y); else { ctx.moveTo(x, y); pen = true; }
      }
      ctx.stroke();
    });
    // window edges across every channel
    ['window_start', 'window_end'].forEach(function (f) {
      if (tm[f] == null) return;
      var x = G.X(tm[f]), on = ED.sel === f;
      ctx.setLineDash([5, 4]); ctx.strokeStyle = on ? '#0f172a' : COL.W; ctx.lineWidth = on ? 2 : 1.2;
      ctx.beginPath(); ctx.moveTo(x, G.T); ctx.lineTo(x, G.T + G.n * (G.hh + G.gap) - G.gap); ctx.stroke(); ctx.setLineDash([]);
    });
    // original positions of points moved in QC (dashed)
    var orig = PREF.ghost && ED.e && ED.e.qc && ED.e.qc.modified ? ED.e.qc.original : null;
    if (orig) {
      G.chs.forEach(function (ch, k) {
        var top = G.top(k), col = ch.role === 'elec' ? COL.E : (ch.role === 'opt' ? COL.O : COL.R);
        chField(ch.role).forEach(function (f) {
          if (orig[f] == null || (tm[f] != null && Math.abs(orig[f] - tm[f]) < 1e-9)) return;
          var x = G.X(orig[f]);
          ctx.strokeStyle = col; ctx.globalAlpha = 0.5; ctx.lineWidth = 1.4; ctx.setLineDash([4, 4]);
          ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + G.hh); ctx.stroke(); ctx.setLineDash([]);
          var lab = (ch.role === 'optref' ? LAB[f].replace('O', 'R') : LAB[f]) + ' before';
          ctx.font = '11px sans-serif'; ctx.fillStyle = col; ctx.fillText(lab, x + 3, top + G.hh * 0.45); ctx.globalAlpha = 1;
        });
      });
      ['window_start', 'window_end'].forEach(function (f) {
        if (orig[f] == null || (tm[f] != null && Math.abs(orig[f] - tm[f]) < 1e-9)) return;
        var x = G.X(orig[f]);
        ctx.strokeStyle = COL.W; ctx.globalAlpha = 0.45; ctx.lineWidth = 1; ctx.setLineDash([2, 5]);
        ctx.beginPath(); ctx.moveTo(x, G.T); ctx.lineTo(x, G.T + G.n * (G.hh + G.gap) - G.gap); ctx.stroke();
        ctx.setLineDash([]); ctx.globalAlpha = 1;
      });
    }
    // landmarks
    G.chs.forEach(function (ch, k) {
      var top = G.top(k), col = ch.role === 'elec' ? COL.E : (ch.role === 'opt' ? COL.O : COL.R);
      var lastX = -1e9, row = 0;                          // points close together: labels on a second row
      chField(ch.role).filter(function (f) { return tm[f] != null; })
        .sort(function (a, b) { return tm[a] - tm[b]; }).forEach(function (f) {
        var x = G.X(tm[f]), on = ED.sel === f, v = valueAt(ch, tm[f]);
        row = (x - lastX < 30) ? (row + 1) % 3 : 0; lastX = x;
        var ly = top + 2 + row * 18;
        ctx.strokeStyle = col; ctx.lineWidth = on ? 2.4 : 1.4; ctx.globalAlpha = on ? 1 : 0.85;
        ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + G.hh); ctx.stroke(); ctx.globalAlpha = 1;
        if (v != null) { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, ch._Y(v), on ? 5.5 : 4, 0, 2 * Math.PI); ctx.fill(); }
        var lab = ch.role === 'optref' ? LAB[f].replace('O', 'R') : LAB[f];
        ctx.font = (on ? 'bold ' : '') + '12px sans-serif';
        var w = ctx.measureText(lab).width + 8;
        ctx.fillStyle = on ? col : '#fff'; ctx.fillRect(x - w / 2, ly, w, 16);
        ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.strokeRect(x - w / 2, ly, w, 16);
        ctx.fillStyle = on ? '#fff' : col; ctx.fillText(lab, x - w / 2 + 4, ly + 12);
      });
    });
    if (PREF.gaps) drawGaps(ctx, G, tm);
    ctx.restore();
    // axes labels
    ctx.fillStyle = '#374151'; ctx.font = '11px sans-serif';
    G.chs.forEach(function (ch, k) {
      var top = G.top(k);
      ctx.save(); ctx.translate(12, top + G.hh / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center';
      ctx.fillText(ch.name + (ch.units ? ' [' + ch.units + ']' : ''), 0, 0); ctx.restore();
      ctx.textAlign = 'right';
      ctx.fillText(fmt(ch._hi), G.L - 4, top + 10); ctx.fillText(fmt(ch._lo), G.L - 4, top + G.hh - 2);
      ctx.textAlign = 'left';
    });
    var yb = G.H - 8;
    ctx.fillText(fmtT(G.t0) + ' s', G.L, yb);
    ctx.textAlign = 'right'; ctx.fillText(fmtT(G.t1) + ' s', G.R, yb); ctx.textAlign = 'center';
    ctx.fillStyle = '#6b7280';
    ctx.fillText(ED.sel ? 'selected: ' + (LAB[ED.sel] === 'W' ? (ED.sel === 'window_start' ? 'window start' : 'window end') : LAB[ED.sel]) +
      ' at ' + fmtT(tm[ED.sel]) + ' s' : 'drag a point, or press 1–7', (G.L + G.R) / 2, yb);
    ctx.textAlign = 'left';
  }
  // time between points: |---- 310 ms ----| between neighbouring points (first row) and over the whole
  // event (O1→O3, E1→E4, second row), at the bottom of the optical and electrical panels
  var GAPS = {opt: [[['event_start', 'event_plateau'], ['event_plateau', 'event_end']], [['event_start', 'event_end']]],
              elec: [[['entry_base_t', 'entry_peak_t'], ['entry_peak_t', 'exit_peak_t'], ['exit_peak_t', 'exit_base_t']],
                     [['entry_base_t', 'exit_base_t']]]};
  var LASTGAPS = [];
  function gapList(tm) {
    var out = [];
    Object.keys(GAPS).forEach(function (role) {
      GAPS[role].forEach(function (row, r) {
        row.forEach(function (pr) {
          if (tm[pr[0]] == null || tm[pr[1]] == null) return;
          out.push({role: role, row: r, a: pr[0], b: pr[1], dt: tm[pr[1]] - tm[pr[0]], text: fmtGap(tm[pr[1]] - tm[pr[0]])});
        });
      });
    });
    return out;
  }
  function drawGaps(ctx, G, tm) {
    LASTGAPS = gapList(tm);
    G.chs.forEach(function (ch, k) {
      if (ch.role !== 'opt' && ch.role !== 'elec') return;
      var top = G.top(k), base = top + G.hh, col = ch.role === 'elec' ? COL.E : COL.O, used = [];
      LASTGAPS.filter(function (g) { return g.role === ch.role; }).forEach(function (g) {
        var x1 = G.X(tm[g.a]), x2 = G.X(tm[g.b]), lo = Math.min(x1, x2), hi = Math.max(x1, x2);
        var y = base - 12 - (1 - g.row) * 22, neg = g.dt < 0, c = neg ? '#b91c1c' : col;
        ctx.strokeStyle = c; ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(lo, y); ctx.lineTo(hi, y);
        ctx.moveTo(lo, y - 5); ctx.lineTo(lo, y + 5); ctx.moveTo(hi, y - 5); ctx.lineTo(hi, y + 5); ctx.stroke();
        ctx.font = '11.5px sans-serif';
        var w = ctx.measureText(g.text).width + 8, cx = (lo + hi) / 2, ty = y;
        // a label that does not fit between the bars goes above them; labels never overlap
        if (w > hi - lo - 4) ty = y - 13;
        for (var guard = 0; guard < 6; guard++) {
          var hitL = used.some(function (u) { return Math.abs(u.y - ty) < 13 && cx - w / 2 < u.x2 && cx + w / 2 > u.x1; });
          if (!hitL) break;
          ty -= 13;
        }
        used.push({x1: cx - w / 2, x2: cx + w / 2, y: ty});
        ctx.fillStyle = 'rgba(255,255,255,0.92)'; ctx.fillRect(cx - w / 2, ty - 7, w, 14);
        ctx.fillStyle = c; ctx.textAlign = 'center'; ctx.fillText(g.text, cx, ty + 4); ctx.textAlign = 'left';
        g.x = cx; g.y = ty;
      });
    });
  }
  function valueAt(ch, t) {
    var a = ch.t, n = a.length;
    if (!n || t < a[0] || t > a[n - 1]) return null;
    var lo = 0, hi = n - 1;
    while (hi - lo > 1) { var m = (lo + hi) >> 1; if (a[m] <= t) lo = m; else hi = m; }
    return ch.y[lo] != null ? ch.y[lo] : ch.y[hi];
  }
  function hit(x, y) {
    var G = geo(), best = null, bd = 8;
    var k = Math.floor((y - G.T) / (G.hh + G.gap));
    if (k >= 0 && k < G.n) {
      chField(G.chs[k].role).forEach(function (f) {
        if (ED.times[f] == null) return;
        var d = Math.abs(G.X(ED.times[f]) - x);
        if (d < bd) { bd = d; best = f; }
      });
    }
    ['window_start', 'window_end'].forEach(function (f) {
      if (ED.times[f] == null) return;
      var d = Math.abs(G.X(ED.times[f]) - x);
      if (d < Math.min(bd, 6)) { bd = d; best = f; }
    });
    return best;
  }
  function pos(ev) { var b = $('qe-cv').getBoundingClientRect(); return [ev.clientX - b.left, ev.clientY - b.top]; }
  function down(ev) {
    if (!ED || !ED.tr || ev.button !== 0) return;
    var p = pos(ev), f = hit(p[0], p[1]);
    if (f && CAN) { ED.sel = f; ED.drag = {f: f}; }
    else { if (f) ED.sel = f; ED.drag = {pan: true, x: p[0], t0: ED.tr.t0, t1: ED.tr.t1}; }
    ev.preventDefault(); draw();
  }
  function move(ev) {
    if (!ED || !ED.tr) return;
    var p = pos(ev), G = geo();
    if (!ED.drag) { $('qe-cv').style.cursor = hit(p[0], p[1]) && CAN ? 'ew-resize' : 'grab'; return; }
    if (ED.drag.f) {
      setTime(ED.drag.f, Math.min(Math.max(G.T2(p[0]), G.t0), G.t1));
    } else if (ED.drag.pan) {
      var dt = (p[0] - ED.drag.x) / (G.R - G.L) * (ED.drag.t1 - ED.drag.t0);
      ED.tr.t0 = ED.drag.t0 - dt; ED.tr.t1 = ED.drag.t1 - dt; ED.range = [ED.tr.t0, ED.tr.t1]; draw();
    }
  }
  function up() {
    if (!ED || !ED.drag) return;
    var d = ED.drag; ED.drag = null;
    if (d.pan && ED.range) fetchRange();
  }
  function setTime(f, t) {
    ED.times[f] = t; ED.dirty = true; ED.armed = false;
    draw(); buttons(); previewSoon();
  }
  var pvT = null;
  function previewSoon() {
    clearTimeout(pvT);
    pvT = setTimeout(function () {
      if (!ED) return;
      var id = ED.e.id;
      api(U.event + id + '/preview', {times: ED.times}).then(function (d) {
        if (!ED || ED.e.id !== id) return;
        ED.meas = d.derived; ED.flags = d.flags; side();
      }, function () {});
    }, 120);
  }
  function wheel(ev) {
    if (!ED || !ED.tr) return;
    ev.preventDefault();
    var G = geo(), t = G.T2(pos(ev)[0]), f = ev.deltaY > 0 ? 1.25 : 0.8;
    var a = t - (t - G.t0) * f, b = t + (G.t1 - t) * f;
    if (b - a < 1e-4) return;
    ED.tr.t0 = a; ED.tr.t1 = b; ED.range = [a, b]; draw();
    clearTimeout(ED.zt); ED.zt = setTimeout(fetchRange, 250);
  }
  function fetchRange() {
    if (!ED) return;
    var id = ED.e.id, rg = ED.range;
    if (!rg) {
      ED.tr = ED.full;
      if (ED.full && ED.fullRange) { ED.full.t0 = ED.fullRange[0]; ED.full.t1 = ED.fullRange[1]; }
      draw(); return;
    }
    api(U.event + id + '?' + qs({t0: rg[0], t1: rg[1], pts: 1800})).then(function (d) {
      if (!ED || ED.e.id !== id || !d.trace || ED.range !== rg) return;
      ED.tr = d.trace; draw();
    }, function () {});
  }
  function keyMove(dir, big) {
    if (!ED || !ED.sel || !CAN || ED.times[ED.sel] == null) return;
    var G = geo(), px = (G.t1 - G.t0) / (G.R - G.L);
    setTime(ED.sel, ED.times[ED.sel] + dir * px * (big ? 10 : 1));
  }
  // ---- actions
  function save() {
    if (!ED || !ED.e || !CAN) return Promise.resolve(true);
    var confirming = !ED.dirty && !!ED.e.review_required;
    if (!ED.dirty && !confirming) { msg('Nothing to save.'); return Promise.resolve(true); }
    var id = ED.e.id;
    msg(confirming ? 'Confirming…' : 'Saving…');
    return api(U.event + id + '/save', {times: ED.times, version: ED.e.version}).then(function (d) {
      if (!ED || ED.e.id !== id) return true;
      ED.e = d.event; ED.times = Object.assign({}, d.event.times); ED.meas = d.event.derived; ED.flags = d.event.flags;
      ED.dirty = false; ED.saved = ED.saved || d.changed;
      remember(d.event); updateItem(d.event); side(); buttons(); draw();
      msg(confirming ? 'Confirmed: checked by a person, it counts in clustering now.' :
          d.changed ? 'Saved.' + (ED.snap.suppressed && !d.event.suppressed ? ' Editing put the event back into clustering (un-suppressed).' : '') +
          (ED.snap.review_required && !d.event.review_required ? ' No longer review required.' : '') : 'Nothing changed.');
      return true;
    }, function (e) {
      msg('Not saved: ' + e.message, true);
      if (e.data && e.data.event) remember(e.data.event);
      if (e.data && e.data.event && ED && ED.e.id === id) { ED.e = e.data.event; ED.times = Object.assign({}, e.data.event.times); ED.dirty = false; side(); buttons(); draw(); }
      return false;
    });
  }
  function step(dir) {
    if (!ED) return;
    var j = ED.i + dir;
    if (j < 0 || j >= VIEW.length) return;
    var auto = $('qe-autosave').checked;
    if (ED.dirty && !auto && !ED.warned) { confirmLeave(); return; }
    (ED.dirty && auto ? save() : Promise.resolve(true)).then(function (ok) {
      if (!ok || !ED) return;
      var id = ED.e && ED.e.id;
      if (id && CAN) api(U.event + id + '/state', {reviewed: true}).then(function (d) { remember(d.event); updateItem(d.event); }, function () {});
      loadEvent(j);
    });
  }
  // Fix (fixer.py, 0.1.31): the server guesses where the points go; they move as if dragged
  var FIXNAME = {optical: 'Fix optical', o2: 'Fix O2', electrical: 'Fix electrical', all: 'Fix all'};
  function fix(part) {
    if (!ED || !ED.e || !CAN || !ED.tr || ED.fixing) return;
    var id = ED.e.id;
    ED.fixing = true;
    msg(FIXNAME[part] + '…');
    api(U.event + id + '/fix', {part: part, times: ED.times}).then(function (d) {
      if (!ED || ED.e.id !== id) return;
      ED.fixing = false;
      var moved = [];
      KEYF.forEach(function (f) {
        var t = d.times[f];
        if (t == null) return;
        if (ED.times[f] == null || Math.abs(ED.times[f] - t) > 5e-5) moved.push(LAB[f]);
        ED.times[f] = t;
      });
      if (moved.length) { ED.dirty = true; ED.armed = false; }
      // keep every point in view
      var ts = KEYF.map(function (f) { return ED.times[f]; }).filter(function (v) { return v != null; });
      var lo = Math.min.apply(null, ts), hi = Math.max.apply(null, ts);
      if (ED.tr && (lo < ED.tr.t0 || hi > ED.tr.t1)) {
        var pad = 0.15 * (hi - lo || 0.1);
        ED.range = [Math.min(lo - pad, ED.tr.t0), Math.max(hi + pad, ED.tr.t1)];
        ED.tr.t0 = ED.range[0]; ED.tr.t1 = ED.range[1];
        fetchRange();
      }
      draw(); buttons(); previewSoon();
      msg(FIXNAME[part] + ': ' + (moved.length ? 'moved ' + moved.join(', ') : 'the points were already there') +
          (d.text ? ' · ' + d.text : '') + (moved.length ? '. Save keeps them, Revert undoes.' : '.'));
    }, function (e) { if (ED) ED.fixing = false; msg(e.message, true); });
  }
  function revert() {
    if (!ED || !ED.e || !CAN) return;
    var s = ED.snap, st = {};
    if (!!s.suppressed !== !!ED.e.suppressed) { st.suppressed = s.suppressed; st.suppress_reason = s.suppress_reason; }
    if (!!s.marked !== !!ED.e.marked || (s.mark_note || '') !== (ED.e.mark_note || '')) { st.marked = s.marked; st.mark_note = s.mark_note; }
    var changedSaved = ED.saved || Object.keys(st).length;
    if (!changedSaved) {
      ED.times = Object.assign({}, s.times); ED.dirty = false; ED.meas = s.derived; ED.flags = s.flags;
      side(); buttons(); draw(); msg('Back to how it was when you opened it.');
      return;
    }
    var id = ED.e.id, fields = Object.assign({}, s.times, s.values);
    api(U.event + id + '/revert', {fields: fields, version: ED.e.version, state: st}).then(function (d) {
      if (!ED || ED.e.id !== id) return;
      ED.e = d.event; ED.times = Object.assign({}, d.event.times); ED.meas = d.event.derived; ED.flags = d.event.flags;
      ED.dirty = false; ED.saved = false; $('qe-note').value = d.event.mark_note || '';
      remember(d.event); updateItem(d.event); side(); buttons(); draw(); msg('Back to how it was when you opened it (saved).');
    }, function (e) { msg('Revert failed: ' + e.message, true); });
  }
  function state(body, done) {
    var id = ED.e.id;
    return api(U.event + id + '/state', body).then(function (d) {
      if (!ED || ED.e.id !== id) return;
      ED.e = Object.assign(ED.e, {suppressed: d.event.suppressed, suppress_reason: d.event.suppress_reason,
                                   marked: d.event.marked, mark_note: d.event.mark_note, reviewed: d.event.reviewed});
      if (!ED.dirty) remember(d.event);
      updateItem(Object.assign({}, d.event, {times: ED.dirty ? ED.times : d.event.times}));
      side(); buttons(); msg(done);
    }, function (e) { msg(e.message, true); });
  }
  function toggleSup() {
    if (!ED || !ED.e || !CAN) return;
    var on = !ED.e.suppressed;
    state({suppressed: on, reason: on ? ($('qe-note').value || '') : ''},
          on ? 'Suppressed: left out of clustering (still in the set, the Tagger and exports).' : 'Un-suppressed: back in clustering.');
  }
  function toggleMark() {
    if (!ED || !ED.e || !CAN) return;
    var on = !ED.e.marked;
    state({marked: on, note: $('qe-note').value || ''}, on ? 'Marked (Show: marked lists these).' : 'Mark removed.');
  }
  function del() {
    if (!ED || !ED.e || !CAN) return;
    if (!ED.armed) { ED.armed = true; buttons(); msg('Click Delete again (or press Del) to delete this event.'); return; }
    var id = ED.e.id, i = ED.i;
    api(U.event + id + '/delete', {}).then(function () {
      LIST = LIST.filter(function (x) { return x.id !== id; });
      delete CACHE[id];
      VIEW.splice(i, 1);
      var c = document.querySelector('.qc-card[data-id="' + id + '"]');
      if (c) c.remove();
      Array.prototype.forEach.call(document.querySelectorAll('.qc-card'), function (el, k) { el.dataset.i = k; });
      SHOWN = Math.max(0, SHOWN - 1);
      progress();
      ED.dirty = false;
      if (VIEW.length) loadEvent(Math.min(i, VIEW.length - 1)); else closeEditor();
      msg('Deleted.');
    }, function (e) { msg('Not deleted: ' + e.message, true); });
  }
  document.addEventListener('keydown', function (ev) {
    var open = ED && $('qc-ed') && $('qc-ed').classList.contains('on');
    if (!open) {
      var tag = ev.target && ev.target.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (ev.key === '+' || ev.key === '=') { setSize(SZ + 1); ev.preventDefault(); }
      else if (ev.key === '-' || ev.key === '_') { setSize(SZ - 1); ev.preventDefault(); }
      return;
    }
    if (ev.target && (ev.target.id === 'qe-note' || ev.target.tagName === 'SELECT')) {
      if (ev.key === 'Escape') ev.target.blur();
      return;
    }
    var k = ev.key, done = true, mod = ev.ctrlKey || ev.metaKey || ev.altKey;
    if (k >= '1' && k <= '7') { ED.sel = KEYF[+k - 1]; draw(); }
    else if (k === '8') { ED.sel = 'window_start'; draw(); }
    else if (k === '9') { ED.sel = 'window_end'; draw(); }
    else if (k === 'ArrowLeft') step(-1);
    else if (k === 'ArrowRight') step(1);
    else if (ev.code === 'Comma') keyMove(-1, ev.shiftKey);
    else if (ev.code === 'Period') keyMove(1, ev.shiftKey);
    else if (k === 'Enter') save();
    else if (k === 'n' || k === 'N') step(1);
    else if (k === 'p' || k === 'P') step(-1);
    else if (k === 'z' || k === 'Z') revert();
    else if ((k === 'o' || k === 'O') && !mod) fix('optical');
    else if ((k === 'h' || k === 'H') && !mod) fix('o2');
    else if ((k === 'e' || k === 'E') && !mod) fix('electrical');
    else if ((k === 'f' || k === 'F') && !mod) fix('all');
    else if (k === 's' || k === 'S') toggleSup();
    else if (k === 'm' || k === 'M') toggleMark();
    else if (k === 'Delete') del();
    else if (k === 't' || k === 'T') { if (ED.tagger) window.open(ED.tagger, '_blank'); }
    else if (k === 'Escape') closeEditor();
    else done = false;
    if (done) ev.preventDefault();
  });

  // for tests/qc_test.py: where a point is on screen
  window.__nanotagQC = {
    state: function () { return ED && ED.e ? {id: ED.e.id, i: ED.i, times: ED.times, dirty: ED.dirty, sel: ED.sel} : null; },
    gaps: function () { return PREF.gaps ? LASTGAPS.map(function (g) { return {a: g.a, b: g.b, text: g.text, row: g.row}; }) : []; },
    fmtGap: fmtGap, pref: function () { return Object.assign({}, PREF); },
    xOf: function (t) { var G = geo(), b = document.getElementById('qe-cv').getBoundingClientRect(); return b.left + G.X(t); },
    yOfChannel: function (k) { var G = geo(), b = document.getElementById('qe-cv').getBoundingClientRect(); return b.top + G.top(k) + G.hh / 2; }
  };
  bar();
  load();
})();
