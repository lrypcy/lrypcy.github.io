/* 左侧目录（rail）：展开状态记忆、当前文章定位、实时关键词过滤、整体收起/展开 */
(function () {
  var KEY = 'pcy-rail-pref';
  var rail = document.getElementById('rail');
  if (!rail) return;

  var pref = { open: [], collapsed: false };
  try {
    var saved = JSON.parse(localStorage.getItem(KEY) || '{}');
    if (saved && Array.isArray(saved.open)) pref.open = saved.open;
    if (saved && typeof saved.collapsed === 'boolean') pref.collapsed = saved.collapsed;
  } catch (e) {}
  function save() { try { localStorage.setItem(KEY, JSON.stringify(pref)); } catch (e) {} }

  var filtering = false;
  var cats = [].slice.call(rail.querySelectorAll('.rail-cat'));

  function restoreCats() {
    cats.forEach(function (d) {
      var name = d.getAttribute('data-cat');
      var isCurrent = d.getAttribute('data-current') === '1';
      d.open = isCurrent || pref.open.indexOf(name) >= 0;
    });
  }

  cats.forEach(function (d) {
    var name = d.getAttribute('data-cat');
    d.addEventListener('toggle', function () {
      if (filtering) return;
      var i = pref.open.indexOf(name);
      if (d.open && i < 0) pref.open.push(name);
      else if (!d.open && i >= 0) pref.open.splice(i, 1);
      save();
    });
  });
  restoreCats();

  /* 当前文章滚动进视野 */
  var current = rail.querySelector('.rail-posts a.is-current');
  var scroll = document.getElementById('railScroll');
  if (current && scroll) {
    var jump = function () {
      var top = current.offsetTop - scroll.clientHeight / 2;
      scroll.scrollTop = top > 0 ? top : 0;
    };
    jump();
    if (window.requestAnimationFrame) window.requestAnimationFrame(jump);
  }

  /* 实时关键词筛选目录 */
  var filterInput = document.getElementById('railFilter');
  if (filterInput) {
    var secs = [].slice.call(rail.querySelectorAll('.rail-sec'));
    filterInput.addEventListener('input', function () {
      var q = filterInput.value.trim().toLowerCase();
      filtering = !!q;
      if (!q) {
        secs.forEach(function (sec) { sec.hidden = false; });
        cats.forEach(function (c) {
          c.hidden = false;
          [].slice.call(c.querySelectorAll('.rail-series')).forEach(function (ser) {
            ser.hidden = false;
            ser.open = ser.getAttribute('data-current-series') === '1';
            [].slice.call(ser.querySelectorAll('.rail-posts li')).forEach(function (li) { li.hidden = false; });
          });
        });
        restoreCats();
        return;
      }

      secs.forEach(function (sec) {
        var secHit = false;
        [].slice.call(sec.querySelectorAll('.rail-cat')).forEach(function (c) {
          var catName = (c.getAttribute('data-cat') || '').toLowerCase();
          var catNameHit = catName.indexOf(q) >= 0;
          var catHit = false;
          [].slice.call(c.querySelectorAll('.rail-series')).forEach(function (ser) {
            var sName = (ser.querySelector('.rail-series-name') ? ser.querySelector('.rail-series-name').textContent : '').toLowerCase();
            var serNameHit = sName.indexOf(q) >= 0;
            var serHit = false;
            [].slice.call(ser.querySelectorAll('.rail-posts li')).forEach(function (li) {
              var txt = (li.textContent || '').toLowerCase();
              var ok = catNameHit || serNameHit || txt.indexOf(q) >= 0;
              li.hidden = !ok;
              if (ok) serHit = true;
            });
            ser.hidden = !serHit;
            ser.open = serHit;
            if (serHit) catHit = true;
          });
          c.hidden = !catHit;
          c.open = catHit;
          if (catHit) secHit = true;
        });
        sec.hidden = !secHit;
      });
    });
  }

  /* 整体收起 / 展开 */
  var btn = document.getElementById('railCollapse');
  function applyCollapsed() {
    document.documentElement.classList.toggle('rail-off', pref.collapsed);
    if (!btn) return;
    var icon = btn.querySelector('.rail-toggle-icon');
    var text = btn.querySelector('.rail-toggle-text');
    if (icon) icon.textContent = pref.collapsed ? '»' : '«';
    if (text) text.textContent = pref.collapsed ? '展开' : '收起';
    btn.title = pref.collapsed ? '展开目录' : '收起目录';
    btn.setAttribute('aria-expanded', pref.collapsed ? 'false' : 'true');
  }
  if (btn) {
    btn.addEventListener('click', function () {
      pref.collapsed = !pref.collapsed;
      applyCollapsed();
      save();
    });
  }
  applyCollapsed();
})();
