/* 现代右侧分级大纲（On This Page）+ 窄屏正文顶部可折叠目录
   - 宽屏 (>=1100px)：挂载于右侧 .outline-card (#outlineNav)，常驻 H2 + H3 层级、滚动高亮、阅读百分比
   - 窄屏 (<1100px)：自动在正文顶部生成 <details class="post-toc"> 可折叠目录卡
   - 文章页与资讯页共用 */
(function () {
  'use strict';

  var BREAK_OUTLINE = 1100;

  window.pcyToc = function (opts) {
    opts = opts || {};
    var body = document.querySelector('.post-body');
    if (!body) return;

    var sel = opts.selector || 'h2, h3';
    var min = typeof opts.minItems === 'number' ? opts.minItems : 2;
    var grouped = !!opts.grouped;

    var hs = [].slice.call(body.querySelectorAll(sel)).filter(function (h) {
      return !h.closest('.post-toc') && !h.closest('.callout');
    });

    var itemCount = grouped
      ? hs.filter(function (h) { return h.tagName !== 'H2'; }).length
      : hs.length;

    var outlineRail = document.getElementById('outlineRail');
    var outlineNav = document.getElementById('outlineNav');
    var outlinePct = document.getElementById('outlinePct');
    var outlineBar = document.getElementById('outlineBar');

    if (itemCount < min) {
      if (outlineNav) outlineNav.innerHTML = '<div class="outline-empty">本篇结构简洁，无需目录跳转。</div>';
      bindAuxButtons();
      return;
    }

    hs.forEach(function (h, i) {
      if (!h.id) h.id = 'sec-' + (i + 1);
    });

    function headingText(h) {
      var clone = h.cloneNode(true);
      var anchors = clone.querySelectorAll('.heading-anchor');
      for (var i = 0; i < anchors.length; i++) anchors[i].remove();
      return (clone.textContent || '').trim();
    }

    function catOf(el) {
      if (!grouped) return '';
      if (el.tagName === 'H2') {
        var own = el.id || '';
        return own.indexOf('cat-') === 0 ? own.slice(4) : '';
      }
      var cur = el.previousElementSibling;
      while (cur) {
        if (cur.tagName === 'H2') {
          var id = cur.id || '';
          return id.indexOf('cat-') === 0 ? id.slice(4) : '';
        }
        cur = cur.previousElementSibling;
      }
      return '';
    }

    /* 1. 填充右侧常驻大纲 (#outlineNav) */
    var railLinks = [];
    if (outlineNav) {
      var ul = document.createElement('ul');
      ul.className = 'outline-list';
      hs.forEach(function (h) {
        var li = document.createElement('li');
        var isSub = h.tagName === 'H3';
        var isSec = grouped && h.tagName === 'H2';
        li.className = 'outline-item' + (isSub ? ' is-sub' : '') + (isSec ? ' is-section' : '');
        var key = catOf(h);
        if (key) li.setAttribute('data-cat', key);

        var a = document.createElement('a');
        a.href = '#' + h.id;
        a.textContent = headingText(h);
        a.addEventListener('click', function (e) {
          e.preventDefault();
          h.scrollIntoView({ behavior: 'smooth', block: 'start' });
          if (history.replaceState) history.replaceState(null, '', '#' + h.id);
        });
        li.appendChild(a);
        ul.appendChild(li);
        railLinks.push(a);
      });
      outlineNav.innerHTML = '';
      outlineNav.appendChild(ul);
    }

    /* 2. 生成窄屏正文顶部可折叠目录卡 (<details class="post-toc">) */
    var inlineToc = document.createElement('details');
    inlineToc.className = 'post-toc post-toc-mobile';
    inlineToc.open = false;
    var summary = document.createElement('summary');
    summary.className = 'post-toc-title';
    summary.textContent = '本文目录 · ' + hs.length + ' 节';
    var mUl = document.createElement('ul');
    var inlineLinks = [];
    hs.forEach(function (h) {
      var li = document.createElement('li');
      if (h.tagName === 'H3') li.className = 'is-sub';
      if (grouped && h.tagName === 'H2') li.classList.add('is-section');
      var key = catOf(h);
      if (key) li.setAttribute('data-cat', key);
      var a = document.createElement('a');
      a.href = '#' + h.id;
      a.textContent = headingText(h);
      a.addEventListener('click', function (e) {
        e.preventDefault();
        h.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
      li.appendChild(a);
      mUl.appendChild(li);
      inlineLinks.push(a);
    });
    inlineToc.appendChild(summary);
    inlineToc.appendChild(mUl);
    body.insertBefore(inlineToc, body.firstChild);

    /* 3. 滚动高亮 + 阅读进度百分比 */
    var lastIdx = -1;
    var raf = 0;

    function updateSpy() {
      raf = 0;
      var y = window.scrollY + 120;
      var idx = 0;
      for (var i = 0; i < hs.length; i++) {
        if (hs[i].getBoundingClientRect().top + window.scrollY <= y) idx = i;
        else break;
      }

      if (idx !== lastIdx) {
        lastIdx = idx;
        for (var j = 0; j < railLinks.length; j++) {
          var on = j === idx;
          railLinks[j].classList.toggle('is-active', on);
          if (on) railLinks[j].setAttribute('aria-current', 'location');
          else railLinks[j].removeAttribute('aria-current');
        }
        for (var k = 0; k < inlineLinks.length; k++) {
          inlineLinks[k].classList.toggle('active', k === idx);
        }
        if (outlineNav && railLinks[idx]) {
          var activeEl = railLinks[idx];
          var navRect = outlineNav.getBoundingClientRect();
          var itemRect = activeEl.getBoundingClientRect();
          if (itemRect.top < navRect.top + 24 || itemRect.bottom > navRect.bottom - 24) {
            outlineNav.scrollTo({
              top: activeEl.offsetTop - outlineNav.clientHeight / 2 + 16,
              behavior: 'smooth'
            });
          }
        }
      }

      var max = document.documentElement.scrollHeight - window.innerHeight;
      var pct = max > 0 ? Math.min(100, Math.max(0, Math.round((window.scrollY / max) * 100))) : 0;
      if (outlinePct) outlinePct.textContent = pct + '%';
      if (outlineBar) outlineBar.style.transform = 'scaleX(' + (pct / 100).toFixed(4) + ')';
    }

    function schedule() {
      if (!raf) raf = requestAnimationFrame(updateSpy);
    }

    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule, { passive: true });
    updateSpy();
    bindAuxButtons();

    function bindAuxButtons() {
      var topBtn = document.getElementById('outlineScrollTop');
      if (topBtn && !topBtn._bound) {
        topBtn._bound = true;
        topBtn.addEventListener('click', function () {
          window.scrollTo({ top: 0, behavior: 'smooth' });
        });
      }
      var cBtn = document.getElementById('openCommentsDrawer');
      if (cBtn && !cBtn._bound) {
        cBtn._bound = true;
        cBtn.addEventListener('click', function () {
          if (window.PCYComments && window.PCYComments.open) window.PCYComments.open();
        });
      }
    }

    window.PCYToc = { reposition: schedule };
  };
})();
