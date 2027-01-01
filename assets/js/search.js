/* 全站命令面板与多词搜索引擎（⌘K / Ctrl+K）
   - 空查询状态：快捷导航 + 主题/专注命令 + 最新文章
   - 多词空格检索：所有词均命中即匹配，按 标题 > 标签 > 分类 > 正文 加权排序
   - 完整键盘导航（↑↓ / ↵ / Esc）与焦点恢复 */
(function () {
  'use strict';

  var overlay = document.getElementById('searchOverlay');
  var input = document.getElementById('searchInput');
  var results = document.getElementById('searchResults');
  var trigger = document.querySelector('.search-trigger');
  if (!overlay || !input || !results) return;

  var posts = null;
  var loading = false;
  var activeIndex = -1;
  var typeFilter = 'all';
  var lastQuery = '';
  var lastFocus = null;
  var recentPosts = [];

  try {
    var recentEl = document.getElementById('pcy-recent-posts');
    if (recentEl) recentPosts = JSON.parse(recentEl.textContent || '[]');
  } catch (e) {}

  function escapeHtml(s) {
    return String(s || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function open() {
    lastFocus = document.activeElement;
    overlay.hidden = false;
    requestAnimationFrame(function () {
      overlay.classList.add('is-open');
    });
    document.body.style.overflow = 'hidden';
    input.value = '';
    lastQuery = '';
    typeFilter = 'all';
    renderHomeView();
    setTimeout(function () { input.focus(); }, 40);
    // 后台预热索引，用户输入第一下几乎零延迟
    loadIndex(function () {});
  }

  function close() {
    overlay.classList.remove('is-open');
    document.body.style.overflow = '';
    activeIndex = -1;
    setTimeout(function () {
      if (!overlay.classList.contains('is-open')) overlay.hidden = true;
    }, 180);
    if (lastFocus && lastFocus.focus) {
      try { lastFocus.focus(); } catch (e) {}
    }
  }

  if (trigger) trigger.addEventListener('click', open);

  document.addEventListener('keydown', function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      if (overlay.classList.contains('is-open')) close();
      else open();
    } else if (e.key === 'Escape' && overlay.classList.contains('is-open')) {
      e.preventDefault();
      close();
    }
  });

  overlay.addEventListener('click', function (e) {
    if (e.target === overlay) close();
  });

  function loadIndex(cb) {
    if (posts) return cb();
    if (window.__PCY_INDEX__) {
      posts = window.__PCY_INDEX__;
      return cb();
    }
    if (loading) return;
    loading = true;
    fetch('/search-index.json')
      .then(function (r) { return r.json(); })
      .then(function (data) {
        posts = Array.isArray(data) ? data : [];
        window.__PCY_INDEX__ = posts;
        loading = false;
        cb();
      })
      .catch(function () {
        loading = false;
        if (lastQuery) {
          results.innerHTML = '<div class="search-empty">搜索索引加载失败，请稍后重试。</div>';
        }
      });
  }

  function renderHomeView() {
    var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    var isPost = document.body.classList.contains('page-post-detail');
    var html = '<div class="search-section-label">快捷操作</div><div class="search-cmd-list">';
    html += '<button type="button" class="search-result-item search-cmd-item" data-cmd="theme">' +
      '<span class="search-cmd-title">' + (isDark ? '切换到浅色模式' : '切换到深色模式') + '</span>' +
      '<kbd class="search-cmd-kbd">T</kbd></button>';
    if (isPost) {
      var isFocus = document.documentElement.classList.contains('focus-mode');
      html += '<button type="button" class="search-result-item search-cmd-item" data-cmd="focus">' +
        '<span class="search-cmd-title">' + (isFocus ? '退出专注阅读模式' : '进入专注阅读模式') + '</span>' +
        '<kbd class="search-cmd-kbd">F</kbd></button>';
    }
    html += '<a class="search-result-item search-cmd-item" href="/"><span class="search-cmd-title">前往 AI Infra 知识全景</span><span class="search-cmd-hint">首页</span></a>';
    html += '<a class="search-result-item search-cmd-item" href="/posts/"><span class="search-cmd-title">浏览全站目录树与系列</span><span class="search-cmd-hint">文章</span></a>';
    html += '<a class="search-result-item search-cmd-item" href="/news/"><span class="search-cmd-title">查看 AI 每日资讯</span><span class="search-cmd-hint">资讯</span></a>';
    html += '</div>';

    if (recentPosts.length) {
      html += '<div class="search-section-label">最新文章</div>';
      for (var i = 0; i < recentPosts.length; i++) {
        var p = recentPosts[i];
        html += '<a class="search-result-item" href="' + escapeHtml(p.url) + '">' +
          '<div class="search-result-title">' + escapeHtml(p.title) + '</div>' +
          '<div class="search-result-meta"><span class="search-result-date">' + escapeHtml(p.date) + '</span>' +
          (p.cat ? ' · ' + escapeHtml(p.cat) : '') + '</div></a>';
      }
    }
    results.innerHTML = html;
    activeIndex = -1;
  }

  function tokenize(query) {
    return query.toLowerCase().split(/\s+/).filter(Boolean);
  }

  function doSearch(query) {
    if (!query || !posts) return [];
    var tokens = tokenize(query);
    if (!tokens.length) return [];
    var full = query.toLowerCase();
    var scored = [];

    for (var i = 0; i < posts.length; i++) {
      var p = posts[i];
      var title = (p.title || '').toLowerCase();
      var tags = (p.tags || []).join(' ').toLowerCase();
      var cats = (p.categories || []).join(' ').toLowerCase();
      var content = (p.content || '').toLowerCase();

      var allMatch = true;
      var score = 0;
      for (var t = 0; t < tokens.length; t++) {
        var tok = tokens[t];
        var hit = false;
        if (title.indexOf(tok) !== -1) { score += 12; hit = true; }
        if (tags.indexOf(tok) !== -1) { score += 6; hit = true; }
        if (cats.indexOf(tok) !== -1) { score += 4; hit = true; }
        if (content.indexOf(tok) !== -1) { score += 1; hit = true; }
        if (!hit) { allMatch = false; break; }
      }
      if (!allMatch) continue;
      if (title.indexOf(full) !== -1) score += 18;
      else if (content.indexOf(full) !== -1) score += 4;
      scored.push({ post: p, score: score });
    }
    scored.sort(function (a, b) {
      if (b.score !== a.score) return b.score - a.score;
      return String(b.post.date || '').localeCompare(String(a.post.date || ''));
    });
    return scored.map(function (s) { return s.post; });
  }

  function cleanMathText(text) {
    return String(text || '')
      .replace(/\\\[|\\\]|\\\(|\\\)|\$\$/g, '')
      .replace(/\\(?:mathrm|mathbf|mathit|mathbb|mathcal|text|operatorname)\{([^}]*)\}/g, '$1')
      .replace(/\\(?:mathrm|mathbf|mathit|mathbb|mathcal|text|operatorname)\s+([A-Za-z0-9])/g, '$1')
      .replace(/\\(?:left|right|big|Big|bigg|Bigg)(?![a-zA-Z])/g, '')
      .replace(/\\pi(?![a-zA-Z])/g, 'π')
      .replace(/\\alpha(?![a-zA-Z])/g, 'α')
      .replace(/\\beta(?![a-zA-Z])/g, 'β')
      .replace(/\\gamma(?![a-zA-Z])/g, 'γ')
      .replace(/\\lambda(?![a-zA-Z])/g, 'λ')
      .replace(/\\theta(?![a-zA-Z])/g, 'θ')
      .replace(/\\sigma(?![a-zA-Z])/g, 'σ')
      .replace(/\\times(?![a-zA-Z])/g, '×')
      .replace(/\\cdot(?![a-zA-Z])/g, '·')
      .replace(/\\(?:to|rightarrow)(?![a-zA-Z])/g, '→')
      .replace(/\\(?:approx)(?![a-zA-Z])/g, '≈')
      .replace(/\\(?:le|leq)(?![a-zA-Z])/g, '≤')
      .replace(/\\(?:ge|geq)(?![a-zA-Z])/g, '≥')
      .replace(/\^\{([^}]*)\}/g, '^$1')
      .replace(/_\{([^}]*)\}/g, '_$1')
      .replace(/\s+/g, ' ');
  }

  function highlightTokens(text, tokens, maxLen) {
    if (!text) return '';
    var safe = escapeHtml(cleanMathText(text));
    if (!tokens.length) return safe.length > maxLen ? safe.slice(0, maxLen) + '…' : safe;

    var lower = safe.toLowerCase();
    var firstIdx = -1;
    for (var i = 0; i < tokens.length; i++) {
      var pos = lower.indexOf(tokens[i]);
      if (pos !== -1 && (firstIdx === -1 || pos < firstIdx)) firstIdx = pos;
    }

    var snippet;
    if (firstIdx === -1) {
      snippet = safe.length > maxLen ? safe.slice(0, maxLen) + '…' : safe;
    } else {
      var start = Math.max(0, firstIdx - 38);
      var end = Math.min(safe.length, firstIdx + maxLen - 20);
      snippet = (start > 0 ? '…' : '') + safe.slice(start, end) + (end < safe.length ? '…' : '');
    }

    var pattern = tokens
      .map(function (tok) { return tok.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); })
      .sort(function (a, b) { return b.length - a.length; })
      .join('|');
    if (!pattern) return snippet;
    return snippet.replace(new RegExp('(' + pattern + ')', 'gi'), '<mark>$1</mark>');
  }

  function typeChipsHtml(matches) {
    var counts = { all: matches.length, post: 0, news: 0 };
    for (var i = 0; i < matches.length; i++) {
      if (matches[i].type === '资讯') counts.news++;
      else counts.post++;
    }
    function chip(key, label, n) {
      return '<button type="button" class="search-type-chip' + (typeFilter === key ? ' is-active' : '') +
        '" data-type="' + key + '">' + label + '<span class="chip-count">' + n + '</span></button>';
    }
    return '<div class="search-type-bar">' +
      chip('all', '全部', counts.all) +
      chip('post', '文章', counts.post) +
      chip('news', '资讯', counts.news) +
      '</div>';
  }

  function renderResults(matches, query) {
    var tokens = tokenize(query);
    var filtered = matches.filter(function (p) {
      if (typeFilter === 'all') return true;
      return p.type === (typeFilter === 'news' ? '资讯' : '文章');
    });

    var html = typeChipsHtml(matches);
    if (!filtered.length) {
      var scope = typeFilter === 'news' ? '资讯' : (typeFilter === 'post' ? '文章' : '内容');
      html += '<div class="search-empty">未找到包含「' + escapeHtml(query) + '」的' + scope + '，试试减少关键词或切换分类。</div>';
      results.innerHTML = html;
      activeIndex = -1;
      return;
    }

    var limit = Math.min(filtered.length, 40);
    for (var i = 0; i < limit; i++) {
      var p = filtered[i];
      var snippet = highlightTokens(p.content, tokens, 118);
      var typeBadge = p.type
        ? '<span class="search-result-type' + (p.type === '资讯' ? ' is-news' : '') + '">' + escapeHtml(p.type) + '</span>'
        : '';
      html += '<a class="search-result-item" href="' + escapeHtml(p.url) + '" data-idx="' + i + '">' +
        '<div class="search-result-title">' + highlightTokens(p.title, tokens, 88) + '</div>' +
        '<div class="search-result-snippet">' + snippet + '</div>' +
        '<div class="search-result-meta">' +
          typeBadge +
          '<span class="search-result-date">' + escapeHtml(p.date) + '</span>' +
          (p.categories && p.categories.length ? ' · ' + escapeHtml(p.categories.join(', ')) : '') +
        '</div>' +
      '</a>';
    }
    if (filtered.length > limit) {
      html += '<div class="search-more-note">已显示最相关的前 ' + limit + ' 条（共 ' + filtered.length + ' 条命中）</div>';
    }
    results.innerHTML = html;
    activeIndex = 0;
    updateActive(results.querySelectorAll('.search-result-item'));
  }

  var timer = 0;
  input.addEventListener('input', function () {
    clearTimeout(timer);
    var q = input.value.trim();
    lastQuery = q;
    if (!q) {
      renderHomeView();
      return;
    }
    timer = setTimeout(function () {
      if (!posts) {
        results.innerHTML = '<div class="search-empty">正在加载检索索引…</div>';
      }
      loadIndex(function () {
        if (lastQuery === q) renderResults(doSearch(q), q);
      });
    }, 60);
  });

  results.addEventListener('click', function (e) {
    var chip = e.target && e.target.closest ? e.target.closest('.search-type-chip') : null;
    if (chip) {
      e.preventDefault();
      typeFilter = chip.getAttribute('data-type');
      if (lastQuery) renderResults(doSearch(lastQuery), lastQuery);
      return;
    }
    var cmdBtn = e.target && e.target.closest ? e.target.closest('[data-cmd]') : null;
    if (cmdBtn) {
      e.preventDefault();
      var cmd = cmdBtn.getAttribute('data-cmd');
      if (cmd === 'theme' && window.PCYTheme) {
        window.PCYTheme.toggle();
        close();
      } else if (cmd === 'focus' && window.PCYRead) {
        var on = window.PCYRead.toggleFocus();
        if (window.PCYToast) window.PCYToast.show(on ? '已进入专注阅读模式' : '已退出专注阅读模式');
        close();
      }
    }
  });

  input.addEventListener('keydown', function (e) {
    var items = results.querySelectorAll('.search-result-item');
    if (!items.length) return;
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      activeIndex = activeIndex < items.length - 1 ? activeIndex + 1 : 0;
      updateActive(items);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      activeIndex = activeIndex > 0 ? activeIndex - 1 : items.length - 1;
      updateActive(items);
    } else if (e.key === 'Enter' && activeIndex >= 0 && items[activeIndex]) {
      e.preventDefault();
      var item = items[activeIndex];
      if (item.hasAttribute('data-cmd')) item.click();
      else if (item.getAttribute('href')) window.location.href = item.getAttribute('href');
    }
  });

  function updateActive(items) {
    for (var i = 0; i < items.length; i++) {
      items[i].classList.toggle('is-active', i === activeIndex);
    }
    if (activeIndex >= 0 && items[activeIndex]) {
      items[activeIndex].scrollIntoView({ block: 'nearest' });
    }
  }
})();
