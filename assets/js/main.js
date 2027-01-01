/* 一身骄傲 · 核心交互与出版级内容渲染引擎
   - 统一 Toast 通知（window.PCYToast）
   - 顶部粘性导航 + 阅读进度条
   - 语义 Callout 渲染（系列导航 / TL;DR 摘要卡 / GitHub [!NOTE|TIP|WARNING|IMPORTANT|CAUTION] / 中文语义块）
   - 出版级配图展板（自动配对图片与「图源」图注 + 图 1 编号 + 暗色模式一键反色适配）
   - IDE 级代码块工具栏（语言 / 行数 / 软换行 / 一键复制 / 超长代码折叠）
   - 宽表格滚动边缘渐隐提示 + 标题锚点复制 + 参考文献学术化排版
   - 侧滑评论抽屉（window.PCYComments，无重载复用 Giscus iframe） */
(function () {
  'use strict';

  /* ---------- 1. 统一 Toast 通知 ---------- */
  var toastEl = null;
  var toastTimer = 0;

  function showToast(msg, isError) {
    if (!toastEl) {
      toastEl = document.createElement('div');
      toastEl.className = 'pcy-toast';
      toastEl.setAttribute('role', 'status');
      toastEl.setAttribute('aria-live', 'polite');
      document.body.appendChild(toastEl);
    }
    toastEl.textContent = msg;
    toastEl.classList.toggle('is-error', !!isError);
    toastEl.classList.add('is-on');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () {
      toastEl.classList.remove('is-on');
    }, isError ? 2600 : 1800);
  }
  window.PCYToast = { show: showToast };

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text);
    }
    return new Promise(function (resolve, reject) {
      var ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.cssText = 'position:fixed;top:-9999px;left:-9999px;opacity:0';
      document.body.appendChild(ta);
      ta.select();
      var ok = false;
      try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
      document.body.removeChild(ta);
      ok ? resolve() : reject(new Error('copy failed'));
    });
  }

  /* ---------- 2. Header 滚动态 + 阅读进度条 ---------- */
  function initScrollUI() {
    var header = document.querySelector('.header');
    var bar = document.querySelector('#readProgress .read-progress-bar');
    var raf = 0;

    function update() {
      raf = 0;
      var y = window.scrollY || window.pageYOffset || 0;
      if (header) header.classList.toggle('scrolled', y > 8);
      if (bar) {
        var docH = document.documentElement.scrollHeight - window.innerHeight;
        var ratio = docH > 0 ? Math.min(1, Math.max(0, y / docH)) : 0;
        bar.style.transform = 'scaleX(' + ratio.toFixed(4) + ')';
      }
    }
    function schedule() { if (!raf) raf = requestAnimationFrame(update); }
    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule, { passive: true });
    update();
  }

  /* ---------- 3. 语义 Callout 自动增强（系列导航 / TL;DR / Alerts） ---------- */
  var CALLOUT_ICONS = {
    series: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>',
    tldr: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    note: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
    tip: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6M10 22h4M12 2a7 7 0 0 0-4 12.7V17h8v-2.3A7 7 0 0 0 12 2z"/></svg>',
    warning: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
  };

  function enhanceCallouts() {
    var body = document.querySelector('.post-body');
    if (!body) return;
    var quotes = [].slice.call(body.querySelectorAll('blockquote'));
    quotes.forEach(function (bq) {
      if (bq.classList.contains('callout')) return;
      var firstP = bq.firstElementChild;
      if (!firstP || firstP.tagName !== 'P') return;

      var raw = (firstP.textContent || '').trim();
      var kind = null;
      var title = '';
      var stripFirstP = false;

      /* 1) GitHub / Obsidian [!TYPE] */
      var gh = /^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*(.*)$/i.exec(raw);
      if (gh) {
        var t = gh[1].toUpperCase();
        kind = (t === 'TIP') ? 'tip' : ((t === 'WARNING' || t === 'CAUTION') ? 'warning' : 'note');
        title = gh[2] || ({ NOTE: '说明', TIP: '提示', IMPORTANT: '要点', WARNING: '注意', CAUTION: '警示' })[t];
        stripFirstP = true;
      }

      /* 2) 本站高频模式：> **系列导航** / > **TL;DR** / > **核心结论** 等 */
      if (!kind) {
        var strong = firstP.firstElementChild;
        var strongTxt = (strong && strong.tagName === 'STRONG') ? (strong.textContent || '').trim() : '';
        var isSoleStrong = strongTxt && raw === strongTxt;

        if (/^系列导航/.test(raw)) {
          kind = 'series';
          title = '系列导航';
          stripFirstP = isSoleStrong;
        } else if (/^TL;?DR/i.test(raw)) {
          kind = 'tldr';
          title = 'TL;DR · 核心摘要';
          stripFirstP = isSoleStrong;
        } else if (isSoleStrong && /^(注意|警告|警示|坑|避坑|边界|常见误区)/.test(strongTxt)) {
          kind = 'warning';
          title = strongTxt;
          stripFirstP = true;
        } else if (isSoleStrong && /^(提示|技巧|核心直觉|直觉|要点|小结|核心结论)/.test(strongTxt)) {
          kind = 'tip';
          title = strongTxt;
          stripFirstP = true;
        }
      }

      if (!kind) return;

      bq.classList.add('callout', 'callout-' + kind);
      var head = document.createElement('div');
      head.className = 'callout-head';
      head.innerHTML = '<span class="callout-icon" aria-hidden="true">' + (CALLOUT_ICONS[kind] || CALLOUT_ICONS.note) + '</span>' +
        '<span class="callout-title">' + title + '</span>';

      if (stripFirstP) {
        firstP.remove();
      } else if (firstP.firstElementChild && firstP.firstElementChild.tagName === 'STRONG') {
        firstP.firstElementChild.remove();
        firstP.innerHTML = firstP.innerHTML.replace(/^\s*[：:]\s*/, '');
      }

      var inner = document.createElement('div');
      inner.className = 'callout-body';
      while (bq.firstChild) inner.appendChild(bq.firstChild);

      /* TL;DR 允许一键折叠收起，快速进入正文 */
      if (kind === 'tldr') {
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'callout-toggle';
        btn.textContent = '收起';
        btn.setAttribute('aria-expanded', 'true');
        btn.addEventListener('click', function () {
          var collapsed = bq.classList.toggle('is-collapsed');
          btn.textContent = collapsed ? '展开' : '收起';
          btn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
        });
        head.appendChild(btn);
      }

      bq.appendChild(head);
      bq.appendChild(inner);
    });
  }

  /* ---------- 4. 出版级配图展板（图片 + 图源自动成组 + 编号 + 暗色反色适配） ---------- */
  function enhanceFigures() {
    if (!document.body.classList.contains('page-post-detail') &&
        !document.body.classList.contains('page-daily-detail')) return;
    var body = document.querySelector('.post-body');
    if (!body) return;

    var figNum = 0;
    var ps = [].slice.call(body.querySelectorAll('p'));
    ps.forEach(function (p) {
      if (p.closest('figure') || p.closest('.editorial-figure')) return;
      /* 找到只包含单张图片（或其 zoom 包装器）的段落 */
      var img = p.querySelector('img');
      if (!img) return;
      var nonImgText = (p.textContent || '').trim();
      if (nonImgText.length > 0 && !p.querySelector('.pcy-zoom-btn')) return;

      figNum += 1;
      var fig = document.createElement('figure');
      fig.className = 'editorial-figure';

      var stage = document.createElement('div');
      stage.className = 'editorial-figure-stage';

      /* 暗色模式下给白底示意图提供一键「反色护眼」按钮 */
      var invBtn = document.createElement('button');
      invBtn.type = 'button';
      invBtn.className = 'fig-invert-btn';
      invBtn.title = '暗色模式下将白底图反色以降低眩光';
      invBtn.textContent = '暗色适配';
      invBtn.setAttribute('aria-pressed', 'false');
      invBtn.addEventListener('click', function (e) {
        e.preventDefault();
        e.stopPropagation();
        var on = fig.classList.toggle('is-inverted');
        invBtn.setAttribute('aria-pressed', on ? 'true' : 'false');
        invBtn.textContent = on ? '恢复原图' : '暗色适配';
      });

      /* 检查紧邻下一个段落是否为斜体「图源 / 图 / Source」图注 */
      var next = p.nextElementSibling;
      var creditHtml = '';
      if (next && next.tagName === 'P') {
        var em = next.children.length === 1 && next.firstElementChild.tagName === 'EM' ? next.firstElementChild : null;
        var nTxt = (next.textContent || '').trim();
        if (em && /^(图源|图\s*\d|Figure|Source|注[：:])/i.test(nTxt)) {
          creditHtml = em.innerHTML;
          next.remove();
        }
      }

      p.parentNode.insertBefore(fig, p);
      while (p.firstChild) stage.appendChild(p.firstChild);
      stage.appendChild(invBtn);
      p.remove();
      fig.appendChild(stage);

      var alt = (img.getAttribute('alt') || '').trim();
      if (alt || creditHtml) {
        var cap = document.createElement('figcaption');
        cap.className = 'editorial-figcaption';
        var html = '<div class="fig-cap-main"><span class="fig-num">图 ' + figNum + '</span>';
        if (alt) html += '<span class="fig-alt">' + alt.replace(/</g, '&lt;') + '</span>';
        html += '</div>';
        if (creditHtml) html += '<div class="fig-credit">' + creditHtml + '</div>';
        cap.innerHTML = html;
        fig.appendChild(cap);
      }
    });
  }

  /* ---------- 5. IDE 级代码块工具栏 + 超长代码折叠 ---------- */
  var LANG_LABELS = {
    py: 'Python', python: 'Python',
    cpp: 'C++', cxx: 'C++', cc: 'C++', c: 'C',
    cuda: 'CUDA', cu: 'CUDA', ptx: 'PTX',
    js: 'JavaScript', javascript: 'JavaScript', ts: 'TypeScript', typescript: 'TypeScript',
    sh: 'Shell', bash: 'Bash', zsh: 'Zsh', shell: 'Shell', console: 'Shell',
    mlir: 'MLIR', llvm: 'LLVM IR', asm: 'Assembly',
    rust: 'Rust', rs: 'Rust', go: 'Go', rb: 'Ruby', ruby: 'Ruby',
    yaml: 'YAML', yml: 'YAML', json: 'JSON', toml: 'TOML',
    html: 'HTML', css: 'CSS', scss: 'SCSS', sql: 'SQL',
    md: 'Markdown', markdown: 'Markdown', tex: 'LaTeX', latex: 'LaTeX',
    diff: 'Diff', plaintext: 'Text', text: 'Text'
  };

  var ICON_COPY = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  var ICON_CHECK = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>';
  var ICON_WRAP = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6h18M3 12h15a3 3 0 1 1 0 6h-4"/><polyline points="16 16 14 18 16 20"/><path d="M3 18h7"/></svg>';

  function detectLang(pre) {
    var sources = [
      pre.className || '',
      pre.parentElement ? (pre.parentElement.className || '') : '',
      pre.parentElement && pre.parentElement.parentElement ? (pre.parentElement.parentElement.className || '') : ''
    ];
    var code = pre.querySelector('code');
    if (code && code.className) sources.unshift(code.className);
    for (var i = 0; i < sources.length; i++) {
      var m = /\blanguage-([a-z0-9_+-]+)\b/i.exec(sources[i]);
      if (m) {
        var raw = m[1].toLowerCase();
        if (raw === 'mermaid') return 'mermaid';
        return LANG_LABELS[raw] || raw.toUpperCase();
      }
    }
    return 'Code';
  }

  function enhanceCodeBlocks() {
    var body = document.querySelector('.post-body');
    if (!body) return;
    [].slice.call(body.querySelectorAll('pre')).forEach(function (pre) {
      if (pre.closest('.code-card')) return;
      var code = pre.querySelector('code');
      if (code && code.classList.contains('language-mermaid')) return;

      var lang = detectLang(pre);
      if (lang === 'mermaid') return;

      var host = pre.closest('div.highlighter-rouge') || pre.closest('div.highlight') || pre;
      if (host.closest('.code-card')) return;

      var rawText = (code ? code.textContent : pre.textContent) || '';
      var lineCount = rawText.replace(/\n$/, '').split('\n').length;

      var card = document.createElement('div');
      card.className = 'code-card';

      var bar = document.createElement('div');
      bar.className = 'code-card-bar';

      var left = document.createElement('div');
      left.className = 'code-card-meta';
      left.innerHTML = '<span class="code-card-lang">' + lang + '</span>' +
        '<span class="code-card-lines">' + lineCount + ' 行</span>';

      var actions = document.createElement('div');
      actions.className = 'code-card-actions';

      var wrapBtn = document.createElement('button');
      wrapBtn.type = 'button';
      wrapBtn.className = 'code-card-btn';
      wrapBtn.title = '切换自动换行';
      wrapBtn.setAttribute('aria-label', '切换自动换行');
      wrapBtn.setAttribute('aria-pressed', 'false');
      wrapBtn.innerHTML = ICON_WRAP;
      wrapBtn.addEventListener('click', function () {
        var on = card.classList.toggle('is-wrap');
        wrapBtn.classList.toggle('is-active', on);
        wrapBtn.setAttribute('aria-pressed', on ? 'true' : 'false');
      });

      var copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'code-card-btn code-copy-btn';
      copyBtn.title = '复制代码';
      copyBtn.setAttribute('aria-label', '复制代码');
      copyBtn.innerHTML = ICON_COPY + '<span>复制</span>';
      copyBtn.addEventListener('click', function () {
        copyText(rawText.replace(/\n$/, '')).then(function () {
          copyBtn.classList.add('is-copied');
          copyBtn.innerHTML = ICON_CHECK + '<span>已复制</span>';
          showToast('代码已复制到剪贴板');
          setTimeout(function () {
            copyBtn.classList.remove('is-copied');
            copyBtn.innerHTML = ICON_COPY + '<span>复制</span>';
          }, 1600);
        }, function () {
          showToast('复制失败，请手动选中复制', true);
        });
      });

      actions.appendChild(wrapBtn);
      actions.appendChild(copyBtn);
      bar.appendChild(left);
      bar.appendChild(actions);

      host.parentNode.insertBefore(card, host);
      card.appendChild(bar);
      card.appendChild(host);

      /* 超过 45 行的长代码块默认折叠，附带渐变展开条 */
      if (lineCount > 45) {
        card.classList.add('is-collapsed');
        var exp = document.createElement('button');
        exp.type = 'button';
        exp.className = 'code-expand-btn';
        exp.textContent = '展开全部 ' + lineCount + ' 行 ↓';
        exp.addEventListener('click', function () {
          var collapsed = card.classList.toggle('is-collapsed');
          exp.textContent = collapsed ? ('展开全部 ' + lineCount + ' 行 ↓') : '收起长代码块 ↑';
        });
        card.appendChild(exp);
      }
    });
  }

  /* ---------- 6. 宽表格横向滚动容器 + 边缘渐隐提示 ---------- */
  function enhanceTables() {
    var body = document.querySelector('.post-body');
    if (!body) return;
    [].slice.call(body.querySelectorAll('table')).forEach(function (tbl) {
      if (tbl.closest('.table-scroll') || tbl.closest('.rouge-table')) return;
      var wrap = document.createElement('div');
      wrap.className = 'table-scroll';
      var inner = document.createElement('div');
      inner.className = 'table-scroll-inner';
      tbl.parentNode.insertBefore(wrap, tbl);
      wrap.appendChild(inner);
      inner.appendChild(tbl);

      function syncEdges() {
        var max = inner.scrollWidth - inner.clientWidth;
        wrap.classList.toggle('can-scroll-left', inner.scrollLeft > 4);
        wrap.classList.toggle('can-scroll-right', max > 4 && inner.scrollLeft < max - 4);
      }
      inner.addEventListener('scroll', syncEdges, { passive: true });
      window.addEventListener('resize', syncEdges, { passive: true });
      if (window.ResizeObserver) new ResizeObserver(syncEdges).observe(inner);
      syncEdges();
    });
  }

  /* ---------- 7. 标题锚点复制 + 参考文献与文末系列备注样式化 ---------- */
  function enhanceHeadingsAndBackmatter() {
    if (!document.body.classList.contains('page-post-detail') &&
        !document.body.classList.contains('page-daily-detail')) return;
    var body = document.querySelector('.post-body');
    if (!body) return;

    [].slice.call(body.querySelectorAll('h2[id], h3[id]')).forEach(function (h) {
      if (h.closest('.post-toc') || h.querySelector('.heading-anchor')) return;
      var txt = (h.textContent || '').trim();
      if (h.tagName === 'H2' && /^(参考|参考文献|References|引用|延展阅读)/i.test(txt)) {
        var next = h.nextElementSibling;
        if (next && (next.tagName === 'UL' || next.tagName === 'OL')) {
          next.classList.add('ref-list');
        }
      }

      var a = document.createElement('a');
      a.className = 'heading-anchor';
      a.href = '#' + h.id;
      a.setAttribute('aria-label', '复制本节链接');
      a.title = '复制本节链接';
      a.textContent = '#';
      a.addEventListener('click', function (e) {
        e.preventDefault();
        var url = location.origin + location.pathname + '#' + h.id;
        if (history.replaceState) history.replaceState(null, '', '#' + h.id);
        copyText(url).then(function () {
          showToast('已复制章节链接');
        }, function () {
          showToast('已定位到该章节');
        });
      });
      h.appendChild(a);
    });

    /* 文末纯文本「上一篇：… 下一篇：…」美化为紧凑系列注脚 */
    [].slice.call(body.querySelectorAll('p')).forEach(function (p) {
      var t = (p.textContent || '').trim();
      if (/^上一篇[：:]/.test(t) && /下一篇[：:]/.test(t) && t.length < 180) {
        p.classList.add('inline-series-note');
      }
    });
  }

  /* ---------- 7b. 超链接全面增强（外链新标签 / 代码链接胶囊 / 站内悬停预览卡 / 锚点高亮） ---------- */
  function cleanPreviewMath(text) {
    return String(text || '')
      .replace(/\\\[|\\\]|\\\(|\\\)|\$\$/g, '')
      .replace(/\\(?:mathrm|mathbf|mathit|mathbb|mathcal|text|operatorname)\{([^}]*)\}/g, '$1')
      .replace(/\\(?:mathrm|mathbf|mathit|mathbb|mathcal|text|operatorname)\s+([A-Za-z0-9])/g, '$1')
      .replace(/\\(?:left|right|big|Big|bigg|Bigg)(?![a-zA-Z])/g, '')
      .replace(/\\pi(?![a-zA-Z])/g, 'π')
      .replace(/\\alpha(?![a-zA-Z])/g, 'α')
      .replace(/\\beta(?![a-zA-Z])/g, 'β')
      .replace(/\\gamma(?![a-zA-Z])/g, 'γ')
      .replace(/\\times(?![a-zA-Z])/g, '×')
      .replace(/\\(?:to|rightarrow)(?![a-zA-Z])/g, '→')
      .replace(/\^\{([^}]*)\}/g, '^$1')
      .replace(/_\{([^}]*)\}/g, '_$1')
      .replace(/\s+/g, ' ')
      .trim();
  }

  function enhanceLinks() {
    if (!document.body.classList.contains('page-post-detail') &&
        !document.body.classList.contains('page-daily-detail')) return;
    var body = document.querySelector('.post-body');
    if (!body) return;

    var PROD_ORIGIN = 'https://lrypcy.github.io';
    var links = [].slice.call(body.querySelectorAll('a[href]'));
    var hasInternalArticleLinks = false;

    links.forEach(function (a) {
      if (a.classList.contains('heading-anchor') || a.closest('.post-toc')) return;
      var rawHref = (a.getAttribute('href') || '').trim();
      if (!rawHref) return;

      /* 识别 <a><code>...</code></a> 代码胶囊链接（去下划线、改边框高亮） */
      var onlyCode = a.children.length === 1 &&
        a.firstElementChild.tagName === 'CODE' &&
        (a.textContent || '').trim() === (a.firstElementChild.textContent || '').trim();
      if (onlyCode) a.classList.add('is-code-link');

      /* 1) 页内锚点链接：平滑滚动 + 目标脉冲高亮 */
      if (rawHref.charAt(0) === '#') {
        a.setAttribute('data-link-kind', 'anchor');
        a.addEventListener('click', function (e) {
          var id = decodeURIComponent(rawHref.slice(1));
          var target = id ? document.getElementById(id) : null;
          if (!target) return;
          e.preventDefault();
          target.scrollIntoView({ behavior: 'smooth', block: 'start' });
          if (history.replaceState) history.replaceState(null, '', rawHref);
          target.classList.remove('anchor-flash');
          void target.offsetWidth;
          target.classList.add('anchor-flash');
          setTimeout(function () { target.classList.remove('anchor-flash'); }, 1500);
        });
        return;
      }

      /* 2) 站内硬编码生产域名归一化（本地预览也留在当前站点） */
      if (rawHref.indexOf(PROD_ORIGIN + '/') === 0) {
        rawHref = rawHref.slice(PROD_ORIGIN.length);
        a.setAttribute('href', rawHref);
      }

      /* 3) 站内相对链接 */
      if (rawHref.charAt(0) === '/') {
        a.setAttribute('data-link-kind', 'internal');
        var pathOnly = rawHref.split('#')[0].split('?')[0];
        if (/^\/\d{4}\/\d{2}\/\d{2}\//.test(pathOnly) || /^\/daily\//.test(pathOnly)) {
          a.setAttribute('data-preview-url', pathOnly);
          hasInternalArticleLinks = true;
        }
        return;
      }

      /* 4) 邮件 / 非 HTTP 协议 */
      if (!/^https?:\/\//i.test(rawHref)) return;

      /* 5) 外链：统一新标签安全打开 + 域类型语义标记与提示 */
      var url;
      try { url = new URL(rawHref); } catch (e) { return; }
      if (url.hostname === location.hostname) {
        a.setAttribute('data-link-kind', 'internal');
        return;
      }

      a.setAttribute('target', '_blank');
      a.setAttribute('rel', 'noopener noreferrer');
      a.setAttribute('data-external', '1');

      var host = url.hostname.replace(/^www\./, '').toLowerCase();
      if (host === 'github.com' || host === 'gist.github.com') {
        a.setAttribute('data-link-kind', 'github');
        if (!a.title) {
          var parts = url.pathname.split('/').filter(Boolean);
          var repo = parts.length >= 2 ? (parts[0] + '/' + parts[1]) : host;
          var line = /^#L\d+/.test(url.hash) ? (' ' + url.hash) : '';
          a.title = 'GitHub · ' + repo + line + '（新标签打开）';
        }
      } else if (host === 'arxiv.org') {
        a.setAttribute('data-link-kind', 'arxiv');
        if (!a.title) a.title = 'arXiv 论文 · ' + url.pathname.replace(/^\/(abs|pdf)\//, '') + '（新标签打开）';
      } else if (/^(docs\.|pytorch\.org|developer\.nvidia\.com|huggingface\.co)/.test(host)) {
        a.setAttribute('data-link-kind', 'docs');
        if (!a.title) a.title = host + ' 官方文档（新标签打开）';
      } else {
        a.setAttribute('data-link-kind', 'ext');
        if (!a.title) a.title = host + '（新标签打开）';
      }
    });

    if (hasInternalArticleLinks && window.matchMedia && window.matchMedia('(hover: hover)').matches) {
      initLinkPreviews(body);
    }
  }

  /* 站内文章链接悬停预览卡（Gwern / Wikipedia 风格，复用 /search-index.json） */
  function initLinkPreviews(body) {
    var pop = null;
    var indexMap = null;
    var loadingIdx = false;
    var openTimer = 0;
    var closeTimer = 0;
    var activeLink = null;

    function ensurePop() {
      if (pop) return pop;
      pop = document.createElement('div');
      pop.className = 'link-preview-pop';
      pop.setAttribute('role', 'tooltip');
      pop.hidden = true;
      pop.addEventListener('mouseenter', function () { clearTimeout(closeTimer); });
      pop.addEventListener('mouseleave', scheduleHide);
      document.body.appendChild(pop);
      return pop;
    }

    function loadMap(cb) {
      if (indexMap) return cb(indexMap);
      if (window.__PCY_INDEX__) {
        buildMap(window.__PCY_INDEX__);
        return cb(indexMap);
      }
      if (loadingIdx) return;
      loadingIdx = true;
      fetch('/search-index.json')
        .then(function (r) { return r.json(); })
        .then(function (data) {
          var arr = Array.isArray(data) ? data : [];
          window.__PCY_INDEX__ = arr;
          buildMap(arr);
          loadingIdx = false;
          cb(indexMap);
        })
        .catch(function () { loadingIdx = false; });
    }

    function buildMap(arr) {
      indexMap = {};
      for (var i = 0; i < arr.length; i++) {
        var u = arr[i].url;
        if (u) indexMap[u] = arr[i];
      }
    }

    function esc(s) {
      return String(s || '').replace(/[&<>"']/g, function (c) {
        return ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c];
      });
    }

    function extractSummary(content) {
      var clean = cleanPreviewMath(content || '');
      clean = clean.replace(/^系列导航[\s\S]*?(?=TL;DR|核心问题|1\.\s|$)/, '').replace(/^TL;DR\s*/, '').trim();
      return clean.length > 130 ? clean.slice(0, 130) + '…' : clean;
    }

    function positionPop(anchor) {
      var r = anchor.getBoundingClientRect();
      var pw = Math.min(360, window.innerWidth - 24);
      pop.style.width = pw + 'px';
      var ph = pop.offsetHeight || 136;
      var left = Math.min(Math.max(12, r.left + r.width / 2 - pw / 2), window.innerWidth - pw - 12);
      var showAbove = r.top > ph + 20 || (window.innerHeight - r.bottom < ph + 20 && r.top > window.innerHeight - r.bottom);
      var top = showAbove ? (r.top - ph - 10) : (r.bottom + 10);
      pop.style.left = Math.round(left) + 'px';
      pop.style.top = Math.round(Math.max(12, top)) + 'px';
    }

    function showFor(a) {
      var key = a.getAttribute('data-preview-url');
      if (!key) return;
      loadMap(function (map) {
        if (activeLink !== a) return;
        var item = map[key] || map[key.replace(/\/$/, '') + '/'];
        if (!item) return;
        var el = ensurePop();
        var cat = item.categories && item.categories.length ? item.categories[0] : (item.type || '站内文章');
        var snippet = extractSummary(item.content);
        el.innerHTML =
          '<div class="lp-pop-meta"><span class="lp-pop-cat">' + esc(cat) + '</span><time>' + esc(item.date || '') + '</time></div>' +
          '<div class="lp-pop-title">' + esc(item.title) + '</div>' +
          (snippet ? '<div class="lp-pop-desc">' + esc(snippet) + '</div>' : '') +
          '<div class="lp-pop-foot">站内文章 · 点击直达</div>';
        el.hidden = false;
        positionPop(a);
        requestAnimationFrame(function () { el.classList.add('is-on'); });
      });
    }

    function hideNow() {
      clearTimeout(openTimer);
      clearTimeout(closeTimer);
      activeLink = null;
      if (!pop) return;
      pop.classList.remove('is-on');
      setTimeout(function () {
        if (!activeLink && pop) pop.hidden = true;
      }, 150);
    }

    function scheduleHide() {
      clearTimeout(openTimer);
      clearTimeout(closeTimer);
      closeTimer = setTimeout(hideNow, 140);
    }

    body.addEventListener('mouseover', function (e) {
      var a = e.target && e.target.closest ? e.target.closest('a[data-preview-url]') : null;
      if (!a || a === activeLink) return;
      clearTimeout(closeTimer);
      clearTimeout(openTimer);
      activeLink = a;
      openTimer = setTimeout(function () { showFor(a); }, 240);
    });

    body.addEventListener('mouseout', function (e) {
      var a = e.target && e.target.closest ? e.target.closest('a[data-preview-url]') : null;
      if (!a) return;
      if (e.relatedTarget && (a.contains(e.relatedTarget) || (pop && pop.contains(e.relatedTarget)))) return;
      scheduleHide();
    });

    window.addEventListener('scroll', hideNow, { passive: true });
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape') hideNow(); });
  }

  /* ---------- 8. 侧滑评论抽屉（原地迁移 Giscus DOM，零重载边读边评） ---------- */
  function initCommentsDrawer() {
    var drawer = document.getElementById('commentsDrawer');
    var backdrop = document.getElementById('commentsBackdrop');
    var drawerBody = document.getElementById('commentsDrawerBody');
    var closeBtn = document.getElementById('closeCommentsDrawer');
    var mount = document.getElementById('giscusMount');
    var section = document.getElementById('postCommentsSection');
    if (!drawer || !backdrop || !drawerBody || !mount || !section) return;

    var isOpen = false;

    function open() {
      if (isOpen) return;
      isOpen = true;
      drawerBody.appendChild(mount);
      backdrop.hidden = false;
      requestAnimationFrame(function () {
        backdrop.classList.add('is-open');
        drawer.classList.add('is-open');
      });
      drawer.setAttribute('aria-hidden', 'false');
    }

    function close() {
      if (!isOpen) return;
      isOpen = false;
      backdrop.classList.remove('is-open');
      drawer.classList.remove('is-open');
      drawer.setAttribute('aria-hidden', 'true');
      setTimeout(function () {
        if (!isOpen) {
          backdrop.hidden = true;
          section.appendChild(mount);
        }
      }, 240);
    }

    if (closeBtn) closeBtn.addEventListener('click', close);
    backdrop.addEventListener('click', close);
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && isOpen) close();
    });

    window.PCYComments = {
      open: open,
      close: close,
      isOpen: function () { return isOpen; }
    };
  }

  /* ---------- 9. 全局快捷热键（T 切主题，F 切专注模式） ---------- */
  function initShortcuts() {
    document.addEventListener('keydown', function (e) {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      var tag = document.activeElement ? document.activeElement.tagName : '';
      if (/^(INPUT|TEXTAREA|SELECT)$/.test(tag) || (document.activeElement && document.activeElement.isContentEditable)) return;
      var overlay = document.getElementById('searchOverlay');
      if (overlay && overlay.classList.contains('is-open')) return;
      var drawer = document.getElementById('drawer');
      if (drawer && drawer.classList.contains('open')) return;
      var cDrawer = document.getElementById('commentsDrawer');
      if (cDrawer && cDrawer.classList.contains('is-open')) return;

      if (e.key === 't' || e.key === 'T') {
        if (window.PCYTheme) { e.preventDefault(); window.PCYTheme.toggle(); }
      } else if (e.key === 'f' || e.key === 'F') {
        if (window.PCYRead && window.PCYRead.toggleFocus) {
          e.preventDefault();
          var on = window.PCYRead.toggleFocus();
          showToast(on ? '已进入专注阅读模式' : '已退出专注阅读模式');
        }
      }
    });
  }

  document.addEventListener('DOMContentLoaded', function () {
    initScrollUI();
    enhanceCallouts();
    enhanceFigures();
    enhanceTables();
    enhanceCodeBlocks();
    enhanceHeadingsAndBackmatter();
    enhanceLinks();
    initCommentsDrawer();
    initShortcuts();
  });
})();
