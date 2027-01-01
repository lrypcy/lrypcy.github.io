/* 主题切换引擎（Light / Dark）+ Giscus & Mermaid 实时联动
   - 首屏防闪烁由 _layouts/default.html <head> 内联脚本提前写入 data-theme
   - 本模块接管切换按钮、系统主题监听与第三方组件联动 */
(function () {
  'use strict';

  var STORAGE_KEY = 'pcy-theme';
  var root = document.documentElement;
  var mq = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;

  function systemTheme() {
    return mq && mq.matches ? 'dark' : 'light';
  }

  function savedTheme() {
    try {
      var v = localStorage.getItem(STORAGE_KEY);
      if (v === 'light' || v === 'dark') return v;
    } catch (e) {}
    return null;
  }

  function currentTheme() {
    return root.getAttribute('data-theme') || savedTheme() || systemTheme();
  }

  function syncGiscus(theme) {
    var frame = document.querySelector('iframe.giscus-frame');
    if (!frame || !frame.contentWindow) return;
    try {
      frame.contentWindow.postMessage(
        { giscus: { setConfig: { theme: theme === 'dark' ? 'dark_dimmed' : 'light' } } },
        'https://giscus.app'
      );
    } catch (e) {}
  }

  function syncButtons(theme) {
    var btns = document.querySelectorAll('[data-theme-toggle]');
    var nextLabel = theme === 'dark' ? '切换到浅色模式' : '切换到深色模式';
    for (var i = 0; i < btns.length; i++) {
      btns[i].setAttribute('aria-label', nextLabel);
      btns[i].setAttribute('title', nextLabel + ' (T)');
      btns[i].setAttribute('aria-pressed', theme === 'dark' ? 'true' : 'false');
    }
  }

  function applyTheme(theme, persist) {
    root.setAttribute('data-theme', theme);
    if (persist) {
      try { localStorage.setItem(STORAGE_KEY, theme); } catch (e) {}
    }
    syncButtons(theme);
    syncGiscus(theme);
    try {
      window.dispatchEvent(new CustomEvent('pcy:theme-change', { detail: { theme: theme } }));
    } catch (e) {}
  }

  function toggleTheme() {
    var next = currentTheme() === 'dark' ? 'light' : 'dark';
    applyTheme(next, true);
    if (window.PCYToast) {
      window.PCYToast.show(next === 'dark' ? '已切换到深色模式' : '已切换到浅色模式');
    }
    return next;
  }

  /* 监听系统深浅色变化（仅在用户未显式锁定主题时自动跟随） */
  if (mq) {
    var onMedia = function (e) {
      if (!savedTheme()) {
        applyTheme(e.matches ? 'dark' : 'light', false);
      }
    };
    if (mq.addEventListener) mq.addEventListener('change', onMedia);
    else if (mq.addListener) mq.addListener(onMedia);
  }

  /* Giscus 是延迟加载的：iframe load 后补同步一次主题 */
  window.addEventListener('message', function (e) {
    if (e.origin === 'https://giscus.app' && e.data && e.data.giscus) {
      syncGiscus(currentTheme());
    }
  });

  function init() {
    var t = currentTheme();
    syncButtons(t);
    document.addEventListener('click', function (e) {
      var btn = e.target && e.target.closest ? e.target.closest('[data-theme-toggle]') : null;
      if (!btn) return;
      e.preventDefault();
      toggleTheme();
    });
  }

  window.PCYTheme = {
    get: currentTheme,
    set: function (t) { applyTheme(t === 'dark' ? 'dark' : 'light', true); },
    toggle: toggleTheme,
    syncGiscus: syncGiscus
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
