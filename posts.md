---
layout: page
title: 文章
no_sidebar: true
no_title: true
---
{% capture known %}{% for sec in site.data.catalog.sections %}{% for c in sec.categories %};{{ c }};{% endfor %}{% endfor %}{% endcapture %}
{%- assign cat_order = '' | split: ',' -%}
{%- for sec in site.data.catalog.sections -%}{%- for cname in sec.categories -%}{%- if site.categories[cname].size > 0 -%}{%- assign cat_order = cat_order | push: cname -%}{%- endif -%}{%- endfor -%}{%- endfor -%}
{%- for cat in site.categories -%}{%- assign k = cat[0] | prepend: ';' | append: ';' -%}{%- unless known contains k -%}{%- assign cat_order = cat_order | push: cat[0] -%}{%- endunless -%}{%- endfor -%}
{% assign graph = site.data.knowledge_graph %}
{% capture tag_sort %}{% for tag in site.tags %}{% assign n = tag[1] | size %}{{ n | prepend: '0000' | slice: -4, 4 }}@@{{ tag[0] }}@@{{ n }}||{% endfor %}{% endcapture %}
{% assign tag_items = tag_sort | split: '||' | sort | reverse %}
{% assign top_tags = 0 %}
{% assign hot_tags = 0 %}
{% assign max_tag_count = 1 %}
{% for it in tag_items %}{% unless it == '' %}
  {% assign f = it | split: '@@' %}{% assign n = f[2] | plus: 0 %}
  {% if n > max_tag_count %}{% assign max_tag_count = n %}{% endif %}
  {% if n >= 10 %}{% assign top_tags = top_tags | plus: 1 %}{% endif %}
  {% if n >= 2 %}{% assign hot_tags = hot_tags | plus: 1 %}{% endif %}
{% endunless %}{% endfor %}

<!-- 轻量全站文章索引：驱动单标签富视图、关联标签推荐与双模式排序（取代旧版 895 组冗余隐藏 DOM） -->
<script type="application/json" id="posts-catalog-data">[{% for p in site.posts %}{%- assign pc = p.content | strip_html | strip_newlines | replace: ' ', '' | size -%}{%- assign pm = pc | divided_by: 380 -%}{%- if pm < 1 -%}{%- assign pm = 1 -%}{%- endif -%}{%- assign pdate = p.date | date: "%Y-%m-%d" -%}{%- capture sk -%}{% include post-sortkey.html title=p.title date=pdate url=p.url %}{%- endcapture -%}{"title":{{ p.title | jsonify }},"url":{{ p.url | jsonify }},"date":{{ pdate | jsonify }},"cats":{{ p.categories | jsonify }},"tags":{{ p.tags | jsonify }},"mins":{{ pm }},"sk":{{ sk | split: '@@' | first | jsonify }}}{% unless forloop.last %},{% endunless %}{% endfor %}]</script>

<!-- 统一目录页头（进入单分类 / 单标签详情时自动收起，让位于专题头卡） -->
<header class="posts-masthead" id="postsMasthead">
  <div class="posts-masthead-copy">
    <h1>文章目录</h1>
    <p>{{ site.posts | size }} 篇深度长文 · {{ graph.series | size }} 个专题系列 · {{ site.categories | size }} 个分类 · {{ site.tags | size }} 个标签</p>
  </div>
  <div class="page-tabs" id="page-tabs" role="tablist" aria-label="文章浏览维度">
    <button class="page-tab is-active" data-tab="cats" type="button" role="tab" aria-selected="true" aria-controls="tab-cats">目录树</button>
    <button class="page-tab" data-tab="tags" type="button" role="tab" aria-selected="false" aria-controls="tab-tags">标签</button>
    <button class="page-tab" data-tab="archives" type="button" role="tab" aria-selected="false" aria-controls="tab-archives">时间归档</button>
  </div>
</header>

<!-- ======================= Tab 1：目录树（分类） ======================= -->
<div id="tab-cats" class="tab-panel" role="tabpanel">
  <div id="cat-home">
    <div id="cat-nav">
      {% for sec in site.data.catalog.sections %}
      <section class="cat-sec-group">
        <div class="cat-sec-head">
          <h2 class="cat-sec-title">{{ sec.name }}</h2>
          <span class="cat-sec-hint">{{ sec.hint }}</span>
        </div>
        <div class="cat-tree">
          {% for cname in sec.categories %}
          {%- assign cnt = site.categories[cname].size | default: 0 -%}
          {%- if cnt > 0 -%}
          {%- assign ccolor = '#1d4ed8' -%}{%- assign cdesc = '' -%}{%- assign nseries = 0 -%}
          {%- for c in graph.categories -%}{%- if c.name == cname -%}{%- assign ccolor = c.color -%}{%- assign cdesc = c.desc -%}{%- endif -%}{%- endfor -%}
          {%- for s in graph.series -%}{%- if s.category == cname -%}{%- assign nseries = nseries | plus: 1 -%}{%- endif -%}{%- endfor -%}
          <a class="cat-row" href="/posts/?cat={{ cname | url_encode }}" data-cat="{{ cname }}" style="--cat-color: {{ ccolor }}">
            <span class="cat-row-dot" aria-hidden="true"></span>
            <span class="cat-row-name">{{ cname }}</span>
            <span class="cat-row-desc">{{ cdesc | strip }}</span>
            <span class="cat-row-meta">{{ cnt }} 篇{% if nseries > 0 %} · {{ nseries }} 系列{% endif %}</span>
            <span class="cat-row-arrow" aria-hidden="true">→</span>
          </a>
          {%- endif -%}
          {% endfor %}
        </div>
      </section>
      {% endfor %}

      {%- assign extra = 0 -%}
      {%- for cat in site.categories -%}{%- assign k = cat[0] | prepend: ';' | append: ';' -%}{%- unless known contains k -%}{%- assign extra = extra | plus: 1 -%}{%- endunless -%}{%- endfor -%}
      {%- if extra > 0 -%}
      <section class="cat-sec-group">
        <div class="cat-sec-head">
          <h2 class="cat-sec-title">其他分类</h2>
          <span class="cat-sec-hint">未纳入分层</span>
        </div>
        <div class="cat-tree">
          {% for cat in site.categories %}
          {%- assign cname = cat[0] -%}
          {%- assign k = cname | prepend: ';' | append: ';' -%}
          {%- unless known contains k -%}
          <a class="cat-row" href="/posts/?cat={{ cname | url_encode }}" data-cat="{{ cname }}" style="--cat-color: #64748b">
            <span class="cat-row-dot" aria-hidden="true"></span>
            <span class="cat-row-name">{{ cname }}</span>
            <span class="cat-row-desc">未纳入分层，点击查看全部文章</span>
            <span class="cat-row-meta">{{ cat[1] | size }} 篇</span>
            <span class="cat-row-arrow" aria-hidden="true">→</span>
          </a>
          {%- endunless -%}
          {% endfor %}
        </div>
      </section>
      {%- endif -%}
    </div>
  </div>

  <div class="cat-detail" id="cat-detail" hidden>
    <div id="cat-panels">
      {% for c in graph.categories %}
      {%- assign nseries = 0 -%}
      {%- for s in graph.series -%}{%- if s.category == c.name -%}{%- assign nseries = nseries | plus: 1 -%}{%- endif -%}{%- endfor -%}
      {%- capture claimed -%}{% for s in graph.series %}{% if s.category == c.name %}{% for p in site.posts %}{% assign pp = p.relative_path | default: p.path %}{% assign hit = false %}{% for pre in s.prefixes %}{% if pp contains pre %}{% assign hit = true %}{% endif %}{% endfor %}{% if hit and s.exclude %}{% for ex in s.exclude %}{% if pp contains ex %}{% assign hit = false %}{% endif %}{% endfor %}{% endif %}{% if hit %};{{ p.url }};{% endif %}{% endfor %}{% endif %}{% endfor %}{%- endcapture -%}
      {%- assign orphans = 0 -%}{% for p in site.categories[c.name] %}{% assign key = p.url | prepend: ';' | append: ';' %}{% unless claimed contains key %}{% assign orphans = orphans | plus: 1 %}{% endunless %}{% endfor %}
      <div class="cat-panel" data-cat="{{ c.name }}" style="--cat-color: {{ c.color }}" hidden>
        <div class="topic-hero">
          <div class="topic-hero-top">
            <button class="topic-back-btn" type="button" data-cat-back>← 全部目录</button>
            <span class="topic-hero-count">{{ site.categories[c.name].size | default: 0 }} 篇文章 · {{ nseries }} 个系列</span>
          </div>
          <h2 class="topic-hero-title"><span class="topic-dot" aria-hidden="true"></span>{{ c.name }}</h2>
          <p class="topic-hero-desc">{{ c.desc }}</p>
        </div>

        {% for s in graph.series %}
        {% if s.category == c.name %}
        {%- capture slist -%}{% for p in site.posts %}{% assign pp = p.relative_path | default: p.path %}{% assign hit = false %}{% for pre in s.prefixes %}{% if pp contains pre %}{% assign hit = true %}{% endif %}{% endfor %}{% if hit and s.exclude %}{% for ex in s.exclude %}{% if pp contains ex %}{% assign hit = false %}{% endif %}{% endfor %}{% endif %}{% if hit %}{% assign pdate = p.date | date: "%Y-%m-%d" %}{% include post-sortkey.html title=p.title date=pdate url=p.url %}||{% endif %}{% endfor %}{%- endcapture -%}
        {%- assign sitems = slist | split: '||' | sort -%}
        {%- assign scount = 0 -%}{% for it in sitems %}{%- unless it == '' -%}{%- assign scount = scount | plus: 1 -%}{%- endunless -%}{%- endfor %}
        <div class="series-block is-open" id="cat-series-{{ s.id }}">
          <div class="series-head">
            <span class="series-dot" style="background: {{ c.color }}"></span>
            <h4>{{ s.name }}</h4>
            <span class="series-count">{{ scount }} 篇</span>
          </div>
          {% if s.desc and s.desc != "" %}<p class="series-desc">{{ s.desc }}</p>{% endif %}
          <ul class="series-posts">
            {% for it in sitems %}{% unless it == '' %}{% assign f = it | split: '@@' %}
            <li>
              <a href="{{ f[3] }}"><span class="series-post-title">{{ f[2] }}</span><time>{{ f[1] }}</time></a>
            </li>
            {% endunless %}{% endfor %}
          </ul>
        </div>
        {% endif %}
        {% endfor %}

        {%- if orphans > 0 -%}
        <div class="series-block series-orphan is-open">
          <div class="series-head">
            <span class="series-dot" style="background: var(--dim)"></span>
            <h4>独立专题与散篇</h4>
            <span class="series-count">{{ orphans }} 篇</span>
          </div>
          <ul class="series-posts">
            {% for p in site.categories[c.name] %}{% assign key = p.url | prepend: ';' | append: ';' %}{% unless claimed contains key %}
            <li>
              <a href="{{ p.url }}"><span class="series-post-title">{{ p.title }}</span><time>{{ p.date | date: "%Y-%m-%d" }}</time></a>
            </li>
            {% endunless %}{% endfor %}
          </ul>
        </div>
        {%- endif -%}

        {%- assign myidx = -1 -%}
        {%- for o in cat_order -%}{%- if o == c.name -%}{%- assign myidx = forloop.index0 -%}{%- endif -%}{%- endfor -%}
        {%- if myidx >= 0 -%}
        {%- assign pn_prev = '' -%}{%- assign pn_next = '' -%}
        {%- if myidx > 0 -%}{%- assign pn_i = myidx | minus: 1 -%}{%- assign pn_prev = cat_order[pn_i] -%}{%- endif -%}
        {%- assign pn_last = cat_order.size | minus: 1 -%}
        {%- if myidx < pn_last -%}{%- assign pn_i = myidx | plus: 1 -%}{%- assign pn_next = cat_order[pn_i] -%}{%- endif -%}
        {%- if pn_prev != '' or pn_next != '' -%}
        <nav class="cat-pn" aria-label="相邻分类导航">
          {%- if pn_prev != '' -%}<a class="cat-pn-link prev" href="/posts/?cat={{ pn_prev | url_encode }}" data-pn="{{ pn_prev }}">← {{ pn_prev }}</a>{%- else -%}<span></span>{%- endif -%}
          {%- if pn_next != '' -%}<a class="cat-pn-link next" href="/posts/?cat={{ pn_next | url_encode }}" data-pn="{{ pn_next }}">{{ pn_next }} →</a>{%- else -%}<span></span>{%- endif -%}
        </nav>
        {%- endif -%}
        {%- endif -%}
      </div>
      {% endfor %}

      {% for cat in site.categories %}
      {%- assign cname = cat[0] -%}
      {%- assign is_known = false -%}
      {%- for c in graph.categories -%}{%- if c.name == cname -%}{%- assign is_known = true -%}{%- endif -%}{%- endfor -%}
      {%- unless is_known -%}
      <div class="cat-panel" data-cat="{{ cname }}" style="--cat-color: #64748b" hidden>
        <div class="topic-hero">
          <div class="topic-hero-top">
            <button class="topic-back-btn" type="button" data-cat-back>← 全部目录</button>
            <span class="topic-hero-count">{{ cat[1] | size }} 篇文章</span>
          </div>
          <h2 class="topic-hero-title"><span class="topic-dot" aria-hidden="true"></span>{{ cname }}</h2>
          <p class="topic-hero-desc">该分类下的全部文章。</p>
        </div>
        <div class="series-block is-open">
          <ul class="series-posts">
            {% for p in cat[1] %}
            <li><a href="{{ p.url }}"><span class="series-post-title">{{ p.title }}</span><time>{{ p.date | date: "%Y-%m-%d" }}</time></a></li>
            {% endfor %}
          </ul>
        </div>
      </div>
      {%- endunless -%}
      {% endfor %}
    </div>
  </div>
</div>

<!-- ======================= Tab 2：标签探索与单标签视图 ======================= -->
<div id="tab-tags" class="tab-panel" role="tabpanel" hidden>
  <div id="tag-nav">
    <div class="tag-toolbar">
      <label class="tag-search">
        <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="7"></circle><path d="M20 20l-4.2-4.2"></path></svg>
        <input id="tagSearch" type="search" autocomplete="off" placeholder="筛选全部 {{ site.tags | size }} 个标签（如 profiling、megatron、fp8）…">
      </label>
      <div class="tag-tier-seg" id="tagTierSeg" role="group" aria-label="按频次筛选标签">
        <button type="button" class="tag-tier-btn" data-tier="top">核心 <b>{{ top_tags }}</b></button>
        <button type="button" class="tag-tier-btn is-active" data-tier="common">常用 <b>{{ hot_tags }}</b></button>
        <button type="button" class="tag-tier-btn" data-tier="all">全部 <b>{{ site.tags | size }}</b></button>
      </div>
      <span class="tag-count-info" id="tagCountInfo"></span>
    </div>

    <!-- Tier 1：核心高频标签视觉卡（>= 10 篇） -->
    <section class="tag-featured-sec" id="tagFeaturedSec">
      <h3 class="tag-group-heading">核心专题标签 <span>10 篇及以上</span></h3>
      <div class="tag-featured-grid">
        {% for it in tag_items %}{% unless it == '' %}
          {% assign f = it | split: '@@' %}{% assign n = f[2] | plus: 0 %}
          {% if n >= 10 %}
            {% assign pct = n | times: 100 | divided_by: max_tag_count %}
        <a class="tag-feat-card" href="/posts/?tag={{ f[1] | url_encode }}" data-tag="{{ f[1] }}" data-count="{{ n }}">
          <div class="tag-feat-row">
            <span class="tag-feat-name">#{{ f[1] }}</span>
            <span class="tag-feat-count">{{ n }} 篇</span>
          </div>
          <span class="tag-feat-bar" aria-hidden="true"><i style="width: {{ pct }}%"></i></span>
        </a>
          {% endif %}
        {% endunless %}{% endfor %}
      </div>
    </section>

    <!-- Tier 2 / 3：全部标签云（支持实时搜索与频次分级） -->
    <section class="tag-all-sec">
      <h3 class="tag-group-heading" id="tagCloudHeading">高频技术标签 <span>2–9 篇</span></h3>
      <div class="tag-cloud" id="tagCloud">
        {% for it in tag_items %}{% unless it == '' %}{% assign f = it | split: '@@' %}{% assign n = f[2] | plus: 0 %}
        <a class="tag-item{% if n >= 10 %} is-top{% elsif n >= 5 %} is-high{% elsif n >= 2 %} is-mid{% else %} is-low{% endif %}" href="/posts/?tag={{ f[1] | url_encode }}" data-tag="{{ f[1] }}" data-count="{{ n }}"><span class="tag-name">{{ f[1] }}</span><span class="tag-count">{{ n }}</span></a>
        {% endunless %}{% endfor %}
      </div>
      <p class="tag-empty" id="tagEmpty" hidden>未找到匹配的标签。</p>
    </section>
  </div>

  <!-- 单标签深度视图（?tag=<name>） -->
  <div id="tag-detail" hidden>
    <div class="topic-hero">
      <div class="topic-hero-top">
        <button class="topic-back-btn" id="tag-back" type="button">← 全部标签</button>
        <div class="tag-sort-seg" id="tagSortSeg" role="group" aria-label="文章排序方式">
          <button type="button" class="tag-sort-btn is-active" data-sort="date">按时间倒序</button>
          <button type="button" class="tag-sort-btn" data-sort="series">按系列顺序</button>
        </div>
      </div>
      <div class="topic-hero-title-row">
        <h2 class="topic-hero-title"><span class="topic-hash" aria-hidden="true">#</span><span id="tag-filter-name"></span></h2>
        <span class="topic-hero-count" id="tag-filter-count"></span>
      </div>
      <div class="tag-related" id="tagRelated" hidden></div>
    </div>
    <div class="tag-article-list" id="tagArticleList"></div>
  </div>
</div>

<!-- ======================= Tab 3：时间归档 ======================= -->
<div id="tab-archives" class="tab-panel" role="tabpanel" hidden>
  <div class="archives" id="archivesList">
    {% assign posts_by_year = site.posts | group_by_exp: "post", "post.date | date: '%Y'" %}
    {% for year_group in posts_by_year %}
    <section class="archive-year-block">
      <h2 class="archive-year">{{ year_group.name }}<span>{{ year_group.items | size }} 篇</span></h2>
      <ul class="archive-list">
        {% for post in year_group.items %}
        <li>
          <span class="archive-date">{{ post.date | date: "%m-%d" }}</span>
          <a href="{{ post.url }}">{{ post.title }}</a>
          {% if post.categories.first %}<span class="archive-cat">{{ post.categories.first }}</span>{% endif %}
        </li>
        {% endfor %}
      </ul>
    </section>
    {% endfor %}
  </div>
  <nav class="pager" id="archivesPager" hidden></nav>
</div>

<noscript>
  <style>
    .tab-panel[hidden] { display: block !important; }
    .page-tabs { display: none !important; }
    .pager { display: none !important; }
  </style>
</noscript>

<script src="/assets/js/pager.js"></script>
<script>
(function () {
  var TABS = ['cats', 'tags', 'archives'];
  var masthead = document.getElementById('postsMasthead');
  var tabBtns = [].slice.call(document.querySelectorAll('#page-tabs .page-tab'));
  var tabPanels = {};
  TABS.forEach(function (t) { tabPanels[t] = document.getElementById('tab-' + t); });
  if (!tabBtns.length || !tabPanels.cats) return;
  var siteTitle = {{ site.share_title | default: site.title | jsonify }};

  var ALL_POSTS = [];
  try {
    ALL_POSTS = JSON.parse(document.getElementById('posts-catalog-data').textContent || '[]');
  } catch (e) {}

  var state = { tab: 'cats', cat: null, tag: null, page: 1, tagSort: 'date', tier: 'common' };
  var archPager = null;

  function esc(s) {
    return String(s || '').replace(/[&<>"']/g, function (c) {
      return ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c];
    });
  }

  function readState() {
    var p = null;
    try { p = new URLSearchParams(location.search); } catch (e) {}
    function q(k) { try { return p ? p.get(k) : null; } catch (e) { return null; } }
    var s = {
      tab: q('tab') || 'cats',
      cat: q('cat') || null,
      tag: q('tag') || null,
      page: parseInt(q('page'), 10) || 1,
      tagSort: state.tagSort || 'date',
      tier: state.tier || 'common'
    };
    if (s.cat) s.tab = 'cats';
    if (s.tag) s.tab = 'tags';
    if (TABS.indexOf(s.tab) < 0) s.tab = 'cats';
    if (!s.tag && location.hash) {
      var raw = location.hash.replace(/^#/, '');
      if (raw) { try { s.tag = decodeURIComponent(raw.replace(/\+/g, ' ')); s.tab = 'tags'; } catch (e) {} }
    }
    return s;
  }

  function syncUrl() {
    var p = [];
    if (state.tab !== 'cats') p.push('tab=' + state.tab);
    if (state.tab === 'cats' && state.cat) p.push('cat=' + encodeURIComponent(state.cat));
    if (state.tab === 'tags' && state.tag) p.push('tag=' + encodeURIComponent(state.tag));
    if (state.tab === 'archives' && state.page > 1) p.push('page=' + state.page);
    var qs = p.join('&');
    if (history.replaceState) history.replaceState(null, '', location.pathname + (qs ? '?' + qs : ''));
  }

  function scrollTop() { window.scrollTo({ top: 0, behavior: 'smooth' }); }

  /* ---- 目录树（分类）---- */
  var catHome = document.getElementById('cat-home');
  var catWrap = document.getElementById('cat-detail');
  var catPanels = [].slice.call(document.querySelectorAll('#cat-panels .cat-panel'));
  var catCards = [].slice.call(document.querySelectorAll('#cat-nav .cat-row'));

  function catPanelOf(cat) {
    for (var i = 0; i < catPanels.length; i++) {
      if (catPanels[i].getAttribute('data-cat') === cat) return catPanels[i];
    }
    return null;
  }

  function renderCats() {
    var g = state.cat ? catPanelOf(state.cat) : null;
    if (state.cat && !g) state.cat = null;
    var solo = !!g;
    if (catHome) catHome.hidden = solo;
    if (catWrap) catWrap.hidden = !solo;
    catPanels.forEach(function (p) { p.hidden = !solo || p !== g; });
    return solo;
  }

  /* ---- 标签：单标签富卡片视图 + 共现相关标签 ---- */
  var tagNav = document.getElementById('tag-nav');
  var tagDetail = document.getElementById('tag-detail');
  var tagNameEl = document.getElementById('tag-filter-name');
  var tagCountEl = document.getElementById('tag-filter-count');
  var tagRelatedEl = document.getElementById('tagRelated');
  var tagArticleList = document.getElementById('tagArticleList');
  var tagSortBtns = [].slice.call(document.querySelectorAll('#tagSortSeg .tag-sort-btn'));

  function postsForTag(tag) {
    return ALL_POSTS.filter(function (p) {
      return Array.isArray(p.tags) && p.tags.indexOf(tag) >= 0;
    });
  }

  function renderTags() {
    var list = state.tag ? postsForTag(state.tag) : [];
    var solo = !!state.tag && list.length > 0;
    if (state.tag && !solo) state.tag = null;

    if (tagNav) tagNav.hidden = solo;
    if (tagDetail) tagDetail.hidden = !solo;
    if (!solo) return false;

    if (tagNameEl) tagNameEl.textContent = state.tag;
    if (tagCountEl) tagCountEl.textContent = list.length + ' 篇文章';

    tagSortBtns.forEach(function (b) {
      b.classList.toggle('is-active', b.getAttribute('data-sort') === state.tagSort);
    });

    /* 排序：时间倒序 vs 系列顺序（修复 02 → 01 → 00 倒读问题） */
    var sorted = list.slice();
    if (state.tagSort === 'series') {
      sorted.sort(function (a, b) {
        var ca = (a.cats && a.cats[0]) || '';
        var cb = (b.cats && b.cats[0]) || '';
        if (ca !== cb) return ca.localeCompare(cb, 'zh-CN');
        return String(a.sk || a.date).localeCompare(String(b.sk || b.date));
      });
    } else {
      sorted.sort(function (a, b) {
        return String(b.date).localeCompare(String(a.date));
      });
    }

    /* 共现相关标签 Top 8 */
    var co = {};
    list.forEach(function (p) {
      (p.tags || []).forEach(function (t) {
        if (t !== state.tag) co[t] = (co[t] || 0) + 1;
      });
    });
    var coKeys = Object.keys(co).sort(function (a, b) { return co[b] - co[a]; }).slice(0, 8);
    if (tagRelatedEl) {
      if (coKeys.length) {
        tagRelatedEl.hidden = false;
        tagRelatedEl.innerHTML = '<span class="tag-related-label">关联标签</span>' +
          coKeys.map(function (t) {
            return '<button type="button" class="tag-related-chip" data-jump-tag="' + esc(t) + '">#' + esc(t) + '<b>' + co[t] + '</b></button>';
          }).join('');
      } else {
        tagRelatedEl.hidden = true;
      }
    }

    /* 渲染富文章卡片 */
    if (tagArticleList) {
      tagArticleList.innerHTML = sorted.map(function (p) {
        var catHtml = (p.cats || []).map(function (c) {
          return '<a class="tag-art-cat" href="/posts/?cat=' + encodeURIComponent(c) + '" data-jump-cat="' + esc(c) + '">' + esc(c) + '</a>';
        }).join('');
        var tagsHtml = (p.tags || []).slice(0, 5).map(function (t) {
          var isCur = t === state.tag;
          return '<button type="button" class="tag-art-tag' + (isCur ? ' is-current' : '') + '" data-jump-tag="' + esc(t) + '">#' + esc(t) + '</button>';
        }).join('');
        return '<article class="tag-art-card">' +
          '<div class="tag-art-meta">' +
            catHtml +
            '<time>' + esc(p.date) + '</time>' +
            '<span class="tag-art-mins">' + p.mins + ' 分钟</span>' +
          '</div>' +
          '<h3 class="tag-art-title"><a href="' + esc(p.url) + '">' + esc(p.title) + '<span class="tag-art-arrow" aria-hidden="true">→</span></a></h3>' +
          '<div class="tag-art-tags">' + tagsHtml + '</div>' +
        '</article>';
      }).join('');
    }
    return true;
  }

  /* ---- 全局渲染 ---- */
  function renderTabs() {
    tabBtns.forEach(function (b) {
      var on = b.getAttribute('data-tab') === state.tab;
      b.classList.toggle('is-active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    TABS.forEach(function (t) { if (tabPanels[t]) tabPanels[t].hidden = state.tab !== t; });
  }

  function render() {
    var catSolo = renderCats();
    var tagSolo = renderTags();
    var isSolo = (state.tab === 'cats' && catSolo) || (state.tab === 'tags' && tagSolo);
    renderTabs();
    if (masthead) masthead.hidden = isSolo;
    if (archPager && archPager.page() !== state.page) archPager.goTo(state.page);
    document.body.classList.toggle('is-filtered', isSolo);
    var suffix = (state.tab === 'cats' && state.cat) ? '：' + state.cat : ((state.tab === 'tags' && state.tag) ? '：#' + state.tag : '');
    document.title = '文章' + suffix + ' | ' + siteTitle;
  }

  /* ---- 交互事件 ---- */
  tabBtns.forEach(function (b) {
    b.addEventListener('click', function () {
      state.tab = b.getAttribute('data-tab');
      syncUrl(); render(); scrollTop();
    });
  });

  catCards.forEach(function (c) {
    c.addEventListener('click', function (e) {
      e.preventDefault();
      state.cat = c.getAttribute('data-cat'); state.tab = 'cats';
      syncUrl(); render(); scrollTop();
    });
  });

  document.addEventListener('click', function (e) {
    if (e.target.closest('[data-cat-back]')) {
      state.cat = null; syncUrl(); render(); scrollTop();
      return;
    }
    var pn = e.target.closest('#cat-panels .cat-pn-link');
    if (pn) {
      e.preventDefault();
      state.cat = pn.getAttribute('data-pn'); syncUrl(); render(); scrollTop();
      return;
    }
    var jTag = e.target.closest('[data-jump-tag]');
    if (jTag) {
      e.preventDefault();
      state.tag = jTag.getAttribute('data-jump-tag'); state.tab = 'tags';
      syncUrl(); render(); scrollTop();
      return;
    }
    var jCat = e.target.closest('[data-jump-cat]');
    if (jCat) {
      e.preventDefault();
      state.cat = jCat.getAttribute('data-jump-cat'); state.tag = null; state.tab = 'cats';
      syncUrl(); render(); scrollTop();
    }
  });

  var tagNavEl = document.getElementById('tag-nav');
  if (tagNavEl) {
    tagNavEl.addEventListener('click', function (e) {
      var a = e.target.closest('a[data-tag]');
      if (!a) return;
      e.preventDefault();
      state.tag = a.getAttribute('data-tag'); state.tab = 'tags';
      syncUrl(); render(); scrollTop();
    });
  }

  var tagBack = document.getElementById('tag-back');
  if (tagBack) {
    tagBack.addEventListener('click', function () {
      state.tag = null; syncUrl(); render(); scrollTop();
    });
  }

  tagSortBtns.forEach(function (b) {
    b.addEventListener('click', function () {
      state.tagSort = b.getAttribute('data-sort');
      renderTags();
    });
  });

  window.addEventListener('popstate', function () { state = readState(); render(); });
  window.addEventListener('hashchange', function () { state = readState(); syncUrl(); render(); });

  /* ---- 标签搜索 + 分级切换 ---- */
  var search = document.getElementById('tagSearch');
  var countInfo = document.getElementById('tagCountInfo');
  var featSec = document.getElementById('tagFeaturedSec');
  var cloudHeading = document.getElementById('tagCloudHeading');
  var tagEmpty = document.getElementById('tagEmpty');
  var tierBtns = [].slice.call(document.querySelectorAll('#tagTierSeg .tag-tier-btn'));
  var cloudItems = [].slice.call(document.querySelectorAll('#tagCloud .tag-item'));

  function renderCloud() {
    var q = ((search && search.value) || '').trim().toLowerCase();
    var tier = state.tier;
    var showFeat = !q && tier !== 'all';
    if (featSec) featSec.hidden = !showFeat;

    var shown = 0;
    cloudItems.forEach(function (a) {
      var name = (a.getAttribute('data-tag') || '').toLowerCase();
      var cnt = parseInt(a.getAttribute('data-count'), 10) || 0;
      var ok;
      if (q) {
        ok = name.indexOf(q) >= 0;
      } else if (tier === 'top') {
        ok = false; // 核心区已用大卡展示
      } else if (tier === 'common') {
        ok = cnt >= 2 && cnt < 10;
      } else {
        ok = true;
      }
      a.hidden = !ok;
      if (ok) shown++;
    });

    var allSec = document.querySelector('.tag-all-sec');
    if (allSec) allSec.hidden = !q && tier === 'top';
    if (tagEmpty) tagEmpty.hidden = !q || shown > 0;
    if (cloudHeading) {
      if (q) cloudHeading.innerHTML = '搜索结果 <span>匹配 ' + shown + ' 个</span>';
      else if (tier === 'all') cloudHeading.innerHTML = '全部标签 <span>按文章数倒序</span>';
      else cloudHeading.innerHTML = '高频技术标签 <span>2–9 篇</span>';
    }
    if (countInfo) {
      if (q) countInfo.textContent = '命中 ' + shown + ' 个';
      else if (tier === 'top') countInfo.textContent = '展示核心 {{ top_tags }} 个';
      else if (tier === 'common') countInfo.textContent = '展示常用 {{ hot_tags }} 个';
      else countInfo.textContent = '共 ' + cloudItems.length + ' 个';
    }
  }

  if (search) search.addEventListener('input', renderCloud);
  tierBtns.forEach(function (b) {
    b.addEventListener('click', function () {
      state.tier = b.getAttribute('data-tier');
      tierBtns.forEach(function (x) { x.classList.toggle('is-active', x === b); });
      renderCloud();
    });
  });
  renderCloud();

  /* ---- 归档分页 ---- */
  function updateYearBlocks() {
    [].slice.call(document.querySelectorAll('#tab-archives .archive-year-block')).forEach(function (blk) {
      blk.hidden = blk.querySelectorAll('.archive-list li:not([hidden])').length === 0;
    });
  }
  var archItems = [].slice.call(document.querySelectorAll('#tab-archives .archive-list li'));
  var pagerReady = false;
  if (window.pcyPager && archItems.length) {
    archPager = window.pcyPager({
      items: archItems,
      perPage: 30,
      container: document.getElementById('archivesPager'),
      onChange: function (p) {
        updateYearBlocks();
        if (!pagerReady) return;
        state.page = p;
        syncUrl();
      }
    });
    pagerReady = true;
  }

  state = readState();
  if (archPager && state.page !== archPager.page()) archPager.goTo(state.page);
  syncUrl();
  render();
})();
</script>
