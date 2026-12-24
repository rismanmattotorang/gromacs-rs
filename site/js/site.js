/* gromacs-rs site: theme button, menu, tabs, copy buttons, reveal on scroll.
   The page is complete without this file. */
(function () {
  'use strict';
  var root = document.documentElement;
  var live = document.getElementById('live');

  /* Theme: the button overrides the system setting and is remembered. */
  document.querySelector('.theme-btn').addEventListener('click', function () {
    var dark = root.dataset.theme
      ? root.dataset.theme === 'dark'
      : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('theme', root.dataset.theme); } catch (e) { /* private mode */ }
  });

  /* Menu on small screens. */
  var nav = document.getElementById('nav');
  var menu = document.querySelector('.menu-btn');
  function setMenu(open) {
    nav.classList.toggle('open', open);
    menu.setAttribute('aria-expanded', String(open));
  }
  menu.addEventListener('click', function () { setMenu(!nav.classList.contains('open')); });
  nav.addEventListener('click', function (e) { if (e.target.closest('a')) setMenu(false); });
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && nav.classList.contains('open')) { setMenu(false); menu.focus(); }
  });

  /* Header line once the page has moved. */
  var header = document.querySelector('.site-header');
  function stuck() { header.classList.toggle('stuck', scrollY > 8); }
  addEventListener('scroll', stuck, { passive: true });
  stuck();

  /* Tabs, with arrow keys, Home and End. */
  document.querySelectorAll('[role=tablist]').forEach(function (list) {
    var tabs = Array.from(list.querySelectorAll('[role=tab]'));
    function select(tab) {
      tabs.forEach(function (t) {
        var on = t === tab;
        t.setAttribute('aria-selected', String(on));
        t.tabIndex = on ? 0 : -1;
        document.getElementById(t.getAttribute('aria-controls')).hidden = !on;
      });
    }
    tabs.forEach(function (tab, i) {
      tab.addEventListener('click', function () { select(tab); });
      tab.addEventListener('keydown', function (e) {
        var to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
        if (to === undefined) return;
        e.preventDefault();
        var next = tabs[(to + tabs.length) % tabs.length];
        select(next);
        next.focus();
      });
    });
    select(tabs[0]);
  });

  /* Copy buttons. */
  document.querySelectorAll('.qs pre, .bib pre').forEach(function (pre) {
    var box = document.createElement('div');
    box.className = 'code';
    pre.replaceWith(box);
    pre.tabIndex = 0;
    var button = document.createElement('button');
    button.type = 'button';
    button.className = 'copy';
    button.textContent = 'Copy';
    box.append(pre, button);
    button.addEventListener('click', function () {
      navigator.clipboard.writeText(pre.textContent.trim()).then(function () {
        button.textContent = 'Copied';
        live.textContent = 'Copied to the clipboard';
      }, function () {
        button.textContent = 'Not copied';
        live.textContent = 'Copying failed. Select the text instead.';
      }).then(function () {
        setTimeout(function () { button.textContent = 'Copy'; live.textContent = ''; }, 2000);
      });
    });
  });

  /* Reveal: only what is still below the first screen. */
  if ('IntersectionObserver' in window && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
    var seen = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add('in'); seen.unobserve(e.target); }
      });
    }, { rootMargin: '0px 0px -8% 0px' });
    document.querySelectorAll('.head, .cards, .ideas, .facts, .shots, .diagram, .result').forEach(function (el) {
      if (el.getBoundingClientRect().top > innerHeight) { el.classList.add('reveal'); seen.observe(el); }
    });
  }
})();
