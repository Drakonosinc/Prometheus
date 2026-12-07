'use strict';

const { describe, it } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const { renderMarkdownSafe, escapeHtml } = require('../renderer/markdown');

describe('escapeHtml', () => {
  it('escapes &, <, >, ", and \'', () => {
    assert.equal(
      escapeHtml(`<div data-x="1" data-y='2'>a & b</div>`),
      '&lt;div data-x=&quot;1&quot; data-y=&#39;2&#39;&gt;a &amp; b&lt;/div&gt;'
    );
  });

  it('handles nullish and empty inputs safely', () => {
    assert.equal(escapeHtml(''), '');
    assert.equal(escapeHtml(null), '');
    assert.equal(escapeHtml(undefined), '');
  });
});

describe('renderMarkdownSafe — XSS safety (Review Focus #4)', () => {
  it('neutralizes raw <script> and event-handler HTML tags', () => {
    const html = renderMarkdownSafe(
      'Hello <script>alert(1)</script> <img src=x onerror=alert(1)> <svg onload="alert(2)">'
    );
    assert.ok(!/<script/i.test(html), 'must not contain raw <script');
    assert.ok(!/<img/i.test(html), 'must not contain raw <img');
    assert.ok(!/<svg/i.test(html), 'must not contain raw <svg');
    assert.ok(!/<[^>]*\sonerror\s*=/i.test(html), 'must not contain an HTML tag with onerror=');
    assert.ok(!/<[^>]*\sonload\s*=/i.test(html), 'must not contain an HTML tag with onload=');
    assert.ok(html.includes('&lt;script&gt;alert(1)&lt;/script&gt;'));
    assert.ok(html.includes('&lt;img src=x onerror=alert(1)&gt;'));
  });

  it('rejects javascript:, data:, vbscript:, and file: links', () => {
    const samples = [
      '[click](javascript:alert(1))',
      '[click](JAVASCRIPT:alert(1))',
      '[click](  javascript:alert(1))',
      '[click](data:text/html,<script>alert(1)</script>)',
      '[click](vbscript:msgbox(1))',
      '[click](file:///etc/passwd)',
    ];

    for (const md of samples) {
      const html = renderMarkdownSafe(md);
      assert.ok(!/<a\b/i.test(html), `must not render <a> for ${md}, got: ${html}`);
      assert.ok(!/javascript:/i.test(html), `must not emit javascript: for ${md}`);
      assert.ok(!/data:text\/html/i.test(html), `must not emit data:text/html for ${md}`);
      assert.ok(html.includes('click'), `must keep inert label for ${md}`);
    }
  });

  it('prevents attribute breakout inside https:// URLs', () => {
    const html = renderMarkdownSafe('[x](https://example.com" onclick="alert(1))');
    assert.ok(!/\sonclick\s*=\s*"/i.test(html), 'must not emit unescaped onclick attribute');
    assert.ok(!/<a[^>]*onclick="/i.test(html), 'must not inject attribute into <a>');
  });

  it('escapes HTML payloads inside <think> blocks and fenced code blocks', () => {
    const html = renderMarkdownSafe(
      '<think><script>alert(1)</script></think>\n\n```html\n<img src=x onerror=alert(1)>\n```'
    );
    assert.ok(!/<script/i.test(html));
    assert.ok(!/<img/i.test(html));
    assert.ok(html.includes('&lt;script&gt;alert(1)&lt;/script&gt;'));
    assert.ok(html.includes('&lt;img src=x onerror=alert(1)&gt;'));
  });
});

describe('renderMarkdownSafe — <think> reasoning trace blocks', () => {
  it('renders closed <think> blocks and following answer cleanly', () => {
    const html = renderMarkdownSafe('<think>step 1\nstep 2</think>Final answer');
    assert.ok(
      html.includes('<details class="think-block"><summary>Reasoning trace</summary><div class="think-content">'),
      `unexpected think markup: ${html}`
    );
    assert.ok(html.includes('step 1'));
    assert.ok(html.includes('step 2'));
    assert.ok(html.includes('</details>'));
    assert.ok(html.includes('<p>Final answer</p>'));
  });

  it('renders streaming unclosed <think> blocks safely without breaking layout', () => {
    const html = renderMarkdownSafe('<think>working on **analysis**...');
    assert.ok(html.includes('<details class="think-block"><summary>Reasoning trace</summary><div class="think-content">'));
    assert.ok(html.includes('<strong>analysis</strong>'));
    assert.ok(html.includes('</div></details>'));
  });

  it('renders multiple <think> blocks in the same response', () => {
    const html = renderMarkdownSafe('<think>first</think>Mid<think>second</think>End');
    const matches = html.match(/<details class="think-block">/g) || [];
    assert.equal(matches.length, 2);
    assert.ok(html.includes('first'));
    assert.ok(html.includes('Mid'));
    assert.ok(html.includes('second'));
    assert.ok(html.includes('End'));
  });
});

describe('renderMarkdownSafe — fenced code blocks', () => {
  it('renders code header with language, Copy button, and escaped code body', () => {
    const html = renderMarkdownSafe('```cpp\nint x = 1 < 2;\n```');
    assert.ok(html.includes('<div class="code-block">'));
    assert.ok(html.includes('<div class="code-header"><span class="code-lang">cpp</span>'));
    assert.ok(html.includes('<button type="button" class="copy-code-btn" data-copy-idx="0">Copy</button>'));
    assert.ok(html.includes('<pre><code>int x = 1 &lt; 2;</code></pre></div>'));
  });

  it('increments data-copy-idx across multiple code blocks', () => {
    const html = renderMarkdownSafe('```js\nconst a = 1;\n```\n\n```py\nx = 2\n```');
    assert.ok(html.includes('data-copy-idx="0"'));
    assert.ok(html.includes('data-copy-idx="1"'));
  });

  it('handles unclosed streaming code fences cleanly', () => {
    const html = renderMarkdownSafe('Here is output:\n```python\nprint("hello")');
    assert.ok(html.includes('<div class="code-block">'));
    assert.ok(html.includes('<span class="code-lang">python</span>'));
    assert.ok(html.includes('print(&quot;hello&quot;)'));
    assert.ok(html.includes('</code></pre></div>'));
  });

  it('does not parse <think> inside a fenced code block as a reasoning trace', () => {
    const html = renderMarkdownSafe('```xml\n<think>literal</think>\n```');
    assert.ok(!html.includes('class="think-block"'));
    assert.ok(html.includes('&lt;think&gt;literal&lt;/think&gt;'));
  });
});

describe('renderMarkdownSafe — standard markdown & safe links', () => {
  it('renders headings, bold, italic, inline code, and preserves snake_case flags', () => {
    const md = [
      '# Title 1',
      '## Title 2',
      '### Title 3',
      'Use **bold**, *italic*, `inline <code/>`, and LLAMA_GDN_REPLAY_CPU=1.',
    ].join('\n\n');
    const html = renderMarkdownSafe(md);
    assert.ok(html.includes('<h1>Title 1</h1>'));
    assert.ok(html.includes('<h2>Title 2</h2>'));
    assert.ok(html.includes('<h3>Title 3</h3>'));
    assert.ok(html.includes('<strong>bold</strong>'));
    assert.ok(html.includes('<em>italic</em>'));
    assert.ok(html.includes('<code>inline &lt;code/&gt;</code>'));
    assert.ok(html.includes('LLAMA_GDN_REPLAY_CPU=1'));
    assert.ok(!html.includes('<em>GDN</em>'));
  });

  it('renders unordered lists, ordered lists, and blockquotes', () => {
    const md = [
      '- alpha',
      '- beta',
      '',
      '1. first',
      '2. second',
      '',
      '> Kernel telemetry active',
    ].join('\n');
    const html = renderMarkdownSafe(md);
    assert.ok(html.includes('<ul><li>alpha</li><li>beta</li></ul>'));
    assert.ok(html.includes('<ol><li>first</li><li>second</li></ol>'));
    assert.ok(html.includes('<blockquote><p>Kernel telemetry active</p></blockquote>'));
  });

  it('renders markdown tables cleanly', () => {
    const md = [
      '| Branch | Mode | Speed |',
      '| :--- | :--- | ---: |',
      '| Rama A | In-RAM | 7.4 tok/s |',
      '| Rama B | io_uring | 4.2 tok/s |',
    ].join('\n');
    const html = renderMarkdownSafe(md);
    assert.ok(html.includes('<table>'));
    assert.ok(html.includes('<thead><tr><th>Branch</th><th>Mode</th><th>Speed</th></tr></thead>'));
    assert.ok(html.includes('<tbody><tr><td>Rama A</td><td>In-RAM</td><td>7.4 tok/s</td></tr>'));
    assert.ok(html.includes('<tr><td>Rama B</td><td>io_uring</td><td>4.2 tok/s</td></tr></tbody></table>'));
  });

  it('renders https:// and http:// links with noopener noreferrer and target="_blank"', () => {
    const html = renderMarkdownSafe('See [Docs](https://example.com/path?a=1&b=2) and [Local](http://127.0.0.1:8080)');
    assert.ok(
      html.includes('<a href="https://example.com/path?a=1&amp;b=2" target="_blank" rel="noopener noreferrer">Docs</a>'),
      `unexpected link output: ${html}`
    );
    assert.ok(
      html.includes('<a href="http://127.0.0.1:8080" target="_blank" rel="noopener noreferrer">Local</a>')
    );
  });

  it('rejects relative/protocol-less URLs and exposes window.renderMarkdownSafe when window exists', () => {
    const html = renderMarkdownSafe('[rel](/etc/passwd) and [proto](//evil.com) and ---');
    assert.ok(!/<a\b/i.test(html));
    const hrHtml = renderMarkdownSafe('above\n\n---\n\nbelow');
    assert.ok(hrHtml.includes('<hr>'));

    const src = fs.readFileSync(path.join(__dirname, '..', 'renderer', 'markdown.js'), 'utf8');
    assert.ok(src.includes('window.renderMarkdownSafe'));
  });
});

describe('design system — tokens.css and styles.css', () => {
  it('defines centralized cyberpunk tokens in tokens.css', () => {
    const tokens = fs.readFileSync(path.join(__dirname, '..', 'renderer', 'tokens.css'), 'utf8');
    for (const token of [
      '--bg-root',
      '--bg-sidebar',
      '--bg-surface',
      '--bg-composer',
      '--accent-cyan',
      '--accent-amber',
      '--accent-violet',
      '--accent-green',
      '--accent-red',
      '--font-sans',
      '--font-mono',
    ]) {
      assert.ok(tokens.includes(token), `missing token ${token}`);
    }
  });

  it('uses CSS custom properties without hardcoded hex colors in styles.css and covers core views', () => {
    const styles = fs.readFileSync(path.join(__dirname, '..', 'renderer', 'styles.css'), 'utf8');
    assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(styles), 'styles.css must use tokens instead of hardcoded hex colors');
    for (const selector of [
      '.titlebar',
      '-webkit-app-region: drag',
      '-webkit-app-region: no-drag',
      '.boot-screen',
      '.bios-card',
      '.installer-screen',
      '.preset-card.active',
      '.workspace',
      '.sidebar',
      '.composer-shell',
      '.telemetry-drawer',
      '.shutdown-overlay',
      'prefers-reduced-motion: reduce',
    ]) {
      assert.ok(styles.includes(selector), `missing selector/rule ${selector}`);
    }
  });
});
