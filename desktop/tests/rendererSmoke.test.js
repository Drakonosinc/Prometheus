'use strict';

const { describe, it } = require('node:test');
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const DESKTOP_DIR = path.resolve(__dirname, '..');
const RENDERER_DIR = path.join(DESKTOP_DIR, 'renderer');
const INDEX_HTML_PATH = path.join(RENDERER_DIR, 'index.html');
const PRELOAD_PATH = path.join(DESKTOP_DIR, 'preload.js');

const RENDERER_JS_FILES = [
  'markdown.js',
  'bootView.js',
  'installerView.js',
  'chatView.js',
  'telemetryDrawer.js',
  'app.js',
];

function readRendererFile(filename) {
  return fs.readFileSync(path.join(RENDERER_DIR, filename), 'utf8');
}

function extractPreloadApiMethods() {
  const src = fs.readFileSync(PRELOAD_PATH, 'utf8');
  const methods = new Set();
  const re = /^\s*([A-Za-z0-9_]+)\s*:\s*\(/gm;
  let match;
  while ((match = re.exec(src)) !== null) {
    methods.add(match[1]);
  }
  return methods;
}

describe('Renderer Smoke & Security Contract', () => {
  it('index.html exists, loads all CSS/JS assets cleanly, and enforces strict CSP with zero inline scripts or handlers', () => {
    const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');

    // Strict CSP check
    const cspTagMatch = html.match(/<meta\s+[^>]*http-equiv=["']Content-Security-Policy["'][^>]*>/i);
    assert.ok(cspTagMatch, 'index.html must include a <meta http-equiv="Content-Security-Policy"> tag');
    const contentMatch = cspTagMatch[0].match(/\bcontent=(?:"([^"]+)"|'([^']+)')/i);
    assert.ok(contentMatch, 'CSP meta tag must include a content attribute');
    const csp = contentMatch[1] || contentMatch[2];
    assert.ok(csp.includes("default-src 'self'"), 'CSP must include default-src \'self\'');
    assert.ok(csp.includes("script-src 'self'"), 'CSP must include script-src \'self\'');
    assert.ok(csp.includes("style-src 'self'"), 'CSP must include style-src \'self\'');
    assert.ok(csp.includes("object-src 'none'"), 'CSP must include object-src \'none\'');
    assert.ok(csp.includes("base-uri 'none'"), 'CSP must include base-uri \'none\'');
    assert.ok(!csp.includes("'unsafe-inline'"), 'CSP must not allow unsafe-inline');
    assert.ok(!csp.includes("'unsafe-eval'"), 'CSP must not allow unsafe-eval');

    // Stylesheet and script references in dependency order
    assert.ok(html.includes('tokens.css'), 'index.html must reference tokens.css');
    assert.ok(html.includes('styles.css'), 'index.html must reference styles.css');

    let lastPos = -1;
    for (const scriptName of RENDERER_JS_FILES) {
      const idx = html.indexOf(scriptName);
      assert.ok(idx !== -1, `index.html must reference ${scriptName}`);
      assert.ok(idx > lastPos, `${scriptName} must appear after previous view scripts`);
      lastPos = idx;
    }

    // Zero inline <script> bodies
    const scriptTags = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)];
    assert.ok(scriptTags.length >= RENDERER_JS_FILES.length);
    for (const [, attrs, body] of scriptTags) {
      assert.ok(/\bsrc\s*=\s*["'][^"']+["']/i.test(attrs), 'Every <script> tag must have a src= attribute');
      assert.equal(body.trim(), '', 'Inline <script> body must be completely empty');
    }

    // Zero inline event handlers (onclick=, onchange=, etc.) or inline style="..."
    assert.ok(!/\son[a-z]+\s*=\s*["']/i.test(html), 'index.html must contain zero inline on* event handlers');
    assert.ok(!/\sstyle\s*=\s*["']/i.test(html), 'index.html must contain zero inline style= attributes');
  });

  it('passes node --check syntax validation on every renderer JS file', () => {
    for (const file of RENDERER_JS_FILES) {
      const fullPath = path.join(RENDERER_DIR, file);
      assert.ok(fs.existsSync(fullPath), `Missing renderer file: ${file}`);
      execFileSync(process.execPath, ['--check', fullPath], { stdio: 'pipe' });
    }
  });

  it('has unique DOM IDs in index.html and resolves every document.getElementById(...) across all view modules', () => {
    const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
    const htmlIds = new Set();
    const duplicates = [];

    for (const match of html.matchAll(/\bid\s*=\s*["']([^"']+)["']/g)) {
      const id = match[1];
      if (htmlIds.has(id)) {
        duplicates.push(id);
      }
      htmlIds.add(id);
    }
    assert.deepEqual(duplicates, [], `Duplicate IDs in index.html: ${duplicates.join(', ')}`);

    const missingIds = [];
    for (const file of RENDERER_JS_FILES) {
      const src = readRendererFile(file);
      for (const match of src.matchAll(/\bgetElementById\s*\(\s*(['"])([^'"]+)\1\s*\)/g)) {
        const refId = match[2];
        if (!htmlIds.has(refId)) {
          missingIds.push(`${file}:#${refId}`);
        }
      }
    }
    assert.deepEqual(missingIds, [], `DOM IDs referenced by JS but missing from index.html: ${missingIds.join(', ')}`);
  });

  it('contains no dangerous eval, new Function, prompt/confirm/alert, or raw innerHTML outside safe renderMarkdownSafe', () => {
    for (const file of RENDERER_JS_FILES) {
      const src = readRendererFile(file);
      assert.ok(!/\beval\s*\(/.test(src), `${file} must not use eval()`);
      assert.ok(!/\bnew\s+Function\s*\(/.test(src), `${file} must not use new Function()`);
      assert.ok(!/\b(?:window\.)?(?:prompt|confirm|alert)\s*\(/.test(src), `${file} must not use blocking prompt/confirm/alert`);

      const innerHtmlAssignments = [...src.matchAll(/\.innerHTML\s*=\s*([^\n;]+)/g)];
      for (const [, rhs] of innerHtmlAssignments) {
        if (file === 'chatView.js') {
          const isSafeMarkdown = rhs.includes('renderMarkdownSafe(') || rhs.trim() === "''" || rhs.trim() === '""';
          assert.ok(isSafeMarkdown, `${file} must only assign innerHTML from renderMarkdownSafe(): got ${rhs}`);
        } else {
          assert.fail(`${file} must use DOM creation / textContent instead of innerHTML: got ${rhs}`);
        }
      }
    }
  });

  it('calls only valid window.prometheusOS IPC methods exposed by preload.js', () => {
    const allowedMethods = extractPreloadApiMethods();
    assert.ok(allowedMethods.size >= 25, 'Expected preload.js API methods to be extracted');

    const unknownCalls = [];
    for (const file of RENDERER_JS_FILES) {
      const src = readRendererFile(file);
      for (const match of src.matchAll(/\bprometheusOS\.([A-Za-z0-9_]+)\b/g)) {
        const method = match[1];
        if (!allowedMethods.has(method)) {
          unknownCalls.push(`${file}:prometheusOS.${method}`);
        }
      }
    }
    assert.deepEqual(unknownCalls, [], `Unknown window.prometheusOS calls: ${unknownCalls.join(', ')}`);
  });

  it('loads every view module cleanly in Node without DOM globals and exports its factory', () => {
    const expectedExports = {
      'markdown.js': 'renderMarkdownSafe',
      'bootView.js': 'createBootView',
      'installerView.js': 'createInstallerView',
      'chatView.js': 'createChatView',
      'telemetryDrawer.js': 'createTelemetryDrawer',
      'app.js': 'createApp',
    };
    for (const [file, exportName] of Object.entries(expectedExports)) {
      const mod = require(path.join(RENDERER_DIR, file));
      assert.equal(typeof mod[exportName], 'function', `${file} must export ${exportName}()`);
    }
  });
});

function createDomHarness() {
  const elementsById = new Map();

  function makeClassList(el) {
    const classes = new Set();
    return {
      add(...tokens) {
        for (const t of tokens) {
          if (t) classes.add(t);
        }
        el._className = [...classes].join(' ');
      },
      remove(...tokens) {
        for (const t of tokens) {
          classes.delete(t);
        }
        el._className = [...classes].join(' ');
      },
      toggle(token, force) {
        const shouldAdd = force === undefined ? !classes.has(token) : Boolean(force);
        if (shouldAdd) classes.add(token);
        else classes.delete(token);
        el._className = [...classes].join(' ');
        return shouldAdd;
      },
      contains(token) {
        return classes.has(token);
      },
      _syncFromString(str) {
        classes.clear();
        for (const part of String(str || '').split(/\s+/)) {
          if (part) classes.add(part);
        }
      },
    };
  }

  function makeElement(tagName = 'div', id = '') {
    const listeners = new Map();
    const attrs = new Map();
    const el = {
      tagName: String(tagName).toUpperCase(),
      id,
      _className: '',
      textContent: '',
      innerHTML: '',
      value: '',
      disabled: false,
      selected: false,
      title: '',
      type: '',
      open: false,
      style: {},
      scrollHeight: 120,
      scrollTop: 0,
      clientHeight: 120,
      children: [],
      parentNode: null,
      attributes: attrs,
      get className() {
        return el._className;
      },
      set className(val) {
        el._className = String(val || '');
        el.classList._syncFromString(el._className);
      },
      appendChild(child) {
        if (!child) return child;
        child.parentNode = el;
        el.children.push(child);
        return child;
      },
      remove() {
        if (!el.parentNode) return;
        const idx = el.parentNode.children.indexOf(el);
        if (idx !== -1) el.parentNode.children.splice(idx, 1);
        el.parentNode = null;
      },
      replaceChildren(...nodes) {
        for (const c of el.children) {
          c.parentNode = null;
        }
        el.children = [];
        for (const n of nodes) {
          el.appendChild(n);
        }
      },
      setAttribute(name, value) {
        attrs.set(name, String(value));
      },
      getAttribute(name) {
        return attrs.get(name) ?? null;
      },
      querySelector(selector) {
        const cls = selector.startsWith('.') ? selector.slice(1) : null;
        for (const child of el.children) {
          if (cls && child.classList.contains(cls)) return child;
          const nested = child.querySelector(selector);
          if (nested) return nested;
        }
        return null;
      },
      closest(selector) {
        const cls = selector.startsWith('.') ? selector.slice(1) : null;
        let cur = el;
        while (cur) {
          if (cls && cur.classList.contains(cls)) return cur;
          cur = cur.parentNode;
        }
        return null;
      },
      focus() {},
      addEventListener(event, handler) {
        if (!listeners.has(event)) listeners.set(event, []);
        listeners.get(event).push(handler);
      },
      dispatch(event, evObj = {}) {
        const payload = {
          target: el,
          preventDefault() {},
          stopPropagation() {},
          ...evObj,
        };
        const handlers = listeners.get(event) || [];
        return handlers.map((fn) => fn(payload));
      },
    };
    el.classList = makeClassList(el);
    return el;
  }

  const document = {
    getElementById(id) {
      if (!elementsById.has(id)) {
        elementsById.set(id, makeElement('div', id));
      }
      return elementsById.get(id);
    },
    createElement(tag) {
      return makeElement(tag);
    },
    addEventListener() {},
  };

  return { document, elementsById };
}

function loadRendererModuleInContext(filename, { document, windowExtras = {} }) {
  const src = readRendererFile(filename);
  const windowObj = {
    addEventListener() {},
    ...windowExtras,
  };
  const moduleObj = { exports: {} };
  const context = vm.createContext({
    window: windowObj,
    document,
    module: moduleObj,
    exports: moduleObj.exports,
    navigator: { clipboard: { writeText: async () => {} } },
    setTimeout,
    clearTimeout,
    Promise,
    Set,
    Map,
    Array,
    Number,
    String,
    Boolean,
    Error,
    console,
  });
  context.globalThis = context;
  vm.runInContext(src, context, { filename });
  return { exports: moduleObj.exports, window: windowObj };
}

describe('Renderer Regression Fixes (Task 8 Fix Round 1)', () => {
  it('app.js always scans and merges sibling native .gguf models even when bootSubsystem returns a saved selectedModel', async () => {
    const { document } = createDomHarness();
    const activeModel = {
      name: 'alpha.gguf',
      path: 'C:\\models\\alpha.gguf',
      sizeGib: 2.5,
    };
    const siblingModel = {
      name: 'beta.gguf',
      path: 'C:\\models\\beta.gguf',
      sizeGib: 4.1,
    };
    const nativeConfig = {
      firstBootComplete: true,
      mode: 'native',
      native: {
        modelDirs: ['C:\\models'],
        selectedModel: activeModel.path,
      },
    };

    const scanCalls = [];
    const setStateCalls = [];

    const prometheusOS = {
      onSubsystemState: () => () => {},
      onSubsystemLog: () => () => {},
      onSubsystemTelemetry: () => () => {},
      onChatDelta: () => () => {},
      onChatDone: () => () => {},
      onChatError: () => () => {},
      onAppShuttingDown: () => () => {},
      init: async () => ({
        hardware: { ramGib: 32 },
        config: nativeConfig,
        subsystem: { state: 'OFF', mode: 'native' },
        sessions: [],
      }),
      bootSubsystem: async () => ({
        ok: true,
        state: { state: 'READY', mode: 'native', activeModel: { ...activeModel } },
        models: [{ ...activeModel }],
      }),
      getConfig: async () => nativeConfig,
      listSessions: async () => [],
      scanLocalModels: async (dirs) => {
        scanCalls.push(dirs);
        return {
          ok: true,
          models: [{ ...activeModel }, { ...siblingModel }],
        };
      },
      minimizeWindow: () => {},
      maximizeWindow: () => {},
      closeWindow: () => {},
      powerOffSubsystem: () => {},
    };

    const { exports } = loadRendererModuleInContext('app.js', {
      document,
      windowExtras: {
        prometheusOS,
        PrometheusBootView: {
          createBootView: () => ({
            show() {},
            hide() {},
            reset() {},
            updateSubsystemState() {},
            appendLog() {},
            showError() {},
          }),
        },
        PrometheusInstallerView: {
          createInstallerView: () => ({
            show() {},
            hide() {},
            open() {},
            appendLog() {},
          }),
        },
        PrometheusChatView: {
          createChatView: () => ({
            show() {},
            hide() {},
            toggleSidebar() {},
            setState(payload) {
              setStateCalls.push(payload);
            },
            updateSubsystemState() {},
            onChatDelta() {},
            onChatDone() {},
            onChatError() {},
          }),
        },
        PrometheusTelemetryDrawer: {
          createTelemetryDrawer: () => ({
            isOpen: () => false,
            close() {},
            toggle() {},
            appendLog() {},
            updateTelemetry() {},
            recordTokSample() {},
          }),
        },
      },
    });

    const app = exports.createApp();
    await app.start();
    // Wait past the 250ms bootTransitionTimer in startBootSequence()
    await new Promise((resolve) => setTimeout(resolve, 350));
    app.cleanup();

    assert.equal(scanCalls.length, 1, 'scanLocalModels must be called in native mode even when boot returns 1 saved model');
    assert.deepEqual(Array.from(scanCalls[0]), ['C:\\models']);
    assert.equal(setStateCalls.length, 1, 'chatView.setState must be invoked on chat workspace transition');
    assert.deepEqual(
      Array.from(setStateCalls[0].models, (m) => m.path),
      ['C:\\models\\alpha.gguf', 'C:\\models\\beta.gguf'],
      'chatView must receive active model merged and deduplicated with all sibling .gguf models'
    );
  });

  it('chatView.js guards pre-stream double-send race when !activeSession and recovers cleanly on error', async () => {
    const { document } = createDomHarness();

    let resolveCreateSession;
    let createSessionCalls = 0;
    let sendChatCalls = 0;
    let abortChatCalls = 0;

    const prometheusOS = {
      createSession: async ({ title, modelPath }) => {
        createSessionCalls += 1;
        return new Promise((resolve) => {
          resolveCreateSession = () => resolve({ id: `sess-${createSessionCalls}`, title, modelPath, messages: [] });
        });
      },
      listSessions: async () => [{ id: 'sess-1', title: 'First prompt', messages: [] }],
      sendChat: async () => {
        sendChatCalls += 1;
        return new Promise(() => {});
      },
      abortChat: () => {
        abortChatCalls += 1;
      },
    };

    const { exports } = loadRendererModuleInContext('chatView.js', {
      document,
      windowExtras: {
        prometheusOS,
        renderMarkdownSafe: (txt) => String(txt || ''),
      },
    });

    const chatView = exports.createChatView();
    chatView.setState({
      config: { mode: 'native' },
      subsystem: { state: 'READY', mode: 'native', activeModel: { name: 'm.gguf', path: '/m.gguf' } },
      models: [{ name: 'm.gguf', path: '/m.gguf' }],
      sessionsList: [],
    });

    const composerInput = document.getElementById('composerInput');
    const sendBtn = document.getElementById('composerSendBtn');
    const stopBtn = document.getElementById('composerStopBtn');
    const thread = document.getElementById('chatThread');

    composerInput.value = 'First prompt';

    // Rapid double-send before createSession resolves: click + Enter + click + stop click
    sendBtn.dispatch('click');
    assert.equal(sendBtn.disabled, true, 'sendBtn must be disabled synchronously on first send');
    assert.equal(stopBtn.classList.contains('hidden'), true, 'stopBtn must stay hidden until stream actually starts');

    composerInput.dispatch('keydown', { key: 'Enter', shiftKey: false, preventDefault() {} });
    sendBtn.dispatch('click');
    stopBtn.dispatch('click');

    assert.equal(createSessionCalls, 1, 'rapid double-send must not invoke createSession twice');
    assert.equal(abortChatCalls, 0, 'rapid double-send must not accidentally trigger abortChat before streaming starts');

    resolveCreateSession();
    await new Promise((resolve) => setTimeout(resolve, 20));

    assert.equal(createSessionCalls, 1, 'only one session should be created after resolution');
    assert.equal(sendChatCalls, 1, 'sendChat must only be called once');
    assert.equal(stopBtn.classList.contains('hidden'), false, 'stopBtn becomes visible once streaming starts');

    const userRows = thread.children.filter((n) => n.className === 'message-row user');
    const assistantRows = thread.children.filter((n) => n.className === 'message-row assistant');
    assert.equal(userRows.length, 1, 'exactly one user message bubble must be appended');
    assert.equal(assistantRows.length, 1, 'exactly one assistant streaming bubble must be appended');

    // Also verify pre-stream error recovery resets pending guard cleanly
    const freshHarness = createDomHarness();
    let freshReject;
    let freshSendCount = 0;
    const freshMod = loadRendererModuleInContext('chatView.js', {
      document: freshHarness.document,
      windowExtras: {
        prometheusOS: {
          createSession: () => new Promise((_, reject) => { freshReject = reject; }),
          listSessions: async () => [],
          sendChat: async () => { freshSendCount += 1; return { ok: true }; },
          abortChat: () => {},
        },
        renderMarkdownSafe: (txt) => String(txt || ''),
      },
    });
    const freshChat = freshMod.exports.createChatView();
    freshChat.setState({
      config: { mode: 'native' },
      subsystem: { state: 'READY', mode: 'native', activeModel: { name: 'm.gguf', path: '/m.gguf' } },
      models: [{ name: 'm.gguf', path: '/m.gguf' }],
      sessionsList: [],
    });

    const freshInput = freshHarness.document.getElementById('composerInput');
    const freshSendBtn = freshHarness.document.getElementById('composerSendBtn');
    freshInput.value = 'Retry me';
    freshSendBtn.dispatch('click');
    assert.equal(freshSendBtn.disabled, true);
    freshReject(new Error('createSession failed'));
    await new Promise((resolve) => setTimeout(resolve, 20));

    assert.equal(freshSendBtn.disabled, false, 'sendBtn must be re-enabled after createSession failure');
    assert.equal(freshSendCount, 0);
  });
});

describe('Final Fix Wave Renderer & CSS Regressions', () => {
  it('installerView disables and hides saveOnlyBtn on mode change while subsystem is active and app.js passes activeSubsystemMode (Important 3)', async () => {
    const { document } = createDomHarness();
    let savedOnlyCalls = 0;
    let rebootCalls = 0;

    const prometheusOS = {
      saveConfig: async (cfg) => cfg,
      applyPreset: async (presetName, cfg) => ({ ...cfg, preset: presetName, mode: presetName === 'extreme_lab' ? 'vm' : cfg.mode }),
    };

    const { exports } = loadRendererModuleInContext('installerView.js', {
      document,
      windowExtras: { prometheusOS },
    });

    const view = exports.createInstallerView({
      onSavedOnly: () => { savedOnlyCalls += 1; },
      onCompleteAndReboot: () => { rebootCalls += 1; },
    });

    const baseCfg = {
      firstBootComplete: true,
      mode: 'vm',
      preset: 'adaptive',
      vm: { wslDistro: 'Ubuntu-22.04', wslDir: '/root/prometheus', ramMb: 8192, vcpus: 6 },
      native: { ramBudgetGib: 12, threads: 6, gpuLayers: 0, apiPort: 8080 },
      attach: { serverUrl: 'http://127.0.0.1:8080' },
    };

    view.open({
      hardware: { ram_gib: 24, cpu: { physical_cores: 6, logical_cpus: 12, isa_flags: ['avx2'] } },
      config: baseCfg,
      context: 'reconfigure',
      currentSubsystemState: 'READY',
      activeSubsystemMode: 'vm',
    });

    const saveOnlyBtn = document.getElementById('installerSaveOnlyBtn');
    const primaryBtn = document.getElementById('installerPrimaryBtn');
    const modeTabNative = document.getElementById('modeTabNative');
    const modeTabVm = document.getElementById('modeTabVm');

    // Same mode -> Guardar Cambios allowed
    assert.equal(saveOnlyBtn.classList.contains('hidden'), false);
    assert.equal(saveOnlyBtn.disabled, false);

    // Switch to native while VM is active -> Guardar Cambios must be hidden and disabled
    modeTabNative.dispatch('click');
    assert.equal(saveOnlyBtn.classList.contains('hidden'), true);
    assert.equal(saveOnlyBtn.disabled, true);
    assert.match(primaryBtn.textContent, /Guardar y Reiniciar/i);

    // Clicking saveOnlyBtn even programmatically must not bypass into onSavedOnly
    saveOnlyBtn.dispatch('click');
    await new Promise((resolve) => setTimeout(resolve, 10));
    assert.equal(savedOnlyCalls, 0);

    // Switching back to active mode re-enables Guardar Cambios
    modeTabVm.dispatch('click');
    assert.equal(saveOnlyBtn.classList.contains('hidden'), false);
    assert.equal(saveOnlyBtn.disabled, false);

    // Verify app.js passes activeSubsystemMode into installerView.open
    const { document: appDoc } = createDomHarness();
    const openCalls = [];
    const appMod = loadRendererModuleInContext('app.js', {
      document: appDoc,
      windowExtras: {
        prometheusOS: {
          onSubsystemState: () => () => {},
          onSubsystemLog: () => () => {},
          onSubsystemTelemetry: () => () => {},
          onChatDelta: () => () => {},
          onChatDone: () => () => {},
          onChatError: () => () => {},
          onAppShuttingDown: () => () => {},
          init: async () => ({
            hardware: { ram_gib: 24 },
            config: { ...baseCfg, firstBootComplete: true },
            subsystem: { state: 'READY', mode: 'native' },
            sessions: [],
          }),
          bootSubsystem: async () => ({ ok: true, state: { state: 'READY', mode: 'native' }, models: [] }),
          getConfig: async () => ({ ...baseCfg, mode: 'native' }),
          listSessions: async () => [],
          scanLocalModels: async () => ({ ok: true, models: [] }),
          minimizeWindow: () => {},
          maximizeWindow: () => {},
          closeWindow: () => {},
          powerOffSubsystem: () => {},
        },
        PrometheusBootView: {
          createBootView: () => ({
            show() {}, hide() {}, reset() {}, updateSubsystemState() {}, appendLog() {}, showError() {},
          }),
        },
        PrometheusInstallerView: {
          createInstallerView: () => ({
            show() {},
            hide() {},
            open(payload) { openCalls.push(payload); },
            appendLog() {},
          }),
        },
        PrometheusChatView: {
          createChatView: (cbs) => {
            appDoc._onOpenBios = cbs.onOpenBios;
            return {
              show() {}, hide() {}, toggleSidebar() {}, setState() {}, updateSubsystemState() {},
              onChatDelta() {}, onChatDone() {}, onChatError() {},
            };
          },
        },
        PrometheusTelemetryDrawer: {
          createTelemetryDrawer: () => ({
            isOpen: () => false, close() {}, toggle() {}, appendLog() {}, updateTelemetry() {}, recordTokSample() {},
          }),
        },
      },
    });
    const app = appMod.exports.createApp();
    await app.start();
    await new Promise((resolve) => setTimeout(resolve, 300));
    appDoc._onOpenBios();
    app.cleanup();

    assert.equal(openCalls.length, 1);
    assert.equal(openCalls[0].activeSubsystemMode, 'native');
  });

  it('styles.css preserves sidebar action buttons on long session titles and prevents boot-screen top clipping (Important 5)', () => {
    const styles = fs.readFileSync(path.join(RENDERER_DIR, 'styles.css'), 'utf8');

    const sessionTitleMatch = styles.match(/\.session-item-title\s*\{([^}]*)\}/);
    assert.ok(sessionTitleMatch, 'missing .session-item-title rule');
    assert.match(sessionTitleMatch[1], /flex\s*:\s*1/);
    assert.match(sessionTitleMatch[1], /min-width\s*:\s*0/);
    assert.match(sessionTitleMatch[1], /text-align\s*:\s*left/);

    const sessionActionsMatch = styles.match(/\.session-item\s+\.composer-controls-right\s*\{([^}]*)\}/);
    assert.ok(sessionActionsMatch, 'missing .session-item .composer-controls-right rule');
    assert.match(sessionActionsMatch[1], /flex-shrink\s*:\s*0/);
    assert.match(sessionActionsMatch[1], /flex-wrap\s*:\s*nowrap/);

    const bootScreenMatch = styles.match(/\.boot-screen\s*\{([^}]*)\}/);
    assert.ok(bootScreenMatch, 'missing .boot-screen rule');
    assert.equal(/align-items\s*:\s*center/.test(bootScreenMatch[1]), false, '.boot-screen must not use align-items: center');
    assert.equal(/justify-content\s*:\s*center/.test(bootScreenMatch[1]), false, '.boot-screen must not use justify-content: center');
    assert.match(bootScreenMatch[1], /flex-direction\s*:\s*column/);
    assert.match(bootScreenMatch[1], /overflow-y\s*:\s*auto/);

    const biosCardMatch = styles.match(/\.bios-card\s*\{([^}]*)\}/);
    assert.ok(biosCardMatch, 'missing .bios-card rule');
    assert.match(biosCardMatch[1], /margin\s*:\s*auto/);
  });

  it('installerView resets lastInspection, prereq badges, and install skip state when vmDistro or vmWslDir changes (Important 6)', async () => {
    const { document } = createDomHarness();
    let installVmOsCalls = 0;

    const prometheusOS = {
      inspectVm: async (vmCfg) => ({
        wslOk: true,
        kvmOk: true,
        qemuOk: true,
        diskExists: true,
        wslDir: vmCfg.wslDir,
        missingPrereqs: [],
      }),
      installVmOs: async () => {
        installVmOsCalls += 1;
        return { ok: true, usedExisting: false };
      },
      saveConfig: async (cfg) => cfg,
    };

    const { exports } = loadRendererModuleInContext('installerView.js', {
      document,
      windowExtras: { prometheusOS },
    });

    const view = exports.createInstallerView({
      onCompleteAndBoot: () => {},
    });

    view.open({
      hardware: { ram_gib: 24, cpu: { physical_cores: 6, logical_cpus: 12, isa_flags: ['avx2'] } },
      config: {
        firstBootComplete: false,
        mode: 'vm',
        preset: 'adaptive',
        vm: { wslDistro: 'Ubuntu-22.04', wslDir: '/root/prometheus', ramMb: 8192, vcpus: 6 },
        native: {},
        attach: {},
      },
      context: 'oobe',
    });

    const inspectBtn = document.getElementById('vmInspectBtn');
    const distroInput = document.getElementById('vmDistroInput');
    const wslDirInput = document.getElementById('vmWslDirInput');
    const badgeWsl = document.getElementById('badgeWsl');
    const badgeKvm = document.getElementById('badgeKvm');
    const badgeQemu = document.getElementById('badgeQemu');
    const badgeDisk = document.getElementById('badgeDisk');
    const summary = document.getElementById('vmInspectSummary');
    const reinstallBtn = document.getElementById('installerReinstallVmBtn');
    const primaryBtn = document.getElementById('installerPrimaryBtn');

    // Run inspection -> sets diskExists=true and shows reinstallBtn
    inspectBtn.dispatch('click');
    await new Promise((resolve) => setTimeout(resolve, 10));
    assert.equal(badgeDisk.textContent, 'prometheus-disk.qcow2: Detectado');
    assert.equal(reinstallBtn.classList.contains('hidden'), false);
    assert.match(primaryBtn.textContent, /Usar instalación existente/i);

    // Edit wslDir -> must reset inspection state and badges back to "Sin verificar"
    wslDirInput.value = '/root/prometheus-alt';
    wslDirInput.dispatch('input');
    assert.equal(badgeWsl.textContent, 'WSL2: Sin verificar');
    assert.equal(badgeKvm.textContent, '/dev/kvm: Sin verificar');
    assert.equal(badgeQemu.textContent, 'QEMU: Sin verificar');
    assert.equal(badgeDisk.textContent, 'prometheus-disk.qcow2: Sin verificar');
    assert.match(summary.textContent, /Verificar Entorno VM/i);
    assert.equal(reinstallBtn.classList.contains('hidden'), true);
    assert.equal(primaryBtn.textContent, 'Instalar y Arrancar Prometheus OS');

    // Inspect again, then edit wslDistro -> must also reset and require installVmOs on primary click
    inspectBtn.dispatch('click');
    await new Promise((resolve) => setTimeout(resolve, 10));
    assert.equal(badgeDisk.textContent, 'prometheus-disk.qcow2: Detectado');

    distroInput.value = 'Ubuntu-24.04';
    distroInput.dispatch('input');
    assert.equal(badgeWsl.textContent, 'WSL2: Sin verificar');
    assert.equal(badgeDisk.textContent, 'prometheus-disk.qcow2: Sin verificar');

    primaryBtn.dispatch('click');
    await new Promise((resolve) => setTimeout(resolve, 10));
    assert.equal(installVmOsCalls, 1, 'stale lastInspection must not skip installVmOs after changing distro');
  });
});
