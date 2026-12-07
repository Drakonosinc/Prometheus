'use strict';

const { describe, it, beforeEach, afterEach } = require('node:test');
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { EventEmitter } = require('node:events');
const fs = require('node:fs');
const Module = require('node:module');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');

const DESKTOP_DIR = path.resolve(__dirname, '..');
const MAIN_PATH = path.join(DESKTOP_DIR, 'main.js');
const PRELOAD_PATH = path.join(DESKTOP_DIR, 'preload.js');
const CHANNELS_PATH = path.join(DESKTOP_DIR, 'src', 'ipcChannels.js');

const REQUIRED_INVOKE_CHANNELS = [
  'app:init',
  'hw:probe',
  'config:get',
  'config:save',
  'config:applyPreset',
  'models:scanLocal',
  'vm:inspect',
  'vm:install',
  'subsystem:boot',
  'subsystem:switchModel',
  'subsystem:reboot',
  'subsystem:powerOff',
  'sessions:list',
  'sessions:create',
  'sessions:get',
  'sessions:rename',
  'sessions:delete',
  'chat:send',
  'chat:abort',
  'dialog:pickDirectory',
  'dialog:pickFile',
  'telemetry:setEnabled',
  'window:minimize',
  'window:maximize',
  'window:close',
];

const REQUIRED_EVENT_CHANNELS = [
  'subsystem:state',
  'subsystem:log',
  'subsystem:telemetry',
  'chat:delta',
  'chat:done',
  'chat:error',
  'app:shuttingDown',
];

function makeTempDir() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'prometheus-ipc-test-'));
}

function loadPreloadWithMockElectron() {
  const exposed = {};
  const invokeCalls = [];
  const ipcEmitter = new EventEmitter();

  const mockIpcRenderer = {
    invoke: async (channel, ...args) => {
      invokeCalls.push({ channel, args });
      return { mocked: true, channel, args };
    },
    on: (channel, listener) => {
      ipcEmitter.on(channel, listener);
    },
    removeListener: (channel, listener) => {
      ipcEmitter.removeListener(channel, listener);
    },
  };

  const mockContextBridge = {
    exposeInMainWorld: (key, api) => {
      exposed[key] = api;
    },
  };

  const mockElectron = {
    contextBridge: mockContextBridge,
    ipcRenderer: mockIpcRenderer,
  };

  const originalLoad = Module._load;
  delete require.cache[PRELOAD_PATH];
  Module._load = function patchedLoad(request, parent, isMain) {
    if (request === 'electron') {
      return mockElectron;
    }
    return originalLoad.call(this, request, parent, isMain);
  };

  try {
    require(PRELOAD_PATH);
  } finally {
    Module._load = originalLoad;
    delete require.cache[PRELOAD_PATH];
  }

  return {
    exposed,
    invokeCalls,
    ipcEmitter,
  };
}

function createMockElectronHarness({ singleInstanceLock = true } = {}) {
  const app = new EventEmitter();
  app.requestSingleInstanceLock = () => singleInstanceLock;
  app.getPath = (name) => {
    if (name === 'userData') {
      return app._userDataDir;
    }
    return os.tmpdir();
  };
  app._userDataDir = os.tmpdir();
  app.quitCalls = 0;
  app.exitCalls = [];
  app.quit = () => {
    app.quitCalls += 1;
    const ev = {
      defaultPrevented: false,
      preventDefault() {
        this.defaultPrevented = true;
      },
    };
    app.emit('before-quit', ev);
    return !ev.defaultPrevented;
  };
  app.exit = (code = 0) => {
    app.exitCalls.push(code);
  };

  const createdWindows = [];
  class MockBrowserWindow extends EventEmitter {
    constructor(options) {
      super();
      this.options = options;
      this.loadedFiles = [];
      this.sentEvents = [];
      this._destroyed = false;
      this._minimized = false;
      this._maximized = false;
      this.focusCalls = 0;
      this.restoreCalls = 0;
      this.minimizeCalls = 0;
      this.windowOpenHandler = null;

      this.webContents = new EventEmitter();
      this.webContents.isDestroyed = () => this._destroyed;
      this.webContents.send = (channel, payload) => {
        this.sentEvents.push({ channel, payload });
      };
      this.webContents.setWindowOpenHandler = (fn) => {
        this.windowOpenHandler = fn;
      };

      createdWindows.push(this);
    }

    isDestroyed() {
      return this._destroyed;
    }

    isMinimized() {
      return this._minimized;
    }

    isMaximized() {
      return this._maximized;
    }

    minimize() {
      this._minimized = true;
      this.minimizeCalls += 1;
    }

    maximize() {
      this._maximized = true;
    }

    unmaximize() {
      this._maximized = false;
    }

    restore() {
      this._minimized = false;
      this.restoreCalls += 1;
    }

    focus() {
      this.focusCalls += 1;
    }

    loadFile(filePath) {
      this.loadedFiles.push(filePath);
      return Promise.resolve();
    }

    close() {
      const ev = {
        defaultPrevented: false,
        preventDefault() {
          this.defaultPrevented = true;
        },
      };
      this.emit('close', ev);
      if (!ev.defaultPrevented) {
        this._destroyed = true;
        this.emit('closed');
        app.emit('window-all-closed');
      }
    }

    destroy() {
      this._destroyed = true;
      this.emit('closed');
    }
  }

  const handlers = new Map();
  const ipcMain = {
    handle: (channel, fn) => {
      handlers.set(channel, fn);
    },
    removeHandler: (channel) => {
      handlers.delete(channel);
    },
  };

  const openExternalCalls = [];
  const shell = {
    openExternal: async (url) => {
      openExternalCalls.push(url);
    },
  };

  const dialog = {
    nextResult: { canceled: false, filePaths: ['C:\\Models\\demo.gguf'] },
    calls: [],
    showOpenDialog: async (win, opts) => {
      dialog.calls.push({ win, opts });
      return dialog.nextResult;
    },
  };

  return {
    electron: {
      app,
      BrowserWindow: MockBrowserWindow,
      ipcMain,
      shell,
      dialog,
    },
    app,
    createdWindows,
    handlers,
    openExternalCalls,
    dialog,
  };
}

function startSseServer(handler) {
  return new Promise((resolve, reject) => {
    const server = http.createServer(handler);
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({
        server,
        url: `http://127.0.0.1:${addr.port}`,
      });
    });
  });
}

describe('IPC Channels, Strict Preload & Electron Main Contract', () => {
  let tmpDir;
  const activeControllers = [];
  const activeServers = [];

  beforeEach(() => {
    tmpDir = makeTempDir();
  });

  afterEach(async () => {
    while (activeControllers.length > 0) {
      const ctrl = activeControllers.pop();
      ctrl.stopTelemetrySampler?.();
      ctrl.abortActiveChat?.();
    }
    while (activeServers.length > 0) {
      const srv = activeServers.pop();
      srv.closeAllConnections?.();
      await new Promise((resolve) => srv.close(resolve));
    }
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('exports frozen IPC_CHANNELS with all required invoke and event channels and zero duplicates', () => {
    const { IPC_CHANNELS } = require(CHANNELS_PATH);

    assert.ok(Object.isFrozen(IPC_CHANNELS));
    assert.ok(Object.isFrozen(IPC_CHANNELS.INVOKE));
    assert.ok(Object.isFrozen(IPC_CHANNELS.EVENTS));

    const invokeValues = Object.values(IPC_CHANNELS.INVOKE);
    const eventValues = Object.values(IPC_CHANNELS.EVENTS);

    for (const channel of REQUIRED_INVOKE_CHANNELS) {
      assert.ok(invokeValues.includes(channel), `Missing invoke channel: ${channel}`);
    }
    for (const channel of REQUIRED_EVENT_CHANNELS) {
      assert.ok(eventValues.includes(channel), `Missing event channel: ${channel}`);
    }

    const allValues = [...invokeValues, ...eventValues];
    assert.equal(
      new Set(allValues).size,
      allValues.length,
      'IPC_CHANNELS must not contain duplicate channel strings'
    );
  });

  it('preload.js exposes strict window.prometheusOS API without raw ipcRenderer, fs, or child_process', async () => {
    const { IPC_CHANNELS } = require(CHANNELS_PATH);
    const { exposed, invokeCalls, ipcEmitter } = loadPreloadWithMockElectron();

    assert.deepEqual(Object.keys(exposed), ['prometheusOS']);
    const api = exposed.prometheusOS;
    assert.ok(api && typeof api === 'object');
    assert.ok(Object.isFrozen(api));

    for (const forbidden of ['ipcRenderer', 'fs', 'child_process', 'require', 'process', 'invoke', 'send', 'on', 'once', 'removeListener']) {
      assert.equal(Object.prototype.hasOwnProperty.call(api, forbidden), false, `Forbidden property exposed: ${forbidden}`);
    }

    const invokeMethodInvocations = [
      ['init', [], IPC_CHANNELS.INVOKE.APP_INIT],
      ['probeHardware', [], IPC_CHANNELS.INVOKE.HW_PROBE],
      ['getConfig', [], IPC_CHANNELS.INVOKE.CONFIG_GET],
      ['saveConfig', [{ mode: 'vm' }], IPC_CHANNELS.INVOKE.CONFIG_SAVE],
      ['applyPreset', ['extreme_lab'], IPC_CHANNELS.INVOKE.CONFIG_APPLY_PRESET],
      ['scanLocalModels', [['C:\\models']], IPC_CHANNELS.INVOKE.MODELS_SCAN_LOCAL],
      ['inspectVm', [{ wslDistro: 'Ubuntu-22.04' }], IPC_CHANNELS.INVOKE.VM_INSPECT],
      ['installVmOs', [{ wslDistro: 'Ubuntu-22.04' }, { forceReinstall: false }], IPC_CHANNELS.INVOKE.VM_INSTALL],
      ['bootSubsystem', [{ mode: 'native' }], IPC_CHANNELS.INVOKE.SUBSYSTEM_BOOT],
      ['switchModel', ['/models/a.gguf', '/models/draft.gguf'], IPC_CHANNELS.INVOKE.SUBSYSTEM_SWITCH_MODEL],
      ['rebootSubsystem', [], IPC_CHANNELS.INVOKE.SUBSYSTEM_REBOOT],
      ['powerOffSubsystem', [], IPC_CHANNELS.INVOKE.SUBSYSTEM_POWER_OFF],
      ['listSessions', [], IPC_CHANNELS.INVOKE.SESSIONS_LIST],
      ['createSession', [{ title: 'Test' }], IPC_CHANNELS.INVOKE.SESSIONS_CREATE],
      ['getSession', ['sess-1'], IPC_CHANNELS.INVOKE.SESSIONS_GET],
      ['renameSession', ['sess-1', 'Renamed'], IPC_CHANNELS.INVOKE.SESSIONS_RENAME],
      ['deleteSession', ['sess-1'], IPC_CHANNELS.INVOKE.SESSIONS_DELETE],
      ['sendChat', [{ sessionId: 'sess-1', content: 'hi' }], IPC_CHANNELS.INVOKE.CHAT_SEND],
      ['abortChat', [], IPC_CHANNELS.INVOKE.CHAT_ABORT],
      ['pickDirectory', [], IPC_CHANNELS.INVOKE.DIALOG_PICK_DIRECTORY],
      ['pickFile', [{ filters: [] }], IPC_CHANNELS.INVOKE.DIALOG_PICK_FILE],
      ['setTelemetryEnabled', [true], IPC_CHANNELS.INVOKE.TELEMETRY_SET_ENABLED],
      ['minimizeWindow', [], IPC_CHANNELS.INVOKE.WINDOW_MINIMIZE],
      ['maximizeWindow', [], IPC_CHANNELS.INVOKE.WINDOW_MAXIMIZE],
      ['closeWindow', [], IPC_CHANNELS.INVOKE.WINDOW_CLOSE],
    ];

    const invokedChannels = new Set();
    for (const [methodName, args, expectedChannel] of invokeMethodInvocations) {
      assert.equal(typeof api[methodName], 'function', `Missing preload method: ${methodName}`);
      await api[methodName](...args);
      invokedChannels.add(invokeCalls[invokeCalls.length - 1].channel);
      assert.equal(invokeCalls[invokeCalls.length - 1].channel, expectedChannel);
    }

    for (const channel of Object.values(IPC_CHANNELS.INVOKE)) {
      assert.ok(invokedChannels.has(channel), `Preload failed to map invoke channel: ${channel}`);
    }

    const eventMethodMappings = [
      ['onSubsystemState', IPC_CHANNELS.EVENTS.SUBSYSTEM_STATE],
      ['onSubsystemLog', IPC_CHANNELS.EVENTS.SUBSYSTEM_LOG],
      ['onSubsystemTelemetry', IPC_CHANNELS.EVENTS.SUBSYSTEM_TELEMETRY],
      ['onChatDelta', IPC_CHANNELS.EVENTS.CHAT_DELTA],
      ['onChatDone', IPC_CHANNELS.EVENTS.CHAT_DONE],
      ['onChatError', IPC_CHANNELS.EVENTS.CHAT_ERROR],
      ['onAppShuttingDown', IPC_CHANNELS.EVENTS.APP_SHUTTING_DOWN],
    ];

    const subscribedChannels = new Set();
    for (const [methodName, expectedChannel] of eventMethodMappings) {
      assert.equal(typeof api[methodName], 'function', `Missing preload listener: ${methodName}`);
      const received = [];
      const unsubscribe = api[methodName]((payload) => received.push(payload));
      assert.equal(typeof unsubscribe, 'function');
      subscribedChannels.add(expectedChannel);

      ipcEmitter.emit(expectedChannel, { sender: 'internal' }, { ok: true, channel: expectedChannel });
      assert.equal(received.length, 1);
      assert.deepEqual(received[0], { ok: true, channel: expectedChannel });

      unsubscribe();
      unsubscribe(); // Idempotent unsubscribe
      ipcEmitter.emit(expectedChannel, { sender: 'internal' }, { ok: false });
      assert.equal(received.length, 1);
      assert.equal(ipcEmitter.listenerCount(expectedChannel), 0);
    }

    for (const channel of Object.values(IPC_CHANNELS.EVENTS)) {
      assert.ok(subscribedChannels.has(channel), `Preload failed to map event channel: ${channel}`);
    }
  });

  it('main.js passes node --check and enforces BrowserWindow security, single-instance lock, and navigation restrictions', () => {
    execFileSync(process.execPath, ['--check', MAIN_PATH], { stdio: 'pipe' });

    const mainSource = fs.readFileSync(MAIN_PATH, 'utf8');
    assert.match(mainSource, /contextIsolation\s*:\s*true/);
    assert.match(mainSource, /nodeIntegration\s*:\s*false/);
    assert.match(mainSource, /frame\s*:\s*false/);
    assert.match(mainSource, /requestSingleInstanceLock/);
    assert.match(mainSource, /before-quit/);

    const { bootstrapElectronApp } = require(MAIN_PATH);
    const { IPC_CHANNELS } = require(CHANNELS_PATH);

    // 1. Single-instance lock failure -> immediate app.quit without opening a window
    const deniedHarness = createMockElectronHarness({ singleInstanceLock: false });
    const deniedResult = bootstrapElectronApp({
      electron: deniedHarness.electron,
      storageDir: path.join(tmpDir, 'denied'),
    });
    assert.equal(deniedResult, null);
    assert.equal(deniedHarness.app.quitCalls, 1);
    assert.equal(deniedHarness.createdWindows.length, 0);

    // 2. Single-instance lock granted -> frameless hardened BrowserWindow + all IPC handlers
    const harness = createMockElectronHarness({ singleInstanceLock: true });
    harness.app._userDataDir = tmpDir;

    const boot = bootstrapElectronApp({
      electron: harness.electron,
      storageDir: path.join(tmpDir, 'prometheus-os'),
      probeHardwareFn: async () => ({
        cpu: { physical_cores: 6, logical_cpus: 12, isa_flags: ['avx2'] },
        ram_gib: 24,
        gpus: [],
        wsl: { available: true, distros: ['Ubuntu-22.04'] },
        recommended_threads: 6,
      }),
    });
    activeControllers.push(boot.controller);

    assert.equal(harness.createdWindows.length, 1);
    const win = harness.createdWindows[0];
    assert.equal(win.options.width, 1360);
    assert.equal(win.options.height, 860);
    assert.equal(win.options.minWidth, 960);
    assert.equal(win.options.minHeight, 620);
    assert.equal(win.options.frame, false);
    assert.equal(win.options.backgroundColor, '#0a0d14');
    assert.equal(win.options.webPreferences.contextIsolation, true);
    assert.equal(win.options.webPreferences.nodeIntegration, false);
    assert.equal(path.basename(win.options.webPreferences.preload), 'preload.js');
    assert.match(win.loadedFiles[0], /renderer[\\/]index\.html$/);

    for (const channel of Object.values(IPC_CHANNELS.INVOKE)) {
      assert.ok(harness.handlers.has(channel), `Missing ipcMain handler for ${channel}`);
    }

    // Window open handler denies child windows and opens ONLY http(s) URLs externally
    assert.deepEqual(win.windowOpenHandler({ url: 'https://example.com/docs' }), { action: 'deny' });
    assert.deepEqual(harness.openExternalCalls, ['https://example.com/docs']);
    assert.deepEqual(win.windowOpenHandler({ url: 'file:///etc/passwd' }), { action: 'deny' });
    assert.deepEqual(win.windowOpenHandler({ url: 'javascript:alert(1)' }), { action: 'deny' });
    assert.deepEqual(harness.openExternalCalls, ['https://example.com/docs']);

    // Navigation away from local index.html is prevented
    const navEvent = { defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } };
    win.webContents.emit('will-navigate', navEvent, 'https://evil.example.com/');
    assert.equal(navEvent.defaultPrevented, true);

    // Second-instance focuses and restores minimized window
    win._minimized = true;
    harness.app.emit('second-instance');
    assert.equal(win.restoreCalls, 1);
    assert.equal(win.focusCalls, 1);
  });

  it('before-quit and window:close perform Zero-Leakage teardown once, abort chat, stop telemetry, and emit app:shuttingDown', async () => {
    const { bootstrapElectronApp } = require(MAIN_PATH);
    const { IPC_CHANNELS } = require(CHANNELS_PATH);

    const harness = createMockElectronHarness({ singleInstanceLock: true });
    let shutdownCalls = 0;
    let resolveShutdown;
    const shutdownGate = new Promise((resolve) => {
      resolveShutdown = resolve;
    });

    const fakeSubsystem = {
      getState: () => ({ state: 'READY', mode: 'vm', serverUrl: 'http://127.0.0.1:8080', activeModel: null, regime: null }),
      shutdown: async () => {
        shutdownCalls += 1;
        await shutdownGate;
      },
    };

    const boot = bootstrapElectronApp({
      electron: harness.electron,
      storageDir: path.join(tmpDir, 'shutdown-test'),
      subsystemManager: fakeSubsystem,
    });
    activeControllers.push(boot.controller);

    const win = harness.createdWindows[0];
    // Enable telemetry sampler so we verify it is cleared on quit
    await harness.handlers.get(IPC_CHANNELS.INVOKE.TELEMETRY_SET_ENABLED)({}, true);
    assert.equal(boot.controller.isTelemetryEnabled(), true);

    // Fire before-quit -> must preventDefault, emit app:shuttingDown, stop telemetry, and run shutdown once
    const quitEvent = { defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } };
    harness.app.emit('before-quit', quitEvent);
    assert.equal(quitEvent.defaultPrevented, true);
    assert.equal(boot.controller.isTelemetryEnabled(), false);

    // Firing window:close concurrently must NOT invoke a second shutdown
    await harness.handlers.get(IPC_CHANNELS.INVOKE.WINDOW_CLOSE)({});
    assert.equal(shutdownCalls, 1);
    assert.ok(
      win.sentEvents.some((e) => e.channel === IPC_CHANNELS.EVENTS.APP_SHUTTING_DOWN),
      'Expected app:shuttingDown event to be pushed to renderer'
    );

    resolveShutdown();
    await new Promise((resolve) => setImmediate(resolve));
    await new Promise((resolve) => setImmediate(resolve));

    assert.equal(shutdownCalls, 1);
    assert.ok(harness.app.quitCalls >= 1);
    assert.equal(win.isDestroyed(), true);
  });

  it('app:init, config:applyPreset, chat:send/abort, and telemetry sampler honor real store/metric contracts without waking WSL2', async () => {
    const { createAppController } = require(MAIN_PATH);
    const { IPC_CHANNELS } = require(CHANNELS_PATH);
    const { ConfigStore } = require('../src/configStore');
    const { SessionStore } = require('../src/sessionStore');

    let inspectCalls = 0;
    const pushedEvents = [];

    const { server, url } = await startSseServer((req, res) => {
      if (req.url === '/v1/chat/completions') {
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        res.write('data: {"choices":[{"delta":{"reasoning_content":"think "}}]}\n\n');
        res.write('data: {"choices":[{"delta":{"content":"Hola"}}]}\n\n');
        res.write('data: {"choices":[{"delta":{"content":" mundo"}}],"timings":{"predicted_n":12,"predicted_ms":1000,"predicted_per_second":12.0,"prompt_per_second":48.5}}\n\n');
        res.write('data: [DONE]\n\n');
        res.end();
        return;
      }
      res.writeHead(404);
      res.end();
    });
    activeServers.push(server);

    const storeDir = path.join(tmpDir, 'ctrl-test');
    const configStore = new ConfigStore(storeDir);
    const sessionStore = new SessionStore(storeDir);

    const fakeSubsystem = {
      getState: () => ({
        state: 'READY',
        mode: 'vm',
        serverUrl: url,
        activeModel: { name: 'test-model.gguf', path: '/models/test-model.gguf', sizeBytes: 1024 },
        regime: { regime: 'rama_a_in_ram', badge: 'Rama A · In-RAM', recommendedEnv: { LLAMA_GDN_REPLAY_CPU: '1' } },
      }),
      inspectVmInstallation: async () => {
        inspectCalls += 1;
        return { wslOk: true, kvmOk: true, qemuOk: true, diskExists: false, missingPrereqs: [] };
      },
      shutdown: async () => {},
    };

    const controller = createAppController({
      storageDir: storeDir,
      configStore,
      sessionStore,
      subsystemManager: fakeSubsystem,
      probeHardwareFn: async () => ({
        cpu: { physical_cores: 6, logical_cpus: 12, isa_flags: ['avx2'] },
        ram_gib: 24,
        gpus: [],
        wsl: { available: true, distros: ['Ubuntu-22.04'] },
        recommended_threads: 6,
      }),
      telemetryIntervalMs: 30,
      onEvent: (channel, payload) => {
        pushedEvents.push({ channel, payload });
      },
    });
    activeControllers.push(controller);

    // 1. app:init does NOT invoke inspectVmInstallation (Zero-Leakage)
    const initRes = await controller.initApp();
    assert.equal(inspectCalls, 0);
    assert.equal(initRes.configExists, false);
    assert.equal(initRes.hardware.ram_gib, 24);
    assert.equal(initRes.config.vm.ramMb, 12288);
    assert.ok(initRes.presets.extreme_lab);

    // 2. config:applyPreset + config:save update and persist preset config
    const labCfg = await controller.applyConfigPreset('extreme_lab', initRes.config);
    assert.equal(labCfg.preset, 'extreme_lab');
    assert.equal(labCfg.mode, 'vm');
    assert.equal(labCfg.vm.ramMb, 8192);
    assert.equal(labCfg.vm.vcpus, 6);
    assert.equal(labCfg.vm.throttleEnabled, true);
    assert.equal(labCfg.vm.bpsTotal, 167772160);
    assert.equal(labCfg.vm.iopsTotal, 150);
    assert.equal(labCfg.vm.enableHugepages, true);

    const saved = await controller.saveConfig(labCfg);
    assert.equal(configStore.exists(), true);
    assert.equal(saved.vm.ramMb, 8192);

    // 3. Telemetry before inference has null lastTokPerSec (never synthetic)
    await controller.setTelemetryEnabled(true);
    await new Promise((resolve) => setTimeout(resolve, 65));
    await controller.setTelemetryEnabled(false);

    const preChatTelemetry = pushedEvents.filter((e) => e.channel === IPC_CHANNELS.EVENTS.SUBSYSTEM_TELEMETRY);
    assert.ok(preChatTelemetry.length >= 2);
    assert.equal(preChatTelemetry[0].payload.lastTokPerSec, null);
    assert.ok(preChatTelemetry[0].payload.host.totalRamBytes > 0);
    assert.deepEqual(preChatTelemetry[0].payload.flags, { LLAMA_GDN_REPLAY_CPU: '1' });

    // 4. chat:send streams deltas, persists user + assistant messages & real metrics, updates telemetry tok/s
    const session = controller.createSession({ title: 'Contract Chat' });
    const chatRes = await controller.sendChat({
      sessionId: session.id,
      content: 'Hola!',
    });
    assert.equal(chatRes.ok, true);
    assert.equal(chatRes.aborted, false);
    assert.equal(chatRes.message.role, 'assistant');
    assert.equal(chatRes.message.content, 'Hola mundo');
    assert.equal(chatRes.message.reasoning, 'think ');
    assert.equal(chatRes.metrics.tokPerSec, 12);

    const persisted = sessionStore.get(session.id);
    assert.equal(persisted.messages.length, 2);
    assert.equal(persisted.messages[0].role, 'user');
    assert.equal(persisted.messages[0].content, 'Hola!');
    assert.equal(persisted.messages[1].role, 'assistant');
    assert.equal(persisted.messages[1].metrics.tokPerSec, 12);

    const deltas = pushedEvents.filter((e) => e.channel === IPC_CHANNELS.EVENTS.CHAT_DELTA);
    const dones = pushedEvents.filter((e) => e.channel === IPC_CHANNELS.EVENTS.CHAT_DONE);
    assert.equal(deltas.length, 3);
    assert.equal(dones.length, 1);
    assert.equal(dones[0].payload.metrics.tokPerSec, 12);

    // Telemetry snapshot after real inference reports real lastTokPerSec = 12
    const postChatSnap = controller.getTelemetrySnapshot();
    assert.equal(postChatSnap.lastTokPerSec, 12);
  });

  it('guards concurrent chat:send, supports chat:abort mid-stream, and emits chat:error on HTTP 503', async () => {
    const { createAppController } = require(MAIN_PATH);
    const { IPC_CHANNELS } = require(CHANNELS_PATH);
    const { ConfigStore } = require('../src/configStore');
    const { SessionStore } = require('../src/sessionStore');

    let serverMode = 'slow_stream';
    const pushedEvents = [];

    const { server, url } = await startSseServer((req, res) => {
      if (req.url !== '/v1/chat/completions') {
        res.writeHead(404);
        res.end();
        return;
      }
      if (serverMode === 'error_503') {
        res.writeHead(503, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: { message: 'Loading model' } }));
        return;
      }
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      res.write('data: {"choices":[{"delta":{"content":"Partial"}}]}\n\n');
    });
    activeServers.push(server);

    const storeDir = path.join(tmpDir, 'abort-test');
    const controller = createAppController({
      storageDir: storeDir,
      configStore: new ConfigStore(storeDir),
      sessionStore: new SessionStore(storeDir),
      subsystemManager: {
        getState: () => ({ state: 'READY', mode: 'native', serverUrl: url, activeModel: null, regime: null }),
        shutdown: async () => {},
      },
      onEvent: (channel, payload) => pushedEvents.push({ channel, payload }),
    });
    activeControllers.push(controller);

    const session = controller.createSession({ title: 'Abortable' });
    const streamPromise = controller.sendChat({ sessionId: session.id, content: 'Stream slowly' });

    // Wait for first delta before testing concurrency guard + abort
    await new Promise((resolve) => {
      const check = () => {
        if (pushedEvents.some((e) => e.channel === IPC_CHANNELS.EVENTS.CHAT_DELTA)) {
          resolve();
          return;
        }
        setTimeout(check, 10);
      };
      check();
    });

    const concurrentRes = await controller.sendChat({ sessionId: session.id, content: 'Second' });
    assert.equal(concurrentRes.ok, false);
    assert.equal(concurrentRes.error.code, 'stream_in_progress');

    const abortRes = controller.abortChat();
    assert.equal(abortRes.ok, true);
    assert.equal(abortRes.aborted, true);

    const finished = await streamPromise;
    assert.equal(finished.aborted, true);
    assert.equal(finished.message.content, 'Partial');

    // Now test HTTP 503 error path
    serverMode = 'error_503';
    const errRes = await controller.sendChat({ sessionId: session.id, content: 'Trigger 503' });
    assert.equal(errRes.ok, false);
    assert.equal(errRes.statusCode, 503);
    assert.ok(
      pushedEvents.some((e) => e.channel === IPC_CHANNELS.EVENTS.CHAT_ERROR && e.payload.statusCode === 503)
    );
  });

  it('wires subsystem boot/switchModel/powerOff, session CRUD, dialogs, and frameless window controls over IPC', async () => {
    const { bootstrapElectronApp } = require(MAIN_PATH);
    const { IPC_CHANNELS } = require(CHANNELS_PATH);
    const { ConfigStore, createDefaultConfig } = require('../src/configStore');

    const harness = createMockElectronHarness({ singleInstanceLock: true });
    const storeDir = path.join(tmpDir, 'ipc-wiring');
    const configStore = new ConfigStore(storeDir);
    const initialCfg = createDefaultConfig({ ram_gib: 16, cpu: { physical_cores: 4, logical_cpus: 8 } });
    initialCfg.preset = 'adaptive';
    initialCfg.vm.ramMb = 6144;
    configStore.save(initialCfg);

    const calls = [];
    const fakeSubsystem = {
      getState: () => ({
        state: 'READY',
        mode: 'vm',
        serverUrl: 'http://127.0.0.1:8080',
        activeModel: { name: 'a.gguf', path: '/opt/models/a.gguf', sizeBytes: 1024 },
        regime: null,
      }),
      boot: async (cfg) => {
        calls.push(['boot', cfg.vm.ramMb]);
        return {
          ok: true,
          serverUrl: 'http://127.0.0.1:8080',
          models: [{ name: 'a.gguf', path: '/opt/models/a.gguf', sizeBytes: 1024, sizeGib: 0 }],
        };
      },
      switchModel: async (_cfg, modelPath, draftPath) => {
        calls.push(['switchModel', modelPath, draftPath]);
        return { ok: true };
      },
      shutdown: async (opts) => {
        calls.push(['shutdown', opts]);
      },
    };

    const boot = bootstrapElectronApp({
      electron: harness.electron,
      storageDir: storeDir,
      configStore,
      subsystemManager: fakeSubsystem,
    });
    activeControllers.push(boot.controller);

    // saveConfig preserves custom ramMb + adaptive preset without resetting ramMb
    const savedCustomRam = await harness.handlers.get(IPC_CHANNELS.INVOKE.CONFIG_SAVE)({}, initialCfg);
    assert.equal(savedCustomRam.preset, 'adaptive');
    assert.equal(savedCustomRam.vm.ramMb, 6144);

    // subsystem:boot caches discovered VM models into config.json
    const bootRes = await harness.handlers.get(IPC_CHANNELS.INVOKE.SUBSYSTEM_BOOT)({}, initialCfg);
    assert.equal(bootRes.ok, true);
    assert.equal(configStore.load({}).config.vm.cachedModels.length, 1);

    // subsystem:switchModel updates selectedModel
    const switchRes = await harness.handlers.get(IPC_CHANNELS.INVOKE.SUBSYSTEM_SWITCH_MODEL)(
      {},
      '/opt/models/b.gguf',
      '/opt/models/draft.gguf'
    );
    assert.equal(switchRes.ok, true);
    assert.equal(configStore.load({}).config.vm.selectedModel, '/opt/models/b.gguf');
    assert.equal(configStore.load({}).config.vm.draftModel, '/opt/models/draft.gguf');

    // sessions CRUD
    const created = await harness.handlers.get(IPC_CHANNELS.INVOKE.SESSIONS_CREATE)({}, { title: 'S1' });
    assert.equal((await harness.handlers.get(IPC_CHANNELS.INVOKE.SESSIONS_LIST)({})).length, 1);
    const renamed = await harness.handlers.get(IPC_CHANNELS.INVOKE.SESSIONS_RENAME)({}, created.id, 'S1-Renamed');
    assert.equal(renamed.title, 'S1-Renamed');
    assert.equal((await harness.handlers.get(IPC_CHANNELS.INVOKE.SESSIONS_GET)({}, created.id)).title, 'S1-Renamed');
    assert.equal(await harness.handlers.get(IPC_CHANNELS.INVOKE.SESSIONS_DELETE)({}, created.id), true);

    // dialogs & window controls
    harness.dialog.nextResult = { canceled: false, filePaths: ['C:\\GGUF'] };
    assert.deepEqual(
      await harness.handlers.get(IPC_CHANNELS.INVOKE.DIALOG_PICK_DIRECTORY)({}),
      { canceled: false, path: 'C:\\GGUF' }
    );
    harness.dialog.nextResult = { canceled: true, filePaths: [] };
    assert.deepEqual(
      await harness.handlers.get(IPC_CHANNELS.INVOKE.DIALOG_PICK_FILE)({}),
      { canceled: true, path: null }
    );

    const win = harness.createdWindows[0];
    await harness.handlers.get(IPC_CHANNELS.INVOKE.WINDOW_MINIMIZE)({});
    assert.equal(win.minimizeCalls, 1);
    const max1 = await harness.handlers.get(IPC_CHANNELS.INVOKE.WINDOW_MAXIMIZE)({});
    assert.equal(max1.maximized, true);
    const max2 = await harness.handlers.get(IPC_CHANNELS.INVOKE.WINDOW_MAXIMIZE)({});
    assert.equal(max2.maximized, false);

    // subsystem:powerOff keeps app open while tearing down subsystem
    const powerRes = await harness.handlers.get(IPC_CHANNELS.INVOKE.SUBSYSTEM_POWER_OFF)({});
    assert.equal(powerRes.ok, true);
    assert.deepEqual(calls[calls.length - 1], ['shutdown', { keepApp: true }]);
  });

  it('applyConfigPreset previews preset without mutating in-memory currentConfig, telemetry, or switchModel (Important 2)', async () => {
    const { createAppController } = require(MAIN_PATH);
    const { ConfigStore, createDefaultConfig } = require('../src/configStore');
    const { SessionStore } = require('../src/sessionStore');

    const storeDir = path.join(tmpDir, 'preset-preview-test');
    const configStore = new ConfigStore(storeDir);
    const savedCfg = createDefaultConfig({ ram_gib: 24, cpu: { physical_cores: 6, logical_cpus: 12 } });
    savedCfg.mode = 'native';
    savedCfg.preset = 'adaptive';
    savedCfg.native.ramBudgetGib = 18;
    configStore.save(savedCfg);

    const switchConfigs = [];
    const fakeSubsystem = {
      getState: () => ({
        state: 'READY',
        mode: 'native',
        serverUrl: 'http://127.0.0.1:8080',
        activeModel: { name: 'a.gguf', path: 'C:\\models\\a.gguf', sizeBytes: 1024 },
        regime: null,
      }),
      switchModel: async (cfg, modelPath) => {
        switchConfigs.push({ cfg: JSON.parse(JSON.stringify(cfg)), modelPath });
        return { ok: true };
      },
      shutdown: async () => {},
    };

    const controller = createAppController({
      storageDir: storeDir,
      configStore,
      sessionStore: new SessionStore(storeDir),
      subsystemManager: fakeSubsystem,
      probeHardwareFn: async () => ({
        cpu: { physical_cores: 6, logical_cpus: 12, isa_flags: ['avx2'] },
        ram_gib: 24,
        gpus: [],
        wsl: { available: true, distros: ['Ubuntu-22.04'] },
        recommended_threads: 6,
      }),
    });
    activeControllers.push(controller);

    await controller.initApp();

    // Preview extreme_lab without saving
    const preview = controller.applyConfigPreset('extreme_lab');
    assert.equal(preview.preset, 'extreme_lab');
    assert.equal(preview.mode, 'vm');
    assert.equal(preview.vm.ramMb, 8192);

    // Telemetry and switchModel BEFORE any getConfig() reload must still use the persisted native config
    assert.equal(controller.getTelemetrySnapshot().allocatedRamGib, 18);

    const swRes = await controller.switchModel('C:\\models\\b.gguf');
    assert.equal(swRes.ok, true);
    assert.equal(switchConfigs.length, 1);
    assert.equal(switchConfigs[0].cfg.mode, 'native');
    assert.equal(switchConfigs[0].cfg.preset, 'adaptive');
    assert.equal(swRes.config.mode, 'native');
    assert.equal(controller.getConfig().mode, 'native');
  });

  it('guards inspectVm, installVmOs, bootSubsystem, switchModel, and rebootSubsystem during shutdownApp without invoking subsystemManager (Critical 1)', async () => {
    const { createAppController } = require(MAIN_PATH);
    const { ConfigStore } = require('../src/configStore');
    const { SessionStore } = require('../src/sessionStore');

    let unexpectedSubsystemCalls = 0;
    let releaseShutdown;
    const shutdownGate = new Promise((resolve) => {
      releaseShutdown = resolve;
    });

    const spySubsystem = {
      getState: () => ({ state: 'READY', mode: 'vm', serverUrl: 'http://127.0.0.1:8080', activeModel: null, regime: null }),
      inspectVmInstallation: async () => {
        unexpectedSubsystemCalls += 1;
        return { wslOk: true, kvmOk: true, qemuOk: true, diskExists: true, missingPrereqs: [] };
      },
      installVmOs: async () => {
        unexpectedSubsystemCalls += 1;
        return { ok: true };
      },
      boot: async () => {
        unexpectedSubsystemCalls += 1;
        return { ok: true };
      },
      switchModel: async () => {
        unexpectedSubsystemCalls += 1;
        return { ok: true };
      },
      reboot: async () => {
        unexpectedSubsystemCalls += 1;
        return { ok: true };
      },
      shutdown: async () => {
        await shutdownGate;
      },
    };

    const storeDir = path.join(tmpDir, 'shutdown-guard-test');
    const controller = createAppController({
      storageDir: storeDir,
      configStore: new ConfigStore(storeDir),
      sessionStore: new SessionStore(storeDir),
      subsystemManager: spySubsystem,
    });
    activeControllers.push(controller);

    const shutdownPromise = controller.shutdownApp();

    const inspectRes = await controller.inspectVm({ wslDistro: 'Ubuntu-22.04' });
    assert.equal(inspectRes.aborted, true);
    assert.equal(inspectRes.wslOk, false);
    assert.deepEqual(inspectRes.missingPrereqs, ['shutting_down']);

    for (const call of [
      controller.installVmOs({ wslDistro: 'Ubuntu-22.04' }),
      controller.bootSubsystem({ mode: 'vm' }),
      controller.switchModel('/models/x.gguf'),
      controller.rebootSubsystem({ mode: 'vm' }),
    ]) {
      const res = await call;
      assert.equal(res.ok, false);
      assert.equal(res.aborted, true);
      assert.equal(res.error?.code, 'shutting_down');
    }

    assert.equal(unexpectedSubsystemCalls, 0);
    releaseShutdown();
    await shutdownPromise;
  });

  it('auto-starts Electron main when launched via package.json entry even though require.main is null', () => {
    const mainExports = require('../main');
    assert.equal(typeof mainExports.shouldAutoStartElectron, 'function');

    // Electron 33 loads package.json "main" with require.main === null, process.type === 'browser'
    assert.equal(
      mainExports.shouldAutoStartElectron({
        electronMod: { app: { whenReady: () => Promise.resolve() } },
        proc: { type: 'browser', versions: { electron: '33.4.11' } },
        isMainModule: false,
      }),
      true
    );

    // Plain Node test runner must NOT auto-start
    assert.equal(
      mainExports.shouldAutoStartElectron({
        electronMod: 'C:\\path\\to\\electron.exe',
        proc: { type: undefined, versions: { node: '24.12.0' } },
        isMainModule: false,
      }),
      false
    );

    // Electron renderer process must NOT auto-start main
    assert.equal(
      mainExports.shouldAutoStartElectron({
        electronMod: { app: undefined },
        proc: { type: 'renderer', versions: { electron: '33.4.11' } },
        isMainModule: false,
      }),
      false
    );
  });
});
