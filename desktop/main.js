'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { pathToFileURL } = require('node:url');

let electronModule = null;
try {
  electronModule = require('electron');
} catch {
  electronModule = null;
}

const {
  PRESETS,
  applyPreset,
  ConfigStore,
  deepClone,
  isPlainObject,
} = require('./src/configStore');
const { SessionStore } = require('./src/sessionStore');
const { probeHostHardware } = require('./src/hardwareProbe');
const { scanLocalModels } = require('./src/modelScanner');
const { SubsystemManager } = require('./src/subsystemManager');
const { ChatBridge } = require('./src/chatBridge');
const { IPC_CHANNELS } = require('./src/ipcChannels');

const { INVOKE, EVENTS } = IPC_CHANNELS;

const GIB = 1024 ** 3;
const TELEMETRY_INTERVAL_MS = 1500;

function round2(value) {
  const rounded = Math.round(value * 100) / 100;
  return Object.is(rounded, -0) ? 0 : rounded;
}

function readCpuTotals(cpusFn = os.cpus) {
  const cpus = (typeof cpusFn === 'function' ? cpusFn() : []) || [];
  let idle = 0;
  let total = 0;
  for (const cpu of cpus) {
    const times = cpu && cpu.times ? cpu.times : {};
    const user = Number(times.user) || 0;
    const nice = Number(times.nice) || 0;
    const sys = Number(times.sys) || 0;
    const irq = Number(times.irq) || 0;
    const cpuIdle = Number(times.idle) || 0;
    idle += cpuIdle;
    total += user + nice + sys + irq + cpuIdle;
  }
  return { idle, total };
}

function computeCpuLoadPct(prev, curr) {
  if (!prev || !curr) {
    return null;
  }
  const totalDelta = curr.total - prev.total;
  const idleDelta = curr.idle - prev.idle;
  if (!Number.isFinite(totalDelta) || totalDelta <= 0) {
    return null;
  }
  const activeRatio = (totalDelta - idleDelta) / totalDelta;
  return Math.max(0, Math.min(100, Math.round(activeRatio * 1000) / 10));
}

function resolveAllocatedRamGib(config, subsystemState) {
  const mode = subsystemState?.mode || config?.mode || null;
  if (mode === 'vm') {
    const ramMb = Number(config?.vm?.ramMb);
    return Number.isFinite(ramMb) && ramMb > 0 ? round2(ramMb / 1024) : null;
  }
  if (mode === 'native') {
    const budget = Number(config?.native?.ramBudgetGib);
    return Number.isFinite(budget) && budget > 0 ? round2(budget) : null;
  }
  return null;
}

function isAllowedExternalUrl(rawUrl) {
  try {
    const parsed = new URL(String(rawUrl || ''));
    return parsed.protocol === 'https:' || parsed.protocol === 'http:';
  } catch {
    return false;
  }
}

function isAllowedLocalNavigation(targetUrl, indexFileUrl) {
  if (typeof targetUrl !== 'string' || !indexFileUrl) {
    return false;
  }
  return targetUrl === indexFileUrl || targetUrl.startsWith(`${indexFileUrl}#`);
}

/**
 * Create the headless main-process controller coordinating stores, hardware probes,
 * subsystem lifecycle, model-agnostic SSE chat streaming, live telemetry, and teardown.
 */
function createAppController(options = {}) {
  const opts = options || {};
  const repoRoot = opts.repoRoot || path.resolve(__dirname, '..');
  const storageDir = opts.storageDir || path.join(os.tmpdir(), 'prometheus-os');
  const osMod = opts.osMod || os;
  const telemetryIntervalMs = Number.isFinite(opts.telemetryIntervalMs)
    ? opts.telemetryIntervalMs
    : TELEMETRY_INTERVAL_MS;

  const configStore = opts.configStore || new ConfigStore(storageDir);
  const sessionStore = opts.sessionStore || new SessionStore(storageDir);
  const probeHardwareFn = opts.probeHardwareFn || probeHostHardware;
  const scanLocalModelsFn = opts.scanLocalModelsFn || scanLocalModels;
  const chatBridge = opts.chatBridge || new ChatBridge();
  const onEvent = typeof opts.onEvent === 'function' ? opts.onEvent : () => {};
  const onQuitApp = typeof opts.onQuitApp === 'function' ? opts.onQuitApp : null;

  let lastHardware = null;
  let currentConfig = null;
  let activeChat = null;
  let lastTokPerSec = null;
  let lastMetrics = null;
  let telemetryTimer = null;
  let prevCpuTotals = readCpuTotals(osMod.cpus);
  let shutdownPromise = null;
  let isShuttingDown = false;

  const emitEvent = (channel, payload) => {
    onEvent(channel, payload);
  };

  function getTelemetrySnapshot(extra = {}) {
    const subState = subsystemManager.getState();
    const currCpu = readCpuTotals(osMod.cpus);
    const cpuLoadPct = computeCpuLoadPct(prevCpuTotals, currCpu);
    prevCpuTotals = currCpu;

    const totalRamBytes = Number(osMod.totalmem?.()) || 0;
    const freeRamBytes = Number(osMod.freemem?.()) || 0;
    const usedRamBytes = Math.max(0, totalRamBytes - freeRamBytes);
    const ramUsagePct = totalRamBytes > 0
      ? Math.round((usedRamBytes / totalRamBytes) * 1000) / 10
      : 0;

    return {
      ts: new Date().toISOString(),
      state: subState.state,
      mode: subState.mode,
      activeModel: subState.activeModel,
      serverUrl: subState.serverUrl,
      regime: subState.regime,
      flags: subState.regime?.recommendedEnv || extra.flags || {},
      allocatedRamGib: extra.allocatedRamGib ?? resolveAllocatedRamGib(currentConfig, subState),
      lastTokPerSec,
      lastMetrics: lastMetrics ? { ...lastMetrics } : null,
      host: {
        totalRamBytes,
        freeRamBytes,
        usedRamBytes,
        totalRamGib: round2(totalRamBytes / GIB),
        usedRamGib: round2(usedRamBytes / GIB),
        ramUsagePct,
        cpuLoadPct,
      },
      ...extra,
    };
  }

  const subsystemManager = opts.subsystemManager || new SubsystemManager({
    repoRoot,
    onState: (state) => emitEvent(EVENTS.SUBSYSTEM_STATE, state),
    onLog: (entry) => emitEvent(EVENTS.SUBSYSTEM_LOG, entry),
    onTelemetry: (extra) => emitEvent(EVENTS.SUBSYSTEM_TELEMETRY, getTelemetrySnapshot(extra)),
  });

  function ensureConfig() {
    if (!currentConfig) {
      currentConfig = configStore.load(lastHardware || {}).config;
    }
    return currentConfig;
  }

  function normalizeConfig(incomingConfig) {
    const savedPreset = incomingConfig?.preset;
    const merged = applyPreset(incomingConfig, 'custom', lastHardware || {});
    if (savedPreset && Object.prototype.hasOwnProperty.call(PRESETS, savedPreset)) {
      merged.preset = savedPreset;
    }
    return merged;
  }

  function persistVmCachedModelsIfSaved(models) {
    if (!Array.isArray(models) || !currentConfig || currentConfig.mode !== 'vm') {
      return;
    }
    currentConfig.vm.cachedModels = deepClone(models);
    if (configStore.exists()) {
      configStore.save(currentConfig);
    }
  }

  function abortActiveChat() {
    if (!activeChat) {
      return { aborted: false, sessionId: null };
    }
    const sessionId = activeChat.sessionId;
    activeChat.abortController.abort();
    return { aborted: true, sessionId };
  }

  function stopTelemetrySampler() {
    if (telemetryTimer) {
      clearInterval(telemetryTimer);
      telemetryTimer = null;
    }
  }

  function startTelemetrySampler() {
    if (telemetryTimer) {
      return;
    }
    prevCpuTotals = readCpuTotals(osMod.cpus);
    emitEvent(EVENTS.SUBSYSTEM_TELEMETRY, getTelemetrySnapshot());
    telemetryTimer = setInterval(() => {
      emitEvent(EVENTS.SUBSYSTEM_TELEMETRY, getTelemetrySnapshot());
    }, telemetryIntervalMs);
    if (typeof telemetryTimer.unref === 'function') {
      telemetryTimer.unref();
    }
  }

  async function initApp() {
    lastHardware = await probeHardwareFn({ repoRoot });
    const configExists = configStore.exists();
    const loaded = configStore.load(lastHardware);
    currentConfig = loaded.config;
    const sessionsLoaded = sessionStore.load();

    return {
      hardware: lastHardware,
      config: deepClone(currentConfig),
      configExists,
      recoveredFromCorrupt: Boolean(loaded.recoveredFromCorrupt),
      backupPath: loaded.backupPath || null,
      sessionsRecovered: Boolean(sessionsLoaded.recoveredFromCorrupt),
      presets: PRESETS,
      subsystem: subsystemManager.getState(),
      sessions: sessionsLoaded.sessions,
    };
  }

  async function probeHardware() {
    lastHardware = await probeHardwareFn({ repoRoot });
    return lastHardware;
  }

  function getConfig() {
    const loaded = configStore.load(lastHardware || {});
    currentConfig = loaded.config;
    return deepClone(currentConfig);
  }

  function saveConfig(incomingConfig) {
    if (!isPlainObject(incomingConfig)) {
      throw new Error('Configuration must be a plain object');
    }
    const normalized = normalizeConfig(incomingConfig);
    configStore.save(normalized);
    currentConfig = normalized;
    return deepClone(currentConfig);
  }

  function shuttingDownResponse() {
    return {
      ok: false,
      aborted: true,
      error: { code: 'shutting_down', message: 'Prometheus OS se está apagando.' },
    };
  }

  function applyConfigPreset(presetNameOrOpts, maybeConfig) {
    let presetName = presetNameOrOpts;
    let baseInput = maybeConfig;
    if (isPlainObject(presetNameOrOpts)) {
      presetName = presetNameOrOpts.presetName || presetNameOrOpts.preset;
      baseInput = presetNameOrOpts.config ?? maybeConfig;
    }
    const base = isPlainObject(baseInput) ? baseInput : ensureConfig();
    const next = applyPreset(base, presetName, lastHardware || {});
    return deepClone(next);
  }

  async function scanLocalModelsHandler(dirs) {
    const targetDirs = dirs !== undefined ? dirs : (ensureConfig().native?.modelDirs || []);
    return scanLocalModelsFn(targetDirs);
  }

  async function inspectVm(vmCfg) {
    if (isShuttingDown || shutdownPromise) {
      return {
        wslOk: false,
        kvmOk: false,
        qemuOk: false,
        diskExists: false,
        missingPrereqs: ['shutting_down'],
        aborted: true,
      };
    }
    const cfg = isPlainObject(vmCfg) ? vmCfg : ensureConfig().vm;
    return subsystemManager.inspectVmInstallation(cfg);
  }

  async function installVmOs(vmCfg, optsArg) {
    if (isShuttingDown || shutdownPromise) {
      return shuttingDownResponse();
    }
    const cfg = isPlainObject(vmCfg) ? vmCfg : ensureConfig().vm;
    return subsystemManager.installVmOs(cfg, optsArg || {});
  }

  async function bootSubsystem(cfg) {
    if (isShuttingDown || shutdownPromise) {
      return shuttingDownResponse();
    }
    const targetConfig = isPlainObject(cfg) ? normalizeConfig(cfg) : ensureConfig();
    currentConfig = targetConfig;
    const res = await subsystemManager.boot(targetConfig);
    if (res && res.ok && targetConfig.mode === 'vm' && Array.isArray(res.models)) {
      persistVmCachedModelsIfSaved(res.models);
    }
    return {
      ...res,
      state: subsystemManager.getState(),
    };
  }

  async function switchModel(modelPathOrOpts, maybeDraftPath) {
    if (isShuttingDown || shutdownPromise) {
      return shuttingDownResponse();
    }
    let modelPath = modelPathOrOpts;
    let draftPath = maybeDraftPath;
    if (isPlainObject(modelPathOrOpts)) {
      modelPath = modelPathOrOpts.modelPath;
      draftPath = modelPathOrOpts.draftPath;
    }
    abortActiveChat();
    const targetConfig = ensureConfig();
    const res = await subsystemManager.switchModel(targetConfig, modelPath, draftPath);
    if (res && res.ok) {
      const mode = targetConfig.mode === 'native' ? 'native' : 'vm';
      targetConfig[mode].selectedModel = modelPath;
      if (draftPath !== undefined) {
        targetConfig[mode].draftModel = draftPath;
      }
      if (configStore.exists()) {
        configStore.save(targetConfig);
      }
    }
    return {
      ...res,
      state: subsystemManager.getState(),
      config: deepClone(targetConfig),
    };
  }

  async function rebootSubsystem(cfg) {
    if (isShuttingDown || shutdownPromise) {
      return shuttingDownResponse();
    }
    abortActiveChat();
    const targetConfig = isPlainObject(cfg) ? normalizeConfig(cfg) : ensureConfig();
    currentConfig = targetConfig;
    const res = await subsystemManager.reboot(targetConfig);
    if (res && res.ok && targetConfig.mode === 'vm' && Array.isArray(res.models)) {
      persistVmCachedModelsIfSaved(res.models);
    }
    return {
      ...res,
      state: subsystemManager.getState(),
    };
  }

  async function powerOffSubsystem(powerOpts = {}) {
    if (powerOpts && powerOpts.quit) {
      return shutdownApp();
    }
    stopTelemetrySampler();
    abortActiveChat();
    await subsystemManager.shutdown({ keepApp: true });
    return {
      ok: true,
      state: subsystemManager.getState(),
    };
  }

  function listSessions() {
    return sessionStore.list();
  }

  function createSession(createOpts) {
    if (typeof createOpts === 'string') {
      return sessionStore.create(createOpts, '');
    }
    const title = createOpts?.title;
    const modelPath = createOpts?.modelPath || '';
    return sessionStore.create(title, modelPath);
  }

  function getSession(id) {
    return sessionStore.get(id);
  }

  function renameSession(idOrOpts, maybeTitle) {
    if (isPlainObject(idOrOpts)) {
      return sessionStore.rename(idOrOpts.id, idOrOpts.title);
    }
    return sessionStore.rename(idOrOpts, maybeTitle);
  }

  function deleteSession(id) {
    return sessionStore.remove(id);
  }

  async function sendChat(payload = {}) {
    if (isShuttingDown || shutdownPromise) {
      return {
        ok: false,
        aborted: true,
        error: { code: 'shutting_down', message: 'Application is shutting down.' },
      };
    }

    if (activeChat) {
      return {
        ok: false,
        aborted: false,
        error: { code: 'stream_in_progress', message: 'A chat completion is already streaming.' },
      };
    }

    const userContent = typeof payload?.content === 'string'
      ? payload.content
      : (typeof payload?.prompt === 'string' ? payload.prompt : '');

    if (!userContent.trim()) {
      const error = { code: 'invalid_request', message: 'Message content cannot be empty.', statusCode: null };
      emitEvent(EVENTS.CHAT_ERROR, {
        sessionId: payload?.sessionId || null,
        error,
        message: error.message,
        statusCode: null,
      });
      return { ok: false, aborted: false, error, message: error.message, statusCode: null };
    }

    const subState = subsystemManager.getState();
    const serverUrl = payload?.serverUrl || subState.serverUrl;
    if (!serverUrl) {
      const error = {
        code: 'subsystem_not_ready',
        message: 'Prometheus OS inference server is not running.',
        statusCode: null,
      };
      emitEvent(EVENTS.CHAT_ERROR, {
        sessionId: payload?.sessionId || null,
        error,
        message: error.message,
        statusCode: null,
      });
      return { ok: false, aborted: false, error, message: error.message, statusCode: null };
    }

    const modelPath = subState.activeModel?.path || payload?.model || '';
    let session = payload?.sessionId ? sessionStore.get(payload.sessionId) : null;
    if (payload?.sessionId && !session) {
      const error = {
        code: 'session_not_found',
        message: `Session not found: ${payload.sessionId}`,
        statusCode: null,
      };
      emitEvent(EVENTS.CHAT_ERROR, {
        sessionId: payload.sessionId,
        error,
        message: error.message,
        statusCode: null,
      });
      return { ok: false, aborted: false, error, message: error.message, statusCode: null };
    }

    if (!session) {
      session = sessionStore.create(userContent.trim().slice(0, 48), modelPath);
    }

    const abortController = new AbortController();
    activeChat = { sessionId: session.id, abortController };

    try {
      const sessionAfterUser = sessionStore.appendMessage(session.id, {
        role: 'user',
        content: userContent,
        modelPath,
      });

      const messages = [];
      const cfg = ensureConfig();
      const effectiveSystemPrompt = typeof payload?.systemPrompt === 'string' && payload.systemPrompt.trim()
        ? payload.systemPrompt.trim()
        : (typeof cfg?.systemPrompt === 'string' && cfg.systemPrompt.trim()
            ? cfg.systemPrompt.trim()
            : '');

      if (effectiveSystemPrompt) {
        messages.push({ role: 'system', content: effectiveSystemPrompt });
      }
      for (const msg of sessionAfterUser.messages) {
        if (msg.role === 'user' || msg.role === 'assistant' || msg.role === 'system') {
          messages.push({ role: msg.role, content: msg.content });
        }
      }

      const result = await chatBridge.streamCompletion({
        serverUrl,
        messages,
        model: payload?.model || subState.activeModel?.name || undefined,
        temperature: payload?.temperature,
        maxTokens: payload?.maxTokens,
        signal: abortController.signal,
        onDelta: ({ content, reasoning, totalContent, totalReasoning }) => {
          emitEvent(EVENTS.CHAT_DELTA, {
            sessionId: session.id,
            content,
            reasoning,
            totalContent,
            totalReasoning,
          });
        },
      });

      if (typeof result.metrics?.tokPerSec === 'number' && Number.isFinite(result.metrics.tokPerSec)) {
        lastTokPerSec = result.metrics.tokPerSec;
        lastMetrics = result.metrics;
      }

      if (result.ok || result.aborted) {
        let updatedSession = sessionStore.get(session.id);
        let savedMessage = null;
        if (result.ok || result.content.length > 0 || result.reasoning.length > 0) {
          updatedSession = sessionStore.appendMessage(session.id, {
            role: 'assistant',
            content: result.content,
            reasoning: result.reasoning,
            metrics: result.metrics,
            modelPath,
          });
          savedMessage = updatedSession.messages[updatedSession.messages.length - 1] || null;
        }

        const donePayload = {
          sessionId: session.id,
          message: savedMessage,
          content: result.content,
          reasoning: result.reasoning,
          metrics: result.metrics,
          aborted: Boolean(result.aborted),
          session: updatedSession,
        };
        emitEvent(EVENTS.CHAT_DONE, donePayload);
        return {
          ok: Boolean(result.ok),
          ...donePayload,
        };
      }

      const errPayload = {
        sessionId: session.id,
        error: result.error,
        message: result.message || result.error?.message || 'Inference failed',
        statusCode: result.statusCode ?? null,
      };
      emitEvent(EVENTS.CHAT_ERROR, errPayload);
      return {
        ok: false,
        aborted: false,
        ...errPayload,
        session: sessionStore.get(session.id),
      };
    } finally {
      if (activeChat && activeChat.abortController === abortController) {
        activeChat = null;
      }
    }
  }

  function abortChat() {
    const res = abortActiveChat();
    return {
      ok: true,
      aborted: res.aborted,
      sessionId: res.sessionId,
    };
  }

  function setTelemetryEnabled(enabled) {
    if (Boolean(enabled) && !isShuttingDown) {
      startTelemetrySampler();
    } else {
      stopTelemetrySampler();
    }
    return { enabled: Boolean(telemetryTimer) };
  }

  function shutdownApp() {
    if (shutdownPromise) {
      return shutdownPromise;
    }
    isShuttingDown = true;
    shutdownPromise = (async () => {
      try {
        stopTelemetrySampler();
        abortActiveChat();
        emitEvent(EVENTS.APP_SHUTTING_DOWN, {
          ts: new Date().toISOString(),
          state: subsystemManager.getState(),
        });
        await subsystemManager.shutdown();
      } catch {
        // Complete quit cleanly even if best-effort teardown logs warnings
      } finally {
        if (onQuitApp) {
          onQuitApp();
        }
      }
    })();
    return shutdownPromise;
  }

  return {
    initApp,
    probeHardware,
    getConfig,
    saveConfig,
    applyConfigPreset,
    scanLocalModels: scanLocalModelsHandler,
    inspectVm,
    installVmOs,
    bootSubsystem,
    switchModel,
    rebootSubsystem,
    powerOffSubsystem,
    listSessions,
    createSession,
    getSession,
    renameSession,
    deleteSession,
    sendChat,
    abortChat,
    setTelemetryEnabled,
    startTelemetrySampler,
    stopTelemetrySampler,
    isTelemetryEnabled: () => Boolean(telemetryTimer),
    getTelemetrySnapshot,
    abortActiveChat,
    shutdownApp,
    subsystemManager,
    configStore,
    sessionStore,
  };
}

function registerIpcHandlers({ ipcMain, controller, dialog, getMainWindow, requestAppQuit }) {
  const handle = (channel, fn) => {
    ipcMain.handle(channel, fn);
  };

  handle(INVOKE.APP_INIT, () => controller.initApp());
  handle(INVOKE.HW_PROBE, () => controller.probeHardware());
  handle(INVOKE.CONFIG_GET, () => controller.getConfig());
  handle(INVOKE.CONFIG_SAVE, (_ev, config) => controller.saveConfig(config));
  handle(INVOKE.CONFIG_APPLY_PRESET, (_ev, presetName, config) =>
    controller.applyConfigPreset(presetName, config)
  );
  handle(INVOKE.MODELS_SCAN_LOCAL, (_ev, dirs) => controller.scanLocalModels(dirs));
  handle(INVOKE.VM_INSPECT, (_ev, vmCfg) => controller.inspectVm(vmCfg));
  handle(INVOKE.VM_INSTALL, (_ev, vmCfg, opts) => controller.installVmOs(vmCfg, opts));
  handle(INVOKE.SUBSYSTEM_BOOT, (_ev, cfg) => controller.bootSubsystem(cfg));
  handle(INVOKE.SUBSYSTEM_SWITCH_MODEL, (_ev, modelPath, draftPath) =>
    controller.switchModel(modelPath, draftPath)
  );
  handle(INVOKE.SUBSYSTEM_REBOOT, (_ev, cfg) => controller.rebootSubsystem(cfg));
  handle(INVOKE.SUBSYSTEM_POWER_OFF, (_ev, opts) => controller.powerOffSubsystem(opts));
  handle(INVOKE.SESSIONS_LIST, () => controller.listSessions());
  handle(INVOKE.SESSIONS_CREATE, (_ev, opts) => controller.createSession(opts));
  handle(INVOKE.SESSIONS_GET, (_ev, id) => controller.getSession(id));
  handle(INVOKE.SESSIONS_RENAME, (_ev, id, title) => controller.renameSession(id, title));
  handle(INVOKE.SESSIONS_DELETE, (_ev, id) => controller.deleteSession(id));
  handle(INVOKE.CHAT_SEND, (_ev, payload) => controller.sendChat(payload));
  handle(INVOKE.CHAT_ABORT, () => controller.abortChat());

  handle(INVOKE.DIALOG_PICK_DIRECTORY, async (_ev, opts = {}) => {
    if (!dialog || typeof dialog.showOpenDialog !== 'function') {
      return { canceled: true, path: null };
    }
    const win = getMainWindow();
    const res = await dialog.showOpenDialog(win || undefined, {
      title: opts?.title || 'Select Directory',
      defaultPath: opts?.defaultPath,
      properties: ['openDirectory'],
    });
    return {
      canceled: Boolean(res?.canceled),
      path: !res?.canceled && Array.isArray(res?.filePaths) && res.filePaths[0]
        ? res.filePaths[0]
        : null,
    };
  });

  handle(INVOKE.DIALOG_PICK_FILE, async (_ev, opts = {}) => {
    if (!dialog || typeof dialog.showOpenDialog !== 'function') {
      return { canceled: true, path: null };
    }
    const win = getMainWindow();
    const res = await dialog.showOpenDialog(win || undefined, {
      title: opts?.title || 'Select File',
      defaultPath: opts?.defaultPath,
      filters: Array.isArray(opts?.filters) ? opts.filters : undefined,
      properties: ['openFile'],
    });
    return {
      canceled: Boolean(res?.canceled),
      path: !res?.canceled && Array.isArray(res?.filePaths) && res.filePaths[0]
        ? res.filePaths[0]
        : null,
    };
  });

  handle(INVOKE.TELEMETRY_SET_ENABLED, (_ev, enabled) => controller.setTelemetryEnabled(enabled));

  handle(INVOKE.WINDOW_MINIMIZE, () => {
    const win = getMainWindow();
    if (win && !win.isDestroyed()) {
      win.minimize();
    }
    return { ok: true };
  });

  handle(INVOKE.WINDOW_MAXIMIZE, () => {
    const win = getMainWindow();
    if (win && !win.isDestroyed()) {
      if (win.isMaximized()) {
        win.unmaximize();
      } else {
        win.maximize();
      }
      return { ok: true, maximized: Boolean(win.isMaximized()) };
    }
    return { ok: false, maximized: false };
  });

  handle(INVOKE.WINDOW_CLOSE, () => {
    const win = getMainWindow();
    if (win && !win.isDestroyed()) {
      win.close();
      return { ok: true };
    }
    return requestAppQuit().then(() => ({ ok: true }));
  });
}

function resolveWindowIconPath() {
  const candidates = process.platform === 'win32'
    ? [path.join(__dirname, 'assets', 'icon.ico'), path.join(__dirname, 'assets', 'icon.png')]
    : [path.join(__dirname, 'assets', 'icon.png'), path.join(__dirname, 'assets', 'icon.ico')];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return undefined;
}

function createMainWindow({ BrowserWindow, shell, rendererHtmlPath = path.join(__dirname, 'renderer', 'index.html') }) {
  const indexFileUrl = pathToFileURL(rendererHtmlPath).href;
  const iconPath = resolveWindowIconPath();
  const win = new BrowserWindow({
    title: 'Prometheus OS',
    width: 1360,
    height: 860,
    minWidth: 960,
    minHeight: 620,
    frame: false,
    backgroundColor: '#0a0d14',
    ...(iconPath ? { icon: iconPath } : {}),
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  if (win.webContents) {
    if (typeof win.webContents.setWindowOpenHandler === 'function') {
      win.webContents.setWindowOpenHandler(({ url }) => {
        if (isAllowedExternalUrl(url) && shell && typeof shell.openExternal === 'function') {
          Promise.resolve(shell.openExternal(url)).catch(() => {});
        }
        return { action: 'deny' };
      });
    }

    if (typeof win.webContents.on === 'function') {
      win.webContents.on('will-navigate', (event, targetUrl) => {
        if (!isAllowedLocalNavigation(targetUrl, indexFileUrl)) {
          event.preventDefault();
        }
      });
    }
  }

  win.loadFile(rendererHtmlPath);
  return win;
}

/**
 * Bootstrap the Electron main process with single-instance lock, strict IPC,
 * frameless hardened BrowserWindow, and Zero-Leakage teardown on exit.
 */
function bootstrapElectronApp(options = {}) {
  const opts = options || {};
  const electron = opts.electron || electronModule;
  if (!electron || typeof electron !== 'object' || !electron.app) {
    throw new Error('Electron app APIs are unavailable.');
  }

  const { app, BrowserWindow, ipcMain, dialog, shell } = electron;

  if (process.platform === 'win32' && typeof app.setAppUserModelId === 'function') {
    app.setAppUserModelId('com.prometheus.os.desktop');
  }

  if (!opts.skipSingleInstanceCheck) {
    const gotLock = app.requestSingleInstanceLock();
    if (!gotLock) {
      app.quit();
      return null;
    }
  }

  const storageDir = opts.storageDir || path.join(app.getPath('userData'), 'prometheus-os');
  let mainWindow = null;
  let hasCompletedTeardown = false;
  let quitCalled = false;

  const finishQuit = () => {
    hasCompletedTeardown = true;
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.close();
    }
    if (!quitCalled) {
      quitCalled = true;
      if (typeof app.quit === 'function') {
        app.quit();
      } else if (typeof app.exit === 'function') {
        app.exit(0);
      }
    }
  };

  const controller = createAppController({
    ...opts,
    storageDir,
    onEvent: (channel, payload) => {
      if (
        mainWindow &&
        !mainWindow.isDestroyed() &&
        mainWindow.webContents &&
        !mainWindow.webContents.isDestroyed()
      ) {
        mainWindow.webContents.send(channel, payload);
      }
      if (typeof opts.onEvent === 'function') {
        opts.onEvent(channel, payload);
      }
    },
    onQuitApp: finishQuit,
  });

  const requestAppQuit = () => controller.shutdownApp();

  registerIpcHandlers({
    ipcMain,
    controller,
    dialog,
    getMainWindow: () => mainWindow,
    requestAppQuit,
  });

  mainWindow = createMainWindow({
    BrowserWindow,
    shell,
    rendererHtmlPath: opts.rendererHtmlPath,
  });

  mainWindow.on('close', (event) => {
    if (!hasCompletedTeardown) {
      event.preventDefault();
      requestAppQuit();
    }
  });

  mainWindow.on('closed', () => {
    mainWindow = null;
  });

  app.on('second-instance', () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      if (typeof mainWindow.isMinimized === 'function' && mainWindow.isMinimized()) {
        mainWindow.restore();
      }
      mainWindow.focus();
    }
  });

  app.on('before-quit', (event) => {
    if (!hasCompletedTeardown) {
      event.preventDefault();
      requestAppQuit();
    }
  });

  app.on('window-all-closed', () => {
    if (hasCompletedTeardown) {
      if (!quitCalled) {
        quitCalled = true;
        app.quit();
      }
      return;
    }
    requestAppQuit();
  });

  return {
    controller,
    getMainWindow: () => mainWindow,
    requestAppQuit,
  };
}

function shouldAutoStartElectron({
  electronMod = electronModule,
  proc = process,
  isMainModule = require.main === module,
} = {}) {
  if (proc && proc.env && proc.env.PROMETHEUS_NO_AUTOSTART === '1') {
    return false;
  }
  const hasElectronApp = Boolean(
    electronMod && typeof electronMod === 'object' && electronMod.app
  );
  if (!hasElectronApp) {
    return false;
  }
  const isElectronBrowser = Boolean(
    proc && proc.versions && proc.versions.electron && proc.type === 'browser'
  );
  return Boolean(isMainModule || isElectronBrowser);
}

function startElectronMain() {
  if (!electronModule || typeof electronModule !== 'object' || !electronModule.app) {
    throw new Error('desktop/main.js must be launched using Electron.');
  }
  const { app, dialog } = electronModule;
  const gotLock = app.requestSingleInstanceLock();
  if (!gotLock) {
    app.quit();
    return null;
  }
  return app
    .whenReady()
    .then(() =>
      bootstrapElectronApp({
        electron: electronModule,
        skipSingleInstanceCheck: true,
      })
    )
    .catch((err) => {
      const msg = err && err.stack ? err.stack : String(err);
      console.error('[prometheus-os] Fatal startup error:', msg);
      if (dialog && typeof dialog.showErrorBox === 'function') {
        dialog.showErrorBox('Prometheus OS — Error de arranque', msg);
      }
      if (typeof app.exit === 'function') {
        app.exit(1);
      }
      return null;
    });
}

if (shouldAutoStartElectron()) {
  startElectronMain();
}

module.exports = {
  createAppController,
  registerIpcHandlers,
  createMainWindow,
  bootstrapElectronApp,
  startElectronMain,
  shouldAutoStartElectron,
  isAllowedExternalUrl,
  isAllowedLocalNavigation,
  computeCpuLoadPct,
};
