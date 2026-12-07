'use strict';

const { contextBridge, ipcRenderer } = require('electron');
const { IPC_CHANNELS } = require('./src/ipcChannels');

const { INVOKE, EVENTS } = IPC_CHANNELS;

function subscribe(channel, callback) {
  if (typeof callback !== 'function') {
    throw new TypeError(`Expected callback function for channel ${channel}`);
  }
  const listener = (_event, payload) => {
    callback(payload);
  };
  ipcRenderer.on(channel, listener);

  let active = true;
  return () => {
    if (!active) {
      return;
    }
    active = false;
    ipcRenderer.removeListener(channel, listener);
  };
}

const api = Object.freeze({
  // Lifecycle & Hardware
  init: () => ipcRenderer.invoke(INVOKE.APP_INIT),
  probeHardware: () => ipcRenderer.invoke(INVOKE.HW_PROBE),

  // Configuration & Presets
  getConfig: () => ipcRenderer.invoke(INVOKE.CONFIG_GET),
  saveConfig: (config) => ipcRenderer.invoke(INVOKE.CONFIG_SAVE, config),
  applyPreset: (presetName, config) => ipcRenderer.invoke(INVOKE.CONFIG_APPLY_PRESET, presetName, config),

  // Models & VM Installation
  scanLocalModels: (dirs) => ipcRenderer.invoke(INVOKE.MODELS_SCAN_LOCAL, dirs),
  inspectVm: (vmCfg) => ipcRenderer.invoke(INVOKE.VM_INSPECT, vmCfg),
  installVmOs: (vmCfg, opts) => ipcRenderer.invoke(INVOKE.VM_INSTALL, vmCfg, opts),

  // Subsystem Runtime
  bootSubsystem: (cfg) => ipcRenderer.invoke(INVOKE.SUBSYSTEM_BOOT, cfg),
  switchModel: (modelPath, draftPath) => ipcRenderer.invoke(INVOKE.SUBSYSTEM_SWITCH_MODEL, modelPath, draftPath),
  rebootSubsystem: (cfg) => ipcRenderer.invoke(INVOKE.SUBSYSTEM_REBOOT, cfg),
  powerOffSubsystem: (opts) => ipcRenderer.invoke(INVOKE.SUBSYSTEM_POWER_OFF, opts),

  // Sessions
  listSessions: () => ipcRenderer.invoke(INVOKE.SESSIONS_LIST),
  createSession: (opts) => ipcRenderer.invoke(INVOKE.SESSIONS_CREATE, opts),
  getSession: (id) => ipcRenderer.invoke(INVOKE.SESSIONS_GET, id),
  renameSession: (id, title) => ipcRenderer.invoke(INVOKE.SESSIONS_RENAME, id, title),
  deleteSession: (id) => ipcRenderer.invoke(INVOKE.SESSIONS_DELETE, id),

  // Chat Streaming
  sendChat: (payload) => ipcRenderer.invoke(INVOKE.CHAT_SEND, payload),
  abortChat: () => ipcRenderer.invoke(INVOKE.CHAT_ABORT),

  // Native Dialogs & Telemetry Toggle
  pickDirectory: (opts) => ipcRenderer.invoke(INVOKE.DIALOG_PICK_DIRECTORY, opts),
  pickFile: (opts) => ipcRenderer.invoke(INVOKE.DIALOG_PICK_FILE, opts),
  setTelemetryEnabled: (enabled) => ipcRenderer.invoke(INVOKE.TELEMETRY_SET_ENABLED, Boolean(enabled)),

  // Frameless Window Controls
  minimizeWindow: () => ipcRenderer.invoke(INVOKE.WINDOW_MINIMIZE),
  maximizeWindow: () => ipcRenderer.invoke(INVOKE.WINDOW_MAXIMIZE),
  closeWindow: () => ipcRenderer.invoke(INVOKE.WINDOW_CLOSE),

  // Push Event Subscriptions (return unsubscribe functions)
  onSubsystemState: (cb) => subscribe(EVENTS.SUBSYSTEM_STATE, cb),
  onSubsystemLog: (cb) => subscribe(EVENTS.SUBSYSTEM_LOG, cb),
  onSubsystemTelemetry: (cb) => subscribe(EVENTS.SUBSYSTEM_TELEMETRY, cb),
  onChatDelta: (cb) => subscribe(EVENTS.CHAT_DELTA, cb),
  onChatDone: (cb) => subscribe(EVENTS.CHAT_DONE, cb),
  onChatError: (cb) => subscribe(EVENTS.CHAT_ERROR, cb),
  onAppShuttingDown: (cb) => subscribe(EVENTS.APP_SHUTTING_DOWN, cb),
});

contextBridge.exposeInMainWorld('prometheusOS', api);
