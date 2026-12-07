'use strict';

/**
 * Frozen IPC channel contract shared between Electron main process and preload bridge.
 * Every string value across INVOKE and EVENTS must remain globally unique.
 */
const IPC_CHANNELS = Object.freeze({
  INVOKE: Object.freeze({
    APP_INIT: 'app:init',
    HW_PROBE: 'hw:probe',
    CONFIG_GET: 'config:get',
    CONFIG_SAVE: 'config:save',
    CONFIG_APPLY_PRESET: 'config:applyPreset',
    MODELS_SCAN_LOCAL: 'models:scanLocal',
    VM_INSPECT: 'vm:inspect',
    VM_INSTALL: 'vm:install',
    SUBSYSTEM_BOOT: 'subsystem:boot',
    SUBSYSTEM_SWITCH_MODEL: 'subsystem:switchModel',
    SUBSYSTEM_REBOOT: 'subsystem:reboot',
    SUBSYSTEM_POWER_OFF: 'subsystem:powerOff',
    SESSIONS_LIST: 'sessions:list',
    SESSIONS_CREATE: 'sessions:create',
    SESSIONS_GET: 'sessions:get',
    SESSIONS_RENAME: 'sessions:rename',
    SESSIONS_DELETE: 'sessions:delete',
    CHAT_SEND: 'chat:send',
    CHAT_ABORT: 'chat:abort',
    DIALOG_PICK_DIRECTORY: 'dialog:pickDirectory',
    DIALOG_PICK_FILE: 'dialog:pickFile',
    TELEMETRY_SET_ENABLED: 'telemetry:setEnabled',
    WINDOW_MINIMIZE: 'window:minimize',
    WINDOW_MAXIMIZE: 'window:maximize',
    WINDOW_CLOSE: 'window:close',
  }),
  EVENTS: Object.freeze({
    SUBSYSTEM_STATE: 'subsystem:state',
    SUBSYSTEM_LOG: 'subsystem:log',
    SUBSYSTEM_TELEMETRY: 'subsystem:telemetry',
    CHAT_DELTA: 'chat:delta',
    CHAT_DONE: 'chat:done',
    CHAT_ERROR: 'chat:error',
    APP_SHUTTING_DOWN: 'app:shuttingDown',
  }),
});

module.exports = {
  IPC_CHANNELS,
};
