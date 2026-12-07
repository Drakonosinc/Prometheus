(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  function setStepStatus(stepEl, labelEl, statusClass, statusText) {
    stepEl.classList.remove('active', 'done', 'error');
    if (statusClass) {
      stepEl.classList.add(statusClass);
    }
    labelEl.textContent = statusText;
  }

  function formatStatusPill(subsystem, config) {
    const state = subsystem?.state || 'OFF';
    const mode = subsystem?.mode || config?.mode || null;
    if (state === 'READY' && mode) {
      if (mode === 'vm') {
        const gib = Math.round((Number(config?.vm?.ramMb) || 8192) / 1024);
        return `VM ${gib}GiB · READY`;
      }
      if (mode === 'native') {
        return 'NATIVE · READY';
      }
      if (mode === 'attach') {
        return 'ATTACH · READY';
      }
    }
    return state;
  }

  function dotClassForState(state) {
    if (state === 'READY') return 'ready';
    if (state === 'ERROR') return 'error';
    if (
      state === 'INSTALLING_OS' ||
      state === 'BOOTING_VM' ||
      state === 'VM_ONLINE' ||
      state === 'STARTING_ENGINE' ||
      state === 'RELOADING_MODEL' ||
      state === 'SHUTTING_DOWN'
    ) {
      return 'booting';
    }
    return 'off';
  }

  function createApp() {
    const titlebarEl = {
      sidebarToggleBtn: document.getElementById('sidebarToggleBtn'),
      statusDot: document.getElementById('titlebarStatusDot'),
      statusText: document.getElementById('titlebarStatusText'),
      regimePill: document.getElementById('titlebarRegimePill'),
      telemetryToggleBtn: document.getElementById('telemetryToggleBtn'),
      minimizeBtn: document.getElementById('winMinimizeBtn'),
      maximizeBtn: document.getElementById('winMaximizeBtn'),
      closeBtn: document.getElementById('winCloseBtn'),
    };

    const shutdownEl = {
      overlay: document.getElementById('shutdownOverlay'),
      engine: document.getElementById('shutdownStepEngine'),
      engineState: document.getElementById('shutdownStepEngineState'),
      stopVm: document.getElementById('shutdownStepStopVm'),
      stopVmState: document.getElementById('shutdownStepStopVmState'),
      fstrim: document.getElementById('shutdownStepFstrim'),
      fstrimState: document.getElementById('shutdownStepFstrimState'),
      wsl: document.getElementById('shutdownStepWsl'),
      wslState: document.getElementById('shutdownStepWslState'),
      logBox: document.getElementById('shutdownLogBox'),
    };

    let hardware = null;
    let config = null;
    let subsystem = { state: 'OFF', mode: null, vmStartedByApp: false, activeModel: null, serverUrl: null, regime: null, error: null };
    let discoveredModels = [];
    let sessionsList = [];
    let currentView = 'boot';
    let previousView = 'boot';
    let isShuttingDown = false;
    let bootTransitionTimer = null;
    const unsubscribers = [];

    const bootView = window.PrometheusBootView.createBootView({
      onRetry: () => {
        if (config) {
          startBootSequence(config, { isReboot: false });
        }
      },
      onOpenBios: () => {
        openBiosConfig({ context: 'reconfigure' });
      },
      onInstallOs: () => {
        openBiosConfig({
          context: 'oobe',
          errorHint: 'No se detectó prometheus-disk.qcow2. Verifica el entorno VM e instala Prometheus OS.',
        });
      },
    });

    const installerView = window.PrometheusInstallerView.createInstallerView({
      onHardwareUpdated: (nextHw) => {
        hardware = nextHw;
      },
      onCancel: () => {
        if (previousView === 'boot' && subsystem?.state !== 'READY') {
          switchView('boot');
          return;
        }
        if (config?.firstBootComplete) {
          showChatWorkspace();
        }
      },
      onSavedOnly: (savedCfg) => {
        config = savedCfg;
        updateTitlebarStatus();
        showChatWorkspace();
      },
      onCompleteAndBoot: (savedCfg) => {
        config = savedCfg;
        startBootSequence(config, { isReboot: false });
      },
      onCompleteAndReboot: (savedCfg) => {
        config = savedCfg;
        startBootSequence(config, { isReboot: true });
      },
    });

    const chatView = window.PrometheusChatView.createChatView({
      onOpenBios: () => openBiosConfig({ context: 'reconfigure' }),
      onConfigUpdated: (nextCfg) => {
        config = nextCfg;
        updateTitlebarStatus();
      },
    });

    const telemetryDrawer = window.PrometheusTelemetryDrawer.createTelemetryDrawer({
      onVisibilityChange: (open) => {
        titlebarEl.telemetryToggleBtn.classList.toggle('active', open);
      },
      onReboot: () => {
        if (config) {
          startBootSequence(config, { isReboot: true });
        }
      },
    });

    function clearBootTimer() {
      if (bootTransitionTimer) {
        clearTimeout(bootTransitionTimer);
        bootTransitionTimer = null;
      }
    }

    function switchView(target) {
      currentView = target;
      bootView.hide();
      installerView.hide();
      chatView.hide();

      if (target === 'boot') {
        bootView.show();
      } else if (target === 'installer') {
        installerView.show();
      } else {
        chatView.show();
      }
      titlebarEl.sidebarToggleBtn.disabled = target !== 'chat';
    }

    function updateTitlebarStatus() {
      const state = subsystem?.state || 'OFF';
      titlebarEl.statusDot.className = `status-dot ${dotClassForState(state)}`;
      titlebarEl.statusText.textContent = formatStatusPill(subsystem, config);

      if (subsystem?.regime?.badge) {
        titlebarEl.regimePill.textContent = subsystem.regime.badge;
        titlebarEl.regimePill.classList.remove('hidden');
      } else {
        titlebarEl.regimePill.classList.add('hidden');
      }
    }

    async function showChatWorkspace() {
      switchView('chat');
      try {
        sessionsList = await window.prometheusOS.listSessions();
      } catch {
        // Retain prior session list if unavailable
      }
      if (config?.mode === 'native') {
        try {
          const scan = await window.prometheusOS.scanLocalModels(config?.native?.modelDirs || []);
          if (Array.isArray(scan?.models)) {
            const seenPaths = new Set();
            const merged = [];
            for (const model of [...discoveredModels, ...scan.models]) {
              if (!model?.path || seenPaths.has(model.path)) continue;
              seenPaths.add(model.path);
              merged.push(model);
            }
            discoveredModels = merged;
          }
        } catch {
          // Non-fatal
        }
      }
      chatView.setState({
        config,
        subsystem,
        models: discoveredModels,
        sessionsList,
      });
    }

    function openBiosConfig({ context = 'reconfigure', errorHint = '' } = {}) {
      clearBootTimer();
      if (currentView !== 'installer') {
        previousView = currentView;
      }
      const isSubsystemActive = Boolean(
        subsystem?.state && subsystem.state !== 'OFF' && subsystem.state !== 'ERROR'
      );
      switchView('installer');
      installerView.open({
        hardware,
        config,
        context,
        currentSubsystemState: subsystem?.state || 'OFF',
        activeSubsystemMode: isSubsystemActive ? (subsystem?.mode || null) : null,
        errorHint,
      });
    }

    async function startBootSequence(targetConfig, { isReboot = false } = {}) {
      clearBootTimer();
      if (telemetryDrawer.isOpen() && isReboot) {
        telemetryDrawer.close();
      }
      switchView('boot');
      bootView.reset({ hardware, config: targetConfig, isReboot });

      try {
        const res = isReboot
          ? await window.prometheusOS.rebootSubsystem(targetConfig)
          : await window.prometheusOS.bootSubsystem(targetConfig);

        if (isShuttingDown || res?.aborted) {
          return;
        }

        if (res?.state) {
          subsystem = res.state;
          updateTitlebarStatus();
        }

        if (res && res.ok) {
          discoveredModels = Array.isArray(res.models) ? res.models : [];
          try {
            config = await window.prometheusOS.getConfig();
          } catch {
            // Keep existing config reference if getConfig fails transiently
          }
          bootView.updateSubsystemState({ ...subsystem, state: 'READY' });
          bootTransitionTimer = setTimeout(() => {
            bootTransitionTimer = null;
            if (!isShuttingDown && currentView === 'boot') {
              showChatWorkspace();
            }
          }, 250);
          return;
        }

        bootView.showError(res?.error || subsystem?.error || {
          code: 'boot_failed',
          message: 'No se pudo iniciar el subsistema Prometheus OS.',
        });
      } catch (err) {
        if (!isShuttingDown) {
          bootView.showError({
            code: 'boot_exception',
            message: err?.message || 'Error inesperado durante el arranque.',
          });
        }
      }
    }

    function showShutdownOverlay(payload) {
      isShuttingDown = true;
      clearBootTimer();
      const stateSnapshot = payload?.state || subsystem;
      const isVmShutdown = Boolean(stateSnapshot?.vmStartedByApp || stateSnapshot?.mode === 'vm');

      shutdownEl.overlay.classList.remove('hidden');
      shutdownEl.logBox.replaceChildren();
      setStepStatus(shutdownEl.engine, shutdownEl.engineState, 'active', 'Deteniendo...');

      if (isVmShutdown) {
        setStepStatus(shutdownEl.stopVm, shutdownEl.stopVmState, '', 'Pendiente');
        setStepStatus(shutdownEl.fstrim, shutdownEl.fstrimState, '', 'Pendiente');
        setStepStatus(shutdownEl.wsl, shutdownEl.wslState, '', 'Pendiente');
      } else {
        setStepStatus(shutdownEl.stopVm, shutdownEl.stopVmState, 'done', 'N/A (Sin VM)');
        setStepStatus(shutdownEl.fstrim, shutdownEl.fstrimState, 'done', 'N/A (Sin VM)');
        setStepStatus(shutdownEl.wsl, shutdownEl.wslState, 'done', 'N/A (Sin VM)');
      }
    }

    function handleShutdownLog(entry) {
      const line = String(entry?.line || '');
      const row = document.createElement('div');
      row.textContent = `[${entry?.source || 'shutdown'}] ${line}`;
      shutdownEl.logBox.appendChild(row);
      shutdownEl.logBox.scrollTop = shutdownEl.logBox.scrollHeight;

      if (line.includes('stop_vm.sh')) {
        setStepStatus(shutdownEl.engine, shutdownEl.engineState, 'done', 'Detenido');
        setStepStatus(shutdownEl.stopVm, shutdownEl.stopVmState, 'active', 'Ejecutando...');
        setStepStatus(shutdownEl.fstrim, shutdownEl.fstrimState, 'active', 'En progreso...');
      } else if (line.includes('VM stop/fstrim warning')) {
        setStepStatus(shutdownEl.stopVm, shutdownEl.stopVmState, 'error', 'Advertencia');
        setStepStatus(shutdownEl.fstrim, shutdownEl.fstrimState, 'error', 'Advertencia');
      } else if (line.includes('wsl --shutdown')) {
        if (!shutdownEl.stopVm.classList.contains('error')) {
          setStepStatus(shutdownEl.stopVm, shutdownEl.stopVmState, 'done', 'OK');
        }
        if (!shutdownEl.fstrim.classList.contains('error')) {
          setStepStatus(shutdownEl.fstrim, shutdownEl.fstrimState, 'done', 'OK');
        }
        setStepStatus(shutdownEl.wsl, shutdownEl.wslState, 'active', 'Apagando...');
      } else if (line.includes('wsl --shutdown warning')) {
        setStepStatus(shutdownEl.wsl, shutdownEl.wslState, 'error', 'Advertencia');
      } else if (line.includes('powered off cleanly')) {
        setStepStatus(shutdownEl.engine, shutdownEl.engineState, 'done', 'OK');
        if (!shutdownEl.wsl.classList.contains('error')) {
          setStepStatus(shutdownEl.wsl, shutdownEl.wslState, 'done', 'OK (0 MB)');
        }
      }
    }

    function bindTitlebarControls() {
      titlebarEl.sidebarToggleBtn.addEventListener('click', () => {
        if (currentView === 'chat') {
          chatView.toggleSidebar();
        }
      });

      titlebarEl.telemetryToggleBtn.addEventListener('click', () => {
        telemetryDrawer.toggle();
      });

      titlebarEl.minimizeBtn.addEventListener('click', () => window.prometheusOS.minimizeWindow());
      titlebarEl.maximizeBtn.addEventListener('click', () => window.prometheusOS.maximizeWindow());
      titlebarEl.closeBtn.addEventListener('click', () => window.prometheusOS.closeWindow());
    }

    function subscribeEvents() {
      const api = window.prometheusOS;
      unsubscribers.push(
        api.onSubsystemState((snapshot) => {
          subsystem = snapshot;
          updateTitlebarStatus();
          if (currentView === 'boot') {
            bootView.updateSubsystemState(snapshot);
          }
          chatView.updateSubsystemState(snapshot);
        }),
        api.onSubsystemLog((entry) => {
          telemetryDrawer.appendLog(entry);
          if (isShuttingDown) {
            handleShutdownLog(entry);
          } else if (currentView === 'boot') {
            bootView.appendLog(entry);
          } else if (currentView === 'installer' && (entry?.source === 'installer' || entry?.source === 'wsl')) {
            installerView.appendLog(entry);
          }
        }),
        api.onSubsystemTelemetry((snapshot) => {
          telemetryDrawer.updateTelemetry(snapshot);
        }),
        api.onChatDelta((payload) => {
          chatView.onChatDelta(payload);
        }),
        api.onChatDone((payload) => {
          chatView.onChatDone(payload);
          if (typeof payload?.metrics?.tokPerSec === 'number' && Number.isFinite(payload.metrics.tokPerSec)) {
            telemetryDrawer.recordTokSample(payload.metrics.tokPerSec);
          }
        }),
        api.onChatError((payload) => {
          chatView.onChatError(payload);
        }),
        api.onAppShuttingDown((payload) => {
          showShutdownOverlay(payload);
        })
      );
    }

    function cleanup() {
      clearBootTimer();
      while (unsubscribers.length > 0) {
        const unsub = unsubscribers.pop();
        try {
          unsub();
        } catch {
          // Ignore unsubscribe errors during unload
        }
      }
    }

    async function start() {
      bindTitlebarControls();
      subscribeEvents();

      const initData = await window.prometheusOS.init();
      hardware = initData.hardware;
      config = initData.config;
      subsystem = initData.subsystem || subsystem;
      sessionsList = Array.isArray(initData.sessions) ? initData.sessions : [];

      if (config?.mode === 'vm' && Array.isArray(config?.vm?.cachedModels)) {
        discoveredModels = config.vm.cachedModels;
      }

      updateTitlebarStatus();

      if (!config?.firstBootComplete) {
        openBiosConfig({ context: 'oobe' });
      } else {
        await startBootSequence(config, { isReboot: false });
      }
    }

    return {
      start,
      cleanup,
    };
  }

  if (typeof window !== 'undefined' && typeof document !== 'undefined') {
    document.addEventListener('DOMContentLoaded', () => {
      if (!window.prometheusOS) {
        return;
      }
      const app = createApp();
      window.addEventListener('beforeunload', () => {
        app.cleanup();
      });
      app.start().catch((err) => {
        const bootErrPanel = document.getElementById('bootErrorPanel');
        const bootErrMsg = document.getElementById('bootErrorMessage');
        const bootViewEl = document.getElementById('bootView');
        if (bootViewEl && bootErrPanel && bootErrMsg) {
          bootViewEl.classList.remove('hidden');
          bootErrMsg.textContent = err?.message || 'Error fatal al inicializar la interfaz.';
          bootErrPanel.classList.remove('hidden');
        }
      });
    });
  }

  return {
    createApp,
  };
});
