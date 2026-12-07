(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (typeof window !== 'undefined') {
    window.PrometheusInstallerView = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const MAX_INSTALL_LOG_LINES = 250;

  function cloneJson(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function parseCsvList(rawText) {
    return String(rawText || '')
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
  }

  function formatCsvList(arr) {
    return Array.isArray(arr) ? arr.filter(Boolean).join(', ') : '';
  }

  function isValidHttpUrl(rawUrl) {
    try {
      const parsed = new URL(String(rawUrl || '').trim());
      return parsed.protocol === 'http:' || parsed.protocol === 'https:';
    } catch {
      return false;
    }
  }

  function createInstallerView(callbacks = {}) {
    const el = {
      root: document.getElementById('installerView'),
      title: document.getElementById('installerTitle'),
      subtitle: document.getElementById('installerSubtitle'),
      backBtn: document.getElementById('installerBackBtn'),
      refreshHwBtn: document.getElementById('installerRefreshHwBtn'),
      hwCpu: document.getElementById('instHwCpu'),
      hwCores: document.getElementById('instHwCores'),
      hwRam: document.getElementById('instHwRam'),
      hwGpu: document.getElementById('instHwGpu'),
      hwWsl: document.getElementById('instHwWsl'),
      modeTabs: {
        vm: document.getElementById('modeTabVm'),
        native: document.getElementById('modeTabNative'),
        attach: document.getElementById('modeTabAttach'),
      },
      presetSection: document.getElementById('presetCardsSection'),
      presetButtons: {
        adaptive: document.getElementById('presetAdaptiveBtn'),
        extreme_lab: document.getElementById('presetExtremeBtn'),
        custom: document.getElementById('presetCustomBtn'),
      },
      vmSection: document.getElementById('installerVmSection'),
      vmRamSlider: document.getElementById('vmRamSlider'),
      vmRamValue: document.getElementById('vmRamValue'),
      vmVcpusSlider: document.getElementById('vmVcpusSlider'),
      vmVcpusValue: document.getElementById('vmVcpusValue'),
      vmDistroInput: document.getElementById('vmDistroInput'),
      vmWslDirInput: document.getElementById('vmWslDirInput'),
      vmApiPortInput: document.getElementById('vmApiPortInput'),
      vmSshPortInput: document.getElementById('vmSshPortInput'),
      vmBinRamaAInput: document.getElementById('vmBinRamaAInput'),
      vmBinRamaBInput: document.getElementById('vmBinRamaBInput'),
      vmModelDirsInput: document.getElementById('vmModelDirsInput'),
      vmSelectedModelInput: document.getElementById('vmSelectedModelInput'),
      vmDraftModelInput: document.getElementById('vmDraftModelInput'),
      vmPinningInput: document.getElementById('vmPinningInput'),
      vmThrottleToggle: document.getElementById('vmThrottleToggle'),
      vmHugepagesToggle: document.getElementById('vmHugepagesToggle'),
      vmBpsGroup: document.getElementById('vmBpsGroup'),
      vmBpsInput: document.getElementById('vmBpsInput'),
      vmIopsGroup: document.getElementById('vmIopsGroup'),
      vmIopsInput: document.getElementById('vmIopsInput'),
      vmInspectBox: document.getElementById('vmInspectBox'),
      vmInspectSummary: document.getElementById('vmInspectSummary'),
      vmPrereqBadges: document.getElementById('vmPrereqBadges'),
      badgeWsl: document.getElementById('badgeWsl'),
      badgeKvm: document.getElementById('badgeKvm'),
      badgeQemu: document.getElementById('badgeQemu'),
      badgeDisk: document.getElementById('badgeDisk'),
      vmInspectBtn: document.getElementById('vmInspectBtn'),
      installLog: document.getElementById('installProgressLog'),
      nativeSection: document.getElementById('installerNativeSection'),
      nativeRamSlider: document.getElementById('nativeRamSlider'),
      nativeRamValue: document.getElementById('nativeRamValue'),
      nativeThreadsSlider: document.getElementById('nativeThreadsSlider'),
      nativeThreadsValue: document.getElementById('nativeThreadsValue'),
      nativeGpuLayersInput: document.getElementById('nativeGpuLayersInput'),
      nativeApiPortInput: document.getElementById('nativeApiPortInput'),
      nativeBinaryInput: document.getElementById('nativeBinaryInput'),
      nativeBrowseBinaryBtn: document.getElementById('nativeBrowseBinaryBtn'),
      nativeModelDirsInput: document.getElementById('nativeModelDirsInput'),
      nativeBrowseDirBtn: document.getElementById('nativeBrowseDirBtn'),
      nativeSelectedModelInput: document.getElementById('nativeSelectedModelInput'),
      nativeBrowseModelBtn: document.getElementById('nativeBrowseModelBtn'),
      nativeDraftModelInput: document.getElementById('nativeDraftModelInput'),
      nativeBrowseDraftBtn: document.getElementById('nativeBrowseDraftBtn'),
      attachSection: document.getElementById('installerAttachSection'),
      attachServerUrlInput: document.getElementById('attachServerUrlInput'),
      errorAlert: document.getElementById('installerErrorAlert'),
      saveOnlyBtn: document.getElementById('installerSaveOnlyBtn'),
      reinstallVmBtn: document.getElementById('installerReinstallVmBtn'),
      primaryBtn: document.getElementById('installerPrimaryBtn'),
    };

    let currentHardware = null;
    let draftConfig = null;
    let modeContext = 'oobe';
    let subsystemState = 'OFF';
    let activeSubsystemMode = null;
    let lastInspection = null;
    let isBusy = false;

    function isModeSwitchWhileActive() {
      const mode = draftConfig?.mode || 'vm';
      return Boolean(
        modeContext === 'reconfigure' &&
          activeSubsystemMode &&
          subsystemState !== 'OFF' &&
          subsystemState !== 'ERROR' &&
          mode !== activeSubsystemMode
      );
    }

    function showError(msg) {
      if (!msg) {
        el.errorAlert.textContent = '';
        el.errorAlert.classList.add('hidden');
        return;
      }
      el.errorAlert.textContent = msg;
      el.errorAlert.classList.remove('hidden');
      if (typeof el.errorAlert.scrollIntoView === 'function') {
        el.errorAlert.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }

    function setBusy(busy) {
      isBusy = Boolean(busy);
      el.primaryBtn.disabled = isBusy;
      el.reinstallVmBtn.disabled = isBusy;
      el.saveOnlyBtn.disabled = isBusy || isModeSwitchWhileActive();
      el.vmInspectBtn.disabled = isBusy;
      el.refreshHwBtn.disabled = isBusy;
      el.backBtn.disabled = isBusy;
    }

    function renderHardware(hardware) {
      currentHardware = hardware || {};
      const cpu = currentHardware.cpu || {};
      el.hwCpu.textContent = cpu.processor || cpu.arch || 'Desconocido';

      const flags = Array.isArray(cpu.isa_flags) ? cpu.isa_flags : [];
      const keyFlags = flags.filter((f) => /^(avx512|avx2|fma|vnni|amx)/i.test(f)).slice(0, 4);
      const coresStr = `${cpu.physical_cores || '?'}C / ${cpu.logical_cpus || '?'}T`;
      el.hwCores.textContent = keyFlags.length > 0 ? `${coresStr} · ${keyFlags.join(' ')}` : coresStr;

      el.hwRam.textContent = Number.isFinite(Number(currentHardware.ram_gib))
        ? `${Number(currentHardware.ram_gib).toFixed(1)} GiB`
        : '--';

      const gpus = Array.isArray(currentHardware.gpus) ? currentHardware.gpus : [];
      el.hwGpu.textContent = gpus.length > 0
        ? gpus.map((g) => (Number.isFinite(Number(g.vram_mib)) ? `${g.name} (${g.vram_mib} MiB)` : g.name)).join(', ')
        : '0 VRAM / CPU-only';

      const distros = currentHardware.wsl?.distros || [];
      el.hwWsl.textContent = currentHardware.wsl?.available
        ? (distros.length > 0 ? distros.join(', ') : 'Disponible')
        : 'No detectado';

      // Configure slider safe bounds from detected host hardware
      const hostRamGib = Number(currentHardware.ram_gib) || 16;
      const maxVmRamMb = Math.max(8192, Math.floor((hostRamGib * 1024 * 0.85) / 512) * 512);
      el.vmRamSlider.max = String(maxVmRamMb);

      const logical = Number(cpu.logical_cpus) || 16;
      el.vmVcpusSlider.max = String(Math.max(6, logical));
      el.nativeThreadsSlider.max = String(Math.max(4, logical));
      el.nativeRamSlider.max = String(Math.max(8, Math.round(hostRamGib * 0.9 * 2) / 2));
    }

    function updateThrottleVisibility() {
      const showThrottle = Boolean(el.vmThrottleToggle.checked);
      el.vmBpsGroup.classList.toggle('hidden', !showThrottle);
      el.vmIopsGroup.classList.toggle('hidden', !showThrottle);
    }

    function updateActionButtons() {
      const mode = draftConfig?.mode || 'vm';
      const isReconfig = modeContext === 'reconfigure';
      const modeChanged = isModeSwitchWhileActive();

      el.backBtn.classList.toggle('hidden', !isReconfig);
      el.saveOnlyBtn.classList.toggle('hidden', !isReconfig || modeChanged);
      el.saveOnlyBtn.disabled = isBusy || modeChanged;

      if (mode === 'vm') {
        const diskExists = Boolean(lastInspection?.diskExists);
        el.reinstallVmBtn.classList.toggle('hidden', !diskExists);

        if (isReconfig) {
          if (modeChanged) {
            el.primaryBtn.textContent = 'Guardar y Reiniciar SO (cambio de modo)';
          } else {
            el.primaryBtn.textContent = subsystemState === 'OFF' || subsystemState === 'ERROR'
              ? 'Guardar y Arrancar Prometheus OS'
              : 'Guardar y Reiniciar Prometheus OS';
          }
        } else if (diskExists) {
          el.primaryBtn.textContent = 'Usar instalación existente (sin sobrescribir)';
        } else {
          el.primaryBtn.textContent = 'Instalar y Arrancar Prometheus OS';
        }
      } else {
        el.reinstallVmBtn.classList.add('hidden');
        if (isReconfig) {
          if (modeChanged) {
            el.primaryBtn.textContent = 'Guardar y Reiniciar SO (cambio de modo)';
          } else {
            el.primaryBtn.textContent = subsystemState === 'OFF' || subsystemState === 'ERROR'
              ? 'Guardar y Arrancar Subsistema'
              : 'Guardar y Reiniciar Subsistema';
          }
        } else if (mode === 'native') {
          el.primaryBtn.textContent = 'Guardar y Arrancar Motor Nativo';
        } else {
          el.primaryBtn.textContent = 'Guardar y Conectar al Servidor';
        }
      }
    }

    function syncSectionVisibility() {
      const mode = draftConfig?.mode || 'vm';
      Object.entries(el.modeTabs).forEach(([tabMode, btn]) => {
        const active = tabMode === mode;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-selected', active ? 'true' : 'false');
      });

      el.vmSection.classList.toggle('hidden', mode !== 'vm');
      el.nativeSection.classList.toggle('hidden', mode !== 'native');
      el.attachSection.classList.toggle('hidden', mode !== 'attach');
      el.presetSection.classList.toggle('hidden', mode === 'attach');

      const preset = draftConfig?.preset || 'custom';
      Object.entries(el.presetButtons).forEach(([presetKey, btn]) => {
        btn.classList.toggle('active', presetKey === preset);
      });

      updateActionButtons();
    }

    function syncFormFromConfig() {
      if (!draftConfig) return;
      const vm = draftConfig.vm || {};
      const native = draftConfig.native || {};
      const attach = draftConfig.attach || {};

      // VM controls
      const ramMb = Number(vm.ramMb) || 8192;
      el.vmRamSlider.value = String(ramMb);
      el.vmRamValue.textContent = `${(ramMb / 1024).toFixed(1)} GiB (${ramMb} MiB)`;

      const vcpus = Number(vm.vcpus) || 6;
      el.vmVcpusSlider.value = String(vcpus);
      el.vmVcpusValue.textContent = `${vcpus} vCPUs`;

      el.vmDistroInput.value = vm.wslDistro || 'Ubuntu-22.04';
      el.vmWslDirInput.value = vm.wslDir || '/root/prometheus';
      el.vmApiPortInput.value = String(vm.apiPort ?? 8080);
      el.vmSshPortInput.value = String(vm.sshPort ?? 2222);
      el.vmBinRamaAInput.value = vm.guestBinaryRamaA || '';
      el.vmBinRamaBInput.value = vm.guestBinaryRamaB || '';
      el.vmModelDirsInput.value = formatCsvList(vm.guestModelDirs);
      el.vmSelectedModelInput.value = vm.selectedModel || '';
      el.vmDraftModelInput.value = vm.draftModel || '';
      el.vmPinningInput.value = vm.vcpuPinning || '';
      el.vmThrottleToggle.checked = Boolean(vm.throttleEnabled);
      el.vmHugepagesToggle.checked = Boolean(vm.enableHugepages);
      el.vmBpsInput.value = String(vm.bpsTotal ?? 167772160);
      el.vmIopsInput.value = String(vm.iopsTotal ?? 150);
      updateThrottleVisibility();

      // Native controls
      const nativeRam = Number(native.ramBudgetGib) || 8;
      el.nativeRamSlider.value = String(nativeRam);
      el.nativeRamValue.textContent = `${nativeRam} GiB`;

      const nativeThreads = Number(native.threads) || 4;
      el.nativeThreadsSlider.value = String(nativeThreads);
      el.nativeThreadsValue.textContent = `${nativeThreads} threads`;

      el.nativeGpuLayersInput.value = String(native.gpuLayers ?? 0);
      el.nativeApiPortInput.value = String(native.apiPort ?? 8080);
      el.nativeBinaryInput.value = native.binaryPath || '';
      el.nativeModelDirsInput.value = formatCsvList(native.modelDirs);
      el.nativeSelectedModelInput.value = native.selectedModel || '';
      el.nativeDraftModelInput.value = native.draftModel || '';

      // Attach controls
      el.attachServerUrlInput.value = attach.serverUrl || 'http://127.0.0.1:8080';

      syncSectionVisibility();
    }

    function readFormIntoDraft() {
      if (!draftConfig) return null;

      draftConfig.vm = {
        ...draftConfig.vm,
        wslDistro: el.vmDistroInput.value.trim() || 'Ubuntu-22.04',
        wslDir: el.vmWslDirInput.value.trim() || '/root/prometheus',
        ramMb: Number(el.vmRamSlider.value) || 8192,
        vcpus: Number(el.vmVcpusSlider.value) || 6,
        throttleEnabled: Boolean(el.vmThrottleToggle.checked),
        bpsTotal: Number(el.vmBpsInput.value) || 167772160,
        iopsTotal: Number(el.vmIopsInput.value) || 150,
        enableHugepages: Boolean(el.vmHugepagesToggle.checked),
        vcpuPinning: el.vmPinningInput.value.trim(),
        sshPort: Number(el.vmSshPortInput.value) || 2222,
        apiPort: Number(el.vmApiPortInput.value) || 8080,
        guestBinaryRamaA: el.vmBinRamaAInput.value.trim() || '/home/researcher/llama-server',
        guestBinaryRamaB: el.vmBinRamaBInput.value.trim(),
        guestModelDirs: parseCsvList(el.vmModelDirsInput.value),
        selectedModel: el.vmSelectedModelInput.value.trim(),
        draftModel: el.vmDraftModelInput.value.trim(),
      };

      draftConfig.native = {
        ...draftConfig.native,
        ramBudgetGib: Number(el.nativeRamSlider.value) || 8,
        threads: Number(el.nativeThreadsSlider.value) || 4,
        gpuLayers: Math.max(0, Number(el.nativeGpuLayersInput.value) || 0),
        apiPort: Number(el.nativeApiPortInput.value) || 8080,
        binaryPath: el.nativeBinaryInput.value.trim(),
        modelDirs: parseCsvList(el.nativeModelDirsInput.value),
        selectedModel: el.nativeSelectedModelInput.value.trim(),
        draftModel: el.nativeDraftModelInput.value.trim(),
      };

      draftConfig.attach = {
        ...draftConfig.attach,
        serverUrl: el.attachServerUrlInput.value.trim() || 'http://127.0.0.1:8080',
      };

      return draftConfig;
    }

    function markCustomPreset() {
      if (!draftConfig || draftConfig.preset === 'custom') return;
      draftConfig.preset = 'custom';
      Object.entries(el.presetButtons).forEach(([presetKey, btn]) => {
        btn.classList.toggle('active', presetKey === 'custom');
      });
    }

    function resetInspectionState() {
      lastInspection = null;
      el.badgeWsl.textContent = 'WSL2: Sin verificar';
      el.badgeKvm.textContent = '/dev/kvm: Sin verificar';
      el.badgeQemu.textContent = 'QEMU: Sin verificar';
      el.badgeDisk.textContent = 'prometheus-disk.qcow2: Sin verificar';
      el.vmInspectBox.classList.remove('ok', 'error');
      el.vmInspectSummary.textContent = 'Haz clic en «Verificar Entorno VM» para inspeccionar WSL2, /dev/kvm, QEMU y discos existentes sin despertar WSL2 automáticamente.';
    }

    function renderInspection(res) {
      lastInspection = res;
      el.badgeWsl.textContent = `WSL2: ${res.wslOk ? 'OK' : 'Falta'}`;
      el.badgeKvm.textContent = `/dev/kvm: ${res.kvmOk ? 'OK' : 'No accesible'}`;
      el.badgeQemu.textContent = `QEMU: ${res.qemuOk ? 'OK' : 'Falta'}`;
      el.badgeDisk.textContent = `prometheus-disk.qcow2: ${res.diskExists ? 'Detectado' : 'No existe'}`;

      el.vmInspectBox.classList.remove('ok', 'error');
      if (!res.wslOk || !res.kvmOk || !res.qemuOk) {
        el.vmInspectBox.classList.add('error');
        const missing = Array.isArray(res.missingPrereqs) && res.missingPrereqs.length > 0
          ? res.missingPrereqs.join(', ')
          : 'wsl';
        el.vmInspectSummary.textContent = `Faltan prerrequisitos de VM en WSL2: ${missing}. Revisa la distro o usa Motor Nativo Local.`;
      } else if (res.diskExists) {
        el.vmInspectBox.classList.add('ok');
        el.vmInspectSummary.textContent = `Entorno VM listo en ${res.wslDir}. Se detectó prometheus-disk.qcow2 existente (puedes reutilizarlo sin sobrescribir o reinstalar desde cero).`;
      } else {
        el.vmInspectBox.classList.add('ok');
        el.vmInspectSummary.textContent = `Prerrequisitos OK en ${res.wslDir}. No existe disco aún; al continuar se ejecutará provision.sh para crear prometheus-disk.qcow2.`;
      }

      updateActionButtons();
    }

    function appendInstallLog(entry) {
      el.installLog.classList.remove('hidden');
      const lineText = typeof entry === 'string'
        ? entry
        : `[${entry?.source || 'installer'}] ${entry?.line || ''}`;
      const row = document.createElement('div');
      row.textContent = lineText;
      el.installLog.appendChild(row);
      while (el.installLog.childElementCount > MAX_INSTALL_LOG_LINES) {
        el.installLog.removeChild(el.installLog.firstElementChild);
      }
      el.installLog.scrollTop = el.installLog.scrollHeight;
    }

    function validateBeforeSave(cfg) {
      if (cfg.mode === 'attach' && !isValidHttpUrl(cfg.attach?.serverUrl)) {
        showError('Ingresa una URL http:// o https:// válida para el servidor externo.');
        return false;
      }
      if (cfg.mode === 'vm' && (!cfg.vm?.wslDistro || !cfg.vm?.wslDir)) {
        showError('Especifica la distribución WSL2 y el directorio destino.');
        return false;
      }
      showError('');
      return true;
    }

    async function handleSaveAndProceed({ forceReinstall = false, saveOnly = false } = {}) {
      if (isBusy) return;
      readFormIntoDraft();
      if (saveOnly && isModeSwitchWhileActive()) {
        showError('Cambiar el modo de ejecución requiere «Guardar y Reiniciar SO».');
        return;
      }
      if (!validateBeforeSave(draftConfig)) {
        return;
      }

      setBusy(true);
      showError('');

      try {
        if (draftConfig.mode === 'vm' && !saveOnly && (modeContext === 'oobe' || forceReinstall)) {
          const skipInstallBecauseExisting = !forceReinstall && Boolean(lastInspection?.diskExists);
          if (!skipInstallBecauseExisting) {
            el.installLog.replaceChildren();
            appendInstallLog({ source: 'installer', line: 'Preparando entorno Prometheus OS en WSL2...' });
            const installRes = await window.prometheusOS.installVmOs(draftConfig.vm, { forceReinstall });
            if (!installRes || !installRes.ok) {
              const errMsg = installRes?.error?.message || 'La instalación del subsistema VM falló.';
              showError(errMsg);
              return;
            }
            if (installRes.usedExisting) {
              appendInstallLog({ source: 'installer', line: 'Disco existente verificado y scripts sincronizados.' });
            } else {
              appendInstallLog({ source: 'installer', line: 'Instalación de Prometheus OS VM completada.' });
            }
          }
        }

        draftConfig.firstBootComplete = true;
        const saved = await window.prometheusOS.saveConfig(draftConfig);
        draftConfig = cloneJson(saved);

        if (saveOnly) {
          if (typeof callbacks.onSavedOnly === 'function') {
            callbacks.onSavedOnly(saved);
          }
          return;
        }

        if (modeContext === 'reconfigure' && subsystemState !== 'OFF' && subsystemState !== 'ERROR') {
          if (typeof callbacks.onCompleteAndReboot === 'function') {
            callbacks.onCompleteAndReboot(saved);
          }
        } else if (typeof callbacks.onCompleteAndBoot === 'function') {
          callbacks.onCompleteAndBoot(saved);
        }
      } catch (err) {
        showError(err?.message || 'Error al guardar la configuración.');
      } finally {
        setBusy(false);
      }
    }

    // Bind mode tabs
    Object.entries(el.modeTabs).forEach(([mode, btn]) => {
      btn.addEventListener('click', () => {
        if (isBusy || !draftConfig) return;
        readFormIntoDraft();
        draftConfig.mode = mode;
        showError('');
        syncSectionVisibility();
      });
    });

    // Bind preset cards
    Object.entries(el.presetButtons).forEach(([presetName, btn]) => {
      btn.addEventListener('click', async () => {
        if (isBusy || !draftConfig) return;
        readFormIntoDraft();
        showError('');
        try {
          const updated = await window.prometheusOS.applyPreset(presetName, draftConfig);
          draftConfig = cloneJson(updated);
          syncFormFromConfig();
        } catch (err) {
          showError(err?.message || 'No se pudo aplicar el preset.');
        }
      });
    });

    // Bind sliders & toggles for instant readout + custom preset marking
    el.vmRamSlider.addEventListener('input', () => {
      const mb = Number(el.vmRamSlider.value) || 8192;
      el.vmRamValue.textContent = `${(mb / 1024).toFixed(1)} GiB (${mb} MiB)`;
      markCustomPreset();
    });
    el.vmVcpusSlider.addEventListener('input', () => {
      el.vmVcpusValue.textContent = `${el.vmVcpusSlider.value} vCPUs`;
      markCustomPreset();
    });
    el.vmThrottleToggle.addEventListener('change', () => {
      updateThrottleVisibility();
      markCustomPreset();
    });
    el.vmHugepagesToggle.addEventListener('change', markCustomPreset);
    el.vmPinningInput.addEventListener('input', markCustomPreset);
    el.vmBpsInput.addEventListener('input', markCustomPreset);
    el.vmIopsInput.addEventListener('input', markCustomPreset);

    const handleVmTargetChange = () => {
      resetInspectionState();
      updateActionButtons();
    };
    el.vmDistroInput.addEventListener('input', handleVmTargetChange);
    el.vmWslDirInput.addEventListener('input', handleVmTargetChange);

    el.nativeRamSlider.addEventListener('input', () => {
      el.nativeRamValue.textContent = `${el.nativeRamSlider.value} GiB`;
      markCustomPreset();
    });
    el.nativeThreadsSlider.addEventListener('input', () => {
      el.nativeThreadsValue.textContent = `${el.nativeThreadsSlider.value} threads`;
      markCustomPreset();
    });

    // On-demand VM inspection
    el.vmInspectBtn.addEventListener('click', async () => {
      if (isBusy) return;
      readFormIntoDraft();
      setBusy(true);
      showError('');
      el.vmInspectSummary.textContent = 'Inspeccionando WSL2, /dev/kvm, QEMU y disco existente...';
      try {
        const res = await window.prometheusOS.inspectVm(draftConfig.vm);
        renderInspection(res);
      } catch (err) {
        showError(err?.message || 'Error al inspeccionar WSL2.');
      } finally {
        setBusy(false);
      }
    });

    // Native file/directory pickers
    el.nativeBrowseBinaryBtn.addEventListener('click', async () => {
      const res = await window.prometheusOS.pickFile({ title: 'Seleccionar binario llama-server' });
      if (!res?.canceled && res?.path) {
        el.nativeBinaryInput.value = res.path;
      }
    });

    el.nativeBrowseDirBtn.addEventListener('click', async () => {
      const res = await window.prometheusOS.pickDirectory({ title: 'Añadir carpeta de modelos .gguf' });
      if (!res?.canceled && res?.path) {
        const existing = parseCsvList(el.nativeModelDirsInput.value);
        if (!existing.includes(res.path)) {
          existing.push(res.path);
          el.nativeModelDirsInput.value = existing.join(', ');
        }
      }
    });

    el.nativeBrowseModelBtn.addEventListener('click', async () => {
      const res = await window.prometheusOS.pickFile({
        title: 'Seleccionar modelo .gguf',
        filters: [{ name: 'GGUF Models', extensions: ['gguf'] }],
      });
      if (!res?.canceled && res?.path) {
        el.nativeSelectedModelInput.value = res.path;
      }
    });

    el.nativeBrowseDraftBtn.addEventListener('click', async () => {
      const res = await window.prometheusOS.pickFile({
        title: 'Seleccionar modelo draft especulativo (.gguf)',
        filters: [{ name: 'GGUF Models', extensions: ['gguf'] }],
      });
      if (!res?.canceled && res?.path) {
        el.nativeDraftModelInput.value = res.path;
      }
    });

    // Refresh hardware probe
    el.refreshHwBtn.addEventListener('click', async () => {
      if (isBusy) return;
      setBusy(true);
      try {
        const hw = await window.prometheusOS.probeHardware();
        renderHardware(hw);
        if (typeof callbacks.onHardwareUpdated === 'function') {
          callbacks.onHardwareUpdated(hw);
        }
      } catch (err) {
        showError(err?.message || 'Error al sondear hardware.');
      } finally {
        setBusy(false);
      }
    });

    // Primary / Reinstall / Save / Back buttons
    el.backBtn.addEventListener('click', () => {
      if (isBusy) return;
      if (typeof callbacks.onCancel === 'function') {
        callbacks.onCancel();
      }
    });

    el.saveOnlyBtn.addEventListener('click', () => handleSaveAndProceed({ saveOnly: true }));
    el.reinstallVmBtn.addEventListener('click', () => handleSaveAndProceed({ forceReinstall: true }));
    el.primaryBtn.addEventListener('click', () => handleSaveAndProceed({ forceReinstall: false }));

    function open({
      hardware,
      config,
      context = 'oobe',
      currentSubsystemState = 'OFF',
      activeSubsystemMode: runningMode = null,
      errorHint = '',
    } = {}) {
      modeContext = context;
      subsystemState = currentSubsystemState;
      const isSubsystemActive = subsystemState !== 'OFF' && subsystemState !== 'ERROR';
      activeSubsystemMode = isSubsystemActive ? (runningMode || null) : null;
      draftConfig = cloneJson(config);

      el.title.textContent = context === 'oobe'
        ? 'Prometheus OS // Instalación & BIOS Setup'
        : 'Prometheus OS // BIOS & Configuración de Hardware';
      el.subtitle.textContent = context === 'oobe'
        ? 'Hardware real detectado. Configura el subsistema operativo e instala o reutiliza Prometheus OS.'
        : 'Ajusta el modo de ejecución, asignación de memoria, hilos y rutas de modelos.';

      resetInspectionState();
      el.installLog.classList.add('hidden');
      el.installLog.replaceChildren();

      renderHardware(hardware);
      syncFormFromConfig();
      showError(errorHint || '');
    }

    function show() {
      el.root.classList.remove('hidden');
    }

    function hide() {
      el.root.classList.add('hidden');
    }

    return {
      open,
      show,
      hide,
      appendLog: appendInstallLog,
    };
  }

  return {
    createInstallerView,
  };
});
