(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (typeof window !== 'undefined') {
    window.PrometheusBootView = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const MAX_BOOT_LOG_LINES = 300;

  const STEP_LABELS_BY_MODE = {
    vm: [
      'POST Hardware',
      'Kernel / VM',
      'Guest SSH',
      'Model Discovery',
      'llama-server',
      'READY',
    ],
    native: [
      'POST Hardware',
      'Host Runtime',
      'Model Scan',
      'Regime Check',
      'llama-server',
      'READY',
    ],
    attach: [
      'POST Hardware',
      'Endpoint Parse',
      'Health Probe',
      'Attach API',
      'Verify Ready',
      'READY',
    ],
  };

  function formatGpuSummary(hardware) {
    const gpus = Array.isArray(hardware?.gpus) ? hardware.gpus : [];
    if (gpus.length === 0) {
      return '0 VRAM / CPU-only';
    }
    return gpus
      .map((g) => (Number.isFinite(Number(g.vram_mib)) ? `${g.name} (${g.vram_mib} MiB)` : g.name))
      .join(', ');
  }

  function formatIsaSummary(hardware) {
    const flags = Array.isArray(hardware?.cpu?.isa_flags) ? hardware.cpu.isa_flags : [];
    const interesting = flags.filter((f) => /^(avx512|avx2|fma|vnni|amx)/i.test(f));
    const isaStr = interesting.length > 0 ? interesting.slice(0, 4).join(' ') : (hardware?.cpu?.arch || '--');
    const wslAvail = hardware?.wsl?.available
      ? `WSL2 (${(hardware.wsl.distros || []).length || 1})`
      : 'WSL2 N/A';
    return `${wslAvail} · ${isaStr}`;
  }

  function formatAllocatedRam(config) {
    const mode = config?.mode || 'vm';
    if (mode === 'vm') {
      const ramMb = Number(config?.vm?.ramMb) || 8192;
      return `${(ramMb / 1024).toFixed(1)} GiB VM`;
    }
    if (mode === 'native') {
      const budget = Number(config?.native?.ramBudgetGib) || 8;
      return `${budget} GiB Presupuesto`;
    }
    return 'Externo';
  }

  function createBootView(callbacks = {}) {
    const el = {
      root: document.getElementById('bootView'),
      subtitle: document.getElementById('bootSubtitle'),
      modeBadge: document.getElementById('bootModeBadge'),
      targetBadge: document.getElementById('bootTargetBadge'),
      hwCpu: document.getElementById('bootHwCpu'),
      hwRam: document.getElementById('bootHwRam'),
      hwGpu: document.getElementById('bootHwGpu'),
      hwWsl: document.getElementById('bootHwWsl'),
      steps: [
        document.getElementById('bootStepPost'),
        document.getElementById('bootStepVm'),
        document.getElementById('bootStepSsh'),
        document.getElementById('bootStepModels'),
        document.getElementById('bootStepEngine'),
        document.getElementById('bootStepReady'),
      ],
      progressBar: document.getElementById('bootProgressBar'),
      consoleBox: document.getElementById('bootConsole'),
      errorPanel: document.getElementById('bootErrorPanel'),
      errorTitle: document.getElementById('bootErrorTitle'),
      errorMessage: document.getElementById('bootErrorMessage'),
      retryBtn: document.getElementById('bootRetryBtn'),
      openBiosBtn: document.getElementById('bootOpenBiosBtn'),
      installOsBtn: document.getElementById('bootInstallOsBtn'),
    };

    let currentMode = 'vm';
    let highestStepIndex = 0;

    el.retryBtn.addEventListener('click', () => {
      if (typeof callbacks.onRetry === 'function') {
        callbacks.onRetry();
      }
    });

    el.openBiosBtn.addEventListener('click', () => {
      if (typeof callbacks.onOpenBios === 'function') {
        callbacks.onOpenBios();
      }
    });

    el.installOsBtn.addEventListener('click', () => {
      if (typeof callbacks.onInstallOs === 'function') {
        callbacks.onInstallOs();
      }
    });

    function setProgress(percent) {
      const clamped = Math.max(0, Math.min(100, Math.round(percent)));
      el.progressBar.style.width = `${clamped}%`;
    }

    function applyStepLabels(mode) {
      const labels = STEP_LABELS_BY_MODE[mode] || STEP_LABELS_BY_MODE.vm;
      el.steps.forEach((stepEl, idx) => {
        const spans = stepEl.querySelectorAll('span');
        if (spans[1] && labels[idx]) {
          spans[1].textContent = labels[idx];
        }
      });
    }

    function setActiveStep(activeIdx, isError = false) {
      highestStepIndex = Math.max(highestStepIndex, activeIdx);
      el.steps.forEach((stepEl, idx) => {
        stepEl.classList.remove('active', 'done', 'error');
        if (idx < activeIdx) {
          stepEl.classList.add('done');
        } else if (idx === activeIdx) {
          stepEl.classList.add(isError ? 'error' : 'active');
        }
      });

      if (activeIdx >= el.steps.length - 1 && !isError) {
        el.steps.forEach((stepEl) => {
          stepEl.classList.remove('active', 'error');
          stepEl.classList.add('done');
        });
      }

      const pct = isError
        ? Math.max(12, Math.round((activeIdx / (el.steps.length - 1)) * 100))
        : Math.round((activeIdx / (el.steps.length - 1)) * 100);
      setProgress(pct);
    }

    function setHardwareReadout(hardware, config) {
      const cpu = hardware?.cpu || {};
      const proc = cpu.processor || cpu.arch || 'CPU';
      const cores = cpu.physical_cores && cpu.logical_cpus
        ? ` (${cpu.physical_cores}C/${cpu.logical_cpus}T)`
        : '';
      el.hwCpu.textContent = `${proc}${cores}`;

      const hostRam = Number.isFinite(Number(hardware?.ram_gib))
        ? `${Number(hardware.ram_gib).toFixed(1)} GiB`
        : '--';
      el.hwRam.textContent = `${hostRam} → ${formatAllocatedRam(config)}`;
      el.hwGpu.textContent = formatGpuSummary(hardware);
      el.hwWsl.textContent = formatIsaSummary(hardware);
    }

    function reset({ hardware, config, isReboot = false } = {}) {
      currentMode = config?.mode || 'vm';
      highestStepIndex = 0;

      applyStepLabels(currentMode);
      setHardwareReadout(hardware, config);

      el.modeBadge.textContent = `MODE: ${currentMode.toUpperCase()}`;
      if (currentMode === 'vm') {
        el.targetBadge.textContent = `${config?.vm?.vcpus || 6} vCPU · ${Math.round((config?.vm?.ramMb || 8192) / 1024)} GiB`;
      } else if (currentMode === 'native') {
        el.targetBadge.textContent = `${config?.native?.threads || 4} hilos · Host`;
      } else {
        el.targetBadge.textContent = config?.attach?.serverUrl || 'http://127.0.0.1:8080';
      }

      el.subtitle.textContent = isReboot
        ? 'Reiniciando Prometheus OS con la nueva asignación de hardware...'
        : 'Ejecutando POST y encendiendo el subsistema Prometheus OS...';

      el.consoleBox.replaceChildren();
      el.errorPanel.classList.add('hidden');
      el.installOsBtn.classList.add('hidden');
      setActiveStep(0, false);
      appendLog({
        ts: new Date().toISOString(),
        source: 'post',
        level: 'info',
        line: `POST hardware detectado: ${el.hwCpu.textContent} · RAM ${el.hwRam.textContent}`,
      });
    }

    function show() {
      el.root.classList.remove('hidden');
    }

    function hide() {
      el.root.classList.add('hidden');
    }

    function appendLog(entry) {
      const lineText = typeof entry === 'string'
        ? entry
        : `[${entry?.source || 'boot'}] ${entry?.line || ''}`;

      const row = document.createElement('div');
      row.textContent = lineText;
      el.consoleBox.appendChild(row);

      while (el.consoleBox.childElementCount > MAX_BOOT_LOG_LINES) {
        el.consoleBox.removeChild(el.consoleBox.firstElementChild);
      }
      el.consoleBox.scrollTop = el.consoleBox.scrollHeight;

      // Advance intermediate step cues from real QEMU/SSH/model log markers
      const rawLine = String(entry?.line || '');
      if (currentMode === 'vm') {
        if (rawLine.includes('Waiting for guest SSH')) {
          setActiveStep(Math.max(highestStepIndex, 2), false);
          el.subtitle.textContent = 'Esperando conectividad SSH con el kernel invitado...';
        } else if (rawLine.includes('scanning guest .gguf')) {
          setActiveStep(Math.max(highestStepIndex, 3), false);
        }
      }
    }

    function updateSubsystemState(snapshot) {
      if (!snapshot) return;
      const st = snapshot.state;

      if (st === 'BOOTING_VM') {
        setActiveStep(1, false);
        el.subtitle.textContent = 'Sincronizando scripts e iniciando kernel QEMU/KVM...';
      } else if (st === 'VM_ONLINE') {
        setActiveStep(3, false);
        el.subtitle.textContent = 'VM en línea · Descubriendo modelos .gguf...';
      } else if (st === 'STARTING_ENGINE') {
        setActiveStep(4, false);
        const modelLabel = snapshot.activeModel?.name ? ` (${snapshot.activeModel.name})` : '';
        el.subtitle.textContent = `Levantando motor llama-server${modelLabel}...`;
      } else if (st === 'READY') {
        setActiveStep(5, false);
        el.subtitle.textContent = 'Prometheus OS operativo · Entrando al Chat Workspace...';
      } else if (st === 'ERROR') {
        showError(snapshot.error);
      }
    }

    function showError(error) {
      const code = error?.code || 'boot_error';
      const message = error?.message || 'El subsistema no pudo completar el arranque.';
      setActiveStep(Math.max(1, highestStepIndex), true);
      el.subtitle.textContent = 'Arranque detenido · Se requiere acción del usuario.';
      el.errorTitle.textContent = `Fallo de Arranque (${code})`;
      el.errorMessage.textContent = message;
      el.errorPanel.classList.remove('hidden');

      if (code === 'needs_install') {
        el.installOsBtn.classList.remove('hidden');
      } else {
        el.installOsBtn.classList.add('hidden');
      }
    }

    return {
      show,
      hide,
      reset,
      appendLog,
      updateSubsystemState,
      showError,
    };
  }

  return {
    createBootView,
  };
});
