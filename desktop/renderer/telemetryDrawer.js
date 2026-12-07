(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (typeof window !== 'undefined') {
    window.PrometheusTelemetryDrawer = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const MAX_SPARK_POINTS = 24;
  const MAX_KERNEL_LOG_LINES = 400;

  function formatTimestamp(isoStr) {
    if (!isoStr) return '--:--:--';
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return '--:--:--';
    return d.toTimeString().slice(0, 8);
  }

  function createTelemetryDrawer(callbacks = {}) {
    const el = {
      drawer: document.getElementById('telemetryDrawer'),
      closeBtn: document.getElementById('drawerCloseBtn'),
      modeState: document.getElementById('telModeState'),
      hostRam: document.getElementById('telHostRam'),
      allocRam: document.getElementById('telAllocRam'),
      cpuLoad: document.getElementById('telCpuLoad'),
      tokValue: document.getElementById('telTokValue'),
      sparklineSvg: document.getElementById('telSparklineSvg'),
      flagChips: document.getElementById('telFlagChips'),
      kernelLogs: document.getElementById('telKernelLogs'),
      rebootBtn: document.getElementById('drawerRebootBtn'),
    };

    let isOpen = false;
    const tokHistory = [];

    function renderSparkline() {
      el.sparklineSvg.replaceChildren();
      if (tokHistory.length === 0) {
        el.tokValue.textContent = 'Sin muestras aún';
        return;
      }

      const latest = tokHistory[tokHistory.length - 1];
      el.tokValue.textContent = `${latest.toFixed(2)} tok/s`;

      const width = 260;
      const height = 44;
      const pad = 4;
      const minVal = Math.min(...tokHistory);
      const maxVal = Math.max(...tokHistory);
      const range = maxVal - minVal;

      const coords = tokHistory.map((val, idx) => {
        const x = tokHistory.length === 1
          ? width / 2
          : pad + (idx / (tokHistory.length - 1)) * (width - pad * 2);
        const norm = range > 0 ? (val - minVal) / range : 0.5;
        const y = height - pad - norm * (height - pad * 2);
        return { x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10 };
      });

      if (coords.length >= 2) {
        const poly = document.createElementNS(SVG_NS, 'polyline');
        poly.setAttribute('fill', 'none');
        poly.setAttribute('stroke', 'currentColor');
        poly.setAttribute('stroke-width', '2');
        poly.setAttribute('stroke-linecap', 'round');
        poly.setAttribute('stroke-linejoin', 'round');
        poly.setAttribute('points', coords.map((p) => `${p.x},${p.y}`).join(' '));
        el.sparklineSvg.appendChild(poly);
      }

      const lastPt = coords[coords.length - 1];
      const dot = document.createElementNS(SVG_NS, 'circle');
      dot.setAttribute('cx', String(lastPt.x));
      dot.setAttribute('cy', String(lastPt.y));
      dot.setAttribute('r', '3');
      dot.setAttribute('fill', 'currentColor');
      el.sparklineSvg.appendChild(dot);
    }

    function recordTokSample(tokPerSec) {
      if (typeof tokPerSec !== 'number' || !Number.isFinite(tokPerSec) || tokPerSec < 0) {
        return;
      }
      tokHistory.push(tokPerSec);
      if (tokHistory.length > MAX_SPARK_POINTS) {
        tokHistory.shift();
      }
      renderSparkline();
    }

    function renderFlags(snapshot) {
      el.flagChips.replaceChildren();
      const chips = [];

      if (snapshot?.regime?.badge) {
        chips.push(snapshot.regime.badge);
      }
      if (snapshot?.flags && typeof snapshot.flags === 'object') {
        for (const [k, v] of Object.entries(snapshot.flags)) {
          chips.push(`${k}=${v}`);
        }
      }

      if (chips.length === 0) {
        const empty = document.createElement('span');
        empty.className = 'flag-chip';
        empty.textContent = 'Sin flags activos';
        el.flagChips.appendChild(empty);
        return;
      }

      for (const label of chips) {
        const span = document.createElement('span');
        span.className = 'flag-chip';
        span.textContent = label;
        el.flagChips.appendChild(span);
      }
    }

    function updateTelemetry(snapshot) {
      if (!snapshot || typeof snapshot !== 'object') return;

      const modeStr = snapshot.mode ? String(snapshot.mode).toUpperCase() : '--';
      const stateStr = snapshot.state || 'OFF';
      el.modeState.textContent = `${modeStr} · ${stateStr}`;

      const host = snapshot.host || {};
      if (Number.isFinite(Number(host.usedRamGib)) && Number.isFinite(Number(host.totalRamGib))) {
        const pct = Number.isFinite(Number(host.ramUsagePct)) ? ` (${host.ramUsagePct}%)` : '';
        el.hostRam.textContent = `${host.usedRamGib} / ${host.totalRamGib} GiB${pct}`;
      } else {
        el.hostRam.textContent = '--';
      }

      el.allocRam.textContent = Number.isFinite(Number(snapshot.allocatedRamGib))
        ? `${Number(snapshot.allocatedRamGib).toFixed(1)} GiB`
        : '--';

      el.cpuLoad.textContent = typeof host.cpuLoadPct === 'number' && Number.isFinite(host.cpuLoadPct)
        ? `${host.cpuLoadPct.toFixed(1)}%`
        : '--';

      if (
        tokHistory.length === 0 &&
        typeof snapshot.lastTokPerSec === 'number' &&
        Number.isFinite(snapshot.lastTokPerSec)
      ) {
        recordTokSample(snapshot.lastTokPerSec);
      }

      renderFlags(snapshot);
    }

    function appendLog(entry) {
      const ts = formatTimestamp(entry?.ts);
      const source = entry?.source || 'kernel';
      const line = entry?.line || '';

      const row = document.createElement('div');
      row.textContent = `[${ts}] [${source}] ${line}`;
      el.kernelLogs.appendChild(row);

      while (el.kernelLogs.childElementCount > MAX_KERNEL_LOG_LINES) {
        el.kernelLogs.removeChild(el.kernelLogs.firstElementChild);
      }
      el.kernelLogs.scrollTop = el.kernelLogs.scrollHeight;
    }

    async function setOpen(nextOpen) {
      isOpen = Boolean(nextOpen);
      el.drawer.classList.toggle('collapsed', !isOpen);
      if (typeof callbacks.onVisibilityChange === 'function') {
        callbacks.onVisibilityChange(isOpen);
      }
      try {
        await window.prometheusOS.setTelemetryEnabled(isOpen);
      } catch {
        // Ignore transient IPC error if window is tearing down
      }
    }

    el.closeBtn.addEventListener('click', () => {
      setOpen(false);
    });

    el.rebootBtn.addEventListener('click', () => {
      if (typeof callbacks.onReboot === 'function') {
        callbacks.onReboot();
      }
    });

    renderSparkline();

    return {
      isOpen: () => isOpen,
      open: () => setOpen(true),
      close: () => setOpen(false),
      toggle: () => setOpen(!isOpen),
      updateTelemetry,
      recordTokSample,
      appendLog,
    };
  }

  return {
    createTelemetryDrawer,
  };
});
