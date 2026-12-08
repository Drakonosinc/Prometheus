'use strict';

const fs = require('node:fs');
const path = require('node:path');

const PRESETS = Object.freeze({
  adaptive: Object.freeze({
    id: 'adaptive',
    label: 'Adaptativo',
    description: 'Ajusta RAM y núcleos según el hardware real detectado en el host.',
  }),
  extreme_lab: Object.freeze({
    id: 'extreme_lab',
    label: 'Laboratorio Extremo',
    description: '8 GiB RAM, 6 vCPUs pineados, 0 VRAM, HDD 160 MiB/s · 150 IOPS y HugePages.',
    vm: Object.freeze({
      ramMb: 8192,
      vcpus: 6,
      throttleEnabled: true,
      bpsTotal: 167772160,
      iopsTotal: 150,
      enableHugepages: true,
      vcpuPinning: '0,2,4,6,8,10',
    }),
  }),
  custom: Object.freeze({
    id: 'custom',
    label: 'Personalizado',
    description: 'Control manual completo por modo de ejecución.',
  }),
});

function isPlainObject(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

function deepClone(value) {
  return JSON.parse(JSON.stringify(value));
}

function deepMerge(defaults, overrides) {
  if (!isPlainObject(defaults)) {
    return overrides !== undefined ? deepClone(overrides) : defaults;
  }
  const result = {};
  const src = isPlainObject(overrides) ? overrides : {};

  for (const key of Object.keys(defaults)) {
    const defVal = defaults[key];
    const ovVal = src[key];

    if (ovVal === undefined) {
      result[key] = deepClone(defVal);
    } else if (isPlainObject(defVal)) {
      result[key] = isPlainObject(ovVal) ? deepMerge(defVal, ovVal) : deepClone(defVal);
    } else if (Array.isArray(defVal)) {
      result[key] = Array.isArray(ovVal) ? deepClone(ovVal) : deepClone(defVal);
    } else {
      result[key] = deepClone(ovVal);
    }
  }

  for (const key of Object.keys(src)) {
    if (!(key in result) && src[key] !== undefined) {
      result[key] = deepClone(src[key]);
    }
  }

  return result;
}

function atomicWriteJson(filePath, data) {
  const dir = path.dirname(filePath);
  fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${filePath}.tmp`;
  const payload = `${JSON.stringify(data, null, 2)}\n`;
  try {
    fs.writeFileSync(tmpPath, payload, 'utf8');
    fs.renameSync(tmpPath, filePath);
  } catch (err) {
    try {
      if (fs.existsSync(tmpPath)) {
        fs.unlinkSync(tmpPath);
      }
    } catch {
      // Best-effort cleanup of failed temp file
    }
    throw err;
  }
}

function uniqueCorruptBackupPath(filePath) {
  const base = `${filePath}.corrupt.${Date.now()}`;
  if (!fs.existsSync(base)) {
    return base;
  }
  let counter = 1;
  while (fs.existsSync(`${base}-${counter}`)) {
    counter += 1;
  }
  return `${base}-${counter}`;
}

function readJsonWithRecovery(filePath, { validate, createFallback }) {
  if (!fs.existsSync(filePath)) {
    return {
      data: createFallback(),
      recoveredFromCorrupt: false,
      backupPath: null,
    };
  }

  try {
    const raw = fs.readFileSync(filePath, 'utf8');
    const parsed = JSON.parse(raw);
    if (!validate(parsed)) {
      throw new Error('JSON schema validation failed');
    }
    return {
      data: parsed,
      recoveredFromCorrupt: false,
      backupPath: null,
    };
  } catch {
    const backupPath = uniqueCorruptBackupPath(filePath);
    fs.renameSync(filePath, backupPath);
    const fallback = createFallback();
    atomicWriteJson(filePath, fallback);
    return {
      data: fallback,
      recoveredFromCorrupt: true,
      backupPath,
    };
  }
}

function computeAdaptiveVmRamMb(hardwareInfo) {
  const ramGib = Number(hardwareInfo?.ram_gib);
  if (Number.isFinite(ramGib) && ramGib > 0) {
    const halfMib = Math.round((ramGib * 0.5 * 1024) / 512) * 512;
    return Math.max(2048, halfMib);
  }
  return 8192;
}

function computeAdaptiveVcpus(hardwareInfo) {
  const phys = Number(hardwareInfo?.cpu?.physical_cores) || Number(hardwareInfo?.recommended_threads);
  if (Number.isFinite(phys) && phys > 0) {
    return Math.max(2, Math.min(Math.floor(phys), 16));
  }
  const logical = Number(hardwareInfo?.cpu?.logical_cpus);
  if (Number.isFinite(logical) && logical > 0) {
    return Math.max(2, Math.min(Math.floor(logical / 2) || 2, 16));
  }
  return 4;
}

function computeExtremeLabPinning(hardwareInfo) {
  const desired = [0, 2, 4, 6, 8, 10];
  const logical = Number(hardwareInfo?.cpu?.logical_cpus);
  if (Number.isFinite(logical) && logical > 0) {
    const capped = desired.filter((cpuIdx) => cpuIdx < logical);
    return capped.length > 0 ? capped.join(',') : '0';
  }
  return desired.join(',');
}

function pickDefaultWslDistro(hardwareInfo) {
  const distros = hardwareInfo?.wsl?.distros;
  if (Array.isArray(distros) && distros.length > 0) {
    if (distros.includes('Ubuntu-22.04')) {
      return 'Ubuntu-22.04';
    }
    return String(distros[0]);
  }
  return 'Ubuntu-22.04';
}

function createDefaultConfig(hardwareInfo = {}) {
  const ramGib = Number(hardwareInfo?.ram_gib);
  const nativeBudget = Number.isFinite(ramGib) && ramGib > 0
    ? Math.max(2, Math.round(ramGib * 0.75 * 10) / 10)
    : 8;
  const nativeThreads = Number(hardwareInfo?.recommended_threads)
    || Number(hardwareInfo?.cpu?.physical_cores)
    || 4;
  const hasDiscreteGpu = Array.isArray(hardwareInfo?.gpus)
    && hardwareInfo.gpus.some((g) => Number(g?.vram_mib) >= 2048);

  return {
    schemaVersion: 1,
    firstBootComplete: false,
    mode: 'vm',
    preset: 'adaptive',
    skipBootAnim: false,
    vm: {
      wslDistro: pickDefaultWslDistro(hardwareInfo),
      wslDir: '/root/prometheus',
      ramMb: computeAdaptiveVmRamMb(hardwareInfo),
      vcpus: computeAdaptiveVcpus(hardwareInfo),
      throttleEnabled: false,
      bpsTotal: 167772160,
      iopsTotal: 150,
      enableHugepages: false,
      vcpuPinning: '',
      sshPort: 2222,
      apiPort: 8080,
      guestBinaryRamaA: '/home/researcher/llama_prism_p250/build/bin/llama-server',
      guestBinaryRamaB: '',
      shutdownWslOnExit: true,
      guestModelDirs: ['/home/researcher/models', '/opt/models'],
      selectedModel: '',
      draftModel: '',
      cachedModels: [],
    },
    native: {
      ramBudgetGib: nativeBudget,
      threads: nativeThreads,
      gpuLayers: hasDiscreteGpu ? 99 : 0,
      apiPort: 8080,
      binaryPath: '',
      modelDirs: [],
      selectedModel: '',
      draftModel: '',
    },
    attach: {
      serverUrl: 'http://127.0.0.1:8080',
    },
  };
}

function applyPreset(config, presetName, hardwareInfo = {}) {
  if (!Object.prototype.hasOwnProperty.call(PRESETS, presetName)) {
    throw new Error(`Unknown preset: ${presetName}`);
  }

  const defaults = createDefaultConfig(hardwareInfo);
  const next = deepMerge(defaults, config);
  next.preset = presetName;

  if (presetName === 'extreme_lab') {
    next.mode = 'vm';
    next.vm.ramMb = PRESETS.extreme_lab.vm.ramMb;
    next.vm.vcpus = PRESETS.extreme_lab.vm.vcpus;
    next.vm.throttleEnabled = PRESETS.extreme_lab.vm.throttleEnabled;
    next.vm.bpsTotal = PRESETS.extreme_lab.vm.bpsTotal;
    next.vm.iopsTotal = PRESETS.extreme_lab.vm.iopsTotal;
    next.vm.enableHugepages = PRESETS.extreme_lab.vm.enableHugepages;
    next.vm.vcpuPinning = computeExtremeLabPinning(hardwareInfo);
  } else if (presetName === 'adaptive') {
    next.vm.ramMb = defaults.vm.ramMb;
    next.vm.vcpus = defaults.vm.vcpus;
    next.vm.throttleEnabled = false;
    next.vm.enableHugepages = false;
    next.vm.vcpuPinning = '';
    next.native.ramBudgetGib = defaults.native.ramBudgetGib;
    next.native.threads = defaults.native.threads;
  }

  return next;
}

class ConfigStore {
  constructor(baseDir) {
    this.baseDir = baseDir;
    this.filePath = path.join(baseDir, 'config.json');
  }

  exists() {
    return fs.existsSync(this.filePath);
  }

  load(hardwareInfo = {}) {
    const defaults = createDefaultConfig(hardwareInfo);
    const result = readJsonWithRecovery(this.filePath, {
      validate: (parsed) => isPlainObject(parsed),
      createFallback: () => deepClone(defaults),
    });

    return {
      config: deepMerge(defaults, result.data),
      recoveredFromCorrupt: result.recoveredFromCorrupt,
      backupPath: result.backupPath,
    };
  }

  save(config) {
    if (!isPlainObject(config)) {
      throw new Error('ConfigStore.save expects a configuration object');
    }
    atomicWriteJson(this.filePath, config);
  }
}

module.exports = {
  PRESETS,
  createDefaultConfig,
  applyPreset,
  ConfigStore,
  atomicWriteJson,
  readJsonWithRecovery,
  deepClone,
  isPlainObject,
};
