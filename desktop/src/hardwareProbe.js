'use strict';

const childProcess = require('node:child_process');
const os = require('node:os');
const path = require('node:path');

const GIB = 1024 ** 3;
const OS_KV_HEADROOM_GIB = 0.85;

function round2(value) {
  const rounded = Math.round(value * 100) / 100;
  return Object.is(rounded, -0) ? 0 : rounded;
}

/**
 * Invoke an injected or default execFile function, supporting both
 * Node callback style `(cmd, args, opts, cb)` and Promise-returning mocks.
 */
function runExecFile(execFileFn, cmd, args, opts) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const cb = (err, stdout, stderr) => {
      if (settled) return;
      settled = true;
      if (err) {
        reject(err);
        return;
      }
      resolve({ stdout: stdout || '', stderr: stderr || '' });
    };

    try {
      const maybePromise = execFileFn(cmd, args, opts, cb);
      if (maybePromise && typeof maybePromise.then === 'function') {
        maybePromise.then(
          (res) => {
            if (settled) return;
            settled = true;
            if (typeof res === 'string') {
              resolve({ stdout: res, stderr: '' });
            } else {
              resolve({
                stdout: (res && res.stdout) || '',
                stderr: (res && res.stderr) || '',
              });
            }
          },
          (err) => {
            if (settled) return;
            settled = true;
            reject(err);
          }
        );
      }
    } catch (err) {
      if (!settled) {
        settled = true;
        reject(err);
      }
    }
  });
}

function buildNodeOsFallback() {
  const cpus = os.cpus() || [];
  const logicalCpus = cpus.length > 0 ? cpus.length : 1;
  const physicalCores = Math.max(1, Math.floor(logicalCpus / 2));
  const processor = (cpus[0] && cpus[0].model ? String(cpus[0].model) : '').trim();

  return {
    cpu: {
      os: os.platform(),
      arch: os.arch(),
      processor,
      physical_cores: physicalCores,
      logical_cpus: logicalCpus,
      isa_flags: [],
    },
    ram_gib: round2(os.totalmem() / GIB),
    gpus: [],
    wsl: { available: false, distros: [] },
    recommended_threads: physicalCores,
    probe_source: 'node_os_fallback',
  };
}

function normalizeIsaFlags(rawFlags) {
  if (Array.isArray(rawFlags)) {
    return rawFlags.map(String);
  }
  if (rawFlags && typeof rawFlags === 'object') {
    return Object.entries(rawFlags)
      .filter(([, v]) => Boolean(v))
      .map(([k]) => String(k));
  }
  return [];
}

function normalizeProbeReport(raw) {
  const fallback = buildNodeOsFallback();
  const cpuIn = raw && typeof raw.cpu === 'object' && raw.cpu !== null ? raw.cpu : {};
  const wslIn = raw && typeof raw.wsl === 'object' && raw.wsl !== null ? raw.wsl : {};

  const logicalCpus = Number.isFinite(Number(cpuIn.logical_cpus)) && Number(cpuIn.logical_cpus) > 0
    ? Number(cpuIn.logical_cpus)
    : fallback.cpu.logical_cpus;
  const physicalCores = Number.isFinite(Number(cpuIn.physical_cores)) && Number(cpuIn.physical_cores) > 0
    ? Number(cpuIn.physical_cores)
    : Math.max(1, Math.floor(logicalCpus / 2));

  const gpus = Array.isArray(raw && raw.gpus)
    ? raw.gpus
        .filter((g) => g && typeof g === 'object' && g.name)
        .map((g) => ({
          name: String(g.name),
          vram_mib: Number.isFinite(Number(g.vram_mib)) ? Number(g.vram_mib) : null,
        }))
    : [];

  const recommendedThreads = Number.isFinite(Number(raw && raw.recommended_threads)) && Number(raw.recommended_threads) > 0
    ? Number(raw.recommended_threads)
    : physicalCores;

  return {
    cpu: {
      os: cpuIn.os ? String(cpuIn.os) : fallback.cpu.os,
      arch: cpuIn.arch ? String(cpuIn.arch) : fallback.cpu.arch,
      processor: cpuIn.processor ? String(cpuIn.processor) : fallback.cpu.processor,
      physical_cores: physicalCores,
      logical_cpus: logicalCpus,
      isa_flags: normalizeIsaFlags(cpuIn.isa_flags),
    },
    ram_gib: Number.isFinite(Number(raw && raw.ram_gib)) && Number(raw.ram_gib) > 0
      ? Number(raw.ram_gib)
      : fallback.ram_gib,
    gpus,
    wsl: {
      available: Boolean(wslIn.available),
      distros: Array.isArray(wslIn.distros) ? wslIn.distros.map(String) : [],
    },
    recommended_threads: recommendedThreads,
    probe_source: 'prometheus_py',
  };
}

/**
 * Probe host CPU, RAM, GPUs, and WSL availability via `prometheus.py probe --json`.
 * Falls back cleanly to Node `os` metrics if Python execution fails.
 */
async function probeHostHardware(options = {}) {
  const opts = options || {};
  const repoRoot = opts.repoRoot || path.resolve(__dirname, '..', '..');
  const execFileFn = opts.execFile || childProcess.execFile;
  const scriptPath = path.join(repoRoot, 'prometheus.py');

  try {
    const { stdout } = await runExecFile(
      execFileFn,
      'python',
      [scriptPath, 'probe', '--json'],
      { cwd: repoRoot, timeout: 10000 }
    );
    const parsed = JSON.parse(String(stdout || '').trim());
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return buildNodeOsFallback();
    }
    return normalizeProbeReport(parsed);
  } catch {
    return buildNodeOsFallback();
  }
}

/**
 * Classify inference regime (Rama A In-RAM vs Rama B Out-of-Core) using pure RAM budget math.
 * Reserves 0.85 GiB for OS + KV/GDN headroom (fits both PTQ1_0 5.67 GiB and PQ2_0 6.87 GiB in 8 GiB VM).
 */
function classifyRegime({ modelBytes, allocatedRamGib, mode: _mode } = {}) {
  const bytes = Number.isFinite(Number(modelBytes)) && Number(modelBytes) > 0
    ? Number(modelBytes)
    : 0;
  const ramGib = Number.isFinite(Number(allocatedRamGib)) && Number(allocatedRamGib) > 0
    ? Number(allocatedRamGib)
    : 0;

  const modelGib = bytes / GIB;
  const headroomGib = round2(ramGib - OS_KV_HEADROOM_GIB - modelGib);
  const fitsInRam = headroomGib >= 0;

  if (fitsInRam) {
    return {
      regime: 'rama_a_in_ram',
      badge: 'En RAM',
      fitsInRam: true,
      headroomGib,
      recommendedEnv: {
        LLAMA_GDN_REPLAY_CPU: '1',
        A4B_PTQ1_FUSE_TAIL: '1',
      },
    };
  }

  return {
    regime: 'rama_b_out_of_core',
    badge: 'Streaming Disco',
    fitsInRam: false,
    headroomGib,
    recommendedEnv: {
      LLAMA_IO_URING: '1',
      DIP_KEEP: '1.0',
    },
  };
}

module.exports = {
  probeHostHardware,
  classifyRegime,
  OS_KV_HEADROOM_GIB,
};
