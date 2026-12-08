'use strict';

const { describe, it, beforeEach, afterEach } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const { probeHostHardware, classifyRegime } = require('../src/hardwareProbe');
const { scanLocalModels, parseRemoteModelListing } = require('../src/modelScanner');

const GIB = 1024 ** 3;

function makeTempDir() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'prometheus-hw-models-test-'));
}

describe('HardwareProbe', () => {
  it('probeHostHardware parses mocked prometheus.py probe --json stdout', async () => {
    const sampleReport = {
      cpu: {
        os: 'Windows',
        arch: 'AMD64',
        processor: 'AMD Ryzen 5 5600X 6-Core Processor',
        physical_cores: 6,
        logical_cpus: 12,
        isa_flags: ['avx2', 'fma', 'f16c'],
      },
      ram_gib: 23.91,
      gpus: [{ name: 'NVIDIA GeForce RTX 3060', vram_mib: 12288 }],
      wsl: { available: true, distros: ['Ubuntu-22.04'] },
      recommended_threads: 6,
    };

    const calls = [];
    const fakeExecFile = (cmd, args, opts, cb) => {
      calls.push({ cmd, args, opts });
      cb(null, JSON.stringify(sampleReport), '');
    };

    const result = await probeHostHardware({
      repoRoot: 'F:\\fake\\repo',
      execFile: fakeExecFile,
    });

    assert.equal(calls.length, 1);
    assert.equal(calls[0].cmd, 'python');
    assert.deepEqual(calls[0].args, [path.join('F:\\fake\\repo', 'prometheus.py'), 'probe', '--json']);

    assert.equal(result.cpu.os, 'Windows');
    assert.equal(result.cpu.arch, 'AMD64');
    assert.equal(result.cpu.processor, 'AMD Ryzen 5 5600X 6-Core Processor');
    assert.equal(result.cpu.physical_cores, 6);
    assert.equal(result.cpu.logical_cpus, 12);
    assert.deepEqual(result.cpu.isa_flags, ['avx2', 'fma', 'f16c']);
    assert.equal(result.ram_gib, 23.91);
    assert.deepEqual(result.gpus, [{ name: 'NVIDIA GeForce RTX 3060', vram_mib: 12288 }]);
    assert.deepEqual(result.wsl, { available: true, distros: ['Ubuntu-22.04'] });
    assert.equal(result.recommended_threads, 6);
    assert.equal(result.probe_source, 'prometheus_py');
  });

  it('probeHostHardware normalizes boolean dict isa_flags emitted by prometheus.py into truthy flag array (Important 1)', async () => {
    const linuxReport = {
      cpu: {
        os: 'Linux',
        arch: 'x86_64',
        processor: 'AMD Ryzen 5 5600X 6-Core Processor',
        physical_cores: 6,
        logical_cpus: 12,
        isa_flags: {
          avx2: true,
          fma: true,
          f16c: true,
          avx512f: false,
          avx512bw: false,
          avx512_vnni: false,
          avx_vnni: false,
        },
      },
      ram_gib: 23.9,
      gpus: [],
      wsl: { available: false, distros: [] },
      recommended_threads: 6,
    };

    const result = await probeHostHardware({
      repoRoot: 'F:\\fake\\repo',
      execFile: (_cmd, _args, _opts, cb) => cb(null, JSON.stringify(linuxReport), ''),
    });

    assert.deepEqual(result.cpu.isa_flags, ['avx2', 'fma', 'f16c']);
    assert.equal(result.probe_source, 'prometheus_py');
  });

  it('probeHostHardware falls back cleanly to Node os metrics when execFile fails with ENOENT', async () => {
    const fakeExecFile = (_cmd, _args, _opts, cb) => {
      const err = new Error('spawn python ENOENT');
      err.code = 'ENOENT';
      cb(err, '', '');
    };

    const result = await probeHostHardware({
      repoRoot: 'F:\\fake\\repo',
      execFile: fakeExecFile,
    });

    assert.equal(typeof result.cpu.os, 'string');
    assert.ok(result.cpu.os.length > 0);
    assert.equal(result.cpu.arch, os.arch());
    assert.equal(result.cpu.logical_cpus, os.cpus().length);
    assert.ok(result.cpu.physical_cores >= 1);
    assert.ok(Array.isArray(result.cpu.isa_flags));
    assert.ok(result.ram_gib > 0);
    assert.deepEqual(result.gpus, []);
    assert.deepEqual(result.wsl, { available: false, distros: [] });
    assert.equal(result.recommended_threads, result.cpu.physical_cores);
    assert.equal(result.probe_source, 'node_os_fallback');
  });

  it('probeHostHardware falls back cleanly when Python emits invalid JSON', async () => {
    const fakeExecFile = (_cmd, _args, _opts, cb) => {
      cb(null, 'not-valid-json{', '');
    };

    const result = await probeHostHardware({
      repoRoot: 'F:\\fake\\repo',
      execFile: fakeExecFile,
    });

    assert.equal(result.probe_source, 'node_os_fallback');
    assert.ok(result.ram_gib > 0);
  });

  it('classifyRegime selects Rama A for 5.67 GiB model in 8.0 GiB VM', () => {
    const res = classifyRegime({
      modelBytes: Math.round(5.67 * GIB),
      allocatedRamGib: 8.0,
      mode: 'vm',
    });

    assert.equal(res.regime, 'rama_a_in_ram');
    assert.equal(res.fitsInRam, true);
    assert.equal(res.headroomGib, 1.48);
    assert.equal(res.badge, 'En RAM');
    assert.equal(res.badge.includes('Rama'), false);
    assert.deepEqual(res.recommendedEnv, {
      LLAMA_GDN_REPLAY_CPU: '1',
      A4B_PTQ1_FUSE_TAIL: '1',
    });
  });

  it('classifyRegime selects Rama B for 15.33 GiB model in 8.0 GiB VM', () => {
    const res = classifyRegime({
      modelBytes: Math.round(15.33 * GIB),
      allocatedRamGib: 8.0,
      mode: 'vm',
    });

    assert.equal(res.regime, 'rama_b_out_of_core');
    assert.equal(res.fitsInRam, false);
    assert.equal(res.headroomGib, -8.18);
    assert.equal(res.badge, 'Streaming Disco');
    assert.equal(res.badge.includes('Rama'), false);
    assert.deepEqual(res.recommendedEnv, {
      LLAMA_IO_URING: '1',
      DIP_KEEP: '1.0',
    });
  });

  it('classifyRegime selects Rama A for 15.33 GiB model in 24.0 GiB Host', () => {
    const res = classifyRegime({
      modelBytes: Math.round(15.33 * GIB),
      allocatedRamGib: 24.0,
      mode: 'native',
    });

    assert.equal(res.regime, 'rama_a_in_ram');
    assert.equal(res.fitsInRam, true);
    assert.equal(res.headroomGib, 7.82);
    assert.deepEqual(res.recommendedEnv, {
      LLAMA_GDN_REPLAY_CPU: '1',
      A4B_PTQ1_FUSE_TAIL: '1',
    });
  });

  it('classifyRegime selects Rama A for PQ2_0 6.87 GiB model in 8.0 GiB VM', () => {
    const res = classifyRegime({
      modelBytes: Math.round(6.87 * GIB),
      allocatedRamGib: 8.0,
      mode: 'vm',
    });

    assert.equal(res.regime, 'rama_a_in_ram');
    assert.equal(res.fitsInRam, true);
    assert.equal(res.headroomGib, 0.28);
  });

  it('classifyRegime treats exact 0.85 GiB headroom boundary as Rama A', () => {
    const res = classifyRegime({
      modelBytes: Math.round(7.15 * GIB),
      allocatedRamGib: 8.0,
      mode: 'vm',
    });

    assert.equal(res.regime, 'rama_a_in_ram');
    assert.equal(res.fitsInRam, true);
    assert.equal(res.headroomGib, 0);
  });
});

describe('ModelScanner', () => {
  let tmpDir;

  beforeEach(() => {
    tmpDir = makeTempDir();
  });

  afterEach(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('scanLocalModels discovers .gguf up to depth 2, ignores non-.gguf/depth 3, sorts, and records missingDirs without throwing', async () => {
    const sub1 = path.join(tmpDir, 'nested');
    const sub2 = path.join(sub1, 'too-deep');
    fs.mkdirSync(sub2, { recursive: true });

    const fileA = path.join(tmpDir, 'zeta-model.gguf');
    const fileB = path.join(sub1, 'alpha-model.GGUF');
    const ignoredTxt = path.join(tmpDir, 'readme.txt');
    const ignoredDeep = path.join(sub2, 'hidden-deep.gguf');

    fs.writeFileSync(fileA, Buffer.alloc(2048));
    fs.writeFileSync(fileB, Buffer.alloc(1024));
    fs.writeFileSync(ignoredTxt, 'not a model');
    fs.writeFileSync(ignoredDeep, Buffer.alloc(512));

    const missingPath = path.join(tmpDir, 'does-not-exist');
    const result = await scanLocalModels([tmpDir, missingPath]);

    assert.deepEqual(result.missingDirs, [missingPath]);
    assert.equal(result.models.length, 2);
    assert.equal(result.models[0].name, 'alpha-model.GGUF');
    assert.equal(result.models[0].path, fileB);
    assert.equal(result.models[0].sizeBytes, 1024);
    assert.equal(typeof result.models[0].sizeGib, 'number');
    assert.equal(typeof result.models[0].mtimeMs, 'number');

    assert.equal(result.models[1].name, 'zeta-model.gguf');
    assert.equal(result.models[1].path, fileA);
    assert.equal(result.models[1].sizeBytes, 2048);
  });

  it('parseRemoteModelListing handles empty output, spaces in paths, and ignores malformed lines', () => {
    assert.deepEqual(parseRemoteModelListing(''), []);
    assert.deepEqual(parseRemoteModelListing('   \n\r\n  '), []);
    assert.deepEqual(parseRemoteModelListing(null), []);

    const sampleOutput = [
      '16460461056\t/mnt/models/my folder/model-q4.gguf',
      'malformed-no-tab',
      'notanumber\t/mnt/models/bad.gguf',
      '12345\t/mnt/models/not-a-model.txt',
      '6088114176\t/home/prometheus/models/arbitrary-1bit.gguf',
      '999\t',
    ].join('\n');

    const parsed = parseRemoteModelListing(sampleOutput);
    assert.equal(parsed.length, 2);
    assert.deepEqual(parsed[0], {
      name: 'arbitrary-1bit.gguf',
      path: '/home/prometheus/models/arbitrary-1bit.gguf',
      sizeBytes: 6088114176,
      sizeGib: 5.67,
    });
    assert.deepEqual(parsed[1], {
      name: 'model-q4.gguf',
      path: '/mnt/models/my folder/model-q4.gguf',
      sizeBytes: 16460461056,
      sizeGib: 15.33,
    });
  });
});
