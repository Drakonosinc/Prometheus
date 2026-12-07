'use strict';

const { describe, it, beforeEach, afterEach } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const {
  PRESETS,
  createDefaultConfig,
  applyPreset,
  ConfigStore,
} = require('../src/configStore');
const { SessionStore } = require('../src/sessionStore');

function makeTempDir() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'prometheus-desktop-test-'));
}

describe('ConfigStore & Presets', () => {
  let tmpDir;

  beforeEach(() => {
    tmpDir = makeTempDir();
  });

  afterEach(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('exports PRESETS with adaptive, extreme_lab, and custom keys', () => {
    assert.ok(PRESETS.adaptive);
    assert.ok(PRESETS.extreme_lab);
    assert.ok(PRESETS.custom);
  });

  it('createDefaultConfig generates mode-scoped sections and adaptive RAM from hardwareInfo.ram_gib', () => {
    const hw24 = {
      cpu: { physical_cores: 6, logical_cpus: 12 },
      ram_gib: 24,
      gpus: [],
      wsl: { available: true, distros: ['Ubuntu-22.04'] },
      recommended_threads: 6,
    };

    const cfg24 = createDefaultConfig(hw24);
    assert.equal(cfg24.schemaVersion, 1);
    assert.equal(cfg24.firstBootComplete, false);
    assert.equal(cfg24.mode, 'vm');
    assert.equal(cfg24.preset, 'adaptive');
    assert.equal(cfg24.skipBootAnim, false);

    // 24 GiB host -> adaptive 12 GiB (12288 MiB), NOT hardcoded 8192
    assert.equal(cfg24.vm.ramMb, 12288);
    assert.equal(cfg24.vm.vcpus, 6);
    assert.equal(cfg24.vm.wslDistro, 'Ubuntu-22.04');
    assert.ok(Array.isArray(cfg24.vm.guestModelDirs));
    assert.ok(Array.isArray(cfg24.vm.cachedModels));
    assert.ok('guestBinaryRamaA' in cfg24.vm);
    assert.ok('guestBinaryRamaB' in cfg24.vm);
    assert.ok('selectedModel' in cfg24.vm);
    assert.ok('draftModel' in cfg24.vm);
    assert.ok('sshPort' in cfg24.vm);
    assert.ok('apiPort' in cfg24.vm);

    assert.ok(cfg24.native);
    assert.equal(typeof cfg24.native.ramBudgetGib, 'number');
    assert.equal(cfg24.native.threads, 6);
    assert.ok(Array.isArray(cfg24.native.modelDirs));

    assert.ok(cfg24.attach);
    assert.match(cfg24.attach.serverUrl, /^http:\/\//);

    // Verify 32 GiB host scales differently as well
    const cfg32 = createDefaultConfig({ ram_gib: 32, cpu: { physical_cores: 8, logical_cpus: 16 } });
    assert.equal(cfg32.vm.ramMb, 16384);
  });

  it('applyPreset extreme_lab sets exact lab constants and caps vcpuPinning to host cores', () => {
    const hw12 = { ram_gib: 24, cpu: { physical_cores: 6, logical_cpus: 12 } };
    const base = createDefaultConfig(hw12);
    base.mode = 'native';

    const lab = applyPreset(base, 'extreme_lab', hw12);
    assert.equal(lab.preset, 'extreme_lab');
    assert.equal(lab.mode, 'vm');
    assert.equal(lab.vm.ramMb, 8192);
    assert.equal(lab.vm.vcpus, 6);
    assert.equal(lab.vm.throttleEnabled, true);
    assert.equal(lab.vm.bpsTotal, 167772160);
    assert.equal(lab.vm.iopsTotal, 150);
    assert.equal(lab.vm.enableHugepages, true);
    assert.equal(lab.vm.vcpuPinning, '0,2,4,6,8,10');

    // On an 8-logical-CPU host, pinning should cap to available cores < 8
    const hw8 = { ram_gib: 16, cpu: { physical_cores: 4, logical_cpus: 8 } };
    const lab8 = applyPreset(base, 'extreme_lab', hw8);
    assert.equal(lab8.vm.vcpuPinning, '0,2,4,6');

    // Switching back to adaptive restores hardware-scaled RAM and disables lab throttle
    const adaptive = applyPreset(lab, 'adaptive', hw12);
    assert.equal(adaptive.preset, 'adaptive');
    assert.equal(adaptive.vm.ramMb, 12288);
    assert.equal(adaptive.vm.throttleEnabled, false);
    assert.equal(adaptive.vm.enableHugepages, false);

    // Custom keeps current settings
    const custom = applyPreset(lab, 'custom', hw12);
    assert.equal(custom.preset, 'custom');
    assert.equal(custom.vm.ramMb, 8192);
  });

  it('ConfigStore save and load round-trip atomically and deep-merge missing fields', () => {
    const store = new ConfigStore(tmpDir);
    assert.equal(store.exists(), false);

    const hw = { ram_gib: 24, cpu: { physical_cores: 6, logical_cpus: 12 } };
    const cfg = createDefaultConfig(hw);
    cfg.firstBootComplete = true;
    cfg.vm.selectedModel = '/home/researcher/models/bonsai-27b.gguf';

    store.save(cfg);
    assert.equal(store.exists(), true);

    // Ensure no leftover .tmp files
    const files = fs.readdirSync(tmpDir);
    assert.equal(files.some((f) => f.endsWith('.tmp')), false);

    const loaded = store.load(hw);
    assert.equal(loaded.recoveredFromCorrupt, false);
    assert.equal(loaded.backupPath, null);
    assert.equal(loaded.config.firstBootComplete, true);
    assert.equal(loaded.config.vm.selectedModel, '/home/researcher/models/bonsai-27b.gguf');

    // Simulate an older partial config missing newer nested fields (and null nested section)
    fs.writeFileSync(
      path.join(tmpDir, 'config.json'),
      JSON.stringify({ schemaVersion: 1, mode: 'native', vm: null, native: { threads: 10 } }),
      'utf8'
    );
    const merged = store.load(hw);
    assert.equal(merged.recoveredFromCorrupt, false);
    assert.equal(merged.config.mode, 'native');
    assert.equal(merged.config.native.threads, 10);
    assert.equal(merged.config.vm.ramMb, 12288);
    assert.ok(merged.config.attach.serverUrl);
  });

  it('ConfigStore.load recovers cleanly from corrupt JSON by backing up file without throwing', () => {
    fs.writeFileSync(path.join(tmpDir, 'config.json'), '{corrupt json', 'utf8');
    const store = new ConfigStore(tmpDir);
    const hw = { ram_gib: 24, cpu: { physical_cores: 6, logical_cpus: 12 } };

    const result = store.load(hw);
    assert.equal(result.recoveredFromCorrupt, true);
    assert.ok(result.backupPath);
    assert.match(path.basename(result.backupPath), /^config\.json\.corrupt\./);
    assert.equal(fs.existsSync(result.backupPath), true);
    assert.equal(fs.readFileSync(result.backupPath, 'utf8'), '{corrupt json');
    assert.equal(result.config.vm.ramMb, 12288);
    assert.equal(result.config.firstBootComplete, false);
  });
});

describe('SessionStore', () => {
  let tmpDir;

  beforeEach(() => {
    tmpDir = makeTempDir();
  });

  afterEach(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('SessionStore.list recovers cleanly from corrupt JSON by backing up file without throwing', () => {
    fs.writeFileSync(path.join(tmpDir, 'sessions.json'), '{corrupt json', 'utf8');
    const store = new SessionStore(tmpDir);

    const sessions = store.list();
    assert.deepEqual(sessions, []);
    assert.equal(store.recoveredFromCorrupt, true);
    assert.ok(store.backupPath);
    assert.match(path.basename(store.backupPath), /^sessions\.json\.corrupt\./);
    assert.equal(fs.existsSync(store.backupPath), true);
    assert.equal(fs.readFileSync(store.backupPath, 'utf8'), '{corrupt json');
  });

  it('supports full CRUD with real metrics and newest-first ordering', () => {
    const store = new SessionStore(tmpDir);
    assert.deepEqual(store.list(), []);

    const s1 = store.create('Session One', '/models/a.gguf');
    const s2 = store.create('Session Two', '/models/b.gguf');

    assert.ok(s1.id);
    assert.equal(s1.title, 'Session One');
    assert.equal(s1.modelPath, '/models/a.gguf');
    assert.deepEqual(s1.messages, []);

    // Newest created session comes first
    let ordered = store.list();
    assert.equal(ordered.length, 2);
    assert.equal(ordered[0].id, s2.id);
    assert.equal(ordered[1].id, s1.id);

    // Appending a message to s1 bumps s1 to newest-first
    const updatedS1 = store.appendMessage(s1.id, {
      role: 'assistant',
      content: 'PTQ1_0 packs 5 trits per byte.',
      metrics: { tokPerSec: 4.35, ttftMs: 420, tokens: 42 },
    });
    assert.equal(updatedS1.messages.length, 1);
    assert.deepEqual(updatedS1.messages[0].metrics, {
      tokPerSec: 4.35,
      ttftMs: 420,
      tokens: 42,
    });

    ordered = store.list();
    assert.equal(ordered[0].id, s1.id);
    assert.equal(ordered[1].id, s2.id);

    const fetched = store.get(s1.id);
    assert.equal(fetched.messages[0].content, 'PTQ1_0 packs 5 trits per byte.');
    assert.equal(store.get('non-existent'), null);

    const renamed = store.rename(s2.id, 'Renamed Two');
    assert.equal(renamed.title, 'Renamed Two');
    assert.equal(store.get(s2.id).title, 'Renamed Two');

    const removed = store.remove(s1.id);
    assert.equal(removed, true);
    assert.equal(store.remove(s1.id), false);
    assert.equal(store.list().length, 1);
    assert.equal(store.list()[0].id, s2.id);

    // Verify no leftover .tmp files
    const files = fs.readdirSync(tmpDir);
    assert.equal(files.some((f) => f.endsWith('.tmp')), false);
  });
});
