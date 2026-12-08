'use strict';

const { describe, it, beforeEach, afterEach } = require('node:test');
const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const { STATES, SubsystemManager } = require('../src/subsystemManager');
const { createDefaultConfig, applyPreset } = require('../src/configStore');

const GIB = 1024 ** 3;

function makeTempDir() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'prometheus-subsystem-test-'));
}

function createFakeChild({
  code = 0,
  signal = null,
  stdoutLines = [],
  stderrLines = [],
  stayAlive = false,
  ignoreSigterm = false,
  delayMs = 5,
  onKill = null,
} = {}) {
  const child = new EventEmitter();
  child.stdout = new EventEmitter();
  child.stderr = new EventEmitter();
  child.killed = false;
  child.exitCode = null;
  let closed = false;
  let timer = null;

  const finish = (exitCode, exitSignal = null) => {
    if (closed) return;
    closed = true;
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
    child.exitCode = exitCode;
    child.emit('exit', exitCode, exitSignal);
    child.emit('close', exitCode, exitSignal);
  };

  child.kill = (sig = 'SIGTERM') => {
    child.killed = true;
    if (onKill) {
      onKill(sig);
    }
    if (!ignoreSigterm || sig === 'SIGKILL') {
      setImmediate(() => finish(null, sig));
    }
    return true;
  };

  setImmediate(() => {
    for (const line of stdoutLines) {
      child.stdout.emit('data', Buffer.from(`${line}\n`, 'utf8'));
    }
    for (const line of stderrLines) {
      child.stderr.emit('data', Buffer.from(`${line}\n`, 'utf8'));
    }
    if (!stayAlive) {
      timer = setTimeout(() => finish(code, signal), delayMs);
    }
  });

  return child;
}

function makeExtremeVmConfig() {
  const hw = {
    ram_gib: 24,
    cpu: { physical_cores: 6, logical_cpus: 12 },
    wsl: { available: true, distros: ['Ubuntu-22.04'] },
  };
  const cfg = applyPreset(createDefaultConfig(hw), 'extreme_lab', hw);
  return cfg;
}

describe('SubsystemManager', () => {
  let tmpDir;

  beforeEach(() => {
    tmpDir = makeTempDir();
  });

  afterEach(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('exports all required STATES and initializes in OFF state', () => {
    const expectedStates = [
      'OFF',
      'INSTALLING_OS',
      'BOOTING_VM',
      'VM_ONLINE',
      'STARTING_ENGINE',
      'READY',
      'RELOADING_MODEL',
      'SHUTTING_DOWN',
      'ERROR',
    ];
    for (const s of expectedStates) {
      assert.equal(STATES[s], s);
    }

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: () => { throw new Error('unexpected spawn'); },
      execFn: () => { throw new Error('unexpected exec'); },
      fetchFn: () => { throw new Error('unexpected fetch'); },
    });

    const state = mgr.getState();
    assert.equal(state.state, STATES.OFF);
    assert.equal(state.vmStartedByApp, false);
    assert.equal(state.activeModel, null);
    assert.equal(state.serverUrl, null);
    assert.equal(state.regime, null);
    assert.equal(state.error, null);
  });

  it('inspectVmInstallation reports missingPrereqs (kvm, qemu-system-x86_64) and diskExists=true when qcow2 is present', async () => {
    const execCalls = [];
    const execFn = (cmd, args, opts, cb) => {
      execCalls.push({ cmd, args, opts });
      cb(
        null,
        ['WSL_OK=1', 'KVM_OK=0', 'QEMU_OK=0', 'DISK_EXISTS=1'].join('\n'),
        ''
      );
    };

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      execFn,
      spawnFn: () => { throw new Error('unexpected spawn'); },
      fetchFn: () => { throw new Error('unexpected fetch'); },
    });

    const vmCfg = { wslDistro: 'Ubuntu-22.04', wslDir: '/root/prometheus' };
    const result = await mgr.inspectVmInstallation(vmCfg);

    assert.equal(execCalls.length, 1);
    assert.equal(execCalls[0].cmd, 'wsl');
    assert.ok(execCalls[0].args.includes('-d'));
    assert.ok(execCalls[0].args.includes('Ubuntu-22.04'));
    assert.ok(execCalls[0].args.includes('-u'));
    assert.ok(execCalls[0].args.includes('root'));

    assert.equal(result.wslOk, true);
    assert.equal(result.kvmOk, false);
    assert.equal(result.qemuOk, false);
    assert.equal(result.diskExists, true);
    assert.equal(result.wslDir, '/root/prometheus');
    assert.deepEqual(result.missingPrereqs, ['kvm', 'qemu-system-x86_64']);
  });

  it('inspectVmInstallation handles WSL missing/ENOENT without throwing', async () => {
    const execFn = (_cmd, _args, _opts, cb) => {
      const err = new Error('spawn wsl ENOENT');
      err.code = 'ENOENT';
      cb(err, '', '');
    };

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      execFn,
      spawnFn: () => { throw new Error('unexpected spawn'); },
      fetchFn: () => { throw new Error('unexpected fetch'); },
    });

    const result = await mgr.inspectVmInstallation({ wslDistro: 'Ubuntu-22.04', wslDir: '/root/prometheus' });
    assert.equal(result.wslOk, false);
    assert.equal(result.kvmOk, false);
    assert.equal(result.qemuOk, false);
    assert.equal(result.diskExists, false);
    assert.ok(result.missingPrereqs.includes('wsl'));
  });

  it('installVmOs with diskExists=true and forceReinstall=false uses existing disk without calling provision.sh', async () => {
    const spawnCalls = [];
    const logs = [];
    const execFn = (_cmd, _args, _opts, cb) => {
      cb(null, ['WSL_OK=1', 'KVM_OK=1', 'QEMU_OK=1', 'DISK_EXISTS=1'].join('\n'), '');
    };
    const spawnFn = (cmd, args, opts) => {
      spawnCalls.push({ cmd, args, opts });
      return createFakeChild({ code: 0, stdoutLines: ['[+] sync ok'] });
    };

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      execFn,
      spawnFn,
      fetchFn: () => { throw new Error('unexpected fetch'); },
      onLog: (entry) => logs.push(entry),
    });

    const res = await mgr.installVmOs(
      { wslDistro: 'Ubuntu-22.04', wslDir: '/root/prometheus' },
      { forceReinstall: false }
    );

    assert.equal(res.ok, true);
    assert.equal(res.usedExisting, true);
    const joinedCmds = spawnCalls.map((c) => `${c.cmd} ${c.args.join(' ')}`);
    assert.equal(joinedCmds.some((s) => s.includes('provision.sh')), false);
    assert.equal(mgr.getState().state, STATES.OFF);
  });

  it('installVmOs with diskExists=false runs sync_to_wsl.sh then provision.sh via wsl -u root and emits INSTALLING_OS logs', async () => {
    const spawnCalls = [];
    const logs = [];
    const states = [];
    const execFn = (_cmd, _args, _opts, cb) => {
      cb(null, ['WSL_OK=1', 'KVM_OK=1', 'QEMU_OK=1', 'DISK_EXISTS=0'].join('\n'), '');
    };
    const spawnFn = (cmd, args, opts) => {
      spawnCalls.push({ cmd, args, opts });
      const line = args.join(' ').includes('provision.sh')
        ? '=== [6/6] ¡Aprovisionamiento de la VM completado con éxito! ==='
        : '=== Sincronizando Prometheus hacia filesystem nativo WSL2 ===';
      return createFakeChild({ code: 0, stdoutLines: [line] });
    };

    const mgr = new SubsystemManager({
      repoRoot: 'F:\\codigos de programacion\\Prometheus',
      execFn,
      spawnFn,
      fetchFn: () => { throw new Error('unexpected fetch'); },
      onState: (s) => states.push(s.state),
      onLog: (entry) => logs.push(entry),
    });

    const res = await mgr.installVmOs(
      { wslDistro: 'Ubuntu-22.04', wslDir: '/root/prometheus' },
      { forceReinstall: false }
    );

    assert.equal(res.ok, true);
    assert.equal(res.usedExisting, false);
    assert.equal(spawnCalls.length, 2);

    const call0 = `${spawnCalls[0].cmd} ${spawnCalls[0].args.join(' ')}`;
    const call1 = `${spawnCalls[1].cmd} ${spawnCalls[1].args.join(' ')}`;
    assert.match(call0, /^wsl -d Ubuntu-22\.04 -u root/);
    assert.ok(call0.includes('sync_to_wsl.sh'));
    assert.match(call1, /^wsl -d Ubuntu-22\.04 -u root/);
    assert.ok(call1.includes('provision.sh'));

    assert.ok(states.includes(STATES.INSTALLING_OS));
    const installLogs = logs.filter((l) => l.state === STATES.INSTALLING_OS);
    assert.ok(installLogs.length >= 2);
    assert.ok(installLogs.some((l) => l.line.includes('Sincronizando')));
    assert.ok(installLogs.some((l) => l.line.includes('Aprovisionamiento')));
    assert.equal(mgr.getState().state, STATES.OFF);
  });

  it('boot in native mode with missing .gguf transitions to ERROR with model_missing without spawning any process', async () => {
    let spawnCount = 0;
    const states = [];
    const cfg = createDefaultConfig({ ram_gib: 24, cpu: { physical_cores: 6, logical_cpus: 12 } });
    cfg.mode = 'native';
    cfg.native.binaryPath = path.join(tmpDir, 'llama-server.exe');
    fs.writeFileSync(cfg.native.binaryPath, 'fake-binary');
    cfg.native.selectedModel = path.join(tmpDir, 'deleted-model.gguf');

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: () => {
        spawnCount += 1;
        return createFakeChild({ code: 0 });
      },
      execFn: () => { throw new Error('unexpected exec'); },
      fetchFn: () => { throw new Error('unexpected fetch'); },
      onState: (s) => states.push(s),
    });

    const res = await mgr.boot(cfg);
    assert.equal(res.ok, false);
    assert.equal(spawnCount, 0);
    assert.equal(mgr.getState().state, STATES.ERROR);
    assert.equal(mgr.getState().error.code, 'model_missing');
    assert.ok(states.some((s) => s.state === STATES.ERROR && s.error?.code === 'model_missing'));
  });

  it('boot in vm mode passes exact env vars, reaches READY, and switchModel reloads engine without stop_vm.sh or run_vm.sh', async () => {
    const cfg = makeExtremeVmConfig();
    const model1Path = '/home/researcher/models/Ternary-Bonsai-2-27B-PTQ1_0.gguf';
    const model2Path = '/home/researcher/models/Qwen3.5-4B-Q4_K_M.gguf';
    const model1Bytes = Math.round(5.67 * GIB);
    const model2Bytes = Math.round(2.7 * GIB);
    cfg.vm.selectedModel = model1Path;

    const spawnCalls = [];
    const execCalls = [];
    const states = [];
    let healthCount = 0;
    let currentEngineChild = null;

    const spawnFn = (cmd, args, opts) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      spawnCalls.push({ cmd, args, opts, cmdStr });

      if (cmdStr.includes('llama-server')) {
        const child = createFakeChild({
          code: 0,
          stdoutLines: ['main: server is listening on http://0.0.0.0:8080'],
          stayAlive: true,
        });
        currentEngineChild = child;
        return child;
      }

      return createFakeChild({ code: 0, stdoutLines: [`[+] ok: ${cmdStr}`] });
    };

    const execFn = (cmd, args, opts, cb) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      execCalls.push({ cmd, args, opts, cmdStr });

      if (cmdStr.includes('find ')) {
        cb(null, `${model1Bytes}\t${model1Path}\n${model2Bytes}\t${model2Path}\n`, '');
        return;
      }
      if (cmdStr.includes('stat -c') && cmdStr.includes(model2Path)) {
        cb(null, `${model2Bytes}\n`, '');
        return;
      }
      if (cmdStr.includes('researcher@localhost true')) {
        cb(null, '', '');
        return;
      }
      cb(null, '', '');
    };

    const fetchFn = async (url) => {
      assert.equal(url, 'http://127.0.0.1:8080/health');
      healthCount += 1;
      return { ok: true, status: 200, json: async () => ({ status: 'ok' }) };
    };

    const mgr = new SubsystemManager({
      repoRoot: 'F:\\codigos de programacion\\Prometheus',
      spawnFn,
      execFn,
      fetchFn,
      sshPollMs: 5,
      healthPollMs: 5,
      onState: (s) => states.push(s.state),
    });

    const bootRes = await mgr.boot(cfg);
    assert.equal(bootRes.ok, true);
    assert.equal(bootRes.serverUrl, 'http://127.0.0.1:8080');
    assert.equal(bootRes.models.length, 2);
    assert.equal(mgr.getState().state, STATES.READY);
    assert.equal(mgr.getState().vmStartedByApp, true);
    assert.equal(mgr.getState().activeModel.path, model1Path);
    assert.equal(mgr.getState().regime.regime, 'rama_a_in_ram');
    assert.ok(healthCount >= 1);

    const allSpawnStrs = spawnCalls.map((c) => c.cmdStr);
    const hugepagesCall = allSpawnStrs.find((s) => s.includes('setup_hugepages.sh'));
    assert.ok(hugepagesCall, 'expected setup_hugepages.sh to run when enableHugepages is true');
    assert.ok(hugepagesCall.includes('RAM_MB=8192'));

    const runVmCall = allSpawnStrs.find((s) => s.includes('run_vm.sh'));
    assert.ok(runVmCall, 'expected run_vm.sh to run');
    assert.ok(runVmCall.includes('RAM_MB=8192'));
    assert.ok(runVmCall.includes('VCPU_CORES=6'));
    assert.ok(runVmCall.includes('THROTTLE_ENABLED=1'));
    assert.ok(runVmCall.includes('API_PORT=8080'));
    assert.ok(runVmCall.includes('ENABLE_HUGEPAGES=1'));
    assert.ok(runVmCall.includes('DAEMON=1'));

    const firstEngineCall = allSpawnStrs.find((s) => s.includes('llama-server'));
    assert.ok(firstEngineCall);
    assert.ok(firstEngineCall.includes('LLAMA_GDN_REPLAY_CPU=1'));
    assert.ok(firstEngineCall.includes('A4B_PTQ1_FUSE_TAIL=1'));
    assert.ok(firstEngineCall.includes('--host 0.0.0.0 --port 8080'));
    assert.ok(firstEngineCall.includes(model1Path));

    // Hot-swap model without touching QEMU
    const spawnCountBeforeSwitch = spawnCalls.length;
    const execCountBeforeSwitch = execCalls.length;
    const statesBeforeSwitch = states.length;

    const switchRes = await mgr.switchModel(cfg, model2Path, '');
    assert.equal(switchRes.ok, true);
    assert.equal(mgr.getState().state, STATES.READY);
    assert.equal(mgr.getState().activeModel.path, model2Path);

    const switchStates = states.slice(statesBeforeSwitch);
    assert.ok(switchStates.includes(STATES.RELOADING_MODEL));
    assert.equal(switchStates[switchStates.length - 1], STATES.READY);

    const postSwitchSpawn = spawnCalls.slice(spawnCountBeforeSwitch).map((c) => c.cmdStr);
    const postSwitchExec = execCalls.slice(execCountBeforeSwitch).map((c) => c.cmdStr);
    const allPostSwitch = [...postSwitchSpawn, ...postSwitchExec];

    assert.equal(allPostSwitch.some((s) => s.includes('stop_vm.sh')), false);
    assert.equal(allPostSwitch.some((s) => s.includes('run_vm.sh')), false);
    assert.equal(allPostSwitch.some((s) => s.includes('wsl --shutdown')), false);
    assert.ok(postSwitchSpawn.some((s) => s.includes('llama-server') && s.includes(model2Path)));

    if (currentEngineChild && !currentEngineChild.killed) {
      currentEngineChild.kill();
    }
  });

  it('calling shutdown() twice concurrently while boot() is in BOOTING_VM aborts boot and runs stop_vm.sh, fstrim, and wsl --shutdown exactly once', async () => {
    const cfg = makeExtremeVmConfig();
    const execCalls = [];
    let stalledBootChild = null;
    let bootStartedResolve;
    const bootStarted = new Promise((r) => { bootStartedResolve = r; });

    const spawnFn = (cmd, args) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      if (cmdStr.includes('run_vm.sh')) {
        stalledBootChild = createFakeChild({ stayAlive: true });
        bootStartedResolve();
        return stalledBootChild;
      }
      return createFakeChild({ code: 0 });
    };

    const execFn = (cmd, args, opts, cb) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      execCalls.push({ cmd, args, cmdStr });
      setTimeout(() => cb(null, '', ''), 15);
    };

    const mgr = new SubsystemManager({
      repoRoot: 'F:\\codigos de programacion\\Prometheus',
      spawnFn,
      execFn,
      fetchFn: async () => ({ ok: true, status: 200 }),
    });

    const bootPromise = mgr.boot(cfg);
    await bootStarted;
    assert.equal(mgr.getState().state, STATES.BOOTING_VM);

    // Concurrent duplicate shutdown calls (Review Focus #2)
    await Promise.all([mgr.shutdown(), mgr.shutdown()]);
    const bootResult = await bootPromise;

    assert.equal(bootResult.ok, false);
    assert.equal(bootResult.aborted, true);
    assert.equal(stalledBootChild.killed, true);
    assert.equal(mgr.getState().state, STATES.OFF);
    assert.equal(mgr.getState().vmStartedByApp, false);

    const stopCalls = execCalls.filter((c) => c.cmdStr.includes('stop_vm.sh'));
    const fstrimCalls = execCalls.filter((c) => c.cmdStr.includes('fstrim -v /'));
    const wslShutdownCalls = execCalls.filter((c) => c.cmd === 'wsl' && c.args.includes('--shutdown'));

    assert.equal(stopCalls.length, 1);
    assert.equal(fstrimCalls.length, 1);
    assert.equal(wslShutdownCalls.length, 1);

    // Subsequent shutdown when already OFF is a clean no-op
    await mgr.shutdown();
    assert.equal(execCalls.filter((c) => c.cmdStr.includes('stop_vm.sh')).length, 1);
    assert.equal(execCalls.filter((c) => c.cmd === 'wsl' && c.args.includes('--shutdown')).length, 1);
  });

  it('boot in vm mode with Rama B model and guestBinaryRamaB launches guestBinaryRamaB with LLAMA_IO_URING=1 and DIP_KEEP=1.0', async () => {
    const cfg = makeExtremeVmConfig();
    const ramaBModel = '/home/researcher/models/Large-27B-Q4_K_M.gguf';
    const ramaBBytes = Math.round(15.33 * GIB);
    cfg.vm.guestBinaryRamaB = '/home/researcher/llama_iouring/build/bin/llama-server';
    cfg.vm.selectedModel = ramaBModel;

    const spawnCalls = [];
    const spawnFn = (cmd, args) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      spawnCalls.push(cmdStr);
      if (cmdStr.includes(cfg.vm.guestBinaryRamaB)) {
        return createFakeChild({ stayAlive: true });
      }
      return createFakeChild({ code: 0 });
    };

    const execFn = (cmd, args, _opts, cb) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      if (cmdStr.includes('find ')) {
        cb(null, `${ramaBBytes}\t${ramaBModel}\n`, '');
        return;
      }
      cb(null, '', '');
    };

    const mgr = new SubsystemManager({
      repoRoot: 'F:\\codigos de programacion\\Prometheus',
      spawnFn,
      execFn,
      fetchFn: async () => ({ ok: true, status: 200 }),
      sshPollMs: 5,
      healthPollMs: 5,
    });

    const res = await mgr.boot(cfg);
    assert.equal(res.ok, true);
    assert.equal(mgr.getState().state, STATES.READY);
    assert.equal(mgr.getState().regime.regime, 'rama_b_out_of_core');

    const engineLaunch = spawnCalls.find((s) => s.includes(cfg.vm.guestBinaryRamaB));
    assert.ok(engineLaunch, 'expected guestBinaryRamaB to be launched');
    assert.ok(engineLaunch.includes('LLAMA_IO_URING=1'));
    assert.ok(engineLaunch.includes('DIP_KEEP=1.0'));
    assert.ok(engineLaunch.includes(ramaBModel));

    await mgr.shutdown();
    assert.equal(mgr.getState().state, STATES.OFF);
  });

  it('boot in vm mode with Rama B model and missing guestBinaryRamaB fails with engine_missing_rama_b', async () => {
    const cfg = makeExtremeVmConfig();
    const ramaBModel = '/home/researcher/models/Large-27B-Q4_K_M.gguf';
    const ramaBBytes = Math.round(15.33 * GIB);
    cfg.vm.guestBinaryRamaB = '';
    cfg.vm.selectedModel = ramaBModel;

    const spawnCalls = [];
    const spawnFn = (cmd, args) => {
      spawnCalls.push(`${cmd} ${args.join(' ')}`);
      return createFakeChild({ code: 0 });
    };
    const execFn = (cmd, args, _opts, cb) => {
      if (`${cmd} ${args.join(' ')}`.includes('find ')) {
        cb(null, `${ramaBBytes}\t${ramaBModel}\n`, '');
        return;
      }
      cb(null, '', '');
    };

    const mgr = new SubsystemManager({
      repoRoot: 'F:\\codigos de programacion\\Prometheus',
      spawnFn,
      execFn,
      fetchFn: async () => ({ ok: true, status: 200 }),
      sshPollMs: 5,
      healthPollMs: 5,
    });

    const res = await mgr.boot(cfg);
    assert.equal(res.ok, false);
    assert.equal(res.error.code, 'engine_missing_rama_b');
    assert.equal(spawnCalls.some((s) => s.includes('llama-server')), false);

    await mgr.shutdown();
  });

  it('shutdown respects vm.shutdownWslOnExit=false and skips wsl --shutdown while stopping QEMU', async () => {
    const cfg = makeExtremeVmConfig();
    cfg.vm.shutdownWslOnExit = false;
    cfg.vm.selectedModel = '/home/researcher/models/Test-PTQ1.gguf';

    const execCalls = [];
    const spawnFn = (cmd, args) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      if (cmdStr.includes('llama-server')) {
        return createFakeChild({ stayAlive: true });
      }
      return createFakeChild({ code: 0 });
    };
    const execFn = (cmd, args, _opts, cb) => {
      execCalls.push(`${cmd} ${args.join(' ')}`);
      if (`${cmd} ${args.join(' ')}`.includes('find ')) {
        cb(null, `${Math.round(5.67 * GIB)}\t${cfg.vm.selectedModel}\n`, '');
        return;
      }
      cb(null, '', '');
    };

    const mgr = new SubsystemManager({
      repoRoot: 'F:\\codigos de programacion\\Prometheus',
      spawnFn,
      execFn,
      fetchFn: async () => ({ ok: true, status: 200 }),
      sshPollMs: 5,
      healthPollMs: 5,
    });

    const res = await mgr.boot(cfg);
    assert.equal(res.ok, true);
    await mgr.shutdown();

    assert.equal(execCalls.some((c) => c.includes('stop_vm.sh')), true);
    assert.equal(execCalls.some((c) => c.includes('wsl --shutdown')), false);
  });

  it('boot in attach mode verifies /health and transitions to READY or ERROR without VM calls', async () => {
    const cfg = createDefaultConfig();
    cfg.mode = 'attach';
    cfg.attach.serverUrl = 'http://127.0.0.1:9090/';

    const mgrOk = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: () => { throw new Error('no spawn in attach mode'); },
      execFn: () => { throw new Error('no exec in attach mode'); },
      fetchFn: async (url) => {
        assert.equal(url, 'http://127.0.0.1:9090/health');
        return { ok: true, status: 200 };
      },
    });

    const okRes = await mgrOk.boot(cfg);
    assert.equal(okRes.ok, true);
    assert.equal(okRes.serverUrl, 'http://127.0.0.1:9090');
    assert.equal(mgrOk.getState().state, STATES.READY);
    assert.equal(mgrOk.getState().vmStartedByApp, false);

    const mgrFail = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: () => { throw new Error('no spawn'); },
      execFn: () => { throw new Error('no exec'); },
      fetchFn: async () => { throw new Error('connect ECONNREFUSED'); },
    });

    const failRes = await mgrFail.boot(cfg);
    assert.equal(failRes.ok, false);
    assert.equal(mgrFail.getState().state, STATES.ERROR);
    assert.equal(mgrFail.getState().error.code, 'attach_unreachable');
  });

  it('reboot runs shutdown followed by boot cleanly', async () => {
    const cfg = createDefaultConfig();
    cfg.mode = 'native';
    const binPath = path.join(tmpDir, 'llama-server');
    const modelPath = path.join(tmpDir, 'model.gguf');
    fs.writeFileSync(binPath, 'bin');
    fs.writeFileSync(modelPath, Buffer.alloc(1024 * 1024));
    cfg.native.binaryPath = binPath;
    cfg.native.selectedModel = modelPath;
    cfg.native.ramBudgetGib = 16;

    const spawned = [];
    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: (cmd, args, opts) => {
        const child = createFakeChild({ stayAlive: true });
        spawned.push({ cmd, args, opts, child });
        return child;
      },
      execFn: () => { throw new Error('no wsl exec in native mode'); },
      fetchFn: async () => ({ ok: true, status: 200 }),
      healthPollMs: 5,
    });

    const b1 = await mgr.boot(cfg);
    assert.equal(b1.ok, true);
    assert.equal(spawned.length, 1);
    assert.equal(spawned[0].child.killed, false);

    const b2 = await mgr.reboot(cfg);
    assert.equal(b2.ok, true);
    assert.equal(spawned.length, 2);
    assert.equal(spawned[0].child.killed, true);
    assert.equal(mgr.getState().state, STATES.READY);

    await mgr.shutdown();
    assert.equal(spawned[1].child.killed, true);
    assert.equal(mgr.getState().state, STATES.OFF);
  });

  it('installVmOs with diskExists=true and forceReinstall=true invokes provision.sh', async () => {
    const spawnCalls = [];
    const execFn = (_cmd, _args, _opts, cb) => {
      cb(null, ['WSL_OK=1', 'KVM_OK=1', 'QEMU_OK=1', 'DISK_EXISTS=1'].join('\n'), '');
    };
    const spawnFn = (cmd, args) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      spawnCalls.push(cmdStr);
      return createFakeChild({ code: 0, stdoutLines: ['provision ok'] });
    };

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      execFn,
      spawnFn,
      fetchFn: () => { throw new Error('unexpected fetch'); },
    });

    const res = await mgr.installVmOs(
      { wslDistro: 'Ubuntu-22.04', wslDir: '/root/prometheus' },
      { forceReinstall: true }
    );
    assert.equal(res.ok, true);
    assert.equal(res.usedExisting, false);
    assert.equal(spawnCalls.some((s) => s.includes('sync_to_wsl.sh')), true);
    assert.equal(spawnCalls.some((s) => s.includes('FORCE_REINSTALL=1 ./provision.sh')), true);
  });

  it('boot in vm mode with adaptive config skips setup_hugepages.sh and sets THROTTLE_ENABLED=0 ENABLE_HUGEPAGES=0', async () => {
    const cfg = createDefaultConfig({ ram_gib: 24, cpu: { physical_cores: 6, logical_cpus: 12 } });
    const modelPath = '/home/researcher/models/test.gguf';
    cfg.vm.selectedModel = modelPath;

    const spawnCalls = [];
    const spawnFn = (cmd, args) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      spawnCalls.push(cmdStr);
      if (cmdStr.includes('llama-server')) {
        return createFakeChild({ stayAlive: true });
      }
      return createFakeChild({ code: 0 });
    };
    const execFn = (_cmd, args, _opts, cb) => {
      const cmdStr = args.join(' ');
      if (cmdStr.includes('find ')) {
        cb(null, `${Math.round(5.5 * GIB)}\t${modelPath}\n`, '');
        return;
      }
      cb(null, '', '');
    };

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn,
      execFn,
      fetchFn: async () => ({ ok: true, status: 200 }),
      sshPollMs: 5,
      healthPollMs: 5,
    });

    const res = await mgr.boot(cfg);
    assert.equal(res.ok, true);
    assert.equal(spawnCalls.some((s) => s.includes('setup_hugepages.sh')), false);
    const runVm = spawnCalls.find((s) => s.includes('run_vm.sh'));
    assert.ok(runVm);
    assert.ok(runVm.includes('RAM_MB=12288'));
    assert.ok(runVm.includes('THROTTLE_ENABLED=0'));
    assert.ok(runVm.includes('ENABLE_HUGEPAGES=0'));

    await mgr.shutdown();
  });

  it('boot in vm mode reports structured needs_install when run_vm.sh reports missing qcow2 disk', async () => {
    const cfg = makeExtremeVmConfig();
    const spawnFn = (cmd, args) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      if (cmdStr.includes('run_vm.sh')) {
        return createFakeChild({
          code: 1,
          stdoutLines: ['[-] No se encontró el disco prometheus-disk.qcow2.', '    Ejecuta primero: ./provision.sh'],
        });
      }
      return createFakeChild({ code: 0 });
    };

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn,
      execFn: (_cmd, _args, _opts, cb) => cb(null, '', ''),
      fetchFn: async () => ({ ok: true, status: 200 }),
    });

    const res = await mgr.boot(cfg);
    assert.equal(res.ok, false);
    assert.equal(mgr.getState().state, STATES.ERROR);
    assert.equal(mgr.getState().error.code, 'needs_install');

    await mgr.shutdown();
  });

  it('boot in native mode reports engine_missing when binaryPath is missing and supports hot-swap switchModel', async () => {
    const model1 = path.join(tmpDir, 'm1.gguf');
    const model2 = path.join(tmpDir, 'm2.gguf');
    fs.writeFileSync(model1, Buffer.alloc(1024 * 1024));
    fs.writeFileSync(model2, Buffer.alloc(2 * 1024 * 1024));

    const cfgMissingBin = createDefaultConfig();
    cfgMissingBin.mode = 'native';
    cfgMissingBin.native.selectedModel = model1;
    cfgMissingBin.native.binaryPath = path.join(tmpDir, 'missing-llama-server');

    let spawnCount = 0;
    const mgrErr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: () => {
        spawnCount += 1;
        return createFakeChild({ stayAlive: true });
      },
      execFn: () => { throw new Error('unexpected exec'); },
      fetchFn: async () => ({ ok: true, status: 200 }),
    });

    const errRes = await mgrErr.boot(cfgMissingBin);
    assert.equal(errRes.ok, false);
    assert.equal(spawnCount, 0);
    assert.equal(mgrErr.getState().state, STATES.ERROR);
    assert.equal(mgrErr.getState().error.code, 'engine_missing');

    // Happy path native boot + switchModel
    const binPath = path.join(tmpDir, 'llama-server');
    fs.writeFileSync(binPath, 'fake-bin');
    const cfgOk = createDefaultConfig();
    cfgOk.mode = 'native';
    cfgOk.native.binaryPath = binPath;
    cfgOk.native.selectedModel = model1;
    cfgOk.native.ramBudgetGib = 16;

    const spawned = [];
    const mgrOk = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: (cmd, args) => {
        const child = createFakeChild({ stayAlive: true });
        spawned.push({ cmd, args, child });
        return child;
      },
      execFn: () => { throw new Error('unexpected exec'); },
      fetchFn: async () => ({ ok: true, status: 200 }),
      healthPollMs: 5,
    });

    const bootOk = await mgrOk.boot(cfgOk);
    assert.equal(bootOk.ok, true);
    assert.equal(mgrOk.getState().state, STATES.READY);
    assert.equal(spawned.length, 1);

    const swOk = await mgrOk.switchModel(cfgOk, model2, '');
    assert.equal(swOk.ok, true);
    assert.equal(spawned.length, 2);
    assert.equal(spawned[0].child.killed, true);
    assert.equal(mgrOk.getState().activeModel.path, model2);
    assert.equal(mgrOk.getState().state, STATES.READY);

    await mgrOk.shutdown();
    assert.equal(spawned[1].child.killed, true);
    assert.equal(mgrOk.getState().state, STATES.OFF);
  });

  it('rejects overlapping lifecycle operations (boot, installVmOs, switchModel) without clobbering active controller or state', async () => {
    const cfg = makeExtremeVmConfig();
    let runVmStartedResolve;
    const runVmStarted = new Promise((r) => { runVmStartedResolve = r; });

    const spawnFn = (cmd, args) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      if (cmdStr.includes('run_vm.sh')) {
        runVmStartedResolve();
        return createFakeChild({ stayAlive: true });
      }
      return createFakeChild({ code: 0 });
    };

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn,
      execFn: (_cmd, _args, _opts, cb) => cb(null, '', ''),
      fetchFn: async () => ({ ok: true, status: 200 }),
      sshTimeoutMs: 250,
      sshPollMs: 10,
      healthTimeoutMs: 250,
      healthPollMs: 10,
    });

    try {
      const bootPromise = mgr.boot(cfg);
      await runVmStarted;
      assert.equal(mgr.getState().state, STATES.BOOTING_VM);

      const overlapOutcome = await Promise.race([
        Promise.all([
          mgr.boot(cfg),
          mgr.installVmOs(cfg.vm, { forceReinstall: false }),
          mgr.switchModel(cfg, '/home/researcher/models/other.gguf', ''),
        ]),
        new Promise((resolve) => setTimeout(() => resolve('TIMED_OUT'), 150)),
      ]);
      assert.notEqual(overlapOutcome, 'TIMED_OUT', 'overlapping calls should reject immediately instead of blocking');

      const [overlapBoot, overlapInstall, overlapSwitch] = overlapOutcome;
      assert.equal(overlapBoot.ok, false);
      assert.equal(overlapBoot.error?.code, 'operation_in_progress');
      assert.equal(overlapInstall.ok, false);
      assert.equal(overlapInstall.error?.code, 'operation_in_progress');
      assert.equal(overlapSwitch.ok, false);
      assert.equal(overlapSwitch.error?.code, 'operation_in_progress');
      assert.equal(mgr.getState().state, STATES.BOOTING_VM);

      await mgr.shutdown();
      const bootRes = await bootPromise;
      assert.equal(bootRes.ok, false);
      assert.equal(bootRes.aborted, true);
      assert.equal(mgr.getState().state, STATES.OFF);
    } finally {
      await mgr.shutdown();
    }
  });

  it('stops existing _engineChild when boot() is invoked while already READY', async () => {
    const binPath = path.join(tmpDir, 'llama-server');
    const model1 = path.join(tmpDir, 'm1.gguf');
    const model2 = path.join(tmpDir, 'm2.gguf');
    fs.writeFileSync(binPath, 'fake-bin');
    fs.writeFileSync(model1, Buffer.alloc(1024 * 1024));
    fs.writeFileSync(model2, Buffer.alloc(1024 * 1024));

    const cfg1 = createDefaultConfig();
    cfg1.mode = 'native';
    cfg1.native.binaryPath = binPath;
    cfg1.native.selectedModel = model1;
    cfg1.native.ramBudgetGib = 16;

    const cfg2 = createDefaultConfig();
    cfg2.mode = 'native';
    cfg2.native.binaryPath = binPath;
    cfg2.native.selectedModel = model2;
    cfg2.native.ramBudgetGib = 16;

    const spawned = [];
    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: () => {
        const child = createFakeChild({ stayAlive: true });
        spawned.push(child);
        return child;
      },
      execFn: () => { throw new Error('unexpected exec'); },
      fetchFn: async () => ({ ok: true, status: 200 }),
      healthTimeoutMs: 250,
      healthPollMs: 10,
    });

    const res1 = await mgr.boot(cfg1);
    assert.equal(res1.ok, true);
    assert.equal(spawned.length, 1);
    assert.equal(spawned[0].killed, false);

    const res2 = await mgr.boot(cfg2);
    assert.equal(res2.ok, true);
    assert.equal(spawned.length, 2);
    assert.equal(spawned[0].killed, true);
    assert.equal(spawned[1].killed, false);

    await mgr.shutdown();
    assert.equal(spawned[1].killed, true);
  });

  it('checks signal.aborted after async awaits in switchModel and does not spawn engine after shutdown abort', async () => {
    const cfg = makeExtremeVmConfig();
    const model1Path = '/home/researcher/models/m1.gguf';
    const model2Path = '/home/researcher/models/m2.gguf';
    const modelBytes = Math.round(4 * GIB);
    cfg.vm.selectedModel = model1Path;

    let engineSpawns = 0;
    let mgr;
    let triggerShutdownOnStop = false;

    const spawnFn = (cmd, args) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      if (cmdStr.includes('llama-server')) {
        engineSpawns += 1;
        return createFakeChild({ stayAlive: true });
      }
      return createFakeChild({ code: 0 });
    };

    const execFn = (_cmd, args, _opts, cb) => {
      const cmdStr = args.join(' ');
      if (cmdStr.includes('find ')) {
        cb(null, `${modelBytes}\t${model1Path}\n${modelBytes}\t${model2Path}\n`, '');
        return;
      }
      if (cmdStr.includes('stat -c')) {
        cb(null, `${modelBytes}\n`, '');
        return;
      }
      if (cmdStr.includes('pkill') && triggerShutdownOnStop) {
        triggerShutdownOnStop = false;
        // Abort switchModel while _stopEngineProcess is in flight, then complete stop command
        setTimeout(() => {
          mgr.shutdown();
          cb(null, '', '');
        }, 5);
        return;
      }
      cb(null, '', '');
    };

    mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn,
      execFn,
      fetchFn: async () => ({ ok: true, status: 200 }),
      sshTimeoutMs: 250,
      sshPollMs: 10,
      healthTimeoutMs: 250,
      healthPollMs: 10,
    });

    const bootRes = await mgr.boot(cfg);
    assert.equal(bootRes.ok, true);
    assert.equal(engineSpawns, 1);

    triggerShutdownOnStop = true;
    const swRes = await mgr.switchModel(cfg, model2Path, '');
    await mgr.shutdown();

    assert.equal(swRes.ok, false);
    assert.equal(swRes.aborted, true);
    assert.equal(engineSpawns, 1);
    assert.equal(mgr.getState().state, STATES.OFF);
  });

  it('awaits aborted _activeChild with SIGKILL escalation during shutdown instead of clearing it early', async () => {
    const cfg = makeExtremeVmConfig();
    const events = [];
    let vmStartedResolve;
    const vmStarted = new Promise((r) => { vmStartedResolve = r; });
    let childClosed = false;

    const spawnFn = (cmd, args) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      if (cmdStr.includes('run_vm.sh')) {
        const child = createFakeChild({
          stayAlive: true,
          ignoreSigterm: true,
          onKill: (sig) => events.push(`kill:${sig}`),
        });
        child.once('close', () => {
          childClosed = true;
          events.push('child:close');
        });
        vmStartedResolve();
        return child;
      }
      return createFakeChild({ code: 0 });
    };

    const execFn = (_cmd, args, _opts, cb) => {
      const cmdStr = args.join(' ');
      if (cmdStr.includes('stop_vm.sh')) {
        events.push('stop_vm.sh');
      }
      cb(null, '', '');
    };

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn,
      execFn,
      fetchFn: async () => ({ ok: true, status: 200 }),
      sshTimeoutMs: 250,
      sshPollMs: 10,
      healthTimeoutMs: 250,
      healthPollMs: 10,
      killTimeoutMs: 40,
    });

    const bootPromise = mgr.boot(cfg);
    await vmStarted;
    assert.equal(mgr.getState().state, STATES.BOOTING_VM);

    await mgr.shutdown();
    const bootRes = await bootPromise;

    assert.equal(bootRes.ok, false);
    assert.equal(bootRes.aborted, true);
    assert.equal(childClosed, true);
    assert.deepEqual(events.filter((e) => e.startsWith('kill:')), ['kill:SIGTERM', 'kill:SIGKILL']);
    assert.ok(events.indexOf('child:close') < events.indexOf('stop_vm.sh'));
    assert.equal(mgr.getState().state, STATES.OFF);
  });

  it('treats signal-killed spawnAndWait children (code=null) as failure rather than exit code 0', async () => {
    const execFn = (_cmd, _args, _opts, cb) => {
      cb(null, ['WSL_OK=1', 'KVM_OK=1', 'QEMU_OK=1', 'DISK_EXISTS=0'].join('\n'), '');
    };
    const spawnFn = (_cmd, args) => {
      if (args.join(' ').includes('provision.sh')) {
        return createFakeChild({ code: null, signal: 'SIGKILL', delayMs: 5 });
      }
      return createFakeChild({ code: 0 });
    };

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      execFn,
      spawnFn,
      fetchFn: () => { throw new Error('unexpected fetch'); },
    });

    const res = await mgr.installVmOs(
      { wslDistro: 'Ubuntu-22.04', wslDir: '/root/prometheus' },
      { forceReinstall: false }
    );
    assert.equal(res.ok, false);
    assert.equal(mgr.getState().state, STATES.ERROR);
    assert.equal(mgr.getState().error.code, 'install_failed');
  });

  it('fails immediately with engine_failed when llama-server exits with code=null signal (SIGSEGV) instead of hitting healthTimeoutMs', async () => {
    const binPath = path.join(tmpDir, 'llama-server');
    const modelPath = path.join(tmpDir, 'm1.gguf');
    fs.writeFileSync(binPath, 'fake-bin');
    fs.writeFileSync(modelPath, Buffer.alloc(1024 * 1024));

    const cfg = createDefaultConfig();
    cfg.mode = 'native';
    cfg.native.binaryPath = binPath;
    cfg.native.selectedModel = modelPath;
    cfg.native.ramBudgetGib = 16;

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: () => createFakeChild({ code: null, signal: 'SIGSEGV', delayMs: 10 }),
      execFn: () => { throw new Error('unexpected exec'); },
      fetchFn: async () => ({ ok: false, status: 503 }),
      healthTimeoutMs: 250,
      healthPollMs: 10,
    });

    const res = await mgr.boot(cfg);
    assert.equal(res.ok, false);
    assert.equal(mgr.getState().state, STATES.ERROR);
    assert.equal(mgr.getState().error.code, 'engine_failed');
  });

  it('uses pkill -f [l]lama-server without self-matching cmdline and waits/SIGKILLs PID file during VM stop', async () => {
    const cfg = makeExtremeVmConfig();
    const model1 = '/home/researcher/models/m1.gguf';
    const model2 = '/home/researcher/models/m2.gguf';
    const modelBytes = Math.round(4 * GIB);
    cfg.vm.selectedModel = model1;

    const execCmds = [];
    const spawnFn = (cmd, args) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      if (cmdStr.includes('llama-server')) {
        return createFakeChild({ stayAlive: true });
      }
      return createFakeChild({ code: 0 });
    };
    const execFn = (_cmd, args, _opts, cb) => {
      const cmdStr = args.join(' ');
      execCmds.push(cmdStr);
      if (cmdStr.includes('find ')) {
        cb(null, `${modelBytes}\t${model1}\n${modelBytes}\t${model2}\n`, '');
        return;
      }
      if (cmdStr.includes('stat -c') && cmdStr.includes(model2)) {
        cb(null, `${modelBytes}\n`, '');
        return;
      }
      cb(null, '', '');
    };

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn,
      execFn,
      fetchFn: async () => ({ ok: true, status: 200 }),
      sshTimeoutMs: 250,
      sshPollMs: 10,
      healthTimeoutMs: 250,
      healthPollMs: 10,
    });

    await mgr.boot(cfg);
    await mgr.switchModel(cfg, model2, '');

    const stopCmd = execCmds.find((s) => s.includes('pkill'));
    assert.ok(stopCmd, 'expected pkill stop command');
    assert.match(stopCmd, /pkill -f (?:'\\''|')\[l\]lama-server/);
    assert.equal(stopCmd.includes('pkill -f llama-server'), false);
    // Ensure literal 'llama-server' never appears in the remote command so bash -c cannot self-match
    assert.equal(stopCmd.replace(/\[l\]lama-server/g, '').includes('llama-server'), false);
    assert.ok(stopCmd.includes('kill -0') && stopCmd.includes('kill -9'));

    await mgr.shutdown();
  });

  it('verifies model existence via SSH stat during VM switchModel instead of trusting stale _lastModels cache', async () => {
    const cfg = makeExtremeVmConfig();
    const model1 = '/home/researcher/models/m1.gguf';
    const model2 = '/home/researcher/models/m2.gguf';
    const modelBytes = Math.round(4 * GIB);
    cfg.vm.selectedModel = model1;

    const spawnCmds = [];
    const execCmds = [];
    const spawnFn = (cmd, args) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      spawnCmds.push(cmdStr);
      if (cmdStr.includes('llama-server')) {
        return createFakeChild({ stayAlive: true });
      }
      return createFakeChild({ code: 0 });
    };
    const execFn = (_cmd, args, _opts, cb) => {
      const cmdStr = args.join(' ');
      execCmds.push(cmdStr);
      if (cmdStr.includes('find ')) {
        // Both models discovered during boot -> cached in _lastModels
        cb(null, `${modelBytes}\t${model1}\n${modelBytes}\t${model2}\n`, '');
        return;
      }
      if (cmdStr.includes('stat -c') && cmdStr.includes(model2)) {
        // Simulate model2 deleted on guest before switchModel
        const err = new Error('stat: cannot statx: No such file or directory');
        err.code = 1;
        cb(err, '', 'No such file');
        return;
      }
      cb(null, '', '');
    };

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn,
      execFn,
      fetchFn: async () => ({ ok: true, status: 200 }),
      sshTimeoutMs: 250,
      sshPollMs: 10,
      healthTimeoutMs: 250,
      healthPollMs: 10,
    });

    const bootRes = await mgr.boot(cfg);
    assert.equal(bootRes.ok, true);
    const engineSpawnsBefore = spawnCmds.filter((s) => s.includes('llama-server')).length;

    const swRes = await mgr.switchModel(cfg, model2, '');
    assert.equal(swRes.ok, false);
    assert.equal(mgr.getState().state, STATES.ERROR);
    assert.equal(mgr.getState().error.code, 'model_missing');
    assert.ok(execCmds.some((s) => s.includes('stat -c') && s.includes(model2)));
    assert.equal(spawnCmds.filter((s) => s.includes('llama-server')).length, engineSpawnsBefore);

    await mgr.shutdown();
  });

  it('checks signal.aborted immediately after await _scanGuestModels and inside _startGuestEngine before mutating state or spawning', async () => {
    const cfg = makeExtremeVmConfig();
    const model1 = '/home/researcher/models/m1.gguf';
    const modelBytes = Math.round(4 * GIB);
    cfg.vm.selectedModel = model1;

    let engineSpawns = 0;
    const statesAfterAbort = [];
    let abortedAtMs = null;
    let mgr;

    const spawnFn = (cmd, args) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      if (cmdStr.includes('llama-server')) {
        engineSpawns += 1;
        return createFakeChild({ stayAlive: true });
      }
      return createFakeChild({ code: 0 });
    };

    const execFn = (_cmd, args, _opts, cb) => {
      const cmdStr = args.join(' ');
      if (cmdStr.includes('find ')) {
        // Resolve execAsync first, then abort before the awaiting _bootVm continuation runs
        cb(null, `${modelBytes}\t${model1}\n`, '');
        abortedAtMs = Date.now();
        mgr.shutdown();
        return;
      }
      cb(null, '', '');
    };

    mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn,
      execFn,
      fetchFn: async () => ({ ok: true, status: 200 }),
      sshTimeoutMs: 250,
      sshPollMs: 10,
      healthTimeoutMs: 250,
      healthPollMs: 10,
      onState: (s) => {
        if (abortedAtMs !== null) {
          statesAfterAbort.push(s.state);
        }
      },
    });

    const bootRes = await mgr.boot(cfg);
    await mgr.shutdown();

    assert.equal(bootRes.ok, false);
    assert.equal(bootRes.aborted, true);
    assert.equal(engineSpawns, 0);
    assert.equal(statesAfterAbort.includes(STATES.STARTING_ENGINE), false);
    assert.equal(statesAfterAbort.includes(STATES.READY), false);
    assert.equal(mgr.getState().state, STATES.OFF);
  });

  it('aborts reboot() when app-exit shutdown() arrives during shutdown({ keepApp: true }) and rejects subsequent ops/inspections (Critical 1)', async () => {
    const cfg = makeExtremeVmConfig();
    const modelPath = '/home/researcher/models/m1.gguf';
    cfg.vm.selectedModel = modelPath;

    let stopVmStartedResolve;
    const stopVmStarted = new Promise((r) => { stopVmStartedResolve = r; });
    let releaseStopVm;
    const stopVmGate = new Promise((r) => { releaseStopVm = r; });

    let runVmCount = 0;
    const execCmds = [];

    const spawnFn = (cmd, args) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      if (cmdStr.includes('run_vm.sh')) {
        runVmCount += 1;
      }
      if (cmdStr.includes('llama-server')) {
        return createFakeChild({ stayAlive: true });
      }
      return createFakeChild({ code: 0 });
    };

    const execFn = (_cmd, args, _opts, cb) => {
      const cmdStr = args.join(' ');
      execCmds.push(cmdStr);
      if (cmdStr.includes('find ')) {
        cb(null, `${Math.round(4 * GIB)}\t${modelPath}\n`, '');
        return;
      }
      if (cmdStr.includes('stop_vm.sh')) {
        stopVmStartedResolve();
        stopVmGate.then(() => cb(null, '', ''));
        return;
      }
      cb(null, '', '');
    };

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn,
      execFn,
      fetchFn: async () => ({ ok: true, status: 200 }),
      sshPollMs: 5,
      healthPollMs: 5,
    });

    const bootRes = await mgr.boot(cfg);
    assert.equal(bootRes.ok, true);
    assert.equal(runVmCount, 1);

    const rebootPromise = mgr.reboot(cfg);
    await stopVmStarted;

    try {
      // Concurrent duplicate reboot while reboot is shutting down must reject immediately without blocking
      const duplicateReboot = await Promise.race([
        mgr.reboot(cfg),
        new Promise((resolve) => setTimeout(() => resolve('TIMED_OUT'), 100)),
      ]);
      assert.notEqual(duplicateReboot, 'TIMED_OUT', 'overlapping reboot() must reject immediately instead of blocking');
      assert.equal(duplicateReboot.ok, false);
      assert.equal(duplicateReboot.error?.code, 'operation_in_progress');

      // User closes window during reboot -> app-exit shutdown() without keepApp latches _terminating
      const exitShutdownPromise = mgr.shutdown();
      releaseStopVm();

      const [rebootRes] = await Promise.all([rebootPromise, exitShutdownPromise]);
      assert.equal(rebootRes.ok, false);
      assert.equal(rebootRes.aborted, true);
      assert.equal(runVmCount, 1, 'reboot() must NOT call boot() after app-exit shutdown() coalesced');
    } finally {
      releaseStopVm();
      await mgr.shutdown();
    }

    // Subsequent lifecycle calls and inspectVmInstallation must abort immediately without running wsl
    const execCountAfter = execCmds.length;
    const inspectAfter = await mgr.inspectVmInstallation(cfg.vm);
    assert.equal(inspectAfter.aborted, true);
    assert.deepEqual(inspectAfter.missingPrereqs, ['shutting_down']);
    assert.equal(execCmds.length, execCountAfter);

    const lateBoot = await mgr.boot(cfg);
    assert.equal(lateBoot.ok, false);
    assert.equal(lateBoot.aborted, true);
    assert.equal(runVmCount, 1);
  });

  it('tears down QEMU and WSL2 on cross-mode boot(native) and stops prior QEMU before retrying boot(vm) (Critical 2)', async () => {
    const vmCfg = makeExtremeVmConfig();
    const vmModel = '/home/researcher/models/m1.gguf';
    vmCfg.vm.selectedModel = vmModel;

    const binPath = path.join(tmpDir, 'llama-server');
    const nativeModel = path.join(tmpDir, 'native.gguf');
    fs.writeFileSync(binPath, 'fake-bin');
    fs.writeFileSync(nativeModel, Buffer.alloc(1024 * 1024));

    const nativeCfg = createDefaultConfig();
    nativeCfg.mode = 'native';
    nativeCfg.native.binaryPath = binPath;
    nativeCfg.native.selectedModel = nativeModel;
    nativeCfg.native.ramBudgetGib = 16;

    const events = [];
    const spawnFn = (cmd, args) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      if (cmdStr.includes('run_vm.sh')) {
        events.push('spawn:run_vm.sh');
      } else if (cmdStr.includes('llama-server') && cmd === 'wsl') {
        events.push('spawn:vm-engine');
        return createFakeChild({ stayAlive: true });
      } else if (cmd === binPath) {
        events.push('spawn:native-engine');
        return createFakeChild({ stayAlive: true });
      }
      return createFakeChild({ code: 0 });
    };

    const execFn = (cmd, args, _opts, cb) => {
      const cmdStr = `${cmd} ${args.join(' ')}`;
      if (cmdStr.includes('stop_vm.sh')) {
        events.push('exec:stop_vm.sh');
      } else if (cmd === 'wsl' && args.includes('--shutdown')) {
        events.push('exec:wsl--shutdown');
      } else if (cmdStr.includes('find ')) {
        cb(null, `${Math.round(4 * GIB)}\t${vmModel}\n`, '');
        return;
      }
      cb(null, '', '');
    };

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn,
      execFn,
      fetchFn: async () => ({ ok: true, status: 200 }),
      sshPollMs: 5,
      healthPollMs: 5,
    });

    // 1. Boot VM -> switch directly to Native via boot(nativeCfg)
    const vmRes = await mgr.boot(vmCfg);
    assert.equal(vmRes.ok, true);
    const nativeRes = await mgr.boot(nativeCfg);
    assert.equal(nativeRes.ok, true);
    assert.equal(mgr.getState().mode, 'native');
    assert.equal(mgr.getState().vmStartedByApp, false);

    assert.ok(events.includes('exec:stop_vm.sh'), 'switching from VM to Native must run stop_vm.sh');
    assert.ok(events.includes('exec:wsl--shutdown'), 'switching from VM to Native must run wsl --shutdown');
    assert.ok(
      events.indexOf('exec:wsl--shutdown') < events.indexOf('spawn:native-engine'),
      'VM/WSL2 teardown must complete before spawning native engine'
    );

    // 2. Retry boot(vm) after run_vm.sh succeeded and failed at guest model resolution
    const failVmCfg = makeExtremeVmConfig();
    failVmCfg.vm.selectedModel = '/home/researcher/models/missing.gguf';

    const retryEvents = [];
    let findEmpty = true;
    const retryMgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: (cmd, args) => {
        const cmdStr = `${cmd} ${args.join(' ')}`;
        if (cmdStr.includes('run_vm.sh')) {
          retryEvents.push('run_vm.sh');
        } else if (cmdStr.includes('llama-server')) {
          retryEvents.push('llama-server');
          return createFakeChild({ stayAlive: true });
        }
        return createFakeChild({ code: 0 });
      },
      execFn: (cmd, args, _opts, cb) => {
        const cmdStr = `${cmd} ${args.join(' ')}`;
        if (cmdStr.includes('stop_vm.sh')) {
          retryEvents.push('stop_vm.sh');
        } else if (cmd === 'wsl' && args.includes('--shutdown')) {
          retryEvents.push('wsl--shutdown');
        } else if (cmdStr.includes('find ')) {
          cb(null, findEmpty ? '' : `${Math.round(4 * GIB)}\t${vmModel}\n`, '');
          return;
        } else if (cmdStr.includes('stat -c')) {
          if (findEmpty) {
            const err = new Error('missing');
            err.code = 1;
            cb(err, '', '');
            return;
          }
          cb(null, `${Math.round(4 * GIB)}\n`, '');
          return;
        }
        cb(null, '', '');
      },
      fetchFn: async () => ({ ok: true, status: 200 }),
      sshPollMs: 5,
      healthPollMs: 5,
    });

    const failedVm = await retryMgr.boot(failVmCfg);
    assert.equal(failedVm.ok, false);
    assert.equal(retryMgr.getState().error?.code, 'model_missing');

    findEmpty = false;
    failVmCfg.vm.selectedModel = vmModel;
    const retriedVm = await retryMgr.boot(failVmCfg);
    assert.equal(retriedVm.ok, true);

    assert.deepEqual(retryEvents, ['run_vm.sh', 'stop_vm.sh', 'run_vm.sh', 'llama-server']);
    await retryMgr.shutdown();
    await mgr.shutdown();
  });

  it('tracks _wslTouchedByApp on inspectVmInstallation/installVmOs so shutdown() and cross-mode boot() shut down WSL2 without ENOENT false positives (Critical 2)', async () => {
    // 1. inspectVmInstallation succeeds -> shutdown() while OFF must run wsl --shutdown (and NOT stop_vm.sh)
    const execCallsA = [];
    const mgrA = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: () => { throw new Error('unexpected spawn'); },
      execFn: (cmd, args, _opts, cb) => {
        execCallsA.push(`${cmd} ${args.join(' ')}`);
        cb(null, ['WSL_OK=1', 'KVM_OK=1', 'QEMU_OK=1', 'DISK_EXISTS=0'].join('\n'), '');
      },
      fetchFn: () => { throw new Error('unexpected fetch'); },
    });

    await mgrA.inspectVmInstallation({ wslDistro: 'Ubuntu-22.04', wslDir: '/root/prometheus' });
    assert.equal(mgrA.getState().state, STATES.OFF);
    await mgrA.shutdown();

    assert.equal(execCallsA.some((c) => c === 'wsl --shutdown'), true);
    assert.equal(execCallsA.some((c) => c.includes('stop_vm.sh')), false);

    // 2. inspectVmInstallation fails with ENOENT -> shutdown() must be a fast no-op
    const execCallsB = [];
    const mgrB = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: () => { throw new Error('unexpected spawn'); },
      execFn: (cmd, args, _opts, cb) => {
        execCallsB.push(`${cmd} ${args.join(' ')}`);
        const err = new Error('spawn wsl ENOENT');
        err.code = 'ENOENT';
        cb(err, '', '');
      },
      fetchFn: () => { throw new Error('unexpected fetch'); },
    });

    const missingWsl = await mgrB.inspectVmInstallation({ wslDistro: 'Ubuntu-22.04', wslDir: '/root/prometheus' });
    assert.equal(missingWsl.wslOk, false);
    await mgrB.shutdown();
    assert.equal(execCallsB.some((c) => c === 'wsl --shutdown'), false);

    // 3. OOBE inspectVmInstallation followed by Native boot() must run wsl --shutdown before starting native engine
    const binPath = path.join(tmpDir, 'llama-server');
    const modelPath = path.join(tmpDir, 'native.gguf');
    fs.writeFileSync(binPath, 'fake-bin');
    fs.writeFileSync(modelPath, Buffer.alloc(1024 * 1024));
    const nativeCfg = createDefaultConfig();
    nativeCfg.mode = 'native';
    nativeCfg.native.binaryPath = binPath;
    nativeCfg.native.selectedModel = modelPath;
    nativeCfg.native.ramBudgetGib = 16;

    const eventsC = [];
    const mgrC = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: () => {
        eventsC.push('spawn:native');
        return createFakeChild({ stayAlive: true });
      },
      execFn: (cmd, args, _opts, cb) => {
        if (cmd === 'wsl' && args.includes('--shutdown')) {
          eventsC.push('exec:wsl--shutdown');
          cb(null, '', '');
          return;
        }
        eventsC.push('exec:inspect');
        cb(null, ['WSL_OK=1', 'KVM_OK=1', 'QEMU_OK=1', 'DISK_EXISTS=1'].join('\n'), '');
      },
      fetchFn: async () => ({ ok: true, status: 200 }),
      healthPollMs: 5,
    });

    await mgrC.inspectVmInstallation({ wslDistro: 'Ubuntu-22.04', wslDir: '/root/prometheus' });
    const nativeBootRes = await mgrC.boot(nativeCfg);
    assert.equal(nativeBootRes.ok, true);
    assert.deepEqual(eventsC, ['exec:inspect', 'exec:wsl--shutdown', 'spawn:native']);
    await mgrC.shutdown();

    // 4. installVmOs finishes in OFF state -> shutdown() must still run wsl --shutdown
    const execCallsD = [];
    const mgrD = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: () => createFakeChild({ code: 0 }),
      execFn: (cmd, args, _opts, cb) => {
        execCallsD.push(`${cmd} ${args.join(' ')}`);
        cb(null, ['WSL_OK=1', 'KVM_OK=1', 'QEMU_OK=1', 'DISK_EXISTS=0'].join('\n'), '');
      },
      fetchFn: () => { throw new Error('unexpected fetch'); },
    });
    const instRes = await mgrD.installVmOs({ wslDistro: 'Ubuntu-22.04', wslDir: '/root/prometheus' });
    assert.equal(instRes.ok, true);
    assert.equal(mgrD.getState().state, STATES.OFF);
    await mgrD.shutdown();
    assert.equal(execCallsD.some((c) => c === 'wsl --shutdown'), true);
    assert.equal(execCallsD.some((c) => c.includes('stop_vm.sh')), false);
  });

  it('switchModel rejects with mode_mismatch when config.mode differs from active subsystem mode (Important 3)', async () => {
    const binPath = path.join(tmpDir, 'llama-server');
    const modelPath = path.join(tmpDir, 'm1.gguf');
    fs.writeFileSync(binPath, 'fake-bin');
    fs.writeFileSync(modelPath, Buffer.alloc(1024 * 1024));

    const nativeCfg = createDefaultConfig();
    nativeCfg.mode = 'native';
    nativeCfg.native.binaryPath = binPath;
    nativeCfg.native.selectedModel = modelPath;
    nativeCfg.native.ramBudgetGib = 16;

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: () => createFakeChild({ stayAlive: true }),
      execFn: () => { throw new Error('unexpected wsl exec'); },
      fetchFn: async () => ({ ok: true, status: 200 }),
      healthPollMs: 5,
    });

    const bootRes = await mgr.boot(nativeCfg);
    assert.equal(bootRes.ok, true);
    assert.equal(mgr.getState().mode, 'native');

    const mismatchedCfg = { ...nativeCfg, mode: 'vm' };
    const swRes = await mgr.switchModel(mismatchedCfg, '/home/researcher/models/vm-only.gguf', '');
    assert.equal(swRes.ok, false);
    assert.equal(swRes.error?.code, 'mode_mismatch');
    assert.equal(mgr.getState().mode, 'native');
    assert.equal(mgr.getState().state, STATES.READY);

    await mgr.shutdown();
  });

  it('retrying _bootNative after ERROR emits STARTING_ENGINE with cleared error before scanning models (Important 4)', async () => {
    const binPath = path.join(tmpDir, 'llama-server');
    const modelDir = path.join(tmpDir, 'models');
    fs.mkdirSync(modelDir, { recursive: true });
    fs.writeFileSync(binPath, 'fake-bin');

    const cfg = createDefaultConfig();
    cfg.mode = 'native';
    cfg.native.binaryPath = binPath;
    cfg.native.modelDirs = [modelDir];
    cfg.native.selectedModel = '';
    cfg.native.ramBudgetGib = 16;

    const emittedStates = [];
    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      spawnFn: () => createFakeChild({ stayAlive: true }),
      execFn: () => { throw new Error('unexpected exec'); },
      fetchFn: async () => ({ ok: true, status: 200 }),
      healthPollMs: 5,
      onState: (s) => emittedStates.push(s),
    });

    // First boot fails because modelDir has no .gguf -> state becomes ERROR
    const failRes = await mgr.boot(cfg);
    assert.equal(failRes.ok, false);
    assert.equal(mgr.getState().state, STATES.ERROR);

    // Add a model and retry boot -> first emitted state must be STARTING_ENGINE (never ERROR)
    fs.writeFileSync(path.join(modelDir, 'm1.gguf'), Buffer.alloc(1024 * 1024));
    const retryStartIdx = emittedStates.length;
    const retryRes = await mgr.boot(cfg);
    assert.equal(retryRes.ok, true);

    const retryStates = emittedStates.slice(retryStartIdx);
    assert.ok(retryStates.length >= 2);
    assert.equal(retryStates[0].state, STATES.STARTING_ENGINE);
    assert.equal(retryStates[0].error, null);
    assert.equal(retryStates[0].activeModel, null);
    assert.equal(retryStates[0].serverUrl, null);
    assert.equal(retryStates[0].regime, null);
    assert.equal(retryStates.some((s) => s.state === STATES.ERROR), false);

    await mgr.shutdown();
  });

  it('uses wsl -e (--exec) instead of -- before bash -lc across inspect, install, boot, hot-swap, and shutdown', async () => {
    const cfg = makeExtremeVmConfig();
    const allWslCalls = [];

    const mgr = new SubsystemManager({
      repoRoot: tmpDir,
      sshPollMs: 5,
      healthPollMs: 5,
      execFn: (cmd, args, _opts, cb) => {
        if (cmd === 'wsl') {
          allWslCalls.push(args);
        }
        const cmdStr = args.join(' ');
        if (cmdStr.includes('WSL_OK=1')) {
          cb(null, 'WSL_OK=1\nKVM_OK=1\nQEMU_OK=1\nDISK_EXISTS=1\n', '');
        } else if (cmdStr.includes('find ')) {
          cb(null, `${Math.round(5.67 * GIB)}\t/home/researcher/models/a.gguf\n`, '');
        } else if (cmdStr.includes('stat -c')) {
          cb(null, `${Math.round(5.67 * GIB)}\n`, '');
        } else {
          cb(null, '', '');
        }
      },
      spawnFn: (cmd, args) => {
        if (cmd === 'wsl') {
          allWslCalls.push(args);
        }
        const cmdStr = args.join(' ');
        if (cmdStr.includes('llama-server') && !cmdStr.includes('pkill')) {
          return createFakeChild({ stayAlive: true, stdoutLines: ['ready'] });
        }
        return createFakeChild({ code: 0, stdoutLines: ['ok'] });
      },
      fetchFn: async () => ({ ok: true, status: 200 }),
    });

    await mgr.inspectVmInstallation(cfg.vm);
    await mgr.installVmOs(cfg.vm, { forceReinstall: false });
    const bootRes = await mgr.boot(cfg);
    assert.equal(bootRes.ok, true);
    const swRes = await mgr.switchModel(cfg, '/home/researcher/models/a.gguf', '');
    assert.equal(swRes.ok, true);
    await mgr.shutdown();

    const bashCalls = allWslCalls.filter((args) => args.includes('bash'));
    assert.ok(bashCalls.length >= 6, `expected >=6 wsl bash calls, got ${bashCalls.length}`);
    for (const args of bashCalls) {
      const bashIdx = args.indexOf('bash');
      assert.equal(
        args[bashIdx - 1],
        '-e',
        `wsl bash call must use -e (--exec) to prevent Windows wsl.exe shell re-parsing: ${JSON.stringify(args)}`
      );
      assert.equal(args.includes('--'), false, `wsl bash call must not pass --: ${JSON.stringify(args)}`);
    }
  });

  it('defaults guestBinaryRamaA to llama_prism_p250 build, auto-resolves legacy default with LD_LIBRARY_PATH, and keeps custom binaries strict', async () => {
    const defCfg = createDefaultConfig();
    assert.equal(defCfg.vm.guestBinaryRamaA, '/home/researcher/llama_prism_p250/build/bin/llama-server');

    const spawnedCmds = [];
    const makeMgr = () =>
      new SubsystemManager({
        repoRoot: tmpDir,
        sshPollMs: 5,
        healthPollMs: 5,
        execFn: (_cmd, args, _opts, cb) => {
          const cmdStr = args.join(' ');
          if (cmdStr.includes('find ')) {
            cb(null, `${Math.round(5.67 * GIB)}\t/home/researcher/models/a.gguf\n`, '');
          } else {
            cb(null, '', '');
          }
        },
        spawnFn: (_cmd, args) => {
          const cmdStr = args.join(' ');
          spawnedCmds.push(cmdStr);
          if (cmdStr.includes('llama-server') && !cmdStr.includes('pkill')) {
            return createFakeChild({ stayAlive: true, stdoutLines: ['ready'] });
          }
          return createFakeChild({ code: 0, stdoutLines: ['ok'] });
        },
        fetchFn: async () => ({ ok: true, status: 200 }),
      });

    // Legacy saved config pointing at /home/researcher/llama-server must probe llama_prism fallback & export LD_LIBRARY_PATH
    const legacyCfg = makeExtremeVmConfig();
    legacyCfg.vm.guestBinaryRamaA = '/home/researcher/llama-server';
    const mgr1 = makeMgr();
    const res1 = await mgr1.boot(legacyCfg);
    assert.equal(res1.ok, true);
    const launchCmd1 = spawnedCmds.find((s) => s.includes('prometheus-llama-server.pid'));
    assert.ok(launchCmd1, 'expected guest llama-server launch command');
    assert.ok(launchCmd1.includes('/home/researcher/llama_prism/build/bin/llama-server'));
    assert.ok(launchCmd1.includes('LD_LIBRARY_PATH'));
    await mgr1.shutdown();

    // Custom explicit binary path must NOT silently fall back to llama_prism
    spawnedCmds.length = 0;
    const customCfg = makeExtremeVmConfig();
    customCfg.vm.guestBinaryRamaA = '/opt/custom/my-llama-server';
    const mgr2 = makeMgr();
    const res2 = await mgr2.boot(customCfg);
    assert.equal(res2.ok, true);
    const launchCmd2 = spawnedCmds.find((s) => s.includes('prometheus-llama-server.pid'));
    assert.ok(launchCmd2.includes('/opt/custom/my-llama-server'));
    assert.equal(launchCmd2.includes('/home/researcher/llama_prism/build/bin/llama-server'), false);
    assert.ok(launchCmd2.includes('LD_LIBRARY_PATH'));
    await mgr2.shutdown();
  });
});
