'use strict';

const childProcess = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');

const { classifyRegime } = require('./hardwareProbe');
const { parseRemoteModelListing, scanLocalModels } = require('./modelScanner');

const GIB = 1024 ** 3;

const STATES = Object.freeze({
  OFF: 'OFF',
  INSTALLING_OS: 'INSTALLING_OS',
  BOOTING_VM: 'BOOTING_VM',
  VM_ONLINE: 'VM_ONLINE',
  STARTING_ENGINE: 'STARTING_ENGINE',
  READY: 'READY',
  RELOADING_MODEL: 'RELOADING_MODEL',
  SHUTTING_DOWN: 'SHUTTING_DOWN',
  ERROR: 'ERROR',
});

function createAbortError(message = 'Operation aborted') {
  const err = new Error(message);
  err.name = 'AbortError';
  err.code = 'ABORT_ERR';
  return err;
}

function isAbortError(err) {
  return Boolean(err && (err.name === 'AbortError' || err.code === 'ABORT_ERR'));
}

function assertNotAborted(signal) {
  if (signal && signal.aborted) {
    throw createAbortError();
  }
}

const closedChildren = new WeakSet();

function createStructuredError(code, message, extra = {}) {
  const err = new Error(message);
  err.structuredCode = code;
  err.structuredExtra = extra;
  return err;
}

function stripNul(text) {
  return String(text || '').replace(/\u0000/g, '');
}

function toWslPath(filePath) {
  const raw = String(filePath || '');
  const normalized = raw.replace(/\\/g, '/');
  const match = /^([A-Za-z]):\/(.*)$/.exec(normalized);
  if (match) {
    return `/mnt/${match[1].toLowerCase()}/${match[2]}`;
  }
  if (/^[A-Za-z]:$/.test(normalized)) {
    return `/mnt/${normalized[0].toLowerCase()}`;
  }
  return normalized;
}

function shQuote(value) {
  const str = String(value ?? '');
  if (!str) {
    return "''";
  }
  if (str === '~') {
    return '"$HOME"';
  }
  if (str.startsWith('~/')) {
    return `"$HOME"/${shQuote(str.slice(2))}`;
  }
  if (/^[A-Za-z0-9_./:-]+$/.test(str)) {
    return str;
  }
  return `'${str.replace(/'/g, "'\\''")}'`;
}

function isExistingFile(filePath) {
  if (typeof filePath !== 'string' || !filePath.trim()) {
    return false;
  }
  try {
    return fs.statSync(filePath).isFile();
  } catch {
    return false;
  }
}

function sleep(ms, signal) {
  if (signal && signal.aborted) {
    return Promise.reject(createAbortError());
  }
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(createAbortError());
    };
    const timer = setTimeout(() => {
      if (signal) {
        signal.removeEventListener('abort', onAbort);
      }
      resolve();
    }, ms);
    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true });
    }
  });
}

function execAsync(execFn, cmd, args, opts = {}, signal = null) {
  if (signal && signal.aborted) {
    return Promise.reject(createAbortError());
  }

  return new Promise((resolve, reject) => {
    let settled = false;

    const cleanup = () => {
      if (signal) {
        signal.removeEventListener('abort', onAbort);
      }
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      reject(createAbortError());
    };

    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true });
    }

    const cb = (err, stdout, stderr) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (err) {
        err.stdout = stripNul(stdout);
        err.stderr = stripNul(stderr);
        reject(err);
        return;
      }
      resolve({
        stdout: stripNul(stdout),
        stderr: stripNul(stderr),
      });
    };

    const execOpts = signal ? { ...opts, signal } : { ...opts };

    try {
      const maybePromise = execFn(cmd, args, execOpts, cb);
      if (maybePromise && typeof maybePromise.then === 'function') {
        maybePromise.then(
          (res) => {
            if (settled) return;
            settled = true;
            cleanup();
            if (typeof res === 'string') {
              resolve({ stdout: stripNul(res), stderr: '' });
            } else {
              resolve({
                stdout: stripNul(res && res.stdout),
                stderr: stripNul(res && res.stderr),
              });
            }
          },
          (err) => {
            if (settled) return;
            settled = true;
            cleanup();
            reject(err);
          }
        );
      }
    } catch (err) {
      if (!settled) {
        settled = true;
        cleanup();
        reject(err);
      }
    }
  });
}

function attachLineStream(stream, onLine) {
  if (!stream || typeof stream.on !== 'function') {
    return () => {};
  }
  let buffer = '';
  const onData = (chunk) => {
    buffer += stripNul(Buffer.isBuffer(chunk) ? chunk.toString('utf8') : String(chunk));
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() || '';
    for (const line of lines) {
      if (line.length > 0) {
        onLine(line);
      }
    }
  };
  stream.on('data', onData);
  return () => {
    stream.removeListener('data', onData);
    if (buffer.trim().length > 0) {
      onLine(buffer.trimEnd());
    }
    buffer = '';
  };
}

function killChild(child, timeoutMs = 400) {
  if (!child) {
    return Promise.resolve();
  }
  if (
    closedChildren.has(child) ||
    child.exitCode !== null ||
    (child.signalCode !== undefined && child.signalCode !== null)
  ) {
    return Promise.resolve();
  }

  return new Promise((resolve) => {
    let settled = false;
    let forceTimer = null;
    let sigkillFallbackTimer = null;

    const done = () => {
      if (settled) return;
      settled = true;
      closedChildren.add(child);
      if (forceTimer) clearTimeout(forceTimer);
      if (sigkillFallbackTimer) clearTimeout(sigkillFallbackTimer);
      if (typeof child.removeListener === 'function') {
        child.removeListener('close', done);
        child.removeListener('exit', done);
      }
      resolve();
    };

    if (typeof child.once === 'function') {
      child.once('close', done);
      child.once('exit', done);
    }

    forceTimer = setTimeout(() => {
      try {
        if (typeof child.kill === 'function') {
          child.kill('SIGKILL');
        }
      } catch {
        // Best-effort force kill
      }
      sigkillFallbackTimer = setTimeout(done, 25);
    }, timeoutMs);

    try {
      if (typeof child.kill === 'function') {
        if (!child.killed) {
          child.kill('SIGTERM');
        }
        if (typeof child.once !== 'function') {
          done();
        }
      } else {
        done();
      }
    } catch {
      done();
    }
  });
}

function spawnAndWait(spawnFn, cmd, args, { env, cwd, signal, onLine, onChild } = {}) {
  if (signal && signal.aborted) {
    return Promise.reject(createAbortError());
  }

  return new Promise((resolve, reject) => {
    let child;
    try {
      const opts = {};
      if (env) opts.env = env;
      if (cwd) opts.cwd = cwd;
      child = spawnFn(cmd, args, opts);
    } catch (err) {
      reject(err);
      return;
    }

    if (onChild) {
      onChild(child, null);
    }

    let settled = false;
    let childCleared = false;
    const outLines = [];
    const errLines = [];

    const clearChildRef = () => {
      if (childCleared) return;
      childCleared = true;
      closedChildren.add(child);
      if (onChild) {
        onChild(null, child);
      }
    };

    const flushOut = attachLineStream(child.stdout, (line) => {
      outLines.push(line);
      if (onLine) onLine('stdout', line);
    });
    const flushErr = attachLineStream(child.stderr, (line) => {
      errLines.push(line);
      if (onLine) onLine('stderr', line);
    });

    const cleanup = () => {
      flushOut();
      flushErr();
      if (signal) {
        signal.removeEventListener('abort', onAbort);
      }
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      try {
        if (typeof child.kill === 'function' && !child.killed) {
          child.kill('SIGTERM');
        }
      } catch {
        // Best-effort kill on abort; _performShutdown awaits killChild before clearing _activeChild
      }
      cleanup();
      reject(createAbortError());
    };

    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true });
    }

    if (typeof child.once === 'function') {
      child.once('exit', () => {
        closedChildren.add(child);
      });
    }

    child.once('error', (err) => {
      clearChildRef();
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    });

    child.once('close', (code, exitSignal) => {
      clearChildRef();
      if (settled) return;
      settled = true;
      cleanup();
      resolve({
        code: typeof code === 'number' ? code : 1,
        signal: exitSignal || null,
        stdout: outLines.join('\n'),
        stderr: errLines.join('\n'),
      });
    });
  });
}

function buildSshCommand({ sshPort, wslDir, remoteCmd, connectTimeout = 5 }) {
  const keyPath = `${wslDir.replace(/\/+$/, '')}/id_rsa_prometheus`;
  return [
    'ssh',
    `-p ${Number(sshPort) || 2222}`,
    `-i ${shQuote(keyPath)}`,
    '-o StrictHostKeyChecking=no',
    '-o UserKnownHostsFile=/dev/null',
    `-o ConnectTimeout=${connectTimeout}`,
    '-o BatchMode=yes',
    '-o LogLevel=ERROR',
    'researcher@localhost',
    shQuote(remoteCmd),
  ].join(' ');
}

function buildLlamaServerArgs({ modelPath, draftModel, host, port, threads, gpuLayers }) {
  const args = [
    '-m',
    modelPath,
    '--host',
    host,
    '--port',
    String(port),
    '-t',
    String(threads),
    '-c',
    '2048',
  ];
  if (Number.isFinite(gpuLayers)) {
    args.push('-ngl', String(gpuLayers));
  }
  if (draftModel) {
    args.push('-md', draftModel);
  }
  return args;
}

function parseKeyValueLines(output) {
  const map = {};
  for (const rawLine of String(output || '').split(/\r?\n/)) {
    const idx = rawLine.indexOf('=');
    if (idx > 0) {
      map[rawLine.slice(0, idx).trim()] = rawLine.slice(idx + 1).trim();
    }
  }
  return map;
}

/**
 * Orchestrates the Prometheus OS subsystem lifecycle across VM (WSL2+QEMU),
 * Native host, and Attach modes with idempotent Zero-Leakage teardown.
 */
class SubsystemManager {
  constructor(options = {}) {
    const opts = options || {};
    this.repoRoot = opts.repoRoot || path.resolve(__dirname, '..', '..');
    this.spawnFn = opts.spawnFn || childProcess.spawn;
    this.execFn = opts.execFn || childProcess.execFile;
    this.fetchFn = opts.fetchFn || globalThis.fetch;
    this.onState = typeof opts.onState === 'function' ? opts.onState : () => {};
    this.onLog = typeof opts.onLog === 'function' ? opts.onLog : () => {};
    this.onTelemetry = typeof opts.onTelemetry === 'function' ? opts.onTelemetry : () => {};

    this.sshTimeoutMs = Number.isFinite(opts.sshTimeoutMs) ? opts.sshTimeoutMs : 60000;
    this.sshPollMs = Number.isFinite(opts.sshPollMs) ? opts.sshPollMs : 1000;
    this.healthTimeoutMs = Number.isFinite(opts.healthTimeoutMs) ? opts.healthTimeoutMs : 120000;
    this.healthPollMs = Number.isFinite(opts.healthPollMs) ? opts.healthPollMs : 500;
    this.killTimeoutMs = Number.isFinite(opts.killTimeoutMs) ? opts.killTimeoutMs : 400;

    this._state = {
      state: STATES.OFF,
      mode: null,
      vmStartedByApp: false,
      activeModel: null,
      serverUrl: null,
      regime: null,
      error: null,
      installStep: null,
    };

    this._vmDistro = 'Ubuntu-22.04';
    this._wslDir = '/root/prometheus';
    this._vmSshPort = 2222;
    this._shutdownWslOnExit = true;
    this._lastModels = [];
    this._wslTouchedByApp = false;
    this._terminating = false;
    this._rebooting = false;

    this._engineChild = null;
    this._engineExitError = null;
    this._onEngineExit = null;
    this._activeChild = null;
    this._activeOperation = null;
    this._shutdownPromise = null;
  }

  _trackChild(child, closedChild) {
    if (child) {
      this._activeChild = child;
    } else if (this._activeChild === closedChild) {
      this._activeChild = null;
    }
  }

  _markWslTouched({ distro, wslDir } = {}) {
    this._wslTouchedByApp = true;
    if (distro) {
      this._vmDistro = distro;
    }
    if (wslDir) {
      this._wslDir = wslDir;
    }
  }

  async _execWsl(args, { distro, wslDir, timeout = 15000, signal = null } = {}) {
    assertNotAborted(signal);
    try {
      const res = await execAsync(this.execFn, 'wsl', args, { timeout }, signal);
      this._markWslTouched({ distro, wslDir });
      return res;
    } catch (err) {
      if (!err || err.code !== 'ENOENT') {
        this._markWslTouched({ distro, wslDir });
      }
      throw err;
    }
  }

  async _spawnWsl(args, { distro, wslDir, signal, onLine } = {}) {
    assertNotAborted(signal);
    try {
      const res = await spawnAndWait(this.spawnFn, 'wsl', args, {
        signal,
        onLine,
        onChild: (child, closedChild) => this._trackChild(child, closedChild),
      });
      this._markWslTouched({ distro, wslDir });
      return res;
    } catch (err) {
      if (!err || err.code !== 'ENOENT') {
        this._markWslTouched({ distro, wslDir });
      }
      throw err;
    }
  }

  async _stopVmInWsl({ distro, wslDir, signal = null, logSource = 'shutdown' } = {}) {
    const stopCmd = `cd ${shQuote(wslDir)} && ./stop_vm.sh && /sbin/fstrim -v /`;
    this._emitLog(logSource, 'Running ./stop_vm.sh && /sbin/fstrim -v / inside WSL2...');
    try {
      await execAsync(
        this.execFn,
        'wsl',
        ['-d', distro, '-u', 'root', '-e', 'bash', '-lc', stopCmd],
        { timeout: 30000 },
        signal
      );
    } catch (err) {
      if (isAbortError(err) || (signal && signal.aborted)) {
        throw createAbortError();
      }
      this._emitLog(logSource, `VM stop/fstrim warning: ${err.message}`, 'warn');
    }
  }

  async _shutdownWslHost({ signal = null, logSource = 'shutdown' } = {}) {
    if (!this._shutdownWslOnExit) {
      this._emitLog(logSource, 'Skipping wsl --shutdown (shutdownWslOnExit=false).');
      this._wslTouchedByApp = false;
      return;
    }
    this._emitLog(logSource, 'Shutting down WSL2 (wsl --shutdown)...');
    try {
      await execAsync(this.execFn, 'wsl', ['--shutdown'], { timeout: 15000 }, signal);
    } catch (err) {
      if (isAbortError(err) || (signal && signal.aborted)) {
        throw createAbortError();
      }
      this._emitLog(logSource, `wsl --shutdown warning: ${err.message}`, 'warn');
    }
    this._wslTouchedByApp = false;
  }

  _beginOperation(name, makeResult) {
    if (this._terminating || this._shutdownPromise) {
      return { ok: false, promise: Promise.resolve(makeResult({ aborted: true })) };
    }
    if (this._activeOperation) {
      return {
        ok: false,
        promise: Promise.resolve(
          makeResult({
            error: {
              code: 'operation_in_progress',
              message: `Cannot start ${name} while ${this._activeOperation.name} is in progress.`,
            },
          })
        ),
      };
    }
    const abortController = new AbortController();
    const op = { name, abortController, promise: null };
    this._activeOperation = op;
    return { ok: true, op, signal: abortController.signal };
  }

  getState() {
    return {
      ...this._state,
      activeModel: this._state.activeModel ? { ...this._state.activeModel } : null,
      regime: this._state.regime
        ? {
            ...this._state.regime,
            recommendedEnv: { ...(this._state.regime.recommendedEnv || {}) },
          }
        : null,
      error: this._state.error ? { ...this._state.error } : null,
    };
  }

  _setState(patch) {
    this._state = {
      ...this._state,
      ...patch,
    };
    this.onState(this.getState());
  }

  _emitLog(source, line, level = 'info') {
    this.onLog({
      ts: new Date().toISOString(),
      state: this._state.state,
      source,
      level,
      line: stripNul(line),
    });
  }

  _emitTelemetry(extra = {}) {
    this.onTelemetry({
      ts: new Date().toISOString(),
      state: this._state.state,
      mode: this._state.mode,
      activeModel: this._state.activeModel,
      serverUrl: this._state.serverUrl,
      regime: this._state.regime,
      ...extra,
    });
  }

  _setError(code, message, extra = {}) {
    const errObj = { code, message, ...extra };
    this._setState({
      state: STATES.ERROR,
      error: errObj,
    });
    this._emitLog('subsystem', `[ERROR:${code}] ${message}`, 'error');
    return errObj;
  }

  /**
   * Inspect WSL2 distribution, /dev/kvm, qemu-system-x86_64, and existing qcow2 disk.
   * Never throws on missing prerequisites.
   */
  async inspectVmInstallation(vmCfg = {}) {
    const distro = vmCfg.wslDistro || 'Ubuntu-22.04';
    const wslDir = vmCfg.wslDir || '/root/prometheus';
    if (Object.prototype.hasOwnProperty.call(vmCfg, 'shutdownWslOnExit')) {
      this._shutdownWslOnExit = vmCfg.shutdownWslOnExit !== false;
    }
    if (this._terminating || this._shutdownPromise) {
      return {
        wslOk: false,
        kvmOk: false,
        qemuOk: false,
        diskExists: false,
        wslDir,
        missingPrereqs: ['shutting_down'],
        aborted: true,
      };
    }

    const probeScript = [
      'KVM_OK=0; [ -r /dev/kvm ] && [ -w /dev/kvm ] && KVM_OK=1',
      'QEMU_OK=0; command -v qemu-system-x86_64 >/dev/null 2>&1 && QEMU_OK=1',
      `DISK_DIR=${shQuote(wslDir)}`,
      'DISK_EXISTS=0; [ -f "$DISK_DIR/prometheus-disk.qcow2" ] && DISK_EXISTS=1',
      'echo "WSL_OK=1"',
      'echo "KVM_OK=$KVM_OK"',
      'echo "QEMU_OK=$QEMU_OK"',
      'echo "DISK_EXISTS=$DISK_EXISTS"',
    ].join('; ');

    try {
      const { stdout } = await this._execWsl(
        ['-d', distro, '-u', 'root', '-e', 'bash', '-lc', probeScript],
        { distro, wslDir, timeout: 15000 }
      );

      if (this._terminating || this._shutdownPromise) {
        return {
          wslOk: false,
          kvmOk: false,
          qemuOk: false,
          diskExists: false,
          wslDir,
          missingPrereqs: ['shutting_down'],
          aborted: true,
        };
      }

      const kv = parseKeyValueLines(stdout);
      const wslOk = kv.WSL_OK === '1';
      if (!wslOk) {
        return {
          wslOk: false,
          kvmOk: false,
          qemuOk: false,
          diskExists: false,
          wslDir,
          missingPrereqs: ['wsl'],
        };
      }

      const kvmOk = kv.KVM_OK === '1';
      const qemuOk = kv.QEMU_OK === '1';
      const diskExists = kv.DISK_EXISTS === '1';
      const missingPrereqs = [];
      if (!kvmOk) missingPrereqs.push('kvm');
      if (!qemuOk) missingPrereqs.push('qemu-system-x86_64');

      return {
        wslOk,
        kvmOk,
        qemuOk,
        diskExists,
        wslDir,
        missingPrereqs,
      };
    } catch {
      if (this._terminating || this._shutdownPromise) {
        return {
          wslOk: false,
          kvmOk: false,
          qemuOk: false,
          diskExists: false,
          wslDir,
          missingPrereqs: ['shutting_down'],
          aborted: true,
        };
      }
      return {
        wslOk: false,
        kvmOk: false,
        qemuOk: false,
        diskExists: false,
        wslDir,
        missingPrereqs: ['wsl'],
      };
    }
  }

  async _runWslSync({ distro, wslDir, signal, source = 'wsl' }) {
    assertNotAborted(signal);
    const wslRepoRoot = toWslPath(this.repoRoot);
    const syncScript = path.posix.join(wslRepoRoot, 'infra/wsl/sync_to_wsl.sh');
    const cmd = `bash ${shQuote(syncScript)} ${shQuote(wslDir)} --src ${shQuote(wslRepoRoot)}`;
    const res = await this._spawnWsl(
      ['-d', distro, '-u', 'root', '-e', 'bash', '-lc', cmd],
      {
        distro,
        wslDir,
        signal,
        onLine: (stream, line) => {
          this._emitLog(source, line, stream === 'stderr' ? 'warn' : 'info');
        },
      }
    );
    assertNotAborted(signal);
    if (res.code !== 0) {
      throw createStructuredError(
        'sync_failed',
        `sync_to_wsl.sh exited with code ${res.code}`,
        { exitCode: res.code }
      );
    }
    return res;
  }

  /**
   * Run OOBE installation into WSL2 ext4 (`sync_to_wsl.sh` + optional `provision.sh`).
   */
  installVmOs(vmCfg = {}, { forceReinstall = false } = {}) {
    const guard = this._beginOperation('installVmOs', (fields) => ({
      ok: false,
      usedExisting: false,
      ...fields,
    }));
    if (!guard.ok) {
      return guard.promise;
    }

    const { op, signal } = guard;
    const distro = vmCfg.wslDistro || 'Ubuntu-22.04';
    const wslDir = vmCfg.wslDir || '/root/prometheus';
    this._vmDistro = distro;
    this._wslDir = wslDir;
    if (Object.prototype.hasOwnProperty.call(vmCfg, 'shutdownWslOnExit')) {
      this._shutdownWslOnExit = vmCfg.shutdownWslOnExit !== false;
    }

    const run = async () => {
      this._setState({
        state: STATES.INSTALLING_OS,
        mode: 'vm',
        error: null,
        installStep: 'inspecting',
      });

      try {
        const inspection = await this.inspectVmInstallation(vmCfg);
        assertNotAborted(signal);
        if (!inspection.wslOk) {
          const err = this._setError(
            'missing_prereqs',
            `WSL2 distribution "${distro}" is not available.`,
            { missingPrereqs: inspection.missingPrereqs }
          );
          return { ok: false, usedExisting: false, error: err };
        }

        this._setState({ installStep: 'syncing' });
        this._emitLog('installer', `Syncing Prometheus scripts to ${wslDir}...`);
        await this._runWslSync({ distro, wslDir, signal, source: 'installer' });
        assertNotAborted(signal);

        if (inspection.diskExists && !forceReinstall) {
          this._emitLog('installer', 'Existing prometheus-disk.qcow2 found; reusing OS disk.');
          this._setState({ state: STATES.OFF, installStep: null });
          return { ok: true, usedExisting: true };
        }

        this._setState({ installStep: 'provisioning' });
        this._emitLog('installer', 'Running provision.sh inside WSL2...');
        const provCmd = forceReinstall
          ? `cd ${shQuote(wslDir)} && FORCE_REINSTALL=1 ./provision.sh`
          : `cd ${shQuote(wslDir)} && ./provision.sh`;
        const provRes = await this._spawnWsl(
          ['-d', distro, '-u', 'root', '-e', 'bash', '-lc', provCmd],
          {
            distro,
            wslDir,
            signal,
            onLine: (stream, line) => {
              this._emitLog('installer', line, stream === 'stderr' ? 'warn' : 'info');
            },
          }
        );
        assertNotAborted(signal);

        if (provRes.code !== 0) {
          const err = this._setError(
            'install_failed',
            `provision.sh exited with code ${provRes.code}`,
            { exitCode: provRes.code }
          );
          return { ok: false, usedExisting: false, error: err };
        }

        this._emitLog('installer', 'Prometheus OS VM provisioning complete.');
        this._setState({ state: STATES.OFF, installStep: null });
        return { ok: true, usedExisting: false };
      } catch (err) {
        if (isAbortError(err) || signal.aborted) {
          return { ok: false, usedExisting: false, aborted: true };
        }
        const code = err.structuredCode || (err.code === 'ENOENT' ? 'missing_prereqs' : 'install_failed');
        const errObj = this._setError(code, err.message, err.structuredExtra || {});
        return { ok: false, usedExisting: false, error: errObj };
      } finally {
        if (this._activeOperation === op) {
          this._activeOperation = null;
        }
      }
    };

    op.promise = run();
    return op.promise;
  }

  /**
   * Boot the selected subsystem mode (`vm`, `native`, or `attach`).
   */
  boot(config = {}) {
    const guard = this._beginOperation('boot', (fields) => ({
      ok: false,
      serverUrl: null,
      models: [],
      ...fields,
    }));
    if (!guard.ok) {
      return guard.promise;
    }

    const { op, signal } = guard;

    const run = async () => {
      try {
        const mode = config.mode || 'vm';
        const wasVmStarted = Boolean(this._state.vmStartedByApp);

        if (this._engineChild) {
          await this._stopEngineProcess({
            mode: this._state.mode === 'vm' ? 'vm' : 'native',
            distro: this._vmDistro,
            wslDir: this._wslDir,
            sshPort: this._vmSshPort,
            signal,
          });
          assertNotAborted(signal);
        }

        if (wasVmStarted) {
          await this._stopVmInWsl({
            distro: this._vmDistro,
            wslDir: this._wslDir,
            signal,
            logSource: 'vm',
          });
          assertNotAborted(signal);
          this._setState({
            state: mode === 'vm' ? STATES.BOOTING_VM : STATES.STARTING_ENGINE,
            vmStartedByApp: false,
            activeModel: null,
            regime: null,
            error: null,
          });
        }

        if (mode !== 'vm' && (wasVmStarted || this._wslTouchedByApp)) {
          await this._shutdownWslHost({ signal, logSource: 'vm' });
          assertNotAborted(signal);
        }

        if (mode === 'vm') {
          return await this._bootVm(config, signal);
        }
        if (mode === 'native') {
          return await this._bootNative(config, signal);
        }
        if (mode === 'attach') {
          return await this._bootAttach(config, signal);
        }
        const err = this._setError('invalid_mode', `Unsupported execution mode: ${mode}`);
        return { ok: false, serverUrl: null, models: [], error: err };
      } catch (err) {
        if (isAbortError(err) || signal.aborted) {
          return { ok: false, aborted: true, serverUrl: null, models: [] };
        }
        const code = err.structuredCode || (err.code === 'ENOENT' ? 'missing_prereqs' : 'boot_failed');
        const errObj = this._setError(code, err.message, err.structuredExtra || {});
        return {
          ok: false,
          serverUrl: null,
          models: this._lastModels,
          error: errObj,
        };
      } finally {
        if (this._activeOperation === op) {
          this._activeOperation = null;
        }
      }
    };

    op.promise = run();
    return op.promise;
  }

  async _waitForGuestSsh({ distro, wslDir, sshPort, signal }) {
    const deadline = Date.now() + this.sshTimeoutMs;
    const sshProbe = buildSshCommand({
      sshPort,
      wslDir,
      remoteCmd: 'true',
      connectTimeout: 3,
    });

    while (Date.now() <= deadline) {
      assertNotAborted(signal);
      try {
        await execAsync(
          this.execFn,
          'wsl',
          ['-d', distro, '-u', 'root', '-e', 'bash', '-lc', sshProbe],
          { timeout: 10000 },
          signal
        );
        assertNotAborted(signal);
        return;
      } catch (err) {
        if (isAbortError(err) || (signal && signal.aborted)) {
          throw createAbortError();
        }
        if (Date.now() >= deadline) {
          throw createStructuredError('vm_ssh_timeout', 'Timed out waiting for VM SSH readiness.');
        }
        await sleep(this.sshPollMs, signal);
        assertNotAborted(signal);
      }
    }
    throw createStructuredError('vm_ssh_timeout', 'Timed out waiting for VM SSH readiness.');
  }

  async _scanGuestModels({ distro, wslDir, sshPort, guestModelDirs, signal }) {
    assertNotAborted(signal);
    const dirs = Array.isArray(guestModelDirs) && guestModelDirs.length > 0
      ? guestModelDirs
      : ['/home/researcher/models', '/opt/models'];
    const quotedDirs = dirs.map(shQuote).join(' ');
    const findCmd = `find ${quotedDirs} -maxdepth 2 -type f -iname '*.gguf' -printf '%s\\t%p\\n' 2>/dev/null || true`;
    const sshCmd = buildSshCommand({ sshPort, wslDir, remoteCmd: findCmd });

    const { stdout } = await execAsync(
      this.execFn,
      'wsl',
      ['-d', distro, '-u', 'root', '-e', 'bash', '-lc', sshCmd],
      { timeout: 15000 },
      signal
    );
    assertNotAborted(signal);

    const models = parseRemoteModelListing(stdout);
    this._lastModels = models;
    return models;
  }

  async _resolveGuestModel({
    models,
    selectedModel,
    distro,
    wslDir,
    sshPort,
    signal,
    forceStat = false,
  }) {
    assertNotAborted(signal);
    if (selectedModel) {
      if (!forceStat) {
        const matched = models.find((m) => m.path === selectedModel);
        if (matched) {
          return matched;
        }
      }
      const statCmd = `[ -f ${shQuote(selectedModel)} ] && stat -c '%s' ${shQuote(selectedModel)}`;
      const sshCmd = buildSshCommand({ sshPort, wslDir, remoteCmd: statCmd });
      try {
        const { stdout } = await execAsync(
          this.execFn,
          'wsl',
          ['-d', distro, '-u', 'root', '-e', 'bash', '-lc', sshCmd],
          { timeout: 10000 },
          signal
        );
        assertNotAborted(signal);
        const bytes = Number(String(stdout).trim());
        if (Number.isFinite(bytes) && bytes > 0) {
          const modelObj = {
            name: path.posix.basename(selectedModel),
            path: selectedModel,
            sizeBytes: bytes,
            sizeGib: Math.round((bytes / GIB) * 100) / 100,
          };
          const idx = this._lastModels.findIndex((m) => m.path === selectedModel);
          if (idx >= 0) {
            this._lastModels[idx] = modelObj;
          }
          return modelObj;
        }
      } catch (err) {
        if (isAbortError(err) || (signal && signal.aborted)) {
          throw createAbortError();
        }
      }
      this._lastModels = this._lastModels.filter((m) => m.path !== selectedModel);
      throw createStructuredError(
        'model_missing',
        `Selected GGUF model not found inside guest VM: ${selectedModel}`,
        { modelPath: selectedModel }
      );
    }

    if (models.length > 0) {
      return models[0];
    }

    throw createStructuredError(
      'model_missing',
      'No .gguf models discovered in guest VM directories.'
    );
  }

  async _stopEngineProcess({ mode, distro, wslDir, sshPort, signal } = {}) {
    if (this._engineChild) {
      await killChild(this._engineChild, this.killTimeoutMs);
      this._engineChild = null;
    }
    this._engineExitError = null;
    assertNotAborted(signal);

    if (mode === 'vm') {
      // Split pidfile string so literal 'llama-server' never appears in bash -c cmdline (avoids pkill self-match).
      const stopRemote =
        'PIDFILE="/tmp/prometheus-llama""-server.pid"; ' +
        'if [ -f "$PIDFILE" ]; then ' +
        'PID=$(cat "$PIDFILE" 2>/dev/null || true); ' +
        'if [ -n "$PID" ]; then ' +
        'kill "$PID" 2>/dev/null || true; ' +
        'i=0; while kill -0 "$PID" 2>/dev/null && [ "$i" -lt 20 ]; do sleep 0.1; i=$((i + 1)); done; ' +
        'if kill -0 "$PID" 2>/dev/null; then kill -9 "$PID" 2>/dev/null || true; sleep 0.1; fi; ' +
        'fi; ' +
        'rm -f "$PIDFILE"; ' +
        'fi; ' +
        "if pkill -f '[l]lama-server' 2>/dev/null; then " +
        "i=0; while pgrep -f '[l]lama-server' >/dev/null 2>&1 && [ \"$i\" -lt 10 ]; do sleep 0.1; i=$((i + 1)); done; " +
        "pkill -9 -f '[l]lama-server' 2>/dev/null || true; " +
        'fi';
      const sshCmd = buildSshCommand({ sshPort, wslDir, remoteCmd: stopRemote });
      try {
        await execAsync(
          this.execFn,
          'wsl',
          ['-d', distro, '-u', 'root', '-e', 'bash', '-lc', sshCmd],
          { timeout: 10000 },
          signal
        );
      } catch (err) {
        if (isAbortError(err) || (signal && signal.aborted)) {
          throw createAbortError();
        }
        // Best-effort remote process cleanup
      }
      assertNotAborted(signal);
    }
  }

  _spawnEngineChild(cmd, args, { env, source }) {
    this._engineExitError = null;
    const child = this.spawnFn(cmd, args, env ? { env } : {});
    this._engineChild = child;

    let markerError = null;
    let lastErrorDetail = '';
    const captureErrorLine = (line, isStderr) => {
      const trimmed = String(line || '').trim();
      if (!trimmed || trimmed.startsWith('__PROMETHEUS_ERR__')) return;
      if (/(error|failed|unknown tensor|invalid|cannot|abort|out of memory|unable to load)/i.test(trimmed)) {
        lastErrorDetail = trimmed;
      } else if (isStderr && !lastErrorDetail) {
        lastErrorDetail = trimmed;
      }
    };
    attachLineStream(child.stdout, (line) => {
      if (line.includes('__PROMETHEUS_ERR__:engine_missing')) {
        markerError = 'engine_missing';
      }
      captureErrorLine(line, false);
      this._emitLog(source, line, 'info');
    });
    attachLineStream(child.stderr, (line) => {
      if (line.includes('__PROMETHEUS_ERR__:engine_missing')) {
        markerError = 'engine_missing';
      }
      captureErrorLine(line, true);
      this._emitLog(source, line, 'warn');
    });

    if (typeof child.once === 'function') {
      child.once('exit', () => {
        closedChildren.add(child);
      });
      child.once('error', (err) => {
        closedChildren.add(child);
        if (this._engineChild === child) {
          this._engineExitError = createStructuredError(
            err.code === 'ENOENT' ? 'engine_missing' : 'engine_failed',
            err.message
          );
          if (this._onEngineExit) {
            this._onEngineExit();
          }
        }
      });
      child.once('close', (code, exitSignal) => {
        closedChildren.add(child);
        if (this._engineChild === child && !child.killed && code !== 0) {
          const detail = code === null
            ? `signal ${exitSignal || 'unknown'}`
            : `code ${code}`;
          const suffix = lastErrorDetail ? ` (${lastErrorDetail.slice(0, 180)})` : '';
          this._engineExitError = createStructuredError(
            markerError || (code === 127 ? 'engine_missing' : 'engine_failed'),
            `llama-server exited prematurely with ${detail}${suffix}`,
            { exitCode: code, signal: exitSignal || null, stderrTail: lastErrorDetail || null }
          );
          if (this._onEngineExit) {
            this._onEngineExit();
          }
        }
      });
    }

    return child;
  }

  async _waitForHealth({ serverUrl, signal }) {
    const deadline = Date.now() + this.healthTimeoutMs;
    const healthUrl = `${serverUrl.replace(/\/+$/, '')}/health`;

    while (Date.now() <= deadline) {
      assertNotAborted(signal);
      if (this._engineExitError) {
        throw this._engineExitError;
      }

      try {
        const res = await this.fetchFn(healthUrl, signal ? { signal } : {});
        assertNotAborted(signal);
        if (this._engineExitError) {
          throw this._engineExitError;
        }
        if (res && (res.ok || res.status === 200)) {
          return;
        }
      } catch (err) {
        if (isAbortError(err) || (signal && signal.aborted)) {
          throw createAbortError();
        }
      }

      assertNotAborted(signal);
      if (this._engineExitError) {
        throw this._engineExitError;
      }

      if (Date.now() >= deadline) {
        throw createStructuredError(
          'engine_health_timeout',
          `Timed out waiting for llama-server /health at ${healthUrl}`
        );
      }

      const sleepAbort = new AbortController();
      const onCallerAbort = () => sleepAbort.abort();
      if (signal) {
        signal.addEventListener('abort', onCallerAbort, { once: true });
      }
      this._onEngineExit = () => sleepAbort.abort();
      try {
        await sleep(this.healthPollMs, sleepAbort.signal);
      } catch (err) {
        assertNotAborted(signal);
        if (this._engineExitError) {
          throw this._engineExitError;
        }
        if (!isAbortError(err)) {
          throw err;
        }
      } finally {
        this._onEngineExit = null;
        if (signal) {
          signal.removeEventListener('abort', onCallerAbort);
        }
      }
    }

    assertNotAborted(signal);
    if (this._engineExitError) {
      throw this._engineExitError;
    }
    throw createStructuredError(
      'engine_health_timeout',
      `Timed out waiting for llama-server /health at ${healthUrl}`
    );
  }

  async _startGuestEngine({ vmCfg, modelObj, draftModel, signal }) {
    assertNotAborted(signal);
    const distro = vmCfg.wslDistro || 'Ubuntu-22.04';
    const wslDir = vmCfg.wslDir || '/root/prometheus';
    const sshPort = Number(vmCfg.sshPort) || 2222;
    const apiPort = Number(vmCfg.apiPort) || 8080;
    const ramMb = Number(vmCfg.ramMb) || 8192;
    const vcpus = Number(vmCfg.vcpus) || 6;
    const serverUrl = `http://127.0.0.1:${apiPort}`;

    const regime = classifyRegime({
      modelBytes: modelObj.sizeBytes,
      allocatedRamGib: ramMb / 1024,
      mode: 'vm',
    });

    const DEFAULT_GUEST_BINARIES = new Set([
      '/home/researcher/llama-server',
      '/home/researcher/llama_prism/build/bin/llama-server',
      '/home/researcher/llama_prism_p250/build/bin/llama-server',
    ]);
    const DEFAULT_GUEST_CANDIDATES = [
      '/home/researcher/llama_prism_p250/build/bin/llama-server',
      '/home/researcher/llama_prism/build/bin/llama-server',
      '/home/researcher/llama.cpp/build/bin/llama-server',
      '/home/researcher/llama-server',
      '/usr/local/bin/llama-server',
    ];

    const isRamaB = regime.regime === 'rama_b_out_of_core';
    if (isRamaB && !vmCfg.guestBinaryRamaB) {
      throw createStructuredError(
        'engine_missing_rama_b',
        'Model exceeds RAM budget and requires a Branch B (io_uring) llama-server binary. Configure guestBinaryRamaB with a binary built using core/llama_iouring_integration.patch.'
      );
    }
    const isRamaBExplicit = Boolean(isRamaB && vmCfg.guestBinaryRamaB);
    const binary = isRamaBExplicit
      ? vmCfg.guestBinaryRamaB
      : vmCfg.guestBinaryRamaA || '/home/researcher/llama_prism_p250/build/bin/llama-server';

    if (!binary) {
      throw createStructuredError('engine_missing', 'No guest llama-server binary configured.');
    }

    assertNotAborted(signal);
    this._setState({
      activeModel: modelObj,
      regime,
      serverUrl,
    });
    this._emitTelemetry({ allocatedRamGib: ramMb / 1024, flags: regime.recommendedEnv });

    const envAssignments = Object.entries(regime.recommendedEnv)
      .map(([k, v]) => `${k}=${shQuote(v)}`)
      .join(' ');
    const serverArgs = buildLlamaServerArgs({
      modelPath: modelObj.path,
      draftModel,
      host: '0.0.0.0',
      port: 8080,
      threads: vcpus,
    }).map(shQuote).join(' ');

    const candidatePaths = !isRamaBExplicit && DEFAULT_GUEST_BINARIES.has(binary)
      ? Array.from(new Set([...DEFAULT_GUEST_CANDIDATES, binary]))
      : [binary];
    const candidateExpr = candidatePaths.map(shQuote).join(' ');
    const fallbackPathLookup = !isRamaBExplicit && DEFAULT_GUEST_BINARIES.has(binary)
      ? 'if [ -z "$BIN" ] && command -v llama-server >/dev/null 2>&1; then BIN="$(command -v llama-server)"; fi'
      : `if [ -z "$BIN" ] && command -v ${shQuote(binary)} >/dev/null 2>&1; then BIN="$(command -v ${shQuote(binary)})"; fi`;

    const remoteCmd = [
      `BIN=""; for c in ${candidateExpr}; do if [ -x "$c" ]; then BIN="$c"; break; fi; done`,
      fallbackPathLookup,
      'if [ -z "$BIN" ]; then echo "__PROMETHEUS_ERR__:engine_missing"; exit 127; fi',
      'BIN_DIR="$(dirname "$BIN")"',
      'echo "[guest] Resolved binary: $BIN"',
      'echo $$ > /tmp/prometheus-llama-server.pid',
      `exec env LD_LIBRARY_PATH="$BIN_DIR:\${LD_LIBRARY_PATH:-}" ${envAssignments} "$BIN" ${serverArgs}`,
    ].join('; ');

    const sshCmd = buildSshCommand({ sshPort, wslDir, remoteCmd });
    this._emitLog('llama-server', `Starting ${binary} (${regime.badge}) on 0.0.0.0:8080`);
    this._spawnEngineChild('wsl', ['-d', distro, '-u', 'root', '-e', 'bash', '-lc', sshCmd], {
      source: 'llama-server',
    });

    await this._waitForHealth({ serverUrl, signal });
    assertNotAborted(signal);
    return { serverUrl, regime };
  }

  async _startNativeEngine({ nativeCfg, modelObj, draftModel, signal }) {
    assertNotAborted(signal);
    const binaryPath = nativeCfg.binaryPath || '';
    if (!isExistingFile(binaryPath)) {
      throw createStructuredError(
        'engine_missing',
        `Native llama-server binary not found: ${binaryPath || '(empty)'}`,
        { binaryPath }
      );
    }

    const apiPort = Number(nativeCfg.apiPort) || 8080;
    const threads = Number(nativeCfg.threads) || 4;
    const gpuLayers = Number.isFinite(Number(nativeCfg.gpuLayers)) ? Number(nativeCfg.gpuLayers) : 0;
    const ramBudgetGib = Number(nativeCfg.ramBudgetGib) || 8;
    const serverUrl = `http://127.0.0.1:${apiPort}`;

    const regime = classifyRegime({
      modelBytes: modelObj.sizeBytes,
      allocatedRamGib: ramBudgetGib,
      mode: 'native',
    });

    assertNotAborted(signal);
    this._setState({
      activeModel: modelObj,
      regime,
      serverUrl,
    });
    this._emitTelemetry({ allocatedRamGib: ramBudgetGib, flags: regime.recommendedEnv });

    const args = buildLlamaServerArgs({
      modelPath: modelObj.path,
      draftModel,
      host: '127.0.0.1',
      port: apiPort,
      threads,
      gpuLayers,
    });

    this._emitLog('llama-server', `Starting native ${binaryPath} (${regime.badge}) on ${serverUrl}`);
    this._spawnEngineChild(binaryPath, args, {
      env: { ...process.env, ...regime.recommendedEnv },
      source: 'llama-server',
    });

    await this._waitForHealth({ serverUrl, signal });
    assertNotAborted(signal);
    return { serverUrl, regime };
  }

  async _bootVm(config, signal) {
    assertNotAborted(signal);
    const vmCfg = config.vm || {};
    const distro = vmCfg.wslDistro || 'Ubuntu-22.04';
    const wslDir = vmCfg.wslDir || '/root/prometheus';
    const ramMb = Number(vmCfg.ramMb) || 8192;
    const vcpus = Number(vmCfg.vcpus) || 6;
    const throttleEnabled = vmCfg.throttleEnabled ? '1' : '0';
    const bpsTotal = Number(vmCfg.bpsTotal) || 167772160;
    const iopsTotal = Number(vmCfg.iopsTotal) || 150;
    const enableHugepages = vmCfg.enableHugepages ? '1' : '0';
    const vcpuPinning = vmCfg.vcpuPinning ? String(vmCfg.vcpuPinning) : '';
    const sshPort = Number(vmCfg.sshPort) || 2222;
    const apiPort = Number(vmCfg.apiPort) || 8080;
    const serverUrl = `http://127.0.0.1:${apiPort}`;

    this._vmDistro = distro;
    this._wslDir = wslDir;
    this._vmSshPort = sshPort;
    this._shutdownWslOnExit = vmCfg.shutdownWslOnExit !== false;

    this._setState({
      state: STATES.BOOTING_VM,
      mode: 'vm',
      vmStartedByApp: true,
      serverUrl,
      error: null,
      installStep: null,
    });

    this._emitLog('vm', 'Syncing repository scripts to WSL2 native ext4...');
    await this._runWslSync({ distro, wslDir, signal, source: 'vm' });
    assertNotAborted(signal);

    if (vmCfg.enableHugepages) {
      this._emitLog('vm', `Configuring 1GB HugePages (RAM_MB=${ramMb})...`);
      const hpCmd = `cd ${shQuote(wslDir)} && RAM_MB=${ramMb} ./setup_hugepages.sh`;
      const hpRes = await this._spawnWsl(
        ['-d', distro, '-u', 'root', '-e', 'bash', '-lc', hpCmd],
        {
          distro,
          wslDir,
          signal,
          onLine: (stream, line) => this._emitLog('vm', line, stream === 'stderr' ? 'warn' : 'info'),
        }
      );
      assertNotAborted(signal);
      if (hpRes.code !== 0) {
        throw createStructuredError(
          'hugepages_failed',
          `setup_hugepages.sh exited with code ${hpRes.code}`,
          { exitCode: hpRes.code }
        );
      }
    }

    const vmEnvParts = [
      `RAM_MB=${ramMb}`,
      `VCPU_CORES=${vcpus}`,
      `THROTTLE_ENABLED=${throttleEnabled}`,
      `BPS_TOTAL=${bpsTotal}`,
      `IOPS_TOTAL=${iopsTotal}`,
      `ENABLE_HUGEPAGES=${enableHugepages}`,
      `SSH_PORT=${sshPort}`,
      `API_PORT=${apiPort}`,
      'DAEMON=1',
    ];
    if (vcpuPinning) {
      vmEnvParts.push(`VCPU_PINNING=${shQuote(vcpuPinning)}`);
    }

    const runVmCmd = `cd ${shQuote(wslDir)} && ${vmEnvParts.join(' ')} ./run_vm.sh`;
    this._emitLog('vm', `Booting QEMU VM (RAM_MB=${ramMb}, VCPU_CORES=${vcpus})...`);
    const vmRes = await this._spawnWsl(
      ['-d', distro, '-u', 'root', '-e', 'bash', '-lc', runVmCmd],
      {
        distro,
        wslDir,
        signal,
        onLine: (stream, line) => this._emitLog('vm', line, stream === 'stderr' ? 'warn' : 'info'),
      }
    );
    assertNotAborted(signal);

    if (vmRes.code !== 0) {
      const combined = `${vmRes.stdout}\n${vmRes.stderr}`;
      if (combined.includes('prometheus-disk.qcow2') || combined.includes('provision.sh')) {
        throw createStructuredError(
          'needs_install',
          'Prometheus OS VM disk not provisioned yet. Run OS installation first.'
        );
      }
      throw createStructuredError(
        'vm_boot_failed',
        `run_vm.sh exited with code ${vmRes.code}`,
        { exitCode: vmRes.code }
      );
    }

    this._emitLog('vm', 'Waiting for guest SSH readiness...');
    await this._waitForGuestSsh({ distro, wslDir, sshPort, signal });
    assertNotAborted(signal);

    this._setState({ state: STATES.VM_ONLINE });
    this._emitLog('vm', 'Guest VM is online; scanning guest .gguf models...');

    const models = await this._scanGuestModels({
      distro,
      wslDir,
      sshPort,
      guestModelDirs: vmCfg.guestModelDirs,
      signal,
    });
    assertNotAborted(signal);

    const activeModel = await this._resolveGuestModel({
      models,
      selectedModel: vmCfg.selectedModel || '',
      distro,
      wslDir,
      sshPort,
      signal,
    });
    assertNotAborted(signal);

    this._setState({ state: STATES.STARTING_ENGINE });
    await this._startGuestEngine({
      vmCfg,
      modelObj: activeModel,
      draftModel: vmCfg.draftModel || '',
      signal,
    });
    assertNotAborted(signal);

    this._setState({ state: STATES.READY });
    this._emitTelemetry({ event: 'ready' });
    return { ok: true, serverUrl, models };
  }

  async _bootNative(config, signal) {
    assertNotAborted(signal);
    const nativeCfg = config.native || {};
    const apiPort = Number(nativeCfg.apiPort) || 8080;
    const serverUrl = `http://127.0.0.1:${apiPort}`;
    const selectedModel = nativeCfg.selectedModel || '';

    this._setState({
      state: STATES.STARTING_ENGINE,
      mode: 'native',
      vmStartedByApp: false,
      activeModel: null,
      serverUrl: null,
      regime: null,
      error: null,
      installStep: null,
    });

    let models = [];
    let modelObj = null;

    if (selectedModel) {
      if (!isExistingFile(selectedModel)) {
        throw createStructuredError(
          'model_missing',
          `GGUF model file not found: ${selectedModel}`,
          { modelPath: selectedModel }
        );
      }
      const stat = fs.statSync(selectedModel);
      modelObj = {
        name: path.basename(selectedModel),
        path: selectedModel,
        sizeBytes: stat.size,
        sizeGib: Math.round((stat.size / GIB) * 100) / 100,
      };
      models = [modelObj];
    } else {
      const scan = await scanLocalModels(nativeCfg.modelDirs || []);
      assertNotAborted(signal);
      models = scan.models;
      if (models.length === 0) {
        throw createStructuredError(
          'model_missing',
          'No .gguf models found in configured local directories.'
        );
      }
      modelObj = models[0];
    }

    this._lastModels = models;
    this._setState({ state: STATES.STARTING_ENGINE });

    await this._startNativeEngine({
      nativeCfg,
      modelObj,
      draftModel: nativeCfg.draftModel || '',
      signal,
    });
    assertNotAborted(signal);

    this._setState({ state: STATES.READY });
    this._emitTelemetry({ event: 'ready' });
    return { ok: true, serverUrl, models };
  }

  async _bootAttach(config, signal) {
    assertNotAborted(signal);
    const attachCfg = config.attach || {};
    const serverUrl = String(attachCfg.serverUrl || 'http://127.0.0.1:8080').replace(/\/+$/, '');

    this._setState({
      state: STATES.STARTING_ENGINE,
      mode: 'attach',
      vmStartedByApp: false,
      serverUrl,
      activeModel: null,
      regime: null,
      error: null,
      installStep: null,
    });

    try {
      const res = await this.fetchFn(`${serverUrl}/health`, signal ? { signal } : {});
      assertNotAborted(signal);
      if (!res || (!res.ok && res.status !== 200)) {
        const statusCode = res ? res.status : 'unknown';
        throw createStructuredError(
          'attach_unreachable',
          `External server /health returned status ${statusCode}`
        );
      }
    } catch (err) {
      if (isAbortError(err) || (signal && signal.aborted)) {
        throw createAbortError();
      }
      if (err.structuredCode) {
        throw err;
      }
      throw createStructuredError(
        'attach_unreachable',
        `Unable to reach external llama-server at ${serverUrl}: ${err.message}`
      );
    }

    assertNotAborted(signal);
    this._setState({ state: STATES.READY });
    this._emitTelemetry({ event: 'ready' });
    return { ok: true, serverUrl, models: [] };
  }

  /**
   * Hot-swap active model without tearing down QEMU in VM mode.
   */
  switchModel(config = {}, modelPath, draftPath) {
    const guard = this._beginOperation('switchModel', (fields) => ({
      ok: false,
      ...fields,
    }));
    if (!guard.ok) {
      return guard.promise;
    }

    const { op, signal } = guard;

    const run = async () => {
      try {
        if (config?.mode && this._state.mode && config.mode !== this._state.mode) {
          return {
            ok: false,
            error: {
              code: 'mode_mismatch',
              message: 'Execution mode changed; reboot required before switching models.',
            },
          };
        }

        const mode = config.mode || this._state.mode || 'vm';
        if (mode === 'attach') {
          return {
            ok: false,
            error: {
              code: 'unsupported_in_attach',
              message: 'Model hot-swap is not supported in attach mode.',
            },
          };
        }

        if (!modelPath) {
          const err = this._setError('model_missing', 'No target GGUF model path provided.');
          return { ok: false, error: err };
        }

        this._setState({
          state: STATES.RELOADING_MODEL,
          error: null,
        });
        this._emitLog('engine', `Hot-swapping model to ${modelPath}...`);

        if (mode === 'vm') {
          const vmCfg = config.vm || {};
          const distro = vmCfg.wslDistro || this._vmDistro || 'Ubuntu-22.04';
          const wslDir = vmCfg.wslDir || this._wslDir || '/root/prometheus';
          const sshPort = Number(vmCfg.sshPort) || this._vmSshPort || 2222;
          const resolvedDraft = draftPath !== undefined ? draftPath : (vmCfg.draftModel || '');

          await this._stopEngineProcess({ mode: 'vm', distro, wslDir, sshPort, signal });
          assertNotAborted(signal);

          const modelObj = await this._resolveGuestModel({
            models: [],
            selectedModel: modelPath,
            distro,
            wslDir,
            sshPort,
            signal,
            forceStat: true,
          });
          assertNotAborted(signal);

          await this._startGuestEngine({
            vmCfg,
            modelObj,
            draftModel: resolvedDraft,
            signal,
          });
          assertNotAborted(signal);
        } else {
          const nativeCfg = config.native || {};
          const resolvedDraft = draftPath !== undefined ? draftPath : (nativeCfg.draftModel || '');

          await this._stopEngineProcess({ mode: 'native', signal });
          assertNotAborted(signal);

          if (!isExistingFile(modelPath)) {
            throw createStructuredError(
              'model_missing',
              `GGUF model file not found: ${modelPath}`,
              { modelPath }
            );
          }
          const stat = fs.statSync(modelPath);
          const modelObj = {
            name: path.basename(modelPath),
            path: modelPath,
            sizeBytes: stat.size,
            sizeGib: Math.round((stat.size / GIB) * 100) / 100,
          };
          await this._startNativeEngine({
            nativeCfg,
            modelObj,
            draftModel: resolvedDraft,
            signal,
          });
          assertNotAborted(signal);
        }

        this._setState({ state: STATES.READY });
        this._emitTelemetry({ event: 'model_switched' });
        return { ok: true };
      } catch (err) {
        if (isAbortError(err) || signal.aborted) {
          return { ok: false, aborted: true };
        }
        const code = err.structuredCode || 'switch_failed';
        const errObj = this._setError(code, err.message, err.structuredExtra || {});
        return { ok: false, error: errObj };
      } finally {
        if (this._activeOperation === op) {
          this._activeOperation = null;
        }
      }
    };

    op.promise = run();
    return op.promise;
  }

  /**
   * Perform idempotent Zero-Leakage teardown (`stop_vm.sh` -> `fstrim` -> `wsl --shutdown`).
   */
  shutdown(options = {}) {
    const keepApp = Boolean(options && options.keepApp);
    if (!keepApp) {
      this._terminating = true;
    }
    if (this._shutdownPromise) {
      return this._shutdownPromise;
    }

    this._shutdownPromise = this._performShutdown().finally(() => {
      this._shutdownPromise = null;
    });
    return this._shutdownPromise;
  }

  async _performShutdown() {
    const activeOp = this._activeOperation;
    const initialActiveChild = this._activeChild;
    const wasVmStarted = Boolean(this._state.vmStartedByApp);
    const wasWslTouched = Boolean(this._wslTouchedByApp);
    const hasActiveWork = Boolean(
      activeOp ||
        this._engineChild ||
        initialActiveChild ||
        this._state.state !== STATES.OFF
    );

    if (!wasVmStarted && !wasWslTouched && !hasActiveWork) {
      return;
    }

    const distro = this._vmDistro || 'Ubuntu-22.04';
    const wslDir = this._wslDir || '/root/prometheus';
    const sshPort = this._vmSshPort || 2222;
    const prevMode = this._state.mode;

    this._setState({
      state: STATES.SHUTTING_DOWN,
      error: null,
      installStep: null,
    });
    this._emitLog('shutdown', 'Initiating Zero-Leakage subsystem teardown...');

    if (activeOp && activeOp.abortController) {
      activeOp.abortController.abort(createAbortError('Shutdown requested'));
    }

    const childToKill = initialActiveChild || this._activeChild;
    if (childToKill) {
      await killChild(childToKill, this.killTimeoutMs);
      if (this._activeChild === childToKill) {
        this._activeChild = null;
      }
    }

    if (activeOp && activeOp.promise) {
      const raceAbort = new AbortController();
      try {
        await Promise.race([
          activeOp.promise.catch(() => {}),
          sleep(1000, raceAbort.signal).catch(() => {}),
        ]);
      } finally {
        raceAbort.abort();
      }
    }

    if (this._activeChild) {
      const leftoverChild = this._activeChild;
      await killChild(leftoverChild, this.killTimeoutMs);
      if (this._activeChild === leftoverChild) {
        this._activeChild = null;
      }
    }

    await this._stopEngineProcess({
      mode: wasVmStarted && prevMode === 'vm' ? 'vm' : 'native',
      distro,
      wslDir,
      sshPort,
    });

    if (wasVmStarted) {
      await this._stopVmInWsl({ distro, wslDir, logSource: 'shutdown' });
    }

    if (wasVmStarted || this._wslTouchedByApp) {
      await this._shutdownWslHost({ logSource: 'shutdown' });
    }

    this._setState({
      state: STATES.OFF,
      vmStartedByApp: false,
      activeModel: null,
      serverUrl: null,
      regime: null,
      error: null,
      installStep: null,
    });
    this._emitLog('shutdown', 'Subsystem powered off cleanly.');
  }

  async reboot(config = {}) {
    if (this._terminating) {
      return { ok: false, aborted: true, serverUrl: null, models: [] };
    }
    if (this._rebooting || this._shutdownPromise || this._activeOperation) {
      return {
        ok: false,
        serverUrl: null,
        models: [],
        error: {
          code: 'operation_in_progress',
          message: `Cannot start reboot while ${
            this._rebooting
              ? 'reboot'
              : (this._activeOperation ? this._activeOperation.name : 'shutdown')
          } is in progress.`,
        },
      };
    }

    this._rebooting = true;
    try {
      await this.shutdown({ keepApp: true });
      if (this._terminating) {
        return { ok: false, aborted: true, serverUrl: null, models: [] };
      }
      return await this.boot(config);
    } finally {
      this._rebooting = false;
    }
  }
}

module.exports = {
  STATES,
  SubsystemManager,
  toWslPath,
  shQuote,
};
