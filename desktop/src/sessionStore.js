'use strict';

const crypto = require('node:crypto');
const path = require('node:path');
const {
  atomicWriteJson,
  readJsonWithRecovery,
  deepClone,
  isPlainObject,
} = require('./configStore');

function createEmptyStore() {
  return {
    schemaVersion: 1,
    sessions: [],
  };
}

function normalizeStore(parsed) {
  if (Array.isArray(parsed)) {
    return { schemaVersion: 1, sessions: parsed };
  }
  return {
    schemaVersion: parsed.schemaVersion || 1,
    sessions: Array.isArray(parsed.sessions) ? parsed.sessions : [],
  };
}

function sortNewestFirst(sessions) {
  return [...sessions].sort((a, b) => {
    const updDiff = (Number(b.updatedAt) || 0) - (Number(a.updatedAt) || 0);
    if (updDiff !== 0) {
      return updDiff;
    }
    return (Number(b.createdAt) || 0) - (Number(a.createdAt) || 0);
  });
}

class SessionStore {
  constructor(baseDir) {
    this.baseDir = baseDir;
    this.filePath = path.join(baseDir, 'sessions.json');
    this.recoveredFromCorrupt = false;
    this.backupPath = null;
  }

  _readStore() {
    const result = readJsonWithRecovery(this.filePath, {
      validate: (parsed) => (
        Array.isArray(parsed)
        || (isPlainObject(parsed) && Array.isArray(parsed.sessions))
      ),
      createFallback: createEmptyStore,
    });
    this.recoveredFromCorrupt = result.recoveredFromCorrupt;
    this.backupPath = result.backupPath;
    return normalizeStore(result.data);
  }

  _nextTimestamp(sessions) {
    let maxTs = 0;
    for (const session of sessions) {
      const u = Number(session.updatedAt) || 0;
      const c = Number(session.createdAt) || 0;
      if (u > maxTs) maxTs = u;
      if (c > maxTs) maxTs = c;
    }
    return Math.max(Date.now(), maxTs + 1);
  }

  load() {
    const store = this._readStore();
    return {
      sessions: deepClone(sortNewestFirst(store.sessions)),
      recoveredFromCorrupt: this.recoveredFromCorrupt,
      backupPath: this.backupPath,
    };
  }

  list() {
    return this.load().sessions;
  }

  get(id) {
    const store = this._readStore();
    const found = store.sessions.find((s) => s.id === id);
    return found ? deepClone(found) : null;
  }

  create(title = 'New Session', modelPath = '') {
    const store = this._readStore();
    const ts = this._nextTimestamp(store.sessions);
    const cleanTitle = String(title || '').trim() || 'New Session';
    const session = {
      id: crypto.randomUUID(),
      title: cleanTitle,
      modelPath: modelPath || '',
      createdAt: ts,
      updatedAt: ts,
      messages: [],
    };
    store.sessions.push(session);
    atomicWriteJson(this.filePath, store);
    return deepClone(session);
  }

  appendMessage(id, msg) {
    const store = this._readStore();
    const session = store.sessions.find((s) => s.id === id);
    if (!session) {
      throw new Error(`Session not found: ${id}`);
    }
    const ts = this._nextTimestamp(store.sessions);
    const entry = {
      id: (msg && msg.id) || crypto.randomUUID(),
      role: (msg && msg.role) || 'user',
      content: msg && msg.content !== undefined ? String(msg.content) : '',
      reasoning: msg && msg.reasoning !== undefined ? String(msg.reasoning) : '',
      metrics: msg && msg.metrics !== undefined ? deepClone(msg.metrics) : null,
      createdAt: (msg && msg.createdAt) || ts,
    };
    if (msg && msg.modelPath) {
      entry.modelPath = msg.modelPath;
    }
    session.messages.push(entry);
    session.updatedAt = ts;
    atomicWriteJson(this.filePath, store);
    return deepClone(session);
  }

  rename(id, title) {
    const store = this._readStore();
    const session = store.sessions.find((s) => s.id === id);
    if (!session) {
      throw new Error(`Session not found: ${id}`);
    }
    const cleanTitle = String(title || '').trim();
    if (cleanTitle) {
      session.title = cleanTitle;
    }
    session.updatedAt = this._nextTimestamp(store.sessions);
    atomicWriteJson(this.filePath, store);
    return deepClone(session);
  }

  remove(id) {
    const store = this._readStore();
    const initialLen = store.sessions.length;
    store.sessions = store.sessions.filter((s) => s.id !== id);
    if (store.sessions.length === initialLen) {
      return false;
    }
    atomicWriteJson(this.filePath, store);
    return true;
  }
}

module.exports = {
  SessionStore,
};
