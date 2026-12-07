'use strict';

const fs = require('node:fs');
const path = require('node:path');

const GIB = 1024 ** 3;
const MAX_SCAN_DEPTH = 2;

function round2(value) {
  const rounded = Math.round(value * 100) / 100;
  return Object.is(rounded, -0) ? 0 : rounded;
}

function isGgufFilename(name) {
  return typeof name === 'string' && name.toLowerCase().endsWith('.gguf');
}

function sortModels(models) {
  return models.sort(
    (a, b) => a.name.localeCompare(b.name) || a.path.localeCompare(b.path)
  );
}

async function collectGgufFiles(dirPath, depth, seenPaths, models) {
  let entries;
  try {
    entries = await fs.promises.readdir(dirPath, { withFileTypes: true });
  } catch {
    return;
  }

  for (const entry of entries) {
    const fullPath = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      if (depth < MAX_SCAN_DEPTH) {
        await collectGgufFiles(fullPath, depth + 1, seenPaths, models);
      }
      continue;
    }

    if (!entry.isFile() || !isGgufFilename(entry.name)) {
      continue;
    }

    const canonical = path.resolve(fullPath);
    if (seenPaths.has(canonical)) {
      continue;
    }

    try {
      const stat = await fs.promises.stat(fullPath);
      if (!stat.isFile()) {
        continue;
      }
      seenPaths.add(canonical);
      models.push({
        name: entry.name,
        path: fullPath,
        sizeBytes: stat.size,
        sizeGib: round2(stat.size / GIB),
        mtimeMs: stat.mtimeMs,
      });
    } catch {
      // Skip files that vanish or become unreadable mid-scan
    }
  }
}

/**
 * Recursively scan local directories up to depth 2 for `.gguf` files.
 * Missing or unreadable root directories are recorded in `missingDirs` without throwing.
 */
async function scanLocalModels(dirs) {
  const dirList = Array.isArray(dirs) ? dirs : dirs ? [dirs] : [];
  const models = [];
  const missingDirs = [];
  const seenPaths = new Set();

  for (const rawDir of dirList) {
    if (typeof rawDir !== 'string' || !rawDir.trim()) {
      continue;
    }
    const dirPath = rawDir.trim();
    try {
      const stat = await fs.promises.stat(dirPath);
      if (!stat.isDirectory()) {
        missingDirs.push(dirPath);
        continue;
      }
    } catch {
      missingDirs.push(dirPath);
      continue;
    }

    await collectGgufFiles(dirPath, 1, seenPaths, models);
  }

  sortModels(models);
  return { models, missingDirs };
}

/**
 * Parse output from `find <dirs> -maxdepth 2 -name '*.gguf' -printf '%s\t%p\n'`.
 * Preserves spaces in paths and ignores empty or malformed lines.
 */
function parseRemoteModelListing(lsOutput) {
  if (typeof lsOutput !== 'string' || !lsOutput.trim()) {
    return [];
  }

  const results = [];
  const seenPaths = new Set();
  const lines = lsOutput.split(/\r?\n/);

  for (const rawLine of lines) {
    const line = rawLine.replace(/\r$/, '');
    if (!line.trim()) {
      continue;
    }

    const tabIdx = line.indexOf('\t');
    if (tabIdx <= 0) {
      continue;
    }

    const sizeStr = line.slice(0, tabIdx).trim();
    const filePath = line.slice(tabIdx + 1).trim();

    if (!/^\d+$/.test(sizeStr) || !filePath || !isGgufFilename(filePath)) {
      continue;
    }

    if (seenPaths.has(filePath)) {
      continue;
    }
    seenPaths.add(filePath);

    const sizeBytes = Number(sizeStr);
    const name = path.posix.basename(filePath);

    results.push({
      name,
      path: filePath,
      sizeBytes,
      sizeGib: round2(sizeBytes / GIB),
    });
  }

  return sortModels(results);
}

module.exports = {
  scanLocalModels,
  parseRemoteModelListing,
};
