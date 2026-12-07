(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (typeof window !== 'undefined') {
    window.renderMarkdownSafe = api.renderMarkdownSafe;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const HTML_ESCAPE_MAP = {
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  };

  /**
   * Escape untrusted text so no raw HTML characters or attribute delimiters survive.
   */
  function escapeHtml(text) {
    if (text === null || text === undefined) return '';
    return String(text).replace(/[&<>"']/g, function (ch) {
      return HTML_ESCAPE_MAP[ch];
    });
  }

  /**
   * Validate an already-HTML-escaped URL string; permit only clean http(s):// URLs.
   */
  function sanitizeHttpUrl(escapedUrl) {
    if (!escapedUrl) return null;
    const trimmed = escapedUrl.trim();
    if (!trimmed) return null;
    // Reject whitespace, control chars, or escaped HTML delimiters that could indicate injection attempts.
    if (/[\s\u0000-\u001f\u007f]/.test(trimmed)) return null;
    if (/&(?:lt|gt|quot|#39);/i.test(trimmed)) return null;
    if (!/^https?:\/\/[^\s]+$/i.test(trimmed)) return null;
    return trimmed;
  }

  function renderInlineFormatting(text) {
    return text
      .replace(/\*\*\*([^\n*]+?)\*\*\*/g, '<strong><em>$1</em></strong>')
      .replace(/\*\*([^\n*]+?)\*\*/g, '<strong>$1</strong>')
      .replace(/(^|[^\w])__([^\n_]+?)__(?=[^\w]|$)/g, '$1<strong>$2</strong>')
      .replace(/\*([^\n*]+?)\*/g, '<em>$1</em>')
      .replace(/(^|[\s(>])_([^_\n]+?)_(?=$|[\s.,!?:;)<])/g, '$1<em>$2</em>');
  }

  function renderInline(escapedText) {
    if (!escapedText) return '';

    const inlineCodes = [];
    let working = escapedText.replace(/`([^`\n]+)`/g, function (_m, code) {
      const idx = inlineCodes.length;
      inlineCodes.push('<code>' + code + '</code>');
      return '\x00ICODE_' + idx + '\x00';
    });

    const links = [];
    working = working.replace(/\[([^\]]+)\]\(([^)]+)\)/g, function (_m, label, rawUrl) {
      const safeUrl = sanitizeHttpUrl(rawUrl);
      const formattedLabel = renderInlineFormatting(label);
      if (!safeUrl) {
        return formattedLabel;
      }
      const idx = links.length;
      links.push(
        '<a href="' + safeUrl + '" target="_blank" rel="noopener noreferrer">' + formattedLabel + '</a>'
      );
      return '\x00LINK_' + idx + '\x00';
    });

    working = renderInlineFormatting(working);

    working = working.replace(/\x00LINK_(\d+)\x00/g, function (_m, idx) {
      return links[Number(idx)];
    });
    working = working.replace(/\x00ICODE_(\d+)\x00/g, function (_m, idx) {
      return inlineCodes[Number(idx)];
    });

    return working;
  }

  function splitTableRow(line) {
    let trimmed = line.trim();
    if (trimmed.startsWith('|')) trimmed = trimmed.slice(1);
    if (trimmed.endsWith('|')) trimmed = trimmed.slice(0, -1);
    return trimmed.split('|').map(function (cell) {
      return cell.trim();
    });
  }

  function isTableSeparatorLine(line) {
    if (!line || !line.includes('|')) return false;
    const cells = splitTableRow(line);
    if (cells.length === 0) return false;
    return cells.every(function (cell) {
      return /^:?-{3,}:?$/.test(cell);
    });
  }

  function isBlockStart(lines, index) {
    const line = lines[index];
    if (!line || !line.trim()) return true;
    if (/^\x00(?:CODE|THINK)_\d+\x00$/.test(line.trim())) return true;
    if (/^#{1,6}\s+/.test(line)) return true;
    if (/^(?:---|___|\*\*\*)\s*$/.test(line.trim())) return true;
    if (/^\s*&gt;\s?/.test(line)) return true;
    if (/^\s*[-*+]\s+/.test(line)) return true;
    if (/^\s*\d+\.\s+/.test(line)) return true;
    if (line.includes('|') && index + 1 < lines.length && isTableSeparatorLine(lines[index + 1])) {
      return true;
    }
    return false;
  }

  function renderBlocks(escapedText) {
    const lines = escapedText.split('\n');
    const blocks = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];

      if (!line.trim()) {
        i += 1;
        continue;
      }

      const placeholderMatch = line.trim().match(/^\x00(?:CODE|THINK)_\d+\x00$/);
      if (placeholderMatch) {
        blocks.push(placeholderMatch[0]);
        i += 1;
        continue;
      }

      const headingMatch = line.match(/^(#{1,6})\s+(.+?)\s*$/);
      if (headingMatch) {
        const level = headingMatch[1].length;
        blocks.push('<h' + level + '>' + renderInline(headingMatch[2]) + '</h' + level + '>');
        i += 1;
        continue;
      }

      if (/^(?:---|___|\*\*\*)\s*$/.test(line.trim())) {
        blocks.push('<hr>');
        i += 1;
        continue;
      }

      if (line.includes('|') && i + 1 < lines.length && isTableSeparatorLine(lines[i + 1])) {
        const headers = splitTableRow(line);
        i += 2;
        const bodyRows = [];
        while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
          bodyRows.push(splitTableRow(lines[i]));
          i += 1;
        }
        const thead =
          '<thead><tr>' +
          headers
            .map(function (cell) {
              return '<th>' + renderInline(cell) + '</th>';
            })
            .join('') +
          '</tr></thead>';
        const tbody =
          '<tbody>' +
          bodyRows
            .map(function (row) {
              return (
                '<tr>' +
                headers
                  .map(function (_h, colIdx) {
                    return '<td>' + renderInline(row[colIdx] || '') + '</td>';
                  })
                  .join('') +
                '</tr>'
              );
            })
            .join('') +
          '</tbody>';
        blocks.push('<table>' + thead + tbody + '</table>');
        continue;
      }

      if (/^\s*&gt;\s?/.test(line)) {
        const quoteLines = [];
        while (i < lines.length && /^\s*&gt;\s?/.test(lines[i])) {
          quoteLines.push(lines[i].replace(/^\s*&gt;\s?/, ''));
          i += 1;
        }
        blocks.push(
          '<blockquote><p>' +
            quoteLines
              .map(function (ql) {
                return renderInline(ql);
              })
              .join('<br>') +
            '</p></blockquote>'
        );
        continue;
      }

      if (/^\s*[-*+]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push('<li>' + renderInline(lines[i].replace(/^\s*[-*+]\s+/, '')) + '</li>');
          i += 1;
        }
        blocks.push('<ul>' + items.join('') + '</ul>');
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push('<li>' + renderInline(lines[i].replace(/^\s*\d+\.\s+/, '')) + '</li>');
          i += 1;
        }
        blocks.push('<ol>' + items.join('') + '</ol>');
        continue;
      }

      const paraLines = [];
      while (i < lines.length && !isBlockStart(lines, i)) {
        paraLines.push(lines[i]);
        i += 1;
      }
      if (paraLines.length > 0) {
        blocks.push(
          '<p>' +
            paraLines
              .map(function (pl) {
                return renderInline(pl);
              })
              .join('<br>') +
            '</p>'
        );
      } else {
        i += 1;
      }
    }

    return blocks.join('\n');
  }

  function extractCodeBlocks(escapedText) {
    const lines = escapedText.split('\n');
    const outLines = [];
    const codeBlocks = [];

    let inFence = false;
    let fenceLen = 3;
    let fenceLang = 'text';
    let fenceLines = [];

    function flushFence() {
      const idx = codeBlocks.length;
      const langLabel = fenceLang || 'text';
      const body = fenceLines.join('\n');
      codeBlocks.push(
        '<div class="code-block">' +
          '<div class="code-header">' +
          '<span class="code-lang">' + langLabel + '</span>' +
          '<button type="button" class="copy-code-btn" data-copy-idx="' + idx + '">Copy</button>' +
          '</div>' +
          '<pre><code>' + body + '</code></pre>' +
          '</div>'
      );
      outLines.push('\x00CODE_' + idx + '\x00');
      inFence = false;
      fenceLang = 'text';
      fenceLines = [];
    }

    for (let i = 0; i < lines.length; i += 1) {
      const line = lines[i];
      if (!inFence) {
        const openMatch = line.match(/^ {0,3}(`{3,})([^`\n]*)$/);
        if (openMatch) {
          inFence = true;
          fenceLen = openMatch[1].length;
          fenceLang = openMatch[2].trim() || 'text';
          fenceLines = [];
        } else {
          outLines.push(line);
        }
      } else {
        const closeMatch = line.match(/^ {0,3}(`{3,})\s*$/);
        if (closeMatch && closeMatch[1].length >= fenceLen) {
          flushFence();
        } else {
          fenceLines.push(line);
        }
      }
    }

    if (inFence) {
      flushFence();
    }

    return {
      text: outLines.join('\n'),
      codeBlocks: codeBlocks,
    };
  }

  function extractThinkBlocks(textWithCodeMask) {
    const thinkBlocks = [];

    function wrapThink(innerEscaped) {
      const idx = thinkBlocks.length;
      const innerHtml = renderBlocks(innerEscaped.trim());
      thinkBlocks.push(
        '<details class="think-block"><summary>Reasoning trace</summary><div class="think-content">' +
          innerHtml +
          '</div></details>'
      );
      return '\n\n\x00THINK_' + idx + '\x00\n\n';
    }

    let working = textWithCodeMask.replace(
      /&lt;think&gt;([\s\S]*?)&lt;\/think&gt;/gi,
      function (_m, inner) {
        return wrapThink(inner);
      }
    );

    // Handle streaming unclosed <think>...
    working = working.replace(/&lt;think&gt;([\s\S]*)$/i, function (_m, inner) {
      return wrapThink(inner);
    });

    return {
      text: working,
      thinkBlocks: thinkBlocks,
    };
  }

  /**
   * Render untrusted Markdown safely into sanitized HTML without external dependencies.
   */
  function renderMarkdownSafe(rawText) {
    if (rawText === null || rawText === undefined) return '';
    const normalized = String(rawText).replace(/\0/g, '').replace(/\r\n?/g, '\n');
    if (!normalized) return '';

    const escaped = escapeHtml(normalized);
    const codeExtracted = extractCodeBlocks(escaped);
    const thinkExtracted = extractThinkBlocks(codeExtracted.text);

    let html = renderBlocks(thinkExtracted.text);

    html = html.replace(/\x00THINK_(\d+)\x00/g, function (_m, idx) {
      return thinkExtracted.thinkBlocks[Number(idx)];
    });
    html = html.replace(/\x00CODE_(\d+)\x00/g, function (_m, idx) {
      return codeExtracted.codeBlocks[Number(idx)];
    });

    return html;
  }

  return {
    renderMarkdownSafe: renderMarkdownSafe,
    escapeHtml: escapeHtml,
  };
});
