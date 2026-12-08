(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (typeof window !== 'undefined') {
    window.PrometheusChatView = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const GIB = 1024 ** 3;
  const OS_KV_HEADROOM_GIB = 0.85;

  const STARTER_PROMPTS = [
    'Ayúdame a diseñar la arquitectura de un proyecto desde cero.',
    'Resume un texto técnico y destaca sus puntos clave.',
    'Escribe código limpio y explícalo paso a paso.',
  ];

  function estimateModelRegime(model, config) {
    const mode = config?.mode || 'vm';
    if (mode === 'attach') {
      return { label: 'Servidor Remoto', cls: 'rama-native' };
    }
    const allocGib = mode === 'vm'
      ? (Number(config?.vm?.ramMb) || 8192) / 1024
      : (Number(config?.native?.ramBudgetGib) || 8);
    const sizeGib = Number(model?.sizeGib)
      || (Number.isFinite(Number(model?.sizeBytes)) ? Number(model.sizeBytes) / GIB : null);

    if (sizeGib === null || sizeGib <= 0) {
      return { label: mode === 'native' ? 'Host Nativo' : 'VM Aislada', cls: 'rama-native' };
    }

    const fitsInRam = (allocGib - OS_KV_HEADROOM_GIB - sizeGib) >= 0;
    return fitsInRam
      ? { label: 'En RAM', cls: 'rama-a' }
      : { label: 'Streaming Disco', cls: 'rama-b' };
  }

  function formatTtft(ttftMs) {
    if (typeof ttftMs !== 'number' || !Number.isFinite(ttftMs)) return null;
    return ttftMs >= 1000 ? `${(ttftMs / 1000).toFixed(2)}s` : `${Math.round(ttftMs)} ms`;
  }

  function buildMetricsBar(metrics) {
    if (!metrics || typeof metrics !== 'object') return null;
    const chips = [];

    if (typeof metrics.tokPerSec === 'number' && Number.isFinite(metrics.tokPerSec)) {
      chips.push({ text: `${metrics.tokPerSec.toFixed(2)} tok/s`, accent: true });
    }
    const ttftStr = formatTtft(metrics.ttftMs);
    if (ttftStr) {
      chips.push({ text: `TTFT ${ttftStr}`, accent: false });
    }
    if (typeof metrics.promptTokPerSec === 'number' && Number.isFinite(metrics.promptTokPerSec)) {
      chips.push({ text: `Prompt ${metrics.promptTokPerSec.toFixed(1)} tok/s`, accent: false });
    }
    if (typeof metrics.predictedTokens === 'number' && Number.isFinite(metrics.predictedTokens) && metrics.predictedTokens > 0) {
      chips.push({ text: `${metrics.predictedTokens} tokens`, accent: false });
    }
    if (typeof metrics.elapsedMs === 'number' && Number.isFinite(metrics.elapsedMs) && metrics.elapsedMs > 0) {
      chips.push({ text: `${(metrics.elapsedMs / 1000).toFixed(2)}s`, accent: false });
    }

    if (chips.length === 0) return null;

    const bar = document.createElement('div');
    bar.className = 'metrics-bar';
    for (const chip of chips) {
      const span = document.createElement('span');
      span.className = chip.accent ? 'metrics-chip accent' : 'metrics-chip';
      span.textContent = chip.text;
      bar.appendChild(span);
    }
    return bar;
  }

  function createChatView(callbacks = {}) {
    const el = {
      workspace: document.getElementById('chatWorkspace'),
      sidebar: document.getElementById('chatSidebar'),
      newSessionBtn: document.getElementById('newSessionBtn'),
      openBiosBtn: document.getElementById('openBiosBtn'),
      openModelsBtn: document.getElementById('openModelsBtn'),
      sessionList: document.getElementById('sessionList'),
      headerTitle: document.getElementById('chatHeaderTitle'),
      headerModelBadge: document.getElementById('chatHeaderModelBadge'),
      banner: document.getElementById('chatBanner'),
      bannerText: document.getElementById('chatBannerText'),
      bannerActionBtn: document.getElementById('chatBannerActionBtn'),
      thread: document.getElementById('chatThread'),
      composerInput: document.getElementById('composerInput'),
      modelSelect: document.getElementById('composerModelSelect'),
      regimeBadge: document.getElementById('composerRegimeBadge'),
      stopBtn: document.getElementById('composerStopBtn'),
      sendBtn: document.getElementById('composerSendBtn'),
      modelsModal: document.getElementById('modelsModal'),
      modelsModalCloseBtn: document.getElementById('modelsModalCloseBtn'),
      modelsModalStatus: document.getElementById('modelsModalStatus'),
      modelsModalList: document.getElementById('modelsModalList'),
      modelsCustomPathInput: document.getElementById('modelsCustomPathInput'),
      modelsDraftPathInput: document.getElementById('modelsDraftPathInput'),
      modelsRescanBtn: document.getElementById('modelsRescanBtn'),
      modelsLoadCustomBtn: document.getElementById('modelsLoadCustomBtn'),
      modelsModalDoneBtn: document.getElementById('modelsModalDoneBtn'),
    };

    let currentConfig = null;
    let currentSubsystem = { state: 'OFF', mode: null, activeModel: null, regime: null, error: null };
    let availableModels = [];
    let sessions = [];
    let activeSession = null;
    let isStreaming = false;
    let isPendingSend = false;
    let streamingRefs = null;
    let editingSessionId = null;

    function autoGrowTextarea() {
      el.composerInput.style.height = 'auto';
      const nextHeight = Math.min(180, Math.max(28, el.composerInput.scrollHeight));
      el.composerInput.style.height = `${nextHeight}px`;
    }

    function isNearBottom() {
      const gap = el.thread.scrollHeight - el.thread.scrollTop - el.thread.clientHeight;
      return gap < 120;
    }

    function scrollThreadToBottom() {
      el.thread.scrollTop = el.thread.scrollHeight;
    }

    function updateRegimeAndHeader() {
      const mode = currentSubsystem?.mode || currentConfig?.mode || 'vm';
      const activeModel = currentSubsystem?.activeModel;
      const modelName = activeModel?.name
        || (mode === 'attach' ? 'Servidor Externo' : 'Sin modelo');

      el.headerModelBadge.textContent = modelName;

      const regime = currentSubsystem?.regime;
      el.regimeBadge.classList.remove('rama-a', 'rama-b', 'rama-native');
      if (regime && regime.badge) {
        el.regimeBadge.textContent = regime.badge;
        el.regimeBadge.classList.add(
          regime.regime === 'rama_b_out_of_core' ? 'rama-b' : 'rama-a'
        );
      } else if (mode === 'attach') {
        el.regimeBadge.textContent = 'Attach · Externo';
        el.regimeBadge.classList.add('rama-native');
      } else if (mode === 'native') {
        el.regimeBadge.textContent = 'Host Nativo';
        el.regimeBadge.classList.add('rama-native');
      } else {
        el.regimeBadge.textContent = '--';
      }
    }

    function updateComposerControls() {
      const state = currentSubsystem?.state || 'OFF';
      const ready = state === 'READY';
      const reloading = state === 'RELOADING_MODEL';
      const busy = isStreaming || isPendingSend;

      el.sendBtn.classList.toggle('hidden', isStreaming);
      el.stopBtn.classList.toggle('hidden', !isStreaming);
      el.sendBtn.disabled = !ready || busy;
      el.composerInput.disabled = reloading;

      const mode = currentSubsystem?.mode || currentConfig?.mode || 'vm';
      el.modelSelect.disabled = busy || reloading || mode === 'attach' || availableModels.length === 0;
    }

    function updateBanner() {
      const state = currentSubsystem?.state || 'OFF';
      if (state === 'READY') {
        el.banner.classList.add('hidden');
        return;
      }

      el.banner.classList.remove('hidden');
      if (state === 'RELOADING_MODEL') {
        el.bannerText.textContent = 'Cambiando modelo .gguf en caliente (VM QEMU activa)...';
        el.bannerActionBtn.classList.add('hidden');
      } else if (state === 'ERROR') {
        const msg = currentSubsystem?.error?.message || 'Error en el subsistema de inferencia.';
        el.bannerText.textContent = msg;
        el.bannerActionBtn.textContent = 'Abrir BIOS / Config';
        el.bannerActionBtn.classList.remove('hidden');
      } else {
        el.bannerText.textContent = `Subsistema en estado ${state}. Verifica BIOS o modelos para habilitar el chat.`;
        el.bannerActionBtn.textContent = 'Abrir BIOS';
        el.bannerActionBtn.classList.remove('hidden');
      }
    }

    function populateModelSelector() {
      const mode = currentSubsystem?.mode || currentConfig?.mode || 'vm';
      const activePath = currentSubsystem?.activeModel?.path
        || currentConfig?.[mode === 'native' ? 'native' : 'vm']?.selectedModel
        || '';

      const list = [...availableModels];
      if (currentSubsystem?.activeModel && !list.some((m) => m.path === currentSubsystem.activeModel.path)) {
        list.unshift(currentSubsystem.activeModel);
      }

      el.modelSelect.replaceChildren();
      if (mode === 'attach') {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = `Attach: ${currentSubsystem?.serverUrl || currentConfig?.attach?.serverUrl || 'Externo'}`;
        el.modelSelect.appendChild(opt);
      } else if (list.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = 'Sin modelos .gguf detectados';
        el.modelSelect.appendChild(opt);
      } else {
        for (const model of list) {
          const opt = document.createElement('option');
          opt.value = model.path;
          const sizeLabel = Number.isFinite(Number(model.sizeGib)) ? ` (${model.sizeGib} GiB)` : '';
          opt.textContent = `${model.name}${sizeLabel}`;
          if (model.path === activePath) {
            opt.selected = true;
          }
          el.modelSelect.appendChild(opt);
        }
      }

      updateComposerControls();
    }

    function buildAssistantBubbleContent(bubbleEl, { content, reasoning, streaming }) {
      bubbleEl.replaceChildren();

      if (reasoning && reasoning.trim()) {
        const details = document.createElement('details');
        details.className = 'think-block';
        if (streaming) {
          details.open = true;
        }
        const summary = document.createElement('summary');
        summary.textContent = 'Reasoning trace';
        const thinkBody = document.createElement('div');
        thinkBody.className = 'think-content';
        thinkBody.innerHTML = typeof window.renderMarkdownSafe === 'function' ? window.renderMarkdownSafe(reasoning) : '';
        details.appendChild(summary);
        details.appendChild(thinkBody);
        bubbleEl.appendChild(details);
      }

      const contentContainer = document.createElement('div');
      if (content && content.length > 0) {
        contentContainer.innerHTML = typeof window.renderMarkdownSafe === 'function' ? window.renderMarkdownSafe(content) : '';
      } else if (streaming && !reasoning) {
        contentContainer.textContent = 'Generando respuesta...';
      }
      bubbleEl.appendChild(contentContainer);
    }

    function createMessageElement(msg) {
      const row = document.createElement('div');
      row.className = `message-row ${msg.role === 'user' ? 'user' : 'assistant'}`;

      if (msg.role === 'user') {
        const bubble = document.createElement('div');
        bubble.className = 'message-bubble';
        bubble.textContent = msg.content || '';
        row.appendChild(bubble);
        return row;
      }

      const metaHeader = document.createElement('div');
      metaHeader.className = 'message-meta-header';
      const senderSpan = document.createElement('span');
      const modelBase = msg.modelPath ? msg.modelPath.split(/[\\/]/).pop() : '';
      senderSpan.textContent = modelBase ? `Prometheus OS · ${modelBase}` : 'Prometheus OS';
      metaHeader.appendChild(senderSpan);
      row.appendChild(metaHeader);

      const bubble = document.createElement('div');
      bubble.className = 'message-bubble markdown-body';
      buildAssistantBubbleContent(bubble, {
        content: msg.content || '',
        reasoning: msg.reasoning || '',
        streaming: false,
      });
      row.appendChild(bubble);

      const metricsBar = buildMetricsBar(msg.metrics);
      if (metricsBar) {
        row.appendChild(metricsBar);
      }
      return row;
    }

    function renderEmptyState() {
      const box = document.createElement('div');
      box.className = 'empty-state';

      const badge = document.createElement('span');
      badge.className = 'badge';
      badge.textContent = currentSubsystem?.activeModel?.name
        ? `${currentSubsystem.activeModel.name} · ${el.regimeBadge.textContent}`
        : `Prometheus OS · ${currentSubsystem?.state || 'OFF'}`;
      box.appendChild(badge);

      const heading = document.createElement('h2');
      heading.textContent = 'Prometheus OS Workspace';
      box.appendChild(heading);

      const desc = document.createElement('p');
      desc.textContent = currentSubsystem?.state === 'READY'
        ? 'El subsistema de inferencia está activo y listo. Envía una consulta o selecciona una sugerencia.'
        : 'Configura o arranca un modelo .gguf desde BIOS & Hardware o el selector de modelos.';
      box.appendChild(desc);

      const chipsWrap = document.createElement('div');
      chipsWrap.className = 'flag-chips';
      for (const promptText of STARTER_PROMPTS) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'btn btn-secondary';
        btn.textContent = promptText;
        btn.addEventListener('click', () => {
          el.composerInput.value = promptText;
          autoGrowTextarea();
          if (currentSubsystem?.state === 'READY' && !isStreaming && !isPendingSend) {
            handleSend();
          } else {
            el.composerInput.focus();
          }
        });
        chipsWrap.appendChild(btn);
      }
      box.appendChild(chipsWrap);
      el.thread.appendChild(box);
    }

    function renderThread() {
      el.thread.replaceChildren();
      const messages = Array.isArray(activeSession?.messages) ? activeSession.messages : [];
      el.headerTitle.textContent = activeSession?.title || 'Nueva Sesión';

      if (messages.length === 0) {
        renderEmptyState();
        return;
      }

      for (const msg of messages) {
        el.thread.appendChild(createMessageElement(msg));
      }
      scrollThreadToBottom();
    }

    function renderSessionsList() {
      el.sessionList.replaceChildren();

      if (!Array.isArray(sessions) || sessions.length === 0) {
        const emptyNote = document.createElement('div');
        emptyNote.className = 'sidebar-section-label';
        emptyNote.textContent = 'Sin conversaciones aún';
        el.sessionList.appendChild(emptyNote);
        return;
      }

      for (const session of sessions) {
        const item = document.createElement('div');
        item.className = 'session-item';
        if (activeSession && activeSession.id === session.id) {
          item.classList.add('active');
        }

        if (editingSessionId === session.id) {
          const input = document.createElement('input');
          input.type = 'text';
          input.className = 'input-field';
          input.value = session.title || '';
          input.setAttribute('aria-label', 'Nuevo título de sesión');

          const commitRename = async () => {
            const nextTitle = input.value.trim();
            editingSessionId = null;
            if (nextTitle && nextTitle !== session.title) {
              try {
                const updated = await window.prometheusOS.renameSession(session.id, nextTitle);
                if (activeSession && activeSession.id === updated.id) {
                  activeSession = updated;
                  el.headerTitle.textContent = updated.title;
                }
                sessions = await window.prometheusOS.listSessions();
              } catch {
                // Keep existing list on transient error
              }
            }
            renderSessionsList();
          };

          input.addEventListener('keydown', (ev) => {
            if (ev.key === 'Enter') {
              ev.preventDefault();
              commitRename();
            } else if (ev.key === 'Escape') {
              ev.preventDefault();
              editingSessionId = null;
              renderSessionsList();
            }
          });
          input.addEventListener('blur', () => {
            if (editingSessionId === session.id) {
              commitRename();
            }
          });

          item.appendChild(input);
          el.sessionList.appendChild(item);
          setTimeout(() => input.focus(), 0);
          continue;
        }

        const selectBtn = document.createElement('button');
        selectBtn.type = 'button';
        selectBtn.className = 'btn-ghost session-item-title';
        selectBtn.textContent = session.title || 'Sesión sin título';
        selectBtn.title = session.title || '';
        selectBtn.addEventListener('click', async () => {
          if (isStreaming || isPendingSend) return;
          const full = await window.prometheusOS.getSession(session.id);
          if (full) {
            activeSession = full;
            renderSessionsList();
            renderThread();
          }
        });

        const actions = document.createElement('div');
        actions.className = 'composer-controls-right';

        const renameBtn = document.createElement('button');
        renameBtn.type = 'button';
        renameBtn.className = 'btn-ghost';
        renameBtn.textContent = '✎';
        renameBtn.title = 'Renombrar sesión';
        renameBtn.setAttribute('aria-label', 'Renombrar sesión');
        renameBtn.addEventListener('click', (ev) => {
          ev.stopPropagation();
          editingSessionId = session.id;
          renderSessionsList();
        });

        const deleteBtn = document.createElement('button');
        deleteBtn.type = 'button';
        deleteBtn.className = 'btn-ghost';
        deleteBtn.textContent = '×';
        deleteBtn.title = 'Eliminar sesión';
        deleteBtn.setAttribute('aria-label', 'Eliminar sesión');
        deleteBtn.addEventListener('click', async (ev) => {
          ev.stopPropagation();
          if (isStreaming || isPendingSend) return;
          await window.prometheusOS.deleteSession(session.id);
          sessions = await window.prometheusOS.listSessions();
          if (activeSession && activeSession.id === session.id) {
            activeSession = sessions[0] ? await window.prometheusOS.getSession(sessions[0].id) : null;
          }
          renderSessionsList();
          renderThread();
        });

        actions.appendChild(renameBtn);
        actions.appendChild(deleteBtn);
        item.appendChild(selectBtn);
        item.appendChild(actions);
        el.sessionList.appendChild(item);
      }
    }

    function appendErrorNotice(text) {
      const row = document.createElement('div');
      row.className = 'message-row assistant';
      const alert = document.createElement('div');
      alert.className = 'prereq-alert error';
      alert.textContent = text;
      row.appendChild(alert);
      el.thread.appendChild(row);
      scrollThreadToBottom();
    }

    async function handleSend() {
      if (isStreaming || isPendingSend || currentSubsystem?.state !== 'READY') return;
      const content = el.composerInput.value.trim();
      if (!content) return;

      isPendingSend = true;
      updateComposerControls();

      let streamRow = null;
      try {
        const modelPath = currentSubsystem?.activeModel?.path || '';
        if (!activeSession) {
          activeSession = await window.prometheusOS.createSession({
            title: content.slice(0, 48),
            modelPath,
          });
          if (!activeSession || !activeSession.id) {
            throw new Error('No se pudo crear la sesión de chat.');
          }
          sessions = await window.prometheusOS.listSessions();
          renderSessionsList();
        }

        el.composerInput.value = '';
        autoGrowTextarea();

        // Remove empty state if present
        const emptyBox = el.thread.querySelector('.empty-state');
        if (emptyBox) {
          emptyBox.remove();
        }

        // Append user bubble immediately
        el.thread.appendChild(createMessageElement({ role: 'user', content }));

        // Create live streaming assistant placeholder
        streamRow = document.createElement('div');
        streamRow.className = 'message-row assistant';
        const metaHeader = document.createElement('div');
        metaHeader.className = 'message-meta-header';
        const modelBase = modelPath ? modelPath.split(/[\\/]/).pop() : '';
        metaHeader.textContent = modelBase ? `Prometheus OS · ${modelBase}` : 'Prometheus OS';
        const bubble = document.createElement('div');
        bubble.className = 'message-bubble markdown-body';
        buildAssistantBubbleContent(bubble, { content: '', reasoning: '', streaming: true });
        streamRow.appendChild(metaHeader);
        streamRow.appendChild(bubble);
        el.thread.appendChild(streamRow);
        scrollThreadToBottom();

        isPendingSend = false;
        isStreaming = true;
        streamingRefs = { sessionId: activeSession.id, row: streamRow, bubble };
        updateComposerControls();

        const res = await window.prometheusOS.sendChat({
          sessionId: activeSession.id,
          content,
        });

        // Fallback cleanup in case sendChat resolved synchronously with error before/without event
        if (res && !res.ok && !res.aborted && isStreaming) {
          isStreaming = false;
          isPendingSend = false;
          streamingRefs = null;
          updateComposerControls();
          if (streamRow.parentNode && (!res.content && !res.reasoning)) {
            streamRow.remove();
          }
          appendErrorNotice(res.message || res.error?.message || 'Error al consultar el modelo.');
        }
      } catch (err) {
        isPendingSend = false;
        isStreaming = false;
        streamingRefs = null;
        updateComposerControls();
        if (streamRow && streamRow.parentNode) {
          streamRow.remove();
        }
        appendErrorNotice(err?.message || 'Error al enviar el mensaje.');
      }
    }

    function onChatDelta(payload) {
      if (!isStreaming || !streamingRefs || payload?.sessionId !== streamingRefs.sessionId) {
        return;
      }
      const stickBottom = isNearBottom();
      buildAssistantBubbleContent(streamingRefs.bubble, {
        content: payload.totalContent || '',
        reasoning: payload.totalReasoning || '',
        streaming: true,
      });
      if (stickBottom) {
        scrollThreadToBottom();
      }
    }

    async function onChatDone(payload) {
      if (!streamingRefs || payload?.sessionId !== streamingRefs.sessionId) {
        return;
      }
      const refs = streamingRefs;
      isStreaming = false;
      isPendingSend = false;
      streamingRefs = null;
      updateComposerControls();

      if (payload.session) {
        activeSession = payload.session;
      }
      sessions = await window.prometheusOS.listSessions();
      renderSessionsList();
      el.headerTitle.textContent = activeSession?.title || 'Nueva Sesión';

      buildAssistantBubbleContent(refs.bubble, {
        content: payload.content || '',
        reasoning: payload.reasoning || '',
        streaming: false,
      });

      const metricsBar = buildMetricsBar(payload.metrics);
      if (metricsBar) {
        refs.row.appendChild(metricsBar);
      }
      scrollThreadToBottom();
    }

    function onChatError(payload) {
      if (!isStreaming) return;
      const refs = streamingRefs;
      isStreaming = false;
      isPendingSend = false;
      streamingRefs = null;
      updateComposerControls();

      if (refs && refs.row && refs.row.parentNode) {
        refs.row.remove();
      }
      appendErrorNotice(payload?.message || payload?.error?.message || 'Error durante la generación.');
    }

    // Delegated Copy Code Button Handler
    el.thread.addEventListener('click', async (ev) => {
      const btn = ev.target.closest('.copy-code-btn');
      if (!btn) return;
      const block = btn.closest('.code-block');
      const codeEl = block ? block.querySelector('pre code') : null;
      const codeText = codeEl ? codeEl.textContent : '';
      if (!codeText) return;

      try {
        await navigator.clipboard.writeText(codeText);
        btn.classList.add('copied');
        btn.textContent = 'Copied';
        setTimeout(() => {
          btn.classList.remove('copied');
          btn.textContent = 'Copy';
        }, 1500);
      } catch {
        btn.textContent = 'Error';
      }
    });

    // Models Modal
    function showModelsStatus(msg, isError = false) {
      if (!msg) {
        el.modelsModalStatus.textContent = '';
        el.modelsModalStatus.classList.add('hidden');
        return;
      }
      el.modelsModalStatus.textContent = msg;
      el.modelsModalStatus.classList.remove('hidden', 'ok', 'error');
      el.modelsModalStatus.classList.add(isError ? 'error' : 'ok');
    }

    function renderModelsModalList() {
      el.modelsModalList.replaceChildren();
      const activePath = currentSubsystem?.activeModel?.path || '';
      const mode = currentSubsystem?.mode || currentConfig?.mode || 'vm';

      if (availableModels.length === 0) {
        const empty = document.createElement('div');
        empty.className = 'prereq-alert';
        empty.textContent = mode === 'vm'
          ? 'No hay modelos .gguf en caché. Asegúrate de tener modelos en /home/researcher/models o /opt/models dentro de la VM, o carga una ruta manual.'
          : 'No se encontraron modelos .gguf en las carpetas locales configuradas.';
        el.modelsModalList.appendChild(empty);
        return;
      }

      const listContainer = document.createElement('div');
      listContainer.className = 'drawer-section';

      for (const model of availableModels) {
        const row = document.createElement('div');
        row.className = 'toggle-row';

        const info = document.createElement('div');
        info.className = 'input-group';
        const titleLine = document.createElement('div');
        titleLine.textContent = `${model.name} (${model.sizeGib ?? '?'} GiB)`;
        const pathLine = document.createElement('span');
        pathLine.className = 'input-label';
        pathLine.textContent = model.path;
        info.appendChild(titleLine);
        info.appendChild(pathLine);

        const rightControls = document.createElement('div');
        rightControls.className = 'composer-controls-right';
        const est = estimateModelRegime(model, currentConfig);
        const badge = document.createElement('span');
        badge.className = `rama-badge ${est.cls}`;
        badge.textContent = est.label;

        const loadBtn = document.createElement('button');
        loadBtn.type = 'button';
        loadBtn.className = model.path === activePath ? 'btn btn-secondary' : 'btn btn-primary';
        loadBtn.textContent = model.path === activePath ? 'Activo' : 'Cargar';
        loadBtn.disabled = model.path === activePath || isStreaming || isPendingSend || mode === 'attach';
        loadBtn.addEventListener('click', async () => {
          await triggerModelSwitch(model.path, el.modelsDraftPathInput.value.trim() || undefined);
        });

        rightControls.appendChild(badge);
        rightControls.appendChild(loadBtn);
        row.appendChild(info);
        row.appendChild(rightControls);
        listContainer.appendChild(row);
      }

      el.modelsModalList.appendChild(listContainer);
    }

    async function triggerModelSwitch(modelPath, draftPath) {
      if (!modelPath || isStreaming || isPendingSend) return;
      showModelsStatus(`Cargando ${modelPath}...`);
      try {
        const res = await window.prometheusOS.switchModel(modelPath, draftPath);
        if (!res || !res.ok) {
          showModelsStatus(res?.error?.message || 'No se pudo cambiar el modelo.', true);
          return;
        }
        if (res.config) {
          currentConfig = res.config;
          if (typeof callbacks.onConfigUpdated === 'function') {
            callbacks.onConfigUpdated(res.config);
          }
        }
        if (res.state) {
          updateSubsystemState(res.state);
        }
        showModelsStatus(`Modelo activo: ${modelPath}`, false);
        renderModelsModalList();
      } catch (err) {
        showModelsStatus(err?.message || 'Error al cambiar de modelo.', true);
      }
    }

    function openModelsModal() {
      const mode = currentConfig?.mode || 'vm';
      el.modelsDraftPathInput.value = currentConfig?.[mode === 'native' ? 'native' : 'vm']?.draftModel || '';
      showModelsStatus('');
      renderModelsModalList();
      el.modelsModal.classList.remove('hidden');
    }

    function closeModelsModal() {
      el.modelsModal.classList.add('hidden');
    }

    // Event bindings
    el.newSessionBtn.addEventListener('click', async () => {
      if (isStreaming || isPendingSend) return;
      const modelPath = currentSubsystem?.activeModel?.path || '';
      activeSession = await window.prometheusOS.createSession({
        title: 'Nueva Sesión',
        modelPath,
      });
      sessions = await window.prometheusOS.listSessions();
      renderSessionsList();
      renderThread();
      el.composerInput.focus();
    });

    el.openBiosBtn.addEventListener('click', () => {
      if (typeof callbacks.onOpenBios === 'function') {
        callbacks.onOpenBios();
      }
    });

    el.openModelsBtn.addEventListener('click', openModelsModal);
    el.modelsModalCloseBtn.addEventListener('click', closeModelsModal);
    el.modelsModalDoneBtn.addEventListener('click', closeModelsModal);
    el.modelsModal.addEventListener('click', (ev) => {
      if (ev.target === el.modelsModal) {
        closeModelsModal();
      }
    });

    el.modelsRescanBtn.addEventListener('click', async () => {
      const mode = currentConfig?.mode || 'vm';
      if (mode === 'native') {
        const res = await window.prometheusOS.scanLocalModels(currentConfig?.native?.modelDirs || []);
        availableModels = Array.isArray(res?.models) ? res.models : [];
        populateModelSelector();
        renderModelsModalList();
        showModelsStatus(`Escaneo completado: ${availableModels.length} modelo(s) .gguf encontrados.`, false);
      } else if (mode === 'vm') {
        showModelsStatus('En Modo VM, los modelos en guest se descubren automáticamente vía SSH al arrancar o reiniciar.', false);
      } else {
        showModelsStatus('En Modo Attach, el modelo lo gestiona el servidor externo.', false);
      }
    });

    el.modelsLoadCustomBtn.addEventListener('click', async () => {
      const customPath = el.modelsCustomPathInput.value.trim();
      const draftPath = el.modelsDraftPathInput.value.trim();
      if (!customPath) {
        showModelsStatus('Ingresa la ruta de un archivo .gguf.', true);
        return;
      }
      await triggerModelSwitch(customPath, draftPath);
    });

    el.bannerActionBtn.addEventListener('click', () => {
      if (typeof callbacks.onOpenBios === 'function') {
        callbacks.onOpenBios();
      }
    });

    el.modelSelect.addEventListener('change', async () => {
      const nextModel = el.modelSelect.value;
      if (!nextModel) return;
      await triggerModelSwitch(nextModel);
    });

    el.composerInput.addEventListener('input', autoGrowTextarea);
    el.composerInput.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' && !ev.shiftKey) {
        ev.preventDefault();
        handleSend();
      }
    });

    el.sendBtn.addEventListener('click', handleSend);
    el.stopBtn.addEventListener('click', () => {
      if (!isStreaming || !streamingRefs) return;
      window.prometheusOS.abortChat();
    });

    function toggleSidebar() {
      el.sidebar.classList.toggle('collapsed');
    }

    function setModels(models) {
      availableModels = Array.isArray(models) ? models : [];
      populateModelSelector();
      if (!el.modelsModal.classList.contains('hidden')) {
        renderModelsModalList();
      }
    }

    function updateSubsystemState(snapshot) {
      if (!snapshot) return;
      currentSubsystem = snapshot;
      updateRegimeAndHeader();
      populateModelSelector();
      updateComposerControls();
      updateBanner();
      if (el.thread.querySelector('.empty-state')) {
        renderThread();
      }
    }

    function setState({ config, subsystem, models, sessionsList } = {}) {
      if (config) currentConfig = config;
      if (subsystem) currentSubsystem = subsystem;
      if (Array.isArray(models)) availableModels = models;
      if (Array.isArray(sessionsList)) {
        sessions = sessionsList;
        if (!activeSession && sessions.length > 0) {
          activeSession = sessions[0];
        }
      }
      updateRegimeAndHeader();
      populateModelSelector();
      updateComposerControls();
      updateBanner();
      renderSessionsList();
      renderThread();
    }

    function show() {
      el.workspace.classList.remove('hidden');
    }

    function hide() {
      el.workspace.classList.add('hidden');
    }

    return {
      show,
      hide,
      toggleSidebar,
      setState,
      setModels,
      updateSubsystemState,
      onChatDelta,
      onChatDone,
      onChatError,
    };
  }

  return {
    createChatView,
  };
});
