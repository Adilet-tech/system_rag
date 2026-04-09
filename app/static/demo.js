(function () {
  const state = window.__INITIAL_STATE__ || { documents: [], debugRetrievalEnabled: false };

  const askForm = document.getElementById("ask-form");
  const uploadForm = document.getElementById("upload-form");
  const documentsList = document.getElementById("documents-list");
  const debugToggle = document.getElementById("debug-toggle");
  const debugPanel = document.getElementById("debug-panel");
  const debugStateBadge = document.getElementById("debug-state-badge");
  const answerCard = document.getElementById("answer-card");
  const answerText = document.getElementById("answer-text");
  const answerSources = document.getElementById("answer-sources");
  const answerRequestId = document.getElementById("answer-request-id");
  const askStatus = document.getElementById("ask-status");
  const uploadStatus = document.getElementById("upload-status");
  const refreshButton = document.getElementById("refresh-documents");
  const debugEmpty = document.getElementById("debug-empty");
  const debugContent = document.getElementById("debug-content");

  function setStatus(target, message, kind) {
    target.textContent = message || "";
    target.classList.remove("is-error", "is-success");
    if (kind) {
      target.classList.add(kind);
    }
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;");
  }

  function renderDocuments(documents) {
    if (!documents.length) {
      documentsList.innerHTML = '<div class="empty-state">Әзірге registry ішінде құжат жоқ.</div>';
      return;
    }

    documentsList.innerHTML = documents
      .map((document) => {
        const failedReason = document.failed_reason
          ? `<div class="doc-meta"><span>Failure:</span><span>${escapeHtml(document.failed_reason)}</span></div>`
          : "";

        return `
          <article class="doc-row" data-document-id="${escapeHtml(document.document_id)}">
            <div class="doc-main">
              <h3>${escapeHtml(document.title)}</h3>
              <div class="doc-meta">
                <span>${escapeHtml(document.document_id)}</span>
                <span>${escapeHtml(document.source_type)}</span>
                <span>status: ${escapeHtml(document.status)}</span>
              </div>
              ${failedReason}
            </div>
            <div class="doc-actions">
              <button type="button" class="ghost-button" data-action="view" data-document-id="${escapeHtml(document.document_id)}">View</button>
              <button type="button" data-action="reindex" data-document-id="${escapeHtml(document.document_id)}">Reindex</button>
              <button type="button" data-action="delete" data-document-id="${escapeHtml(document.document_id)}">Delete</button>
            </div>
          </article>
        `;
      })
      .join("");
  }

  async function refreshDocuments() {
    try {
      const response = await fetch("/documents");
      const documents = await response.json();
      state.documents = documents;
      renderDocuments(documents);
    } catch (error) {
      setStatus(uploadStatus, `Documents refresh failed: ${error.message}`, "is-error");
    }
  }

  function renderSources(sources) {
    answerSources.innerHTML = (sources || [])
      .map((source) => `<li>${escapeHtml(source)}</li>`)
      .join("");
  }

  function renderDebug(debug) {
    if (!debug) {
      debugEmpty.classList.remove("is-hidden");
      debugContent.classList.add("is-hidden");
      debugStateBadge.textContent = state.debugRetrievalEnabled ? "No debug payload" : "Debug off";
      return;
    }

    debugEmpty.classList.add("is-hidden");
    debugContent.classList.remove("is-hidden");
    debugStateBadge.textContent = "Debug on";

    const pairs = [
      ["debug-language", debug.language_detected],
      ["debug-intent", debug.intent],
      ["debug-strategy", debug.retrieval_strategy],
      ["debug-evidence-status", debug.evidence_status],
      ["debug-model", debug.model],
      ["debug-extracted-articles", (debug.extracted_article_numbers || []).join(", ") || "-"],
      ["debug-matched-articles", (debug.matched_article_numbers || []).join(", ") || "-"],
    ];
    pairs.forEach(([id, value]) => {
      const element = document.getElementById(id);
      if (element) {
        element.textContent = value || "-";
      }
    });

    const renderChunkList = (id, chunks) => {
      const host = document.getElementById(id);
      host.innerHTML = (chunks || [])
        .map((chunk) => `<pre class="chunk-item">${escapeHtml(chunk)}</pre>`)
        .join("");
    };

    renderChunkList("debug-parent-chunks", debug.merged_parent_chunks || debug.retrieved_chunks);
    renderChunkList("debug-leaf-chunks", debug.retrieved_leaf_chunks);
  }

  async function submitAsk(event) {
    event.preventDefault();
    const submitButton = document.getElementById("ask-submit");
    const question = document.getElementById("question-input").value.trim();
    if (!question) {
      setStatus(askStatus, "Сұрақты енгізіңіз.", "is-error");
      return;
    }

    submitButton.disabled = true;
    setStatus(askStatus, "Сұрақ өңделіп жатыр...");

    try {
      const response = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Сұрау қатемен аяқталды.");
      }

      answerCard.classList.remove("is-hidden");
      answerText.textContent = payload.answer;
      answerRequestId.textContent = payload.request_id ? `request_id: ${payload.request_id}` : "";
      renderSources(payload.sources);
      renderDebug(payload.debug || null);
      setStatus(askStatus, "Жауап дайын.", "is-success");
    } catch (error) {
      setStatus(askStatus, error.message, "is-error");
      renderDebug(null);
    } finally {
      submitButton.disabled = false;
    }
  }

  async function submitUpload(event) {
    event.preventDefault();
    const submitButton = document.getElementById("upload-submit");
    const formData = new FormData(uploadForm);

    submitButton.disabled = true;
    setStatus(uploadStatus, "Құжат жүктеліп, индекс жасалып жатыр...");

    try {
      const response = await fetch("/documents/ingest", {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Ingest қатемен аяқталды.");
      }

      await refreshDocuments();
      uploadForm.reset();
      setStatus(
        uploadStatus,
        `Құжат индекстелді: ${payload.document_id} (${payload.chunk_count} chunks)`,
        "is-success",
      );
    } catch (error) {
      setStatus(uploadStatus, error.message, "is-error");
    } finally {
      submitButton.disabled = false;
    }
  }

  async function handleDocumentAction(event) {
    const button = event.target.closest("button[data-action]");
    if (!button) {
      return;
    }

    const action = button.dataset.action;
    const documentId = button.dataset.documentId;
    if (!documentId) {
      return;
    }

    if (action === "view") {
      try {
        const response = await fetch(`/documents/${documentId}`);
        const payload = await response.json();
        if (!response.ok) {
          throw new Error(payload.detail || "Document fetch failed.");
        }
        setStatus(
          uploadStatus,
          `${payload.document_id}: status=${payload.status}, active_version=${payload.active_version || "-"}`,
          "is-success",
        );
      } catch (error) {
        setStatus(uploadStatus, error.message, "is-error");
      }
      return;
    }

    const confirmDelete =
      action !== "delete" ||
      window.confirm(`Delete document "${documentId}" from registry and index?`);
    if (!confirmDelete) {
      return;
    }

    button.disabled = true;
    try {
      const response = await fetch(
        action === "delete" ? `/documents/${documentId}` : `/documents/${documentId}/reindex`,
        { method: action === "delete" ? "DELETE" : "POST" },
      );
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || `${action} failed.`);
      }
      await refreshDocuments();
      setStatus(
        uploadStatus,
        action === "delete"
          ? `Құжат жойылды: ${payload.document_id}`
          : `Қайта индекстелді: ${payload.document_id}`,
        "is-success",
      );
    } catch (error) {
      setStatus(uploadStatus, error.message, "is-error");
    } finally {
      button.disabled = false;
    }
  }

  function syncDebugVisibility() {
    const enabled = debugToggle.checked;
    debugPanel.classList.toggle("is-hidden", !enabled);
  }

  askForm.addEventListener("submit", submitAsk);
  uploadForm.addEventListener("submit", submitUpload);
  documentsList.addEventListener("click", handleDocumentAction);
  refreshButton.addEventListener("click", refreshDocuments);
  debugToggle.addEventListener("change", syncDebugVisibility);

  renderDocuments(state.documents || []);
  renderDebug(null);
  syncDebugVisibility();
})();
