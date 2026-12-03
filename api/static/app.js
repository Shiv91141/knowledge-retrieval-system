const docsList = document.getElementById('documents-list');
const uploadForm = document.getElementById('upload-form');
const uploadMessage = document.getElementById('upload-message');
const githubImportForm = document.getElementById('github-import-form');
const githubImportMessage = document.getElementById('github-import-message');
const refreshDocsBtn = document.getElementById('refresh-docs-btn');
const rebuildBtn = document.getElementById('rebuild-btn');
const indexState = document.getElementById('index-state');
const indexCounts = document.getElementById('index-counts');
const chatForm = document.getElementById('chat-form');
const queryInput = document.getElementById('query-input');
const topKInput = document.getElementById('top-k-input');
const answerCard = document.getElementById('answer-card');
const answerText = document.getElementById('answer-text');
const sourcesList = document.getElementById('sources-list');
let workspaceReady;

function escapeHtml(value) {
  const str = value === null || value === undefined ? '' : String(value);
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

async function fetchJson(url, options) {
  if (workspaceReady) await workspaceReady;
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || data.message || 'Request failed');
  }
  return data;
}

async function initializeWorkspace() {
  const response = await fetch('/health');
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || data.message || 'Could not initialize a workspace');
  }
}

workspaceReady = initializeWorkspace();

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return '';
  const units = ['B', 'KB', 'MB', 'GB'];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(value >= 10 || unit === 0 ? 0 : 1)} ${units[unit]}`;
}

function renderDocuments(documents) {
  docsList.innerHTML = '';
  if (!documents.length) {
    docsList.innerHTML = '<p class="muted">No uploaded documents yet.</p>';
    return;
  }
  for (const doc of documents) {
    const card = document.createElement('div');
    card.className = 'document-card';
    card.innerHTML = `
      <div class="panel-head compact">
        <strong>${escapeHtml(doc.file_name)}</strong>
        <button class="danger" data-id="${escapeHtml(doc.id)}">Delete</button>
      </div>
      <p class="doc-meta">${escapeHtml(doc.extension)} • ${formatBytes(doc.size_bytes)} • ${escapeHtml(doc.uploaded_at_utc)}</p>
      <p class="doc-meta">${escapeHtml(doc.relative_path)}</p>
    `;
    card.querySelector('button').addEventListener('click', async () => {
      if (!confirm(`Delete ${doc.file_name}?`)) return;
      try {
        await fetchJson(`/documents/${doc.id}`, { method: 'DELETE' });
        await loadDocuments();
      } catch (error) {
        alert(error.message);
      }
    });
    docsList.appendChild(card);
  }
}

function renderSources(docs) {
  sourcesList.innerHTML = '';
  if (!docs.length) {
    sourcesList.innerHTML = '<p class="muted">No retrieved chunks yet.</p>';
    return;
  }
  for (const doc of docs) {
    const card = document.createElement('div');
    card.className = 'source-card';
    card.innerHTML = `
      <p><strong>${escapeHtml(doc.source || 'unknown source')}</strong></p>
      <p class="source-meta">score: ${Number(doc.score).toFixed(4)}${doc.reranker_score !== null && doc.reranker_score !== undefined ? ` • reranker: ${Number(doc.reranker_score).toFixed(4)}` : ''}</p>
      <p>${escapeHtml(doc.content)}</p>
    `;
    sourcesList.appendChild(card);
  }
}

async function loadDocuments() {
  const data = await fetchJson('/documents');
  renderDocuments(data.documents || []);
}

async function loadIndexStatus() {
  const status = await fetchJson('/index/status');
  indexState.textContent = `State: ${status.state}`;
  if (status.counts) {
    indexCounts.textContent = `${status.counts.num_documents || 0} docs • ${status.counts.num_chunks || 0} chunks`;
  } else {
    indexCounts.textContent = 'Index not built yet';
  }
  rebuildBtn.disabled = status.state === 'processing' || status.state === 'queued';
}

uploadForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const fileInput = document.getElementById('file-input');
  if (!fileInput.files.length) return;
  const formData = new FormData();
  formData.append('file', fileInput.files[0]);
  uploadMessage.textContent = 'Uploading...';
  try {
    const result = await fetchJson('/documents/upload', {
      method: 'POST',
      body: formData,
    });
    uploadMessage.textContent = result.message;
    uploadForm.reset();
    await loadDocuments();
  } catch (error) {
    uploadMessage.textContent = error.message;
  }
});

githubImportForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const repoUrl = document.getElementById('github-repo-url').value.trim();
  const branch = document.getElementById('github-branch').value.trim();
  const paths = document.getElementById('github-paths').value
    .split(/[\n,]/)
    .map(path => path.trim())
    .filter(Boolean);
  const tokenInput = document.getElementById('github-token');
  const token = tokenInput.value;
  if (!repoUrl) return;

  githubImportMessage.textContent = 'Downloading and importing repository documents...';
  try {
    const result = await fetchJson('/documents/import/github', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        repo_url: repoUrl,
        branch: branch || null,
        paths: paths.length ? paths : null,
        token: token || null,
      }),
    });
    const skipped = result.skipped || {};
    const skippedCount = Object.values(skipped).reduce((total, count) => total + Number(count || 0), 0);
    const limitNote = result.limit_reached ? ' Import limit reached.' : '';
    githubImportMessage.textContent = `Imported ${result.imported} file(s); skipped ${skippedCount}.${limitNote} ${result.message || 'Indexing started.'}`;
    githubImportForm.reset();
    await Promise.all([loadDocuments(), loadIndexStatus()]);
  } catch (error) {
    githubImportMessage.textContent = error.message;
  } finally {
    tokenInput.value = '';
  }
});

refreshDocsBtn.addEventListener('click', () => {
  loadDocuments().catch(error => alert(error.message));
});

rebuildBtn.addEventListener('click', async () => {
  try {
    const result = await fetchJson('/index/rebuild', { method: 'POST' });
    indexState.textContent = result.message;
    await loadIndexStatus();
  } catch (error) {
    alert(error.message);
  }
});

chatForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const query = queryInput.value.trim();
  if (!query) return;
  answerCard.classList.remove('hidden');
  answerText.textContent = 'Thinking...';
  sourcesList.innerHTML = '';
  try {
    const result = await fetchJson('/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        top_k: Number(topKInput.value || 5),
      }),
    });
    answerText.textContent = result.answer;
    renderSources(result.retrieved_docs || []);
  } catch (error) {
    answerText.textContent = error.message;
  }
});

workspaceReady
  .then(() => Promise.all([loadDocuments(), loadIndexStatus()]))
  .catch(error => {
    indexState.textContent = error.message;
    console.error(error);
  });
setInterval(() => {
  loadIndexStatus().catch(() => {});
}, 5000);
