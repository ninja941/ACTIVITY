const form = document.getElementById('extract-form');
const fileInput = document.getElementById('pdf-file');
const fileLabel = document.getElementById('file-label');
const manualStepsInput = document.getElementById('manual-steps');
const useAiInput = document.getElementById('use-ai');
const statusEl = document.getElementById('status');
const submitBtn = document.getElementById('submit-btn');
const resultCard = document.getElementById('results');
const metaEl = document.getElementById('meta');
const stepsEl = document.getElementById('steps');
const warningsEl = document.getElementById('warnings');
const copyBtn = document.getElementById('copy-steps');
const jsonPreviewEl = document.getElementById('json-preview');
const STORAGE_KEY = 'pdf_procedure_extractor_settings_v2';

let lastResult = null;
let lastStepsText = '';

hydrateSettings();

fileInput.addEventListener('change', () => {
  const file = fileInput.files?.[0];
  fileLabel.textContent = file ? `Selected: ${file.name}` : 'Drop a PDF here or click to choose';
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();

  const file = fileInput.files?.[0];
  const manualSteps = (manualStepsInput.value || '').trim();
  if (!file && !manualSteps) {
    setStatus('Provide a PDF or paste manual steps before extracting.', true);
    return;
  }

  const formData = new FormData();
  const mode = document.getElementById('mode').value;
  const useAi = useAiInput.checked;

  if (file) formData.append('file', file);
  if (manualSteps) formData.append('manual_steps', manualSteps);
  formData.append('mode', mode);
  formData.append('use_ai', useAi ? '1' : '0');
  persistSettings();

  if (manualSteps) {
    setStatus('Generating JSON from manual steps...');
  } else {
    setStatus('Extracting and inferring procedural order...');
  }

  submitBtn.disabled = true;

  try {
    const response = await fetch('/api/extract', {
      method: 'POST',
      body: formData,
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || 'Extraction failed.');
    }

    lastResult = payload;
    render(payload);
    setStatus('Done. JSON saved.');
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    submitBtn.disabled = false;
  }
});

copyBtn.addEventListener('click', async () => {
  if (!lastStepsText) return;
  try {
    await navigator.clipboard.writeText(lastStepsText);
    setStatus('Steps copied to clipboard.');
  } catch (error) {
    setStatus('Unable to copy automatically.', true);
  }
});

function render(data) {
  resultCard.classList.remove('hidden');

  const doc = data.document || {};
  const extraction = data.extraction || {};
  const summary = data.summary || {};
  const ai = extraction.ai || {};
  const aiProvider = ai.provider || 'AI';
  const aiLabel = ai.used ? `${aiProvider}${ai.method ? ` (${ai.method})` : ''}` : 'Heuristic';

  metaEl.innerHTML = [
    `<div><strong>File:</strong> ${escapeHtml(doc.filename || '')}</div>`,
    `<div><strong>Title:</strong> ${escapeHtml(doc.title || '')}</div>`,
    `<div><strong>Detected type:</strong> ${escapeHtml(doc.detected_type || 'generic')}</div>`,
    `<div><strong>Pages:</strong> ${Number(doc.page_count || 0)} | <strong>Extraction:</strong> ${escapeHtml(extraction.method || 'unknown')}</div>`,
    `<div><strong>AI:</strong> ${escapeHtml(aiLabel)}</div>`,
    `<div><strong>Steps:</strong> ${Number(summary.step_count || 0)}</div>`,
  ].join('');

  stepsEl.innerHTML = '';
  const steps = Array.isArray(data.steps) ? data.steps : [];
  lastStepsText = '';
  if (steps.length === 0) {
    const li = document.createElement('li');
    li.textContent = 'No strong ordered procedure was inferred. Try switching mode.';
    stepsEl.appendChild(li);
  } else {
    const lines = [];
    for (const step of steps) {
      const li = document.createElement('li');
      li.textContent = step.text || '';
      stepsEl.appendChild(li);
      lines.push(`${step.order}. ${step.text || ''}`);
    }
    lastStepsText = lines.join('\n');
  }

  warningsEl.innerHTML = '';
  const warnings = Array.isArray(data.warnings) ? data.warnings : [];
  if (warnings.length > 0) {
    for (const warning of warnings) {
      const li = document.createElement('li');
      li.textContent = warning;
      warningsEl.appendChild(li);
    }
  }

  jsonPreviewEl.textContent = JSON.stringify(buildSimplified(data), null, 2);
}

function setStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.style.color = isError ? '#b7442d' : '#6a6458';
}

function escapeHtml(input) {
  return String(input)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function buildSimplified(data) {
  if (data && typeof data.final_schema === 'object' && data.final_schema) {
    return data.final_schema;
  }

  const filename = data.document?.filename || 'document.pdf';
  const docId = data.document?.title || filename.replace(/\.pdf$/i, '');
  const domain = data.document?.detected_type || 'generic';
  const steps = Array.isArray(data.steps) ? data.steps.map((s) => s.text || '') : [];
  return {
    [filename]: [
      {
        doc_id: docId,
        domain,
        steps,
      },
    ],
  };
}

function persistSettings() {
  const payload = {
    mode: document.getElementById('mode').value,
    useAi: useAiInput.checked,
  };
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  } catch (error) {
    // Best effort only.
  }
}

function hydrateSettings() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (saved.mode) document.getElementById('mode').value = saved.mode;
    if (typeof saved.useAi === 'boolean') useAiInput.checked = saved.useAi;
  } catch (error) {
    // Ignore malformed local data.
  }
}
