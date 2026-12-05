const dropZone       = document.getElementById('drop-zone');
const fileInput      = document.getElementById('file-input');
const dropContent    = document.getElementById('drop-content');
const imagePreview   = document.getElementById('image-preview');
const previewImg     = document.getElementById('preview-img');
const classifyBtn    = document.getElementById('classify-btn');
const resultEmpty    = document.getElementById('result-empty');
const resultContent  = document.getElementById('result-content');
const resultClass    = document.getElementById('result-class');
const confidenceVal  = document.getElementById('confidence-value');
const confidenceFill = document.getElementById('confidence-fill');
const alternativesEl = document.getElementById('alternatives-list');
const inferenceTime  = document.getElementById('inference-time');

const FRIENDLY = {
  crazing: 'CRAZING',
  inclusion: 'INCLUSION',
  patches: 'PATCHES',
  pitted_surface: 'PITTED SURFACE',
  'rolled-in_scale': 'ROLLED-IN SCALE',
  scratches: 'SCRATCHES',
};

let currentFile = null;

function handleFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  currentFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    dropContent.hidden = true;
    imagePreview.hidden = false;
    classifyBtn.disabled = false;
    resultContent.hidden = true;
    resultEmpty.hidden = false;
    inferenceTime.textContent = '';
  };
  reader.readAsDataURL(file);
}

dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', (e) => handleFile(e.target.files[0]));

classifyBtn.addEventListener('click', async () => {
  if (!currentFile) return;
  classifyBtn.disabled = true;
  classifyBtn.innerHTML = '<span>◌ SCANNING...</span>';
  imagePreview.classList.add('scanning');
  resultEmpty.hidden = true;
  resultContent.hidden = true;

  const formData = new FormData();
  formData.append('file', currentFile);

  const start = performance.now();
  try {
    const res = await fetch('/predict', { method: 'POST', body: formData });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const elapsed = Math.round(performance.now() - start);
    showResult(data, elapsed);
  } catch (err) {
    resultEmpty.hidden = false;
    resultEmpty.innerHTML = `<p style="color:#ff4466">ERROR: ${err.message}</p>`;
  } finally {
    classifyBtn.disabled = false;
    classifyBtn.innerHTML = '<span>▸ INITIATE SCAN</span>';
    imagePreview.classList.remove('scanning');
  }
});

function showResult(data, elapsed) {
  resultEmpty.hidden = true;
  resultContent.hidden = false;
  const top = data.top3[0];

  resultClass.textContent = FRIENDLY[top.class_name] || top.class_name;
  inferenceTime.textContent = `${elapsed}ms`;

  animateNumber(confidenceVal, 0, top.confidence * 100, 800);
  confidenceFill.style.width = '0%';
  setTimeout(() => { confidenceFill.style.width = `${top.confidence * 100}%`; }, 100);

  alternativesEl.innerHTML = '';
  data.top3.slice(1).forEach((alt) => {
    const row = document.createElement('div');
    row.className = 'alt-row';
    row.innerHTML = `
      <span class="alt-name">${FRIENDLY[alt.class_name] || alt.class_name}</span>
      <span class="alt-conf">${(alt.confidence * 100).toFixed(2)}%</span>
    `;
    alternativesEl.appendChild(row);
  });
}

function animateNumber(el, from, to, duration) {
  const start = performance.now();
  function tick(now) {
    const progress = Math.min((now - start) / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);
    el.textContent = (from + (to - from) * eased).toFixed(1);
    if (progress < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}