// ── Global Variables ──
let ws = null;
let streamActive = false;
let cocoClasses = [];
let selectedClasses = new Set();
let frameCount = 0;
let lastFrameTime = performance.now();
let totalDetections = 0;
let alarmActive = false;
let audioCtx = null;

// Local storage key for snapshots
const STORAGE_KEY = 'cv_detector_snapshots';

// ── Tab Switching ──
document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    tab.classList.add('active');
    document.getElementById('tab-' + tab.dataset.tab).classList.add('active');
  });
});

// ── Slider Initializations ──
const confSlider = document.getElementById('conf-slider');
const confVal = document.getElementById('conf-val');
confSlider.addEventListener('input', () => {
  confVal.textContent = confSlider.value + '%';
});

const blendSlider = document.getElementById('blend-slider');
const blendVal = document.getElementById('blend-val');
blendSlider.addEventListener('input', () => {
  blendVal.textContent = blendSlider.value + '%';
});

// ── Retrieve & Populate COCO Classes ──
async function loadClasses() {
  try {
    const res = await fetch('/detect/classes');
    const data = await res.json();
    cocoClasses = data.classes; // Dict or array
    
    const badgesContainer = document.getElementById('class-badges');
    const alertTarget = document.getElementById('alert-target');
    
    // Clear initial
    badgesContainer.innerHTML = '';
    alertTarget.innerHTML = '';
    
    // Convert to array of entries/values
    const classesArray = Object.values(cocoClasses);
    
    classesArray.forEach(cls => {
      // Create filter badge
      const badge = document.createElement('span');
      badge.className = 'class-badge';
      badge.textContent = cls;
      badge.dataset.class = cls;
      badge.addEventListener('click', () => toggleClassFilter(badge, cls));
      badgesContainer.appendChild(badge);
      
      // Populate security alert dropdown
      const opt = document.createElement('option');
      opt.value = cls;
      opt.textContent = cls;
      alertTarget.appendChild(opt);
    });
    
    // Set default alert target to 'person' if exists
    if (classesArray.includes('person')) {
      alertTarget.value = 'person';
    }
  } catch (err) {
    console.error("Failed to load coco classes:", err);
  }
}

function toggleClassFilter(badge, className) {
  if (selectedClasses.has(className)) {
    selectedClasses.delete(className);
    badge.classList.remove('active');
  } else {
    selectedClasses.add(className);
    badge.classList.add('active');
  }
  
  // Update UI count
  const countText = document.getElementById('filter-count');
  if (selectedClasses.size === 0) {
    countText.textContent = `All (${Object.keys(cocoClasses).length})`;
  } else {
    countText.textContent = `${selectedClasses.size} Selected`;
  }
}

// Class Search filtering
const classSearch = document.getElementById('class-search');
classSearch.addEventListener('input', () => {
  const q = classSearch.value.toLowerCase().trim();
  document.querySelectorAll('.class-badge').forEach(badge => {
    const name = badge.dataset.class.toLowerCase();
    if (name.includes(q)) {
      badge.style.display = 'inline-block';
    } else {
      badge.style.display = 'none';
    }
  });
});

// ── Audio Beep Synthesizer (Web Audio API) ──
function playAlarmBeep() {
  try {
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (audioCtx.state === 'suspended') {
      audioCtx.resume();
    }
    
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    
    osc.type = 'sine';
    osc.frequency.setValueAtTime(880, audioCtx.currentTime); // High pitched beep
    
    gain.gain.setValueAtTime(0.2, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.18);
    
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    
    osc.start();
    osc.stop(audioCtx.currentTime + 0.18);
  } catch (e) {
    console.warn("Audio Context beep blocked or failed:", e);
  }
}

// ── Live Webcam Stream (WebSocket) ──
async function startStream() {
  const status = document.getElementById('status');
  
  // Initialize audio context on user action
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ 
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 24 } } 
    });
    document.getElementById('webcam').srcObject = stream;
  } catch (err) {
    setStatus('Camera access denied or unavailable.', 'error');
    return;
  }

  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/stream`);

  ws.onopen = () => {
    streamActive = true;
    setStatus('🟢 Connecting to server pipeline...', 'live');
    document.getElementById('btn-start').disabled = true;
    document.getElementById('btn-stop').disabled = false;
    document.getElementById('btn-snapshot').disabled = false;
    sendFrame();
  };

  ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    
    // Update output feed image
    document.getElementById('output-img').src = data.image;
    
    // Update dynamic detections list badges
    renderDetections(data.detections, 'detection-list');
    
    // Track FPS
    const now = performance.now();
    const fps = 1000 / (now - lastFrameTime);
    lastFrameTime = now;
    document.getElementById('metric-fps').textContent = fps.toFixed(1);
    
    // Track Total Detections
    totalDetections += data.count;
    document.getElementById('metric-total').textContent = totalDetections;
    
    // Render Analytics Chart
    updateAnalyticsChart(data.detections);
    
    // Check Security Monitor Alerts
    checkSecurityMonitor(data.detections);
    
    setStatus(`🟢 Stream Live — ${data.count} object(s) detected`, 'live');
    
    if (streamActive) {
      // Send next frame after brief timeout to avoid flooding socket
      setTimeout(sendFrame, 30);
    }
  };

  ws.onerror = () => setStatus('WebSocket pipeline error.', 'error');
  ws.onclose = () => { 
    if (streamActive) setStatus('Pipeline disconnected.', ''); 
    cleanupAlarm();
  };
}

function sendFrame() {
  const video = document.getElementById('webcam');
  const canvas = document.getElementById('capture');
  if (!video.videoWidth || !streamActive) return;
  
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0);
  
  const b64 = canvas.toDataURL('image/jpeg', 0.75);
  
  // Package features dynamically
  const payload = {
    image: b64,
    conf_thresh: parseFloat(confSlider.value) / 100,
    tf_blend: parseFloat(blendSlider.value) / 100,
    allowed_classes: selectedClasses.size > 0 ? Array.from(selectedClasses) : null,
    run_preprocess: document.getElementById('preprocess-toggle').checked
  };
  
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function stopStream() {
  streamActive = false;
  if (ws) ws.close();
  const video = document.getElementById('webcam');
  if (video.srcObject) {
    video.srcObject.getTracks().forEach(t => t.stop());
  }
  document.getElementById('btn-start').disabled = false;
  document.getElementById('btn-stop').disabled = true;
  document.getElementById('btn-snapshot').disabled = true;
  setStatus('Stopped.', '');
  cleanupAlarm();
}

function setStatus(msg, cls) {
  const el = document.getElementById('status');
  el.textContent = msg;
  el.className = 'status ' + (cls || '');
}

// ── Security Monitor Alerts Logic ──
function checkSecurityMonitor(detections) {
  const monitorEnabled = document.getElementById('alert-toggle').checked;
  const targetClass = document.getElementById('alert-target').value;
  
  if (!monitorEnabled) {
    cleanupAlarm();
    return;
  }
  
  const hasTarget = detections.some(d => d.class_name === targetClass);
  
  if (hasTarget) {
    triggerAlarm();
  } else {
    cleanupAlarm();
  }
}

function triggerAlarm() {
  alarmActive = true;
  document.body.classList.add('alarm-active');
  const banner = document.getElementById('alarm-banner');
  banner.style.display = 'flex';
  
  const now = new Date();
  document.getElementById('alarm-time').textContent = now.toLocaleTimeString();
  
  document.getElementById('alert-card').classList.add('active');
  
  // Play the synthesized sound
  playAlarmBeep();
}

function cleanupAlarm() {
  alarmActive = false;
  document.body.classList.remove('alarm-active');
  document.getElementById('alarm-banner').style.display = 'none';
  document.getElementById('alert-card').classList.remove('active');
}

function toggleAlertMonitor() {
  if (!document.getElementById('alert-toggle').checked) {
    cleanupAlarm();
  }
}

// ── Analytics Bar Chart Logic ──
function updateAnalyticsChart(detections) {
  const chart = document.getElementById('analytics-chart');
  if (detections.length === 0) return;
  
  // Aggregate counts of active objects in frame
  const counts = {};
  detections.forEach(d => {
    counts[d.class_name] = (counts[d.class_name] || 0) + 1;
  });
  
  // Generate HTML for bar rows
  let html = '';
  for (const [cls, count] of Object.entries(counts)) {
    // Find max value to normalize width (percentage)
    const maxVal = Math.max(...Object.values(counts));
    const widthPct = (count / maxVal) * 100;
    
    html += `
      <div class="chart-bar-row">
        <div class="bar-label" title="${cls}">${cls}</div>
        <div class="bar-track">
          <div class="bar-fill" style="width: ${widthPct}%"></div>
        </div>
        <div class="bar-value">${count}</div>
      </div>
    `;
  }
  
  chart.innerHTML = html;
}

// Render active list badges
function renderDetections(detections, containerId) {
  const el = document.getElementById(containerId);
  if (detections.length === 0) {
    el.innerHTML = '<span class="text-muted">No objects detected.</span>';
    return;
  }
  
  el.innerHTML = detections.map(d =>
    `<span class="det-badge">${d.class_name} — ${Math.round(d.refined_confidence * 100)}%</span>`
  ).join('');
}

// ── Snapshot persistent management ──
function loadSnapshots() {
  const raw = localStorage.getItem(STORAGE_KEY);
  const snapshots = raw ? JSON.parse(raw) : [];
  
  const gallery = document.getElementById('snapshot-gallery');
  const countBadge = document.getElementById('gallery-count');
  const emptyMsg = document.getElementById('gallery-empty-msg');
  
  // Clear extra contents
  const existingCards = gallery.querySelectorAll('.snapshot-card');
  existingCards.forEach(c => c.remove());
  
  countBadge.textContent = `${snapshots.length} Snapshots`;
  
  if (snapshots.length === 0) {
    emptyMsg.style.display = 'block';
    return;
  }
  
  emptyMsg.style.display = 'none';
  
  snapshots.forEach((snap, idx) => {
    const card = document.createElement('div');
    card.className = 'snapshot-card';
    card.innerHTML = `
      <div class="snapshot-actions">
        <button class="snapshot-btn download-btn" onclick="downloadSnapshot('${snap.image}', ${snap.id})" title="Download Image">⬇</button>
        <button class="snapshot-btn delete-btn" onclick="deleteSnapshot(${snap.id})" title="Delete Snapshot">❌</button>
      </div>
      <div class="snapshot-img-wrap">
        <img src="${snap.image}" alt="snapshot"/>
      </div>
      <div class="snapshot-info">
        <div class="snapshot-time">${snap.time}</div>
        <div class="snapshot-objects" title="${snap.objects}">${snap.objects}</div>
      </div>
    `;
    gallery.appendChild(card);
  });
}

function takeSnapshot() {
  const outputImg = document.getElementById('output-img');
  if (!streamActive || outputImg.src.includes('placeholder.svg')) return;
  
  // Parse detection badges list currently shown
  const badges = document.querySelectorAll('#detection-list .det-badge');
  const objectsText = badges.length > 0 
    ? Array.from(badges).map(b => b.textContent.split(' — ')[0]).join(', ')
    : 'No objects';
    
  const timestamp = new Date();
  const timeStr = timestamp.toLocaleDateString() + ' ' + timestamp.toLocaleTimeString();
  
  const snap = {
    id: Date.now(),
    image: outputImg.src,
    time: timeStr,
    objects: objectsText
  };
  
  const raw = localStorage.getItem(STORAGE_KEY);
  const snapshots = raw ? JSON.parse(raw) : [];
  snapshots.unshift(snap); // Add to beginning
  
  localStorage.setItem(STORAGE_KEY, JSON.stringify(snapshots));
  loadSnapshots();
  
  // Micro animation trigger on gallery count
  const badge = document.getElementById('gallery-count');
  badge.style.transform = 'scale(1.2)';
  setTimeout(() => { badge.style.transform = 'scale(1)'; }, 200);
}

function deleteSnapshot(id) {
  const raw = localStorage.getItem(STORAGE_KEY);
  if (!raw) return;
  
  let snapshots = JSON.parse(raw);
  snapshots = snapshots.filter(snap => snap.id !== id);
  localStorage.setItem(STORAGE_KEY, JSON.stringify(snapshots));
  
  loadSnapshots();
}

function downloadSnapshot(base64Src, id) {
  const link = document.createElement('a');
  link.href = base64Src;
  link.download = `snapshot_${id}.jpg`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}

// ── Image Upload logic ──
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');

dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => handleFile(fileInput.files[0]));

async function handleFile(file) {
  if (!file || !file.type.startsWith('image/')) return;

  // Show original preview
  const reader = new FileReader();
  reader.onload = e => { 
    document.getElementById('orig-img').src = e.target.result; 
  };
  reader.readAsDataURL(file);

  // Compile active parameters to append to form data
  const form = new FormData();
  form.append('file', file);
  form.append('conf_thresh', (parseFloat(confSlider.value) / 100).toString());
  form.append('tf_blend', (parseFloat(blendSlider.value) / 100).toString());
  form.append('run_preprocess', document.getElementById('preprocess-toggle').checked);
  
  if (selectedClasses.size > 0) {
    form.append('allowed_classes', JSON.stringify(Array.from(selectedClasses)));
  }

  dropZone.innerHTML = '<p>⏳ Processing Frame via YOLOv8 + TensorFlow Re-Scorer ...</p>';
  
  try {
    const res = await fetch('/detect/image', { method: 'POST', body: form });
    const data = await res.json();

    document.getElementById('det-img').src = data.image;
    document.getElementById('upload-result').style.display = 'grid';
    
    const detList = document.getElementById('upload-detections');
    detList.style.display = 'flex';
    renderDetections(data.detections, 'upload-detections');

    dropZone.innerHTML = `<p>✅ Found ${data.count} object(s). Drop another image or <label for="file-input" class="link">browse files</label></p>`;
  } catch (err) {
    console.error("Upload error:", err);
    dropZone.innerHTML = `<p style="color:var(--danger)">❌ Detections failed. Try again or <label for="file-input" class="link">browse files</label></p>`;
  }
}

// ── On Initialization ──
window.addEventListener('DOMContentLoaded', () => {
  loadClasses();
  loadSnapshots();
  
  // Preprocess card visual toggle
  const preprocessToggle = document.getElementById('preprocess-toggle');
  const preprocessCard = document.getElementById('preprocess-card');
  preprocessToggle.addEventListener('change', () => {
    if (preprocessToggle.checked) {
      preprocessCard.classList.add('active');
      preprocessCard.style.borderColor = 'var(--accent)';
      preprocessCard.style.background = 'rgba(0, 242, 254, 0.05)';
    } else {
      preprocessCard.classList.remove('active');
      preprocessCard.style.borderColor = 'rgba(255,255,255,0.05)';
      preprocessCard.style.background = 'rgba(0, 242, 254, 0.02)';
    }
  });
});
