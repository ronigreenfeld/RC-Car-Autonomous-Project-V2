/* =====================================================================
   PRODUCTION PIT-WALL DASHBOARD CONTROLLER
   100% live FastAPI /api/* & /ws/manual wiring (zero mock telemetry)
   ===================================================================== */

let activeMode = 'live:auto';
let activeCategory = 'drive';
let lastLiveMode = 'live:auto';
let lastSimMode = 'simulator:pink_realistic';
let lastVideoMode = '';
let simDirection = 'cw';
let simSpeedMult = 1.0;
let isRunning = false;
let isPaused = false;
let isStopping = false;
let currentShowOverlay = true;
let currentRecordLive = true;
let currentSpeedCap = 17.0;
let currentCornerFloor = 14.8;
let currentManualSpeed = 40.0;

const savedCountdown = localStorage.getItem('rc_start_countdown');
let countdownEnabled = savedCountdown === null ? true : savedCountdown === 'true';

const heldKeys = new Set();
let manualWs = null;
let manualInFlight = false;
let statusInFlight = false;
let soundMuted = false;
let videoBrowsePending = false;
let countdownActive = false;
let countdownTimers = [];
let finishChimePlayed = false;
let audioCtx = null;
let toastTimer = null;

/* =====================================================================
   240° GT SPEEDOMETER SVG SETUP (viewBox="0 0 200 158", Center 100,92, R=62)
   ===================================================================== */
const SPD_CX = 100, SPD_CY = 92, SPD_R = 62;

function polar(cx, cy, r, deg) {
  const rad = (deg * Math.PI) / 180;
  return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
}

function arcPath(cx, cy, r, startDeg, endDeg) {
  const s = polar(cx, cy, r, startDeg);
  const e = polar(cx, cy, r, endDeg);
  const large = (endDeg - startDeg) > 180 ? 1 : 0;
  return `M ${s.x.toFixed(2)} ${s.y.toFixed(2)} A ${r} ${r} 0 ${large} 1 ${e.x.toFixed(2)} ${e.y.toFixed(2)}`;
}

function initSpeedGauge() {
  const base = document.getElementById('spdBaseArc');
  const redline = document.getElementById('spdRedlineArc');
  const ticksG = document.getElementById('spdTicks');
  if (!base || !redline || !ticksG) return;

  base.setAttribute('d', arcPath(SPD_CX, SPD_CY, SPD_R, 150, 390));
  redline.setAttribute('d', arcPath(SPD_CX, SPD_CY, SPD_R, 342, 390));

  let html = '';
  const totalTicks = 20;
  for (let i = 0; i <= totalTicks; i++) {
    const frac = i / totalTicks;
    const deg = 150 + frac * 240;
    const isMajor = i % 4 === 0;
    const isRed = frac >= 0.80;
    const p1 = polar(SPD_CX, SPD_CY, SPD_R - 7, deg);
    const p2 = polar(SPD_CX, SPD_CY, isMajor ? SPD_R - 16 : SPD_R - 11.5, deg);
    const col = isRed ? '#ff2a4b' : (isMajor ? 'rgba(238,242,247,0.8)' : 'rgba(148,163,184,0.35)');
    html += `<line x1="${p1.x.toFixed(1)}" y1="${p1.y.toFixed(1)}" x2="${p2.x.toFixed(1)}" y2="${p2.y.toFixed(1)}" stroke="${col}" stroke-width="${isMajor ? 1.8 : 1}" stroke-linecap="round" />`;
  }
  ticksG.innerHTML = html;
}

function updateSpeedGauge(algoSpd, motorSpd, mode, running) {
  const spdAbs = Math.max(0, Math.min(100, Math.abs(algoSpd)));
  const endDeg = 150 + (spdAbs / 100.0) * 240.0;
  const needleDeg = -120.0 + (spdAbs / 100.0) * 240.0;

  const progArc = document.getElementById('spdProgArc');
  if (progArc) {
    progArc.setAttribute('d', spdAbs > 0.5 ? arcPath(SPD_CX, SPD_CY, SPD_R, 150, endDeg) : '');
  }
  const needle = document.getElementById('spdNeedleGroup');
  if (needle) {
    needle.setAttribute('transform', `rotate(${needleDeg.toFixed(1)} ${SPD_CX} ${SPD_CY})`);
  }
  const vSpd = document.getElementById('vSpeed');
  if (vSpd) vSpd.textContent = Math.round(algoSpd) + '%';

  const vOut = document.getElementById('vSpeedOut');
  if (vOut) {
    vOut.textContent = (mode === 'live:auto' && running) ? `OUT ${motorSpd.toFixed(1)}%` : '';
  }
}

/* =====================================================================
   AUDIO, SPEECH & COUNTDOWN
   ===================================================================== */
function getAudioCtx() {
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (AC) audioCtx = new AC();
  }
  if (audioCtx && audioCtx.state === 'suspended') {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

function playTone(freq, durationMs, gainVal = 0.16, type = 'sine') {
  if (soundMuted) return;
  try {
    const ctx = getAudioCtx();
    if (!ctx) return;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = type;
    osc.frequency.value = freq;
    g.gain.setValueAtTime(gainVal, ctx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + durationMs / 1000);
    osc.connect(g);
    g.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + durationMs / 1000);
  } catch (e) {}
}

function playFinishChime() {
  if (soundMuted) return;
  playTone(587.3, 140, 0.18, 'triangle');
  setTimeout(() => playTone(784.0, 140, 0.18, 'triangle'), 140);
  setTimeout(() => playTone(1046.5, 360, 0.22, 'triangle'), 280);
  speakText('One minute complete!');
}

function speakText(text) {
  if (soundMuted || !('speechSynthesis' in window)) return;
  try {
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = 'en-US';
    u.rate = 1.15;
    u.pitch = 1.05;
    window.speechSynthesis.speak(u);
  } catch (e) {}
}

function toggleMute() {
  soundMuted = !soundMuted;
  const btn = document.getElementById('btnMute');
  const icon = document.getElementById('muteIcon');
  const text = document.getElementById('muteText');
  if (icon) icon.textContent = soundMuted ? '🔇' : '🔊';
  if (text) text.textContent = soundMuted ? 'Muted' : 'Sound';
  if (btn) btn.classList.toggle('muted', soundMuted);
  if (soundMuted && 'speechSynthesis' in window) {
    window.speechSynthesis.cancel();
  }
}

function syncCountdownToggles() {
  const btnLive = document.getElementById('chkCountdown');
  const btnSim = document.getElementById('chkSimCountdown');
  if (btnLive) btnLive.classList.toggle('active', countdownEnabled);
  if (btnSim) btnSim.classList.toggle('active', countdownEnabled);
}

function toggleCountdownSetting() {
  countdownEnabled = !countdownEnabled;
  localStorage.setItem('rc_start_countdown', String(countdownEnabled));
  syncCountdownToggles();
  showToast('Start Countdown: ' + (countdownEnabled ? 'ON (3-2-1)' : 'OFF (Instant)'));
}

function cancelCountdown() {
  countdownTimers.forEach(id => clearTimeout(id));
  countdownTimers = [];
  countdownActive = false;
  const ov = document.getElementById('countdownOverlay');
  if (ov) ov.classList.remove('active');
}

function setF1Lights(step) {
  const ov = document.getElementById('countdownOverlay');
  const txt = document.getElementById('countdownNum');
  const b1 = document.getElementById('f1L1');
  const b2 = document.getElementById('f1L2');
  const b3 = document.getElementById('f1L3');
  if (!ov || !txt) return;
  ov.classList.add('active');
  txt.classList.remove('go');
  [b1, b2, b3].forEach(b => { if (b) b.className = 'f1-light'; });
  if (step === 3) {
    b1.classList.add('red'); txt.textContent = '3';
  } else if (step === 2) {
    b1.classList.add('red'); b2.classList.add('red'); txt.textContent = '2';
  } else if (step === 1) {
    b1.classList.add('red'); b2.classList.add('red'); b3.classList.add('red'); txt.textContent = '1';
  } else if (step === 0) {
    [b1, b2, b3].forEach(b => b.classList.add('green'));
    txt.textContent = 'GO!';
    txt.classList.add('go');
  }
}

function showToast(msg) {
  const el = document.getElementById('toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('show');
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.classList.remove('show');
  }, 2400);
}

/* =====================================================================
   SHORTCUTS BAR & VIEWPORT PILL
   ===================================================================== */
function updateHotkeyLegend(mode) {
  const el = document.getElementById('shortcutsList');
  if (!el) return;
  if (mode === 'live:manual') {
    el.innerHTML =
      '<span class="kbd-item"><kbd>W/A/S/D</kbd> Drive</span>' +
      '<span class="kbd-item"><kbd>+</kbd>/<kbd>-</kbd> Speed ±10%</span>' +
      '<span class="kbd-item"><kbd>1</kbd>-<kbd>0</kbd> Speed 10-100%</span>' +
      '<span class="kbd-item"><kbd>P</kbd> Snapshot</span>' +
      '<span class="kbd-item"><kbd>O</kbd> Overlay</span>' +
      '<span class="kbd-item"><kbd>SPACE</kbd> E-Stop</span>';
  } else if (mode === 'live:auto') {
    el.innerHTML =
      '<span class="kbd-item"><kbd>SPACE</kbd> E-Stop</span>' +
      '<span class="kbd-item"><kbd>R</kbd> Restart</span>' +
      '<span class="kbd-item"><kbd>P</kbd> Snapshot</span>' +
      '<span class="kbd-item"><kbd>O</kbd> Overlay</span>' +
      '<span class="kbd-item"><kbd>+</kbd>/<kbd>-</kbd> Cap ±1%</span>' +
      '<span class="kbd-item"><kbd>M</kbd> Mute</span>';
  } else if (mode.startsWith('video:') || activeCategory === 'video') {
    el.innerHTML =
      '<span class="kbd-item"><kbd>SPACE</kbd> Pause</span>' +
      '<span class="kbd-item"><kbd>←</kbd>/<kbd>→</kbd> Step</span>' +
      '<span class="kbd-item"><kbd>X</kbd> 0.5x/1x/2x</span>' +
      '<span class="kbd-item"><kbd>O</kbd> Overlay</span>' +
      '<span class="kbd-item"><kbd>R</kbd> Restart</span>' +
      '<span class="kbd-item"><kbd>P</kbd> Snapshot</span>' +
      '<span class="kbd-item"><kbd>ESC</kbd> Stop</span>';
  } else {
    el.innerHTML =
      '<span class="kbd-item"><kbd>1</kbd>-<kbd>3</kbd> Tracks</span>' +
      '<span class="kbd-item"><kbd>D</kbd> CW/CCW</span>' +
      '<span class="kbd-item"><kbd>X</kbd> 0.5x/1x/2x</span>' +
      '<span class="kbd-item"><kbd>SPACE</kbd> Pause</span>' +
      '<span class="kbd-item"><kbd>←</kbd>/<kbd>→</kbd> Step</span>' +
      '<span class="kbd-item"><kbd>R</kbd> Restart</span>' +
      '<span class="kbd-item"><kbd>ESC</kbd> Stop</span>';
  }
}

function updateViewportPill(mode) {
  if (window.activeTab && window.activeTab !== 'live') return;
  const pill = document.querySelector('.header-mode-pill');
  if (pill) pill.classList.remove('rev-mode');
  const el = document.getElementById('vpModeText');
  if (!el) return;
  if (activeCategory === 'video' && !mode.startsWith('video:')) {
    el.textContent = 'VIDEO · UPLOAD MP4';
  } else if (mode === 'live:manual') {
    el.textContent = 'LIVE · MANUAL';
  } else if (mode === 'live:auto') {
    el.textContent = 'LIVE · AUTONOMOUS';
  } else if (mode.startsWith('video:')) {
    el.textContent = 'VIDEO · ' + mode.slice(6);
  } else {
    let trk = 'PINK';
    if (mode === 'simulator:white_realistic') trk = 'WHITE';
    else if (mode === 'simulator:dark_realistic') trk = 'DARK';
    el.textContent = `SIM · FPV ONLY · ${trk} ${simDirection.toUpperCase()}`;
  }
}

/* =====================================================================
   MODE & OPTIONS API CALLS
   ===================================================================== */
async function setModeDirect(mode, autoRestart = false) {
  videoBrowsePending = false;
  cancelCountdown();
  if (document.activeElement) document.activeElement.blur();
  activeMode = mode;
  if (mode.startsWith('live:')) lastLiveMode = mode;
  else if (mode.startsWith('simulator')) lastSimMode = mode;
  else if (mode.startsWith('video:')) lastVideoMode = mode;
  heldKeys.clear();
  updatePadHighlights();
  await fetch('/api/mode', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode })
  });
  if (autoRestart) {
    await fetch('/api/start', { method: 'POST' });
  }
  refreshStatus();
}

function selectCategory(cat) {
  activeCategory = cat;
  if (cat === 'drive') {
    setModeDirect(lastLiveMode);
  } else if (cat === 'sim') {
    setModeDirect(lastSimMode);
  } else if (cat === 'video') {
    const sel = document.getElementById('videoSelect');
    const firstValid = sel && sel.options.length > 0 && sel.options[0].value ? sel.options[0].value : '';
    const target = lastVideoMode || (firstValid ? ('video:' + firstValid) : '');
    if (target) {
      videoBrowsePending = false;
      setModeDirect(target);
    } else {
      videoBrowsePending = true;
      document.getElementById('modeLiveBtn').classList.remove('active');
      document.getElementById('modeSimBtn').classList.remove('active');
      document.getElementById('modeVideoBtn').classList.add('active');
      document.getElementById('panelLive').classList.add('hidden');
      document.getElementById('panelSim').classList.add('hidden');
      document.getElementById('panelVideo').classList.remove('hidden');
      document.getElementById('simVidActions').classList.remove('hidden');
      document.getElementById('liveActions').classList.add('hidden');
      const td = document.getElementById('tuningDrawer');
      if (td) td.classList.add('hidden');
      updatePrimaryButton();
      updateViewportPill(activeMode);
      updateHotkeyLegend(activeMode);
      showToast('Upload an MP4 to begin');
    }
  }
}

function selectRecordedVideo() {
  const sel = document.getElementById('videoSelect');
  if (sel && sel.value) {
    setModeDirect('video:' + sel.value);
  }
}

async function uploadNewVideo(inputEl) {
  const file = inputEl.files && inputEl.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append('file', file);
  showToast('Uploading ' + file.name + '...');
  try {
    const res = await fetch('/api/upload_video', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) {
      showToast('Upload failed: ' + (data.detail || res.statusText));
      return;
    }
    showToast('Uploaded ' + data.filename);
    await setModeDirect('video:' + data.filename);
  } catch (e) {
    showToast('Upload error');
  } finally {
    inputEl.value = '';
  }
}

async function toggleSimDirection() {
  const nextDir = simDirection === 'cw' ? 'ccw' : 'cw';
  simDirection = nextDir;
  const wasRunning = isRunning;
  await fetch('/api/options', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sim_direction: nextDir })
  });
  showToast('Direction: ' + nextDir.toUpperCase());
  if (wasRunning) {
    await setModeDirect(activeMode, true);
  } else {
    refreshStatus();
  }
}

async function toggleSimSpeed() {
  let nextMult = 1.0;
  if (simSpeedMult < 0.75) nextMult = 1.0;
  else if (simSpeedMult < 1.5) nextMult = 2.0;
  else nextMult = 0.5;
  simSpeedMult = nextMult;
  await fetch('/api/options', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sim_speed_mult: nextMult })
  });
  showToast('Playback Speed: ' + nextMult + 'x');
  refreshStatus();
}

function toggleOverlay() {
  currentShowOverlay = !currentShowOverlay;
  document.getElementById('chkOverlay').classList.toggle('active', currentShowOverlay);
  updateOptions();
  showToast('Vision Overlay: ' + (currentShowOverlay ? 'ON' : 'OFF'));
}

function toggleRecord() {
  if (isRunning) return;
  currentRecordLive = !currentRecordLive;
  document.getElementById('chkRecord').classList.toggle('active', currentRecordLive);
  updateOptions();
  showToast('Record Live: ' + (currentRecordLive ? 'ON' : 'OFF'));
}

function onCapInput() {
  const val = parseFloat(document.getElementById('speedCapSlider').value);
  if (activeMode === 'live:manual') {
    currentManualSpeed = val || 40.0;
    document.getElementById('speedCapVal').textContent = Math.round(currentManualSpeed) + '%';
  } else {
    currentSpeedCap = val || 17.0;
    document.getElementById('speedCapVal').textContent = Math.round(currentSpeedCap) + '%';
  }
}

function formatFloorLabel(pct) {
  const raw = Math.max(0, Math.min(255, Math.round(128 + (pct / 100.0) * 127)));
  return pct.toFixed(1) + '% (0x' + raw.toString(16).toUpperCase().padStart(2, '0') + ')';
}

function onFloorInput() {
  const el = document.getElementById('cornerFloorSlider');
  if (!el) return;
  const val = parseFloat(el.value);
  currentCornerFloor = Number.isFinite(val) ? Math.round(val * 10) / 10 : 14.8;
  document.getElementById('cornerFloorVal').textContent = formatFloorLabel(currentCornerFloor);
}

async function updateOptions() {
  if (document.activeElement) document.activeElement.blur();
  await fetch('/api/options', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      show_overlay: currentShowOverlay,
      record_live: currentRecordLive,
      speed_cap: currentSpeedCap,
      corner_floor: currentCornerFloor,
      manual_speed: currentManualSpeed
    })
  });
}

/* =====================================================================
   SESSION ACTIONS (START / STOP / PAUSE / RESTART / E-STOP / SNAPSHOT)
   ===================================================================== */
function toggleStartStop() {
  if (isRunning || countdownActive) {
    stopRace();
  } else {
    startRace();
  }
}

async function startRace() {
  if (document.activeElement) document.activeElement.blur();
  if (isRunning || countdownActive) return;
  if (videoBrowsePending && !activeMode.startsWith('video:')) {
    showToast('Upload an MP4 first');
    return;
  }
  finishChimePlayed = false;

  // Always skip 3-2-1 countdown in Video, Manual, or when Countdown toggle is OFF
  if (activeMode === 'live:manual' || activeMode.startsWith('video:') || !countdownEnabled) {
    await fetch('/api/start', { method: 'POST' });
    refreshStatus();
    return;
  }

  countdownActive = true;
  updatePrimaryButton();
  getAudioCtx();

  setF1Lights(3); playTone(440, 140, 0.16); speakText('3');
  countdownTimers.push(setTimeout(() => {
    if (!countdownActive) return;
    setF1Lights(2); playTone(440, 140, 0.16); speakText('2');
  }, 1000));
  countdownTimers.push(setTimeout(() => {
    if (!countdownActive) return;
    setF1Lights(1); playTone(440, 140, 0.16); speakText('1');
  }, 2000));
  countdownTimers.push(setTimeout(async () => {
    if (!countdownActive) return;
    setF1Lights(0); playTone(880, 280, 0.22); speakText('Go!');
    await fetch('/api/start', { method: 'POST' });
    refreshStatus();
    countdownTimers.push(setTimeout(() => cancelCountdown(), 450));
  }, 3000));
}

function updatePrimaryButton() {
  const btn = document.getElementById('btnPrimary');
  if (!btn) return;
  const blockedNoVideo = videoBrowsePending && !activeMode.startsWith('video:');
  if (isStopping) {
    btn.disabled = true;
    btn.className = 'btn-primary-smart stop-save';
    btn.innerHTML = '<span>⏳</span><span>STOPPING...</span>';
  } else if (isRunning || countdownActive) {
    btn.disabled = false;
    btn.className = 'btn-primary-smart stop-save';
    btn.innerHTML = '<span>⏹</span><span>STOP &amp; SAVE</span>';
  } else {
    btn.disabled = blockedNoVideo;
    btn.className = 'btn-primary-smart start';
    btn.innerHTML = '<span>▶</span><span>START</span>';
  }
}

async function togglePause() {
  await fetch('/api/pause', { method: 'POST' });
  refreshStatus();
}

async function stepFrame(delta) {
  if (!isRunning || !isPaused || activeMode.startsWith('live:')) return;
  try {
    await fetch('/api/step', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ delta })
    });
    refreshStatus();
  } catch (e) {}
}

async function restartRace() {
  if (document.activeElement) document.activeElement.blur();
  cancelCountdown();
  heldKeys.clear();
  updatePadHighlights();
  await fetch('/api/stop', { method: 'POST' });
  isRunning = false;
  await refreshStatus();
  startRace();
}

async function adjustSpeedCap(delta) {
  if (!activeMode.startsWith('live:')) return;
  const slider = document.getElementById('speedCapSlider');
  if (activeMode === 'live:manual') {
    const next = Math.max(10, Math.min(100, Math.round(currentManualSpeed + delta)));
    currentManualSpeed = next;
    slider.min = '10';
    slider.max = '100';
    slider.value = next;
    document.getElementById('speedCapVal').textContent = next + '%';
    await updateOptions();
    showToast('Manual Speed: ' + next + '%');
  } else {
    const next = Math.max(5, Math.min(40, Math.round(currentSpeedCap + delta)));
    currentSpeedCap = next;
    slider.min = '5';
    slider.max = '40';
    slider.value = next;
    document.getElementById('speedCapVal').textContent = next + '%';
    await updateOptions();
    showToast('Speed Cap: ' + next + '%');
  }
}

async function stopRace() {
  if (isStopping) return;
  isStopping = true;
  cancelCountdown();
  heldKeys.clear();
  updatePadHighlights();
  updatePrimaryButton();
  try {
    await fetch('/api/stop', { method: 'POST' });
  } finally {
    isStopping = false;
    await refreshStatus();
  }
}

async function emergencyStop() {
  cancelCountdown();
  heldKeys.clear();
  updatePadHighlights();
  await fetch('/api/emergency_stop', { method: 'POST' });
  showToast('EMERGENCY STOP TRIGGERED');
  refreshStatus();
}

async function takeSnapshot() {
  const fl = document.getElementById('flashOverlay');
  if (fl) {
    fl.classList.remove('active');
    void fl.offsetWidth;
    fl.classList.add('active');
  }
  try {
    const res = await fetch('/api/snapshot', { method: 'POST' });
    const data = await res.json();
    if (res.ok && data.ok) {
      showToast('Snapshot saved! Downloading snapshot.jpg...');
      const a = document.createElement('a');
      a.href = data.url + '?t=' + Date.now();
      a.download = 'snapshot.jpg';
      a.click();
      refreshStatus();
    } else {
      showToast('Snapshot unavailable (no frame yet)');
    }
  } catch (e) {
    showToast('Snapshot failed');
  }
}

/* =====================================================================
   EXPORTS & POPOVER
   ===================================================================== */
function toggleExportMenu(e) {
  if (e) e.stopPropagation();
  const caretBtn = document.querySelector('.btn-export-caret');
  if (caretBtn && caretBtn.disabled) return;
  const pop = document.getElementById('exportPopover');
  if (pop) pop.classList.toggle('open');
}

function downloadArtifact(url, filename) {
  if (url === '/download/all.zip') {
    const zipBtn = document.getElementById('btnExportZip');
    if (isRunning || !zipBtn || zipBtn.disabled) return;
  }
  const pop = document.getElementById('exportPopover');
  if (pop) pop.classList.remove('open');
  const a = document.createElement('a');
  a.href = url + '?t=' + Date.now();
  a.download = filename;
  a.click();
}

document.addEventListener('click', (e) => {
  const pop = document.getElementById('exportPopover');
  if (pop && pop.classList.contains('open') && !e.target.closest('.export-footer')) {
    pop.classList.remove('open');
  }
});

/* =====================================================================
   MANUAL DRIVE (/ws/manual + 120ms HEARTBEAT + POST /api/manual FALLBACK)
   ===================================================================== */
function computeManualCmd() {
  let throttle = 0.0;
  let steering = 50.0;
  if (heldKeys.has('w')) throttle += currentManualSpeed;
  if (heldKeys.has('s')) throttle -= currentManualSpeed;
  if (heldKeys.has('a')) steering -= 50.0;
  if (heldKeys.has('d')) steering += 50.0;
  return { throttle, steering };
}

function updatePadHighlights() {
  document.querySelectorAll('.wasd-key').forEach(btn => {
    btn.classList.toggle('pressed', heldKeys.has(btn.dataset.key));
  });
}

function ensureManualWs() {
  if (!isRunning || activeMode !== 'live:manual') {
    if (manualWs) {
      try { manualWs.close(); } catch (e) {}
      manualWs = null;
    }
    return;
  }
  if (manualWs && (manualWs.readyState === WebSocket.OPEN || manualWs.readyState === WebSocket.CONNECTING)) {
    return;
  }
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  try {
    manualWs = new WebSocket(proto + '//' + location.host + '/ws/manual');
    manualWs.onopen = () => sendManualHeartbeat();
    manualWs.onclose = () => { manualWs = null; };
    manualWs.onerror = () => {};
  } catch (e) {
    manualWs = null;
  }
}

async function sendManualHeartbeat(isEdge = false) {
  if (!isRunning || activeMode !== 'live:manual') return;
  const cmd = computeManualCmd();
  if (manualWs && manualWs.readyState === WebSocket.OPEN) {
    manualWs.send(JSON.stringify(cmd));
    return;
  }
  ensureManualWs();
  if (manualInFlight && !isEdge) return;
  manualInFlight = true;
  try {
    await fetch('/api/manual', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(cmd)
    });
  } catch (e) {} finally {
    manualInFlight = false;
  }
}

function mapKeyEvent(e) {
  const c = e.code || '';
  if (c === 'KeyW' || c === 'ArrowUp') return 'w';
  if (c === 'KeyS' || c === 'ArrowDown') return 's';
  if (c === 'KeyA' || c === 'ArrowLeft') return 'a';
  if (c === 'KeyD' || c === 'ArrowRight') return 'd';
  const low = (e.key || '').toLowerCase();
  if (low === 'w' || e.key === "'") return 'w';
  if (low === 's' || e.key === 'ד') return 's';
  if (low === 'a' || e.key === 'ש') return 'a';
  if (low === 'd' || e.key === 'ג') return 'd';
  return null;
}

window.addEventListener('keydown', (e) => {
  if (window.activeTab && window.activeTab !== 'live') return;
  const code = e.code || '';
  const tag = (e.target && e.target.tagName) ? e.target.tagName.toUpperCase() : '';
  const isLive = activeMode.startsWith('live:');

  // Safety keys always work immediately
  if (code === 'Space') {
    if (isLive && (isRunning || countdownActive)) {
      e.preventDefault();
      emergencyStop();
      return;
    }
    if (!isLive && isRunning && tag !== 'INPUT') {
      e.preventDefault();
      togglePause();
      return;
    }
  }
  if (code === 'Escape' && (isRunning || countdownActive)) {
    e.preventDefault();
    if (isLive) emergencyStop();
    else stopRace();
    return;
  }

  // Hold-to-drive keys take priority in live:manual
  if (isRunning && activeMode === 'live:manual') {
    const mk = mapKeyEvent(e);
    if (mk) {
      e.preventDefault();
      if (!heldKeys.has(mk)) {
        heldKeys.add(mk);
        updatePadHighlights();
        sendManualHeartbeat(true);
      }
      return;
    }
  }

  // Paused frame-by-frame stepping (ArrowLeft / ArrowRight) in Simulator & Video
  if (!isLive && isRunning && isPaused && (code === 'ArrowLeft' || code === 'ArrowRight')) {
    e.preventDefault();
    stepFrame(code === 'ArrowLeft' ? -1 : 1);
    return;
  }

  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || e.repeat) return;

  if (code === 'KeyR') {
    e.preventDefault();
    restartRace();
  } else if (code === 'KeyP') {
    e.preventDefault();
    takeSnapshot();
  } else if (code === 'KeyM' && !activeMode.startsWith('video:') && activeCategory !== 'video') {
    e.preventDefault();
    toggleMute();
  } else if (code === 'KeyO') {
    e.preventDefault();
    toggleOverlay();
  } else if (code === 'Enter' && !isRunning && !countdownActive) {
    e.preventDefault();
    startRace();
  } else if ((code === 'Equal' || code === 'NumpadAdd') && isLive) {
    e.preventDefault();
    const step = activeMode === 'live:manual' ? 10 : (e.shiftKey ? 5 : 1);
    adjustSpeedCap(step);
  } else if ((code === 'Minus' || code === 'NumpadSubtract') && isLive) {
    e.preventDefault();
    const step = activeMode === 'live:manual' ? -10 : (e.shiftKey ? -5 : -1);
    adjustSpeedCap(step);
  } else if (activeMode === 'live:manual' && /^Digit[0-9]$/.test(code)) {
    e.preventDefault();
    const d = parseInt(code.slice(5), 10);
    const preset = d === 0 ? 100 : d * 10;
    adjustSpeedCap(preset - currentManualSpeed);
  } else if (!isLive && activeCategory === 'sim' && (code === 'Digit1' || code === 'Digit2' || code === 'Digit3')) {
    e.preventDefault();
    const map = {
      Digit1: 'simulator:pink_realistic',
      Digit2: 'simulator:white_realistic',
      Digit3: 'simulator:dark_realistic'
    };
    setModeDirect(map[code], isRunning);
  } else if (activeMode.startsWith('simulator') && activeCategory === 'sim' && code === 'KeyD') {
    e.preventDefault();
    toggleSimDirection();
  } else if (!isLive && code === 'KeyX') {
    e.preventDefault();
    toggleSimSpeed();
  }
});

window.addEventListener('keyup', (e) => {
  const mk = mapKeyEvent(e);
  if (mk && heldKeys.has(mk)) {
    heldKeys.delete(mk);
    updatePadHighlights();
    sendManualHeartbeat(true);
  }
});

window.addEventListener('blur', () => {
  if (heldKeys.size > 0) {
    heldKeys.clear();
    updatePadHighlights();
    sendManualHeartbeat(true);
  }
});

function bindWasdPad() {
  document.querySelectorAll('.wasd-key').forEach(btn => {
    const k = btn.dataset.key;
    btn.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      heldKeys.add(k);
      updatePadHighlights();
      sendManualHeartbeat(true);
    });
    const release = () => {
      if (!heldKeys.has(k)) return;
      heldKeys.delete(k);
      updatePadHighlights();
      sendManualHeartbeat(true);
    };
    btn.addEventListener('pointerup', release);
    btn.addEventListener('pointerleave', release);
    btn.addEventListener('pointercancel', release);
  });
}

/* =====================================================================
   DOM SYNC & /api/status POLLING (250 ms)
   ===================================================================== */
function syncModes(currentMode, availableVideos = [], calInfo = null) {
  const isLive = currentMode.startsWith('live:');
  const isVid = currentMode.startsWith('video:');
  const isSim = currentMode.startsWith('simulator');
  if (videoBrowsePending && !isVid) {
    activeCategory = 'video';
  } else if (isLive) {
    activeCategory = 'drive';
  } else if (isVid) {
    activeCategory = 'video';
    videoBrowsePending = false;
  } else if (isSim) {
    activeCategory = 'sim';
  }

  document.getElementById('modeLiveBtn').classList.toggle('active', activeCategory === 'drive');
  document.getElementById('modeSimBtn').classList.toggle('active', activeCategory === 'sim');
  document.getElementById('modeVideoBtn').classList.toggle('active', activeCategory === 'video');

  document.getElementById('panelLive').classList.toggle('hidden', activeCategory !== 'drive');
  document.getElementById('panelSim').classList.toggle('hidden', activeCategory !== 'sim');
  document.getElementById('panelVideo').classList.toggle('hidden', activeCategory !== 'video');

  document.getElementById('simVidActions').classList.toggle('hidden', activeCategory === 'drive');
  document.getElementById('liveActions').classList.toggle('hidden', activeCategory !== 'drive');
  const td = document.getElementById('tuningDrawer');
  if (td) td.classList.toggle('hidden', activeCategory !== 'drive');

  // Live sub-bar highlights + calibration pill
  document.getElementById('subAutoBtn').classList.toggle('active', currentMode === 'live:auto');
  document.getElementById('subManualBtn').classList.toggle('active', currentMode === 'live:manual');
  if (calInfo) {
    document.getElementById('calPill').textContent =
      `${calInfo.profile_name} | trim ${calInfo.steering_trim_raw >= 0 ? '+' : ''}${calInfo.steering_trim_raw} | floor ${calInfo.live_corner_floor}%`;
  }

  // Simulator & Video speed/dir highlights (1-3, D, X)
  document.getElementById('trkPink').classList.toggle('active', currentMode === 'simulator' || currentMode === 'simulator:pink_realistic');
  document.getElementById('trkWhite').classList.toggle('active', currentMode === 'simulator:white_realistic');
  document.getElementById('trkDark').classList.toggle('active', currentMode === 'simulator:dark_realistic');
  document.getElementById('simDirVal').textContent = simDirection.toUpperCase();
  document.getElementById('simSpdVal').textContent = simSpeedMult + 'x';
  const vidSpd = document.getElementById('vidSpdVal');
  if (vidSpd) vidSpd.textContent = simSpeedMult + 'x';

  // Video dropdown sync (session-only temporary uploads)
  const sel = document.getElementById('videoSelect');
  const existing = Array.from(sel.options).filter(o => o.value).map(o => o.value);
  if (JSON.stringify(availableVideos) !== JSON.stringify(existing) || sel.options.length === 0) {
    sel.innerHTML = '';
    if (availableVideos.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'Upload an MP4 to begin';
      opt.disabled = true;
      opt.selected = true;
      sel.appendChild(opt);
    } else {
      availableVideos.forEach(v => {
        const opt = document.createElement('option');
        opt.value = v;
        opt.textContent = v;
        sel.appendChild(opt);
      });
    }
  }
  if (isVid) {
    const curName = currentMode.slice(6);
    if (availableVideos.includes(curName)) sel.value = curName;
  }

  updateViewportPill(currentMode);
  updateHotkeyLegend(currentMode);
}

async function refreshStatus() {
  if (window.activeTab && window.activeTab !== 'live') return;
  if (statusInFlight) return;
  statusInFlight = true;
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    activeMode = data.mode;
    isRunning = !!data.running;
    isPaused = !!data.paused;
    ensureManualWs();

    const wheelVal = Number(data.wheel ?? 50);
    const algoSpd = Number(data.algo_speed ?? data.speed ?? 0);
    const motorSpd = Number(data.speed ?? 0);
    const elapsed = Number(data.elapsed_s ?? 0);
    const isLive = data.mode.startsWith('live:');

    // Standby overlay, Snapshot button & on-screen REC badge visibility
    const standby = document.getElementById('standbyOverlay');
    if (standby) standby.classList.toggle('hidden', isRunning || countdownActive);
    const snapBtn = document.getElementById('btnSnap');
    if (snapBtn) snapBtn.classList.toggle('hidden', !isRunning);
    const recBadge = document.getElementById('recBadge');
    if (recBadge) {
      recBadge.classList.toggle('active', isRunning && !!data.record_live);
    }

    // Steering Wheel SVG (-90 deg full left .. +90 deg full right)
    const wheelDeg = ((wheelVal - 50.0) / 50.0) * 90.0;
    const wheelSvg = document.getElementById('gtWheelSvg');
    if (wheelSvg) wheelSvg.style.transform = `rotate(${wheelDeg.toFixed(1)}deg)`;
    document.getElementById('vWheel').textContent = Math.round(wheelVal) + '%';

    // 240° GT Speedometer SVG
    updateSpeedGauge(algoSpd, motorSpd, data.mode, isRunning);

    // LAPS / OFF-TRACK / TIME
    const offVal = data.off_track ?? 0;
    const lapCount = data.lap_count ?? data.laps ?? 0;
    document.getElementById('vLaps').textContent = lapCount;
    const lapMetaEl = document.getElementById('vLapMeta');
    if (lapMetaEl) {
      if (!data.mode.startsWith('simulator')) {
        if (typeof data.last_lap_s === 'number' && typeof data.best_lap_s === 'number') {
          lapMetaEl.textContent = `${data.last_lap_s.toFixed(1)}s · ★${data.best_lap_s.toFixed(1)}s`;
        } else if (isRunning && typeof data.current_lap_s === 'number' && data.current_lap_s > 0) {
          lapMetaEl.textContent = `${data.current_lap_s.toFixed(1)}s`;
        } else {
          lapMetaEl.textContent = '';
        }
      } else {
        lapMetaEl.textContent = '';
      }
    }
    const offEl = document.getElementById('vOffTrack');
    offEl.textContent = offVal;
    offEl.style.color = offVal > 0 ? 'var(--red)' : 'var(--green)';
    document.getElementById('vTime').textContent = elapsed.toFixed(1) + 's';

    // 60s race progress bar
    const pct60 = Math.max(0, Math.min(100, (elapsed / 60.0) * 100.0));
    const barFill = document.getElementById('raceBarFill');
    const barLbl = document.getElementById('raceBarText');
    barFill.style.width = pct60.toFixed(1) + '%';
    barLbl.textContent = `${elapsed.toFixed(1)}s / 60s`;
    const hit60 = elapsed >= 60.0;
    barFill.classList.toggle('done', hit60);
    barLbl.classList.toggle('done', hit60);
    if (isRunning && hit60 && !finishChimePlayed) {
      finishChimePlayed = true;
      playFinishChime();
      showToast('60 SECONDS COMPLETE! (Continuing...)');
    }
    if (!isRunning && elapsed < 1.0) {
      finishChimePlayed = false;
    }

    // Header Status & FPS badges + Tuning drawer timing pill
    const badge = document.getElementById('statusBadge');
    const fpsBadge = document.getElementById('fpsBadge');
    const diagTiming = document.getElementById('diagTiming');
    if (countdownActive) {
      badge.textContent = 'GET READY...';
      badge.className = 'status-pill paused';
      fpsBadge.className = 'fps-badge tabular';
      if (diagTiming) diagTiming.textContent = 'COUNTDOWN';
    } else if (isRunning && isPaused) {
      badge.textContent = 'PAUSED';
      badge.className = 'status-pill paused';
      fpsBadge.className = 'fps-badge tabular';
      if (diagTiming) diagTiming.textContent = 'PAUSED';
    } else if (isRunning) {
      const ctrlFps = (typeof data.ctrl_fps === 'number') ? data.ctrl_fps : Number(data.fps || 0);
      const camFps = (typeof data.stream_fps === 'number') ? data.stream_fps : Number(data.fps || 0);
      const extra = data.rtsp_status ? (' | ' + data.rtsp_status) : '';
      badge.textContent = 'LIVE ' + ctrlFps.toFixed(0) + ' Hz' + extra;
      badge.className = 'status-pill running';
      const dtMs = Math.round(data.dt_ms || 0);
      const lowFps = (data.frame > 10) && ((ctrlFps < 18) || (dtMs > 60));
      const timingTxt = (lowFps ? '⚠ ' : '') + 'Ctrl ' + ctrlFps.toFixed(1) + ' Hz | Cam ' + camFps.toFixed(1) + ' | ' + dtMs + 'ms';
      fpsBadge.textContent = timingTxt;
      fpsBadge.className = 'fps-badge tabular visible ' + (lowFps ? 'warn' : 'live');
      fpsBadge.title = data.rtsp_last_error
        ? ('RTSP (' + (data.rtsp_transport || 'udp') + '): ' + data.rtsp_last_error)
        : '';
      if (diagTiming) diagTiming.textContent = timingTxt;
    } else {
      badge.textContent = 'STANDBY';
      badge.className = 'status-pill';
      fpsBadge.className = 'fps-badge tabular';
      if (diagTiming) diagTiming.textContent = 'STANDBY';
    }

    // Action buttons
    updatePrimaryButton();
    const pauseBtn = document.getElementById('btnPause');
    pauseBtn.disabled = !isRunning || isLive;
    pauseBtn.classList.toggle('paused-active', isRunning && isPaused);
    document.getElementById('pauseIcon').textContent = isPaused ? '▶' : '⏸';
    document.getElementById('pauseText').textContent = isPaused ? 'Resume' : 'Pause';
    const canStep = isRunning && isPaused && !isLive;
    const stepBackBtn = document.getElementById('btnStepBack');
    const stepFwdBtn = document.getElementById('btnStepFwd');
    if (stepBackBtn) stepBackBtn.disabled = !canStep;
    if (stepFwdBtn) stepFwdBtn.disabled = !canStep;

    // Live options & manual pad
    document.getElementById('manualPad').classList.toggle('hidden', data.mode !== 'live:manual');
    currentShowOverlay = !!data.show_overlay;
    currentRecordLive = !!data.record_live;
    document.getElementById('chkOverlay').classList.toggle('active', currentShowOverlay);
    const recBtn = document.getElementById('chkRecord');
    recBtn.classList.toggle('active', currentRecordLive);
    recBtn.disabled = isRunning;

    const slider = document.getElementById('speedCapSlider');
    const flrSlider = document.getElementById('cornerFloorSlider');
    const flrBlock = document.getElementById('floorSliderBlock');
    if (typeof data.speed_cap === 'number') currentSpeedCap = data.speed_cap;
    if (typeof data.corner_floor === 'number') currentCornerFloor = data.corner_floor;
    if (typeof data.manual_speed === 'number') currentManualSpeed = data.manual_speed;

    if (flrBlock) flrBlock.classList.toggle('hidden', data.mode === 'live:manual');
    if (flrSlider && document.activeElement !== flrSlider) {
      flrSlider.value = currentCornerFloor.toFixed(1);
      document.getElementById('cornerFloorVal').textContent =
        (typeof data.corner_floor_raw_hex === 'string')
          ? (currentCornerFloor.toFixed(1) + '% (' + data.corner_floor_raw_hex + ')')
          : formatFloorLabel(currentCornerFloor);
    }
    if (slider && document.activeElement !== slider) {
      if (data.mode === 'live:manual') {
        document.getElementById('speedCapLabel').textContent = 'Speed';
        slider.min = '10';
        slider.max = '100';
        slider.value = Math.round(currentManualSpeed);
        document.getElementById('speedCapVal').textContent = Math.round(currentManualSpeed) + '%';
      } else {
        document.getElementById('speedCapLabel').textContent = 'Cap';
        slider.min = '5';
        slider.max = '40';
        slider.value = Math.round(currentSpeedCap);
        document.getElementById('speedCapVal').textContent = Math.round(currentSpeedCap) + '%';
      }
    }

    if (typeof data.sim_direction === 'string') simDirection = data.sim_direction;
    if (typeof data.sim_speed_mult === 'number') simSpeedMult = data.sim_speed_mult;
    syncModes(data.mode, data.available_videos || [], data.calibration || null);
    // [V2 HOOK] Sync FPV Simulator scenario dropdown & ground-truth pill
    if (typeof window._v2SyncFpvScenario === 'function') window._v2SyncFpvScenario(data);

    // Export footer & popover artifacts state
    const art = data.artifacts || {};
    const anyArt = !!(art['telemetry.csv'] || art['overlay.mp4'] || art['raw.mp4'] || art['snapshot.jpg']);
    const canZip = anyArt && !isRunning;
    const canCaret = isRunning ? !!art['snapshot.jpg'] : anyArt;
    const zipBtn = document.getElementById('btnExportZip');
    zipBtn.disabled = !canZip;
    zipBtn.classList.toggle('ready', canZip);
    document.getElementById('exportTag').textContent = canZip ? 'READY' : 'ZIP';
    const caretBtn = document.querySelector('.btn-export-caret');
    if (caretBtn) caretBtn.disabled = !canCaret;
    if (!canCaret) {
      const pop = document.getElementById('exportPopover');
      if (pop) pop.classList.remove('open');
    }
    document.getElementById('dlCsv').disabled = !art['telemetry.csv'];
    document.getElementById('dlOverlay').disabled = !art['overlay.mp4'];
    document.getElementById('dlRaw').disabled = !art['raw.mp4'];
    document.getElementById('dlSnap').disabled = !art['snapshot.jpg'];
  } catch (e) {} finally {
    statusInFlight = false;
  }
}

/* =====================================================================
   BOOT
   ===================================================================== */
document.addEventListener('DOMContentLoaded', () => {
  initSpeedGauge();
  bindWasdPad();
  syncCountdownToggles();
  setInterval(refreshStatus, 250);
  setInterval(sendManualHeartbeat, 120);
  refreshStatus();
});
