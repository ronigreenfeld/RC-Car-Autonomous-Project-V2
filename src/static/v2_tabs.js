/* V2 Extension Tabs: Overhead Smart Referee & Overhead Autonomous Drive */

    let refTool = 'none';
    let refPickedPts = [];
    let refPickedGates = [];
    let refStatusInFlight = false;
    let refBrushDown = false;
    let refLastBrushTs = 0;
    let refIsRunning = false;
    let refDiscoveredCams = null;
    let refSeekDragging = false;
    let refLastExportId = null;
    let refSourceKind = 'synthetic';
    let refRaceState = 'IDLE';
    let refAutoBusy = { corners: false, mask: false };
    let refAutoWarnTimer = { corners: null, mask: null };

    function v2ToggleHelpModal(open) {
      const m = document.getElementById('v2HelpModal');
      if (!m) return;
      const show = (open === undefined) ? m.classList.contains('hidden') : !!open;
      m.classList.toggle('hidden', !show);
    }

    function _v2Toast(msg) {
      if (typeof showToast === 'function') {
        showToast(msg);
      }
    }

    function _v2FormatGtPill(pillEl, scenarioId, m) {
      if (!pillEl) return;
      const sid = String(scenarioId || 'clean');
      if (sid === 'clean' || !m) {
        pillEl.textContent = 'Clean';
        pillEl.className = 'v2-gt-pill tabular';
        return;
      }
      const hits = Number(m.collision_count || 0);
      if (hits > 0) {
        pillEl.textContent = `${hits} Hit${hits > 1 ? 's' : ''}`;
        pillEl.className = 'v2-gt-pill tabular warn';
        return;
      }
      if (sid === 'parking_bay') {
        if (m.in_parking_bay) {
          const err = m.parking_heading_err_deg != null ? `${Number(m.parking_heading_err_deg).toFixed(0)}°` : 'OK';
          pillEl.textContent = `IN BAY ${err}`;
          pillEl.className = 'v2-gt-pill tabular ok';
        } else {
          pillEl.textContent = 'Bay: Out';
          pillEl.className = 'v2-gt-pill tabular active';
        }
        return;
      }
      if (m.nearest_pedestrian_dist_px != null) {
        pillEl.textContent = `0H · Ped ${Math.round(Number(m.nearest_pedestrian_dist_px))}px`;
      } else if (m.lead_vehicle_gap_px != null) {
        pillEl.textContent = `0H · Gap ${Math.round(Number(m.lead_vehicle_gap_px))}px`;
      } else if (m.nearest_obstacle_dist_px != null) {
        pillEl.textContent = `0H · Obs ${Math.round(Number(m.nearest_obstacle_dist_px))}px`;
      } else {
        pillEl.textContent = '0 Hits';
      }
      pillEl.className = 'v2-gt-pill tabular active';
    }

    async function v2SetFpvScenario(val) {
      try {
        const res = await fetch('/api/options', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ scenario: val }),
        });
        const data = await res.json();
        if (data && data.rejected) {
          _v2Toast(data.message || 'Stop simulator before changing scenario');
          const sel = document.getElementById('fpvScenarioSel');
          if (sel && data.scenario_id) sel.value = data.scenario_id;
          return;
        }
        if (typeof refreshStatus === 'function') refreshStatus();
      } catch (e) {}
    }

    function _v2FormatAebPill(pillEl, enabled, aebState) {
      if (!pillEl) return;
      if (!enabled) {
        pillEl.textContent = 'AEB: OFF';
        pillEl.className = 'v2-gt-pill tabular';
        return;
      }
      const st = String(aebState || 'CLEAR').toUpperCase();
      if (st === 'YIELD_STOP') {
        pillEl.textContent = 'AEB: YIELD';
        pillEl.className = 'v2-gt-pill tabular warn';
      } else if (st === 'SLOWING') {
        pillEl.textContent = 'AEB: SLOW';
        pillEl.className = 'v2-gt-pill tabular active';
      } else if (st === 'BYPASSED_R') {
        pillEl.textContent = 'AEB: BYPASSED (R)';
        pillEl.className = 'v2-gt-pill tabular';
      } else {
        pillEl.textContent = 'AEB: CLEAR';
        pillEl.className = 'v2-gt-pill tabular ok';
      }
    }

    let _fpvAebEnabled = true;
    async function v2ToggleFpvAeb() {
      _fpvAebEnabled = !_fpvAebEnabled;
      const btn = document.getElementById('chkFpvAeb');
      if (btn) btn.classList.toggle('active', _fpvAebEnabled);
      try {
        await fetch('/api/options', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ aeb_enabled: _fpvAebEnabled }),
        });
        if (typeof refreshStatus === 'function') refreshStatus();
      } catch (e) {}
    }

    function _v2FormatOvtPill(pillEl, enabled, ovtState, ovtSide) {
      if (!pillEl) return;
      if (!enabled) {
        pillEl.textContent = 'OVT: OFF';
        pillEl.className = 'v2-gt-pill tabular';
        return;
      }
      const st = String(ovtState || 'LANE_KEEP').toUpperCase();
      if (st === 'BYPASSED_R') {
        pillEl.textContent = 'OVT: BYPASSED (R)';
        pillEl.className = 'v2-gt-pill tabular';
      } else if (st === 'BLOCKED') {
        pillEl.textContent = 'OVT: BLOCKED';
        pillEl.className = 'v2-gt-pill tabular warn';
      } else if (st === 'SHIFT_OUT' || st === 'PASS_HOLD') {
        const sLbl = String(ovtSide || 'left').toUpperCase() === 'RIGHT' ? 'RIGHT' : 'LEFT';
        pillEl.textContent = `OVT: ${sLbl}`;
        pillEl.className = 'v2-gt-pill tabular active';
      } else if (st === 'RETURN_CENTER') {
        pillEl.textContent = 'OVT: RETURN';
        pillEl.className = 'v2-gt-pill tabular active';
      } else {
        pillEl.textContent = 'OVT: CLEAR';
        pillEl.className = 'v2-gt-pill tabular ok';
      }
    }

    let _fpvOvtEnabled = true;
    async function v2ToggleFpvOvt() {
      _fpvOvtEnabled = !_fpvOvtEnabled;
      const btn = document.getElementById('chkFpvOvt');
      if (btn) btn.classList.toggle('active', _fpvOvtEnabled);
      try {
        await fetch('/api/options', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ overtake_enabled: _fpvOvtEnabled }),
        });
        if (typeof refreshStatus === 'function') refreshStatus();
      } catch (e) {}
    }

    function _v2FormatAccPill(pillEl, enabled, accState) {
      if (!pillEl) return;
      if (!enabled) {
        pillEl.textContent = 'ACC: OFF';
        pillEl.className = 'v2-gt-pill tabular';
        return;
      }
      const st = String(accState || 'CRUISE').toUpperCase();
      if (st === 'BYPASSED_R') {
        pillEl.textContent = 'ACC: BYPASSED (R)';
        pillEl.className = 'v2-gt-pill tabular';
      } else if (st === 'STOP_AND_GO') {
        pillEl.textContent = 'ACC: STOP';
        pillEl.className = 'v2-gt-pill tabular warn';
      } else if (st === 'FOLLOW') {
        pillEl.textContent = 'ACC: FOLLOW';
        pillEl.className = 'v2-gt-pill tabular active';
      } else {
        pillEl.textContent = 'ACC: CRUISE';
        pillEl.className = 'v2-gt-pill tabular ok';
      }
    }

    let _fpvAccEnabled = true;
    async function v2ToggleFpvAcc() {
      _fpvAccEnabled = !_fpvAccEnabled;
      const btn = document.getElementById('chkFpvAcc');
      if (btn) btn.classList.toggle('active', _fpvAccEnabled);
      try {
        await fetch('/api/options', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ acc_enabled: _fpvAccEnabled }),
        });
        if (typeof refreshStatus === 'function') refreshStatus();
      } catch (e) {}
    }

    window._v2SyncFpvScenario = function (data) {
      const sel = document.getElementById('fpvScenarioSel');
      const pill = document.getElementById('fpvScenarioGtPill');
      if (sel) {
        if (data.scenario_id && document.activeElement !== sel) {
          sel.value = data.scenario_id;
        }
        sel.disabled = !!data.running;
      }
      _v2FormatGtPill(pill, data.scenario_id, data.scenario_metrics);
      if (typeof data.aeb_enabled === 'boolean') {
        _fpvAebEnabled = data.aeb_enabled;
        const aebBtn = document.getElementById('chkFpvAeb');
        if (aebBtn) aebBtn.classList.toggle('active', _fpvAebEnabled);
      }
      _v2FormatAebPill(document.getElementById('fpvAebPill'), _fpvAebEnabled, data.aeb_state);
      if (typeof data.overtake_enabled === 'boolean') {
        _fpvOvtEnabled = data.overtake_enabled;
        const ovtBtn = document.getElementById('chkFpvOvt');
        if (ovtBtn) ovtBtn.classList.toggle('active', _fpvOvtEnabled);
      }
      _v2FormatOvtPill(document.getElementById('fpvOvtPill'), _fpvOvtEnabled, data.overtake_state, data.overtake_side);
      if (typeof data.acc_enabled === 'boolean') {
        _fpvAccEnabled = data.acc_enabled;
        const accBtn = document.getElementById('chkFpvAcc');
        if (accBtn) accBtn.classList.toggle('active', _fpvAccEnabled);
      }
      _v2FormatAccPill(document.getElementById('fpvAccPill'), _fpvAccEnabled, data.acc_state);
    };

    function _setCalFeedback(text, level = '') {
      const el = document.getElementById('refCalFeedback');
      if (!el) return;
      el.textContent = text;
      el.className = 'v2-status-line' + (level ? ' ' + level : '');
    }

    async function refDownloadExport() {
      if (!refLastExportId) return;
      const safeId = String(refLastExportId).split(/[\\/]/).pop();
      const btn = document.getElementById('btnRefDownloadZip');
      const btnSticky = document.getElementById('btnRefDownloadZipSticky');
      const msgEl = document.getElementById('refStatusMsg');
      if (btn) btn.disabled = true;
      if (btnSticky) btnSticky.disabled = true;
      try {
        const res = await fetch(`/api/referee/exports/${encodeURIComponent(safeId)}/download`);
        if (!res.ok) {
          let detail = `HTTP ${res.status}`;
          try {
            const j = await res.json();
            if (j && j.detail) detail += `: ${j.detail}`;
          } catch (_) {}
          if (msgEl) msgEl.textContent = `Download ZIP failed (${detail})`;
          _v2Toast(`Download ZIP failed (${detail})`);
          return;
        }
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${safeId}.zip`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1500);
        if (msgEl) msgEl.textContent = `Downloaded ${safeId}.zip`;
        _v2Toast(`Downloaded ${safeId}.zip`);
      } catch (e) {
        if (msgEl) msgEl.textContent = `Download ZIP failed: ${e}`;
        _v2Toast(`Download ZIP failed: ${e}`);
      } finally {
        if (btn) btn.disabled = !refLastExportId;
        if (btnSticky) btnSticky.disabled = !refLastExportId;
      }
    }

    async function refRunAuto(kind) {
      if (refAutoBusy[kind]) return;
      // Clear any active manual tool highlight immediately
      if (refTool !== 'none') setRefTool('none');
      const isCorners = kind === 'corners';
      const btn = document.getElementById(isCorners ? 'btnAutoCorners' : 'btnAutoMask');
      const origLabel = isCorners ? 'Auto 4C' : 'Auto Mask';
      refAutoBusy[kind] = true;
      if (refAutoWarnTimer[kind]) {
        clearTimeout(refAutoWarnTimer[kind]);
        refAutoWarnTimer[kind] = null;
      }
      if (btn) {
        btn.classList.remove('mode-warn', 'mode-applied');
        btn.classList.add('mode-running');
        btn.textContent = isCorners ? 'Auto 4C...' : 'Auto Mask...';
      }
      _setCalFeedback(isCorners ? 'Running Auto 4C (ArUco 0-3)...' : 'Running Auto Track Mask...', 'info');

      try {
        await refPost(isCorners ? '/api/referee/auto_corners' : '/api/referee/auto_mask', {});
        // Give worker one loop tick (~350ms) to process and push updated status
        await new Promise(r => setTimeout(r, 380));
        const res = await fetch('/api/referee/status');
        const st = await res.json();
        const ok = isCorners ? (st.corners_mode === 'auto') : (st.mask_mode === 'auto');
        if (btn) {
          btn.classList.remove('mode-running');
          btn.textContent = origLabel;
          if (ok) {
            btn.classList.add('mode-applied');
          } else {
            btn.classList.add('mode-warn');
            refAutoWarnTimer[kind] = setTimeout(() => {
              btn.classList.remove('mode-warn');
            }, 3500);
          }
        }
        if (ok) {
          _setCalFeedback(
            st.last_message || (isCorners ? 'Auto 4C active (ArUco 0-3)' : 'Auto Mask active'),
            'ok'
          );
        } else {
          _setCalFeedback(
            st.last_message || (isCorners ? 'Auto 4C failed — use manual 2. 4C' : 'Auto Mask failed — use manual 3. Wand'),
            'warn'
          );
        }
      } catch (e) {
        if (btn) {
          btn.classList.remove('mode-running');
          btn.textContent = origLabel;
        }
        _setCalFeedback(`${origLabel} request failed`, 'warn');
      } finally {
        refAutoBusy[kind] = false;
        setTimeout(refreshRefereeStatus, 100);
      }
    }

    function _setRefStreamVisible(live) {
      const img = document.getElementById('refVideo');
      const ov = document.getElementById('refOfflineOverlay');
      if (img) {
        img.classList.toggle('live', !!live);
        if (live) {
          if (window.activeTab === 'referee' && !img.src.includes('/referee/video_feed')) {
            img.src = '/referee/video_feed?t=' + Date.now();
          }
        } else {
          img.removeAttribute('src');
        }
      }
      if (ov) ov.classList.toggle('hidden', !!live);
    }

    async function loadRefereeCameras() {
      if (refDiscoveredCams !== null) return;
      try {
        const res = await fetch('/api/referee/cameras');
        const data = await res.json();
        refDiscoveredCams = data.cameras || [];
      } catch (e) {
        refDiscoveredCams = [
          { index: 0, name: 'USB Webcam 0' },
          { index: 1, name: 'USB Webcam 1' },
        ];
      }
    }

    function refClearStep() {
      const step = document.getElementById('refClearStepSel').value;
      if (step) refPost('/api/referee/clear_step', { step });
    }


    function _detachMjpeg(img) {
      if (!img) return;
      if (img.getAttribute('src')) {
        img.src = '';
        img.removeAttribute('src');
      }
    }

    window.activeTab = 'live';

function _v2UpdateHeader(modeText, isRev, fpsText, fpsLive, statusText, statusCls) {
  const pill = document.querySelector('.header-mode-pill');
  const vpEl = document.getElementById('vpModeText');
  const fpsEl = document.getElementById('fpsBadge');
  const stEl = document.getElementById('statusBadge');
  if (vpEl && modeText) vpEl.textContent = modeText;
  if (pill) pill.classList.toggle('rev-mode', !!isRev);
  if (fpsEl) {
    if (fpsText) {
      fpsEl.textContent = fpsText;
      fpsEl.classList.add('visible');
      fpsEl.classList.toggle('live', !!fpsLive);
    } else {
      fpsEl.classList.remove('visible', 'live');
    }
  }
  if (stEl && statusText) {
    stEl.textContent = statusText;
    stEl.className = 'status-pill' + (statusCls ? (' ' + statusCls) : '');
  }
}

function _odArcPath(cx, cy, r, startDeg, endDeg) {
  const toRad = (d) => (d * Math.PI) / 180.0;
  const x1 = cx + r * Math.cos(toRad(startDeg));
  const y1 = cy + r * Math.sin(toRad(startDeg));
  const x2 = cx + r * Math.cos(toRad(endDeg));
  const y2 = cy + r * Math.sin(toRad(endDeg));
  const large = Math.abs(endDeg - startDeg) > 180 ? 1 : 0;
  return `M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${r} ${r} 0 ${large} 1 ${x2.toFixed(2)} ${y2.toFixed(2)}`;
}

function _odInitSpeedGauge() {
  const base = document.getElementById('odSpdBaseArc');
  const red = document.getElementById('odSpdRedlineArc');
  const ticks = document.getElementById('odSpdTicks');
  if (base) base.setAttribute('d', _odArcPath(100, 92, 62, 150, 390));
  if (red) red.setAttribute('d', _odArcPath(100, 92, 62, 342, 390));
  if (ticks && !ticks.dataset.built) {
    ticks.dataset.built = '1';
    let html = '';
    for (let i = 0; i <= 20; i++) {
      const deg = 150 + (i / 20) * 240;
      const rad = (deg * Math.PI) / 180;
      const major = i % 4 === 0;
      const r1 = major ? 50 : 53;
      const r2 = 57;
      const x1 = (100 + r1 * Math.cos(rad)).toFixed(1);
      const y1 = (92 + r1 * Math.sin(rad)).toFixed(1);
      const x2 = (100 + r2 * Math.cos(rad)).toFixed(1);
      const y2 = (92 + r2 * Math.sin(rad)).toFixed(1);
      const col = i >= 16 ? 'rgba(255,42,75,0.75)' : (major ? 'rgba(238,242,247,0.55)' : 'rgba(140,155,176,0.28)');
      html += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${col}" stroke-width="${major ? 1.8 : 1}" />`;
    }
    ticks.innerHTML = html;
  }
}
document.addEventListener('DOMContentLoaded', _odInitSpeedGauge);
setTimeout(_odInitSpeedGauge, 120);

function showTab(name, btn) {
  window.activeTab = name;
  const liveMain = document.getElementById('tab-live');
  const refSec = document.getElementById('tab-referee');
  const odSec = document.getElementById('tab-overhead-drive');
  if (liveMain) liveMain.classList.toggle('hidden', name !== 'live');
  if (refSec) refSec.classList.toggle('hidden', name !== 'referee');
  if (odSec) odSec.classList.toggle('hidden', name !== 'overhead-drive');
  document.querySelectorAll('.v2-tab-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');

  // Detach inactive MJPEG streams so Chrome never hits its 6-connection HTTP/1.1 limit
  const mainImg = document.getElementById('videoFeed');
  const refImg = document.getElementById('refVideo');
  const odImg = document.getElementById('odVideo');
  const pipImg = document.getElementById('odFpvPipImg');

  if (name === 'live') {
    if (mainImg && !String(mainImg.getAttribute('src') || '').includes('/video_feed')) {
      mainImg.src = '/video_feed?t=' + Date.now();
    }
    _detachMjpeg(refImg);
    _detachMjpeg(odImg);
    _detachMjpeg(pipImg);
    if (typeof updateViewportPill === 'function' && typeof activeMode !== 'undefined') {
      updateViewportPill(activeMode);
    }
    if (typeof refreshStatus === 'function') refreshStatus();
  } else {
    _detachMjpeg(mainImg);
    if (name === 'referee') {
      _detachMjpeg(odImg);
      _detachMjpeg(pipImg);
      _v2UpdateHeader('REFEREE · MONITOR', false, '', false, 'STANDBY', '');
      loadRefereeCameras();
      refreshRefereeStatus();
    } else if (name === 'overhead-drive') {
      _detachMjpeg(refImg);
      _odInitSpeedGauge();
      _v2UpdateHeader(`${odMode.toUpperCase()} · ${odGear}`, odGear === 'R', '', false, odFsmState || 'IDLE', '');
      if (odIsRunning) {
        _setOdStreamVisible(true);
      } else {
        _odResetStandbyUi();
      }
      odSyncModeUi(odMode);
      refreshOverheadDriveStatus();
    }
  }
}

function showRefSubtab(name, btn) {
      document.querySelectorAll('.ref-subpanel').forEach(p => p.classList.remove('active'));
      const parent = btn ? btn.parentElement : null;
      if (parent) parent.querySelectorAll('.seg-btn').forEach(b => b.classList.remove('active'));
      const subEl = document.getElementById('ref-sub-' + name);
      if (subEl) subEl.classList.add('active');
      if (btn) btn.classList.add('active');
    }

    async function refPost(url, body) {
      try {
        const res = await fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body || {})
        });
        const data = await res.json();
        setTimeout(refreshRefereeStatus, 120);
        return data;
      } catch (e) {
        return { ok: false };
      }
    }

    function refSelectSourceKind(kind) {
      refSourceKind = kind;
      const bUsb = document.getElementById('refSrcBtnUsb');
      const bSim = document.getElementById('refSrcBtnSim');
      const bVid = document.getElementById('refSrcBtnVid');
      if (bUsb) bUsb.classList.toggle('active', kind === 'usb');
      if (bSim) bSim.classList.toggle('active', kind === 'synthetic');
      if (bVid) bVid.classList.toggle('active', kind === 'video');

      const usbRow = document.getElementById('refUsbCamRow');
      const vidRow = document.getElementById('refVidUploadRow');
      const connRow = document.getElementById('refConnectRow');
      if (usbRow) usbRow.style.display = kind === 'usb' ? 'block' : 'none';
      if (vidRow) vidRow.style.display = kind === 'video' ? 'flex' : 'none';
      if (connRow) connRow.style.display = (kind === 'video' && !refIsRunning) ? 'none' : 'flex';

      const srcSel = document.getElementById('refSource');
      if (srcSel) {
        if (kind === 'synthetic') {
          srcSel.value = 'synthetic';
        } else if (kind === 'usb') {
          if (!String(srcSel.value || '').startsWith('usb:')) {
            const usbOpt = Array.from(srcSel.options).find(o => o.value.startsWith('usb:'));
            if (usbOpt) srcSel.value = usbOpt.value;
          }
        } else if (kind === 'video') {
          const vidOpt = Array.from(srcSel.options).find(o => o.value.startsWith('upload:'));
          if (vidOpt) srcSel.value = vidOpt.value;
        }
      }
      if (refIsRunning && (kind === 'synthetic' || kind === 'usb')) {
        refStartWorker();
      }
    }

    function refToggleConnect() {
      if (refIsRunning) {
        refStopWorker();
      } else {
        refStartWorker();
      }
    }

    async function refToggleRace() {
      if (refRaceState === 'RACING') {
        await refPost('/api/referee/race/reset', {});
      } else {
        await refStartRace();
      }
    }

    function refOnSourceChange() {
      if (refIsRunning) {
        refStartWorker();
      }
    }

    async function refStartWorker() {
      const srcSel = document.getElementById('refSource');
      let src = srcSel ? srcSel.value : 'synthetic';
      if (refSourceKind === 'synthetic') {
        src = 'synthetic';
        if (srcSel) srcSel.value = 'synthetic';
      } else if (refSourceKind === 'usb' && !String(src).startsWith('usb:')) {
        const usbOpt = srcSel && Array.from(srcSel.options).find(o => o.value.startsWith('usb:'));
        src = usbOpt ? usbOpt.value : 'usb:0';
        if (srcSel && usbOpt) srcSel.value = src;
      }
      const perf = document.getElementById('refPerfMeta');
      if (perf) perf.textContent = 'CONNECTING...';
      await refPost('/api/referee/start', { source: src });
      await refApplyConfig();
      refIsRunning = true;
      _setRefStreamVisible(true);
    }

    function refStopWorker() {
      refIsRunning = false;
      _setRefStreamVisible(false);
      refPost('/api/referee/stop', {});
    }

    async function refStartRace() {
      if (!refIsRunning) {
        await refStartWorker();
      } else {
        await refApplyConfig();
      }
      await refPost('/api/referee/race/start', {});
    }

    async function refUploadVideo(input) {
      const file = input && input.files && input.files[0];
      if (!file) return;
      const msgEl = document.getElementById('refStatusMsg');
      if (msgEl) msgEl.textContent = `Uploading ${file.name}...`;
      const fd = new FormData();
      fd.append('file', file);
      try {
        const res = await fetch('/api/referee/upload_video', { method: 'POST', body: fd });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          if (msgEl) msgEl.textContent = `Upload failed: ${data.detail || 'error'}`;
          _v2Toast(`Upload failed: ${data.detail || 'error'}`);
        } else {
          refIsRunning = true;
          refSourceKind = 'video';
          _setRefStreamVisible(true);
          const srcSel = document.getElementById('refSource');
          if (srcSel) {
            srcSel.dataset.vids = '';
          }
          _v2Toast(`Loaded session video: ${file.name}`);
          setTimeout(refreshRefereeStatus, 180);
        }
      } catch (e) {
        if (msgEl) msgEl.textContent = 'Upload failed: network error';
      } finally {
        input.value = '';
      }
    }

    function refOnVideoSeekInput(val) {
      refSeekDragging = true;
      const lbl = document.getElementById('refVideoFrameLbl');
      const sl = document.getElementById('refVideoSeek');
      if (lbl && sl) lbl.textContent = `${val}/${sl.max}`;
    }

    function refOnVideoSeekCommit(val) {
      refSeekDragging = false;
      refPost('/api/referee/video_seek', { frame: Number(val) });
    }

    function setRefTool(tool) {
      refTool = (refTool === tool) ? 'none' : tool;
      refPickedPts = [];
      refPickedGates = [];
      ['toolCorners', 'toolWand', 'toolErase', 'toolPaint', 'toolFinish', 'toolSectors', 'toolSampleA', 'toolSampleB'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.classList.remove('active-tool');
      });
      const map = {
        corners: ['toolCorners', 'Click 4 mat corners on RAW view: TL → TR → BR → BL'],
        wand: ['toolWand', 'Click inside the road surface to build Track Mask'],
        erase: ['toolErase', 'Click & drag to ERASE unwanted areas from Track Mask (click button again when done)'],
        paint: ['toolPaint', 'Click & drag to ADD areas to Track Mask (click button again when done)'],
        finish: ['toolFinish', 'Click 2 points across the track to set Shared Finish Line (auto-places S1-S3)'],
        sectors: ['toolSectors', 'Click 2 points per sector gate (S1, S2, S3 = 6 clicks)'],
        sampleA: ['toolSampleA', 'Click directly on Car A roof sticker'],
        sampleB: ['toolSampleB', 'Click directly on Car B roof sticker'],
      };
      if (refTool !== 'none' && map[refTool]) {
        const el = document.getElementById(map[refTool][0]);
        if (el) el.classList.add('active-tool');
        document.getElementById('refToolHint').textContent = map[refTool][1];
        _setCalFeedback(map[refTool][1], 'info');
        if (refTool === 'corners') {
          const bAuto = document.getElementById('btnAutoCorners');
          if (bAuto) bAuto.classList.remove('mode-applied', 'mode-warn');
          refPost('/api/referee/view_mode', { view_mode: 'raw' });
        } else {
          if (refTool === 'wand' || refTool === 'erase' || refTool === 'paint') {
            const bMask = document.getElementById('btnAutoMask');
            if (bMask) bMask.classList.remove('mode-applied', 'mode-warn');
          }
          refPost('/api/referee/view_mode', { view_mode: 'topdown' });
        }
      } else {
        document.getElementById('refToolHint').textContent = refIsRunning
          ? 'READY — Calibrate or press START RACE'
          : 'Select a source and click Connect to begin';
        refPost('/api/referee/view_mode', { view_mode: 'topdown' });
      }
    }

    function _getRefVideoCoords(ev) {
      const img = document.getElementById('refVideo');
      const stage = document.getElementById('refStage');
      const el = (img && img.classList.contains('live')) ? img : stage;
      const rect = el.getBoundingClientRect();
      // Compute exact rendered 16:9 content box inside object-fit: contain (zero letterbox offset)
      const natW = (img && img.naturalWidth) ? img.naturalWidth : 640.0;
      const natH = (img && img.naturalHeight) ? img.naturalHeight : 360.0;
      const natAspect = natW / Math.max(1.0, natH);
      const boxAspect = rect.width / Math.max(1.0, rect.height);
      let drawW = rect.width, drawH = rect.height, offX = 0.0, offY = 0.0;
      if (boxAspect > natAspect) {
        drawH = rect.height;
        drawW = drawH * natAspect;
        offX = (rect.width - drawW) * 0.5;
      } else {
        drawW = rect.width;
        drawH = drawW / natAspect;
        offY = (rect.height - drawH) * 0.5;
      }
      const x = Math.max(0.0, Math.min(640.0, ((ev.clientX - (rect.left + offX)) / Math.max(1.0, drawW)) * 640.0));
      const y = Math.max(0.0, Math.min(360.0, ((ev.clientY - (rect.top + offY)) / Math.max(1.0, drawH)) * 360.0));
      return { x, y };
    }

    function _sendBrushEvent(ev) {
      const now = performance.now();
      if (now - refLastBrushTs < 45) return;
      refLastBrushTs = now;
      const { x, y } = _getRefVideoCoords(ev);
      refPost('/api/referee/mask/brush', {
        x,
        y,
        radius: 24,
        erase: refTool === 'erase',
      });
    }

    function onRefMouseDown(ev) {
      if (refTool !== 'erase' && refTool !== 'paint') return;
      ev.preventDefault();
      refBrushDown = true;
      refLastBrushTs = 0;
      _sendBrushEvent(ev);
    }

    function onRefMouseMove(ev) {
      if (!refBrushDown) return;
      if (refTool !== 'erase' && refTool !== 'paint') return;
      ev.preventDefault();
      _sendBrushEvent(ev);
    }

    function onRefMouseUp() {
      if (refBrushDown) {
        refBrushDown = false;
        refPost('/api/referee/recompute_centerline', {});
      }
    }

    function onRefCanvasClick(ev) {
      if (refTool === 'none' || refTool === 'erase' || refTool === 'paint') return;
      const { x, y } = _getRefVideoCoords(ev);

      if (refTool === 'corners') {
        refPickedPts.push([x, y]);
        document.getElementById('refToolHint').textContent = `Corners picked: ${refPickedPts.length}/4`;
        if (refPickedPts.length === 4) {
          refPost('/api/referee/corners', { corners: refPickedPts });
          setRefTool('none');
        }
      } else if (refTool === 'wand') {
        refPost('/api/referee/mask/magic_wand', { x, y, tolerance: 28.0 });
        setRefTool('none');
      } else if (refTool === 'finish') {
        refPickedPts.push([x, y]);
        document.getElementById('refToolHint').textContent = `Finish line points: ${refPickedPts.length}/2`;
        if (refPickedPts.length === 2) {
          refPost('/api/referee/shared_line', {
            gate: { p1: refPickedPts[0], p2: refPickedPts[1], label: 'Finish' },
            auto_sectors: true,
          });
          setRefTool('none');
        }
      } else if (refTool === 'sectors') {
        refPickedPts.push([x, y]);
        if (refPickedPts.length === 2) {
          const idx = refPickedGates.length + 1;
          refPickedGates.push({ p1: refPickedPts[0], p2: refPickedPts[1], label: 'S' + idx });
          refPickedPts = [];
          document.getElementById('refToolHint').textContent = `Sector gates: ${refPickedGates.length}/3`;
          if (refPickedGates.length === 3) {
            refPost('/api/referee/sectors', { gates: refPickedGates });
            setRefTool('none');
          }
        }
      } else if (refTool === 'sampleA') {
        refPost('/api/referee/sample_color', { car_id: 'Car A', x, y });
        setRefTool('none');
      } else if (refTool === 'sampleB') {
        refPost('/api/referee/sample_color', { car_id: 'Car B', x, y });
        setRefTool('none');
      }
    }

    function refApplyConfig() {
      const offPct = Number(document.getElementById('slOffThresh').value);
      const parallax = Number(document.getElementById('slParallax').value);
      const debounce = Number(document.getElementById('slDebounce').value);
      const hTol = Number(document.getElementById('slHueTol').value);
      document.getElementById('valOffThresh').textContent = offPct + '%';
      document.getElementById('valParallax').textContent = parallax + ' px';
      document.getElementById('valDebounce').textContent = String(debounce);
      document.getElementById('valHueTol').textContent = String(hTol);

      const participantMode = document.getElementById('refParticipantMode').value;
      const raceMode = document.getElementById('refRaceMode').value;
      const [winCond, winVal] = document.getElementById('refWinRule').value.split(':');
      const fgOnlyEl = document.getElementById('chkFgOnly');
      const recEl = document.getElementById('chkRecordRace');
      const fgOnly = fgOnlyEl ? fgOnlyEl.checked : false;
      const toolB = document.getElementById('toolSampleB');
      if (toolB) toolB.style.display = participantMode === 'solo' ? 'none' : '';
      const stickerRow = document.getElementById('refStickerRow');
      const hueTolRow = document.getElementById('refHueTolRow');
      if (stickerRow) stickerRow.style.display = fgOnly ? 'none' : 'grid';
      if (hueTolRow) hueTolRow.style.display = fgOnly ? 'none' : 'flex';
      const cfg = {
        participant_mode: participantMode,
        race_mode: raceMode,
        win_condition: winCond,
        target_laps: winCond === 'laps' ? Number(winVal) : 3,
        race_duration_s: winCond === 'timed' ? Number(winVal) : 60.0,
        off_track_threshold_pct: offPct / 100.0,
        parallax_margin_px: parallax,
        off_track_debounce_frames: debounce,
        fg_only_single_car: fgOnly,
        record_race: recEl ? recEl.checked : true,
        h_tol: hTol,
      };
      return refPost('/api/referee/config', { config: cfg });
    }

    function refSaveProfile() {
      const name = (document.getElementById('refProfileName').value || 'default').trim();
      refPost('/api/referee/profile/save', { name });
    }

    function refLoadProfile() {
      const name = document.getElementById('refProfileList').value;
      if (name) refPost('/api/referee/profile/load', { name });
    }

    async function refreshRefereeStatus() {
      if (window.activeTab !== 'referee' || refStatusInFlight) return;
      refStatusInFlight = true;
      try {
        const res = await fetch('/api/referee/status');
        const st = await res.json();
        refIsRunning = !!st.running;
        refRaceState = st.race_state || 'IDLE';
        _setRefStreamVisible(refIsRunning);
        const meta = document.getElementById('refPerfMeta');
        const stateTag = st.race_state && st.race_state !== 'IDLE' ? ` | ${st.race_state}` : '';
        meta.textContent = st.running
          ? `${st.source} | ${st.fps} FPS (${st.proc_ms}ms) | ${st.race_elapsed_s.toFixed(1)}s${stateTag}`
          : 'OFFLINE';

        // Update Connect / Disconnect and Start / Stop Race buttons
        const btnConn = document.getElementById('btnRefConnect');
        const connRow = document.getElementById('refConnectRow');
        if (btnConn) {
          btnConn.textContent = refIsRunning ? 'Disconnect' : 'Connect Source';
          btnConn.classList.toggle('finish-accent', refIsRunning);
        }
        if (connRow) {
          connRow.style.display = (refSourceKind === 'video' && !refIsRunning) ? 'none' : 'flex';
        }
        const btnRace = document.getElementById('btnRefStartRace');
        if (btnRace) {
          const isRacing = refRaceState === 'RACING';
          btnRace.classList.toggle('start', !isRacing);
          btnRace.classList.toggle('stop', isRacing);
          btnRace.innerHTML = isRacing
            ? '<span>■</span><span>STOP RACE</span>'
            : '<span>▶</span><span>START RACE</span>';
        }

        // Pulsing red REC badge whenever racing + Record MP4 is checked across ALL 3 sources
        const recBadge = document.getElementById('refRecBadge');
        const chkRec = document.getElementById('chkRecordRace');
        if (recBadge) {
          const recActive = !!(st.running && refRaceState === 'RACING' && (!chkRec || chkRec.checked));
          recBadge.classList.toggle('active', recActive);
        }

        // Update stage hint when no manual calibration tool is active
        const hintEl = document.getElementById('refToolHint');
        if (hintEl && refTool === 'none') {
          if (!st.running) {
            hintEl.textContent = 'Select a source and click Connect to begin';
          } else if (refRaceState === 'RACING') {
            hintEl.textContent = 'RACING — Live officiating active';
          } else if (refRaceState === 'FINISHED') {
            hintEl.textContent = st.winner ? `FINISHED — ${st.winner}` : 'FINISHED — Race export ready';
          } else {
            hintEl.textContent = 'READY — Calibrate or press START RACE';
          }
        }

        // Sync Pit-Wall top header for Smart Referee
        const isSoloMode = (st.participant_mode || 'head_to_head') === 'solo';
        const refFmt = (isSoloMode ? 'SOLO' : 'H2H') + ' · ' + String(st.race_mode || 'SHARED').toUpperCase();
        const refStCls = st.race_state === 'RACING' ? 'running' : (st.race_state === 'FINISHED' ? 'paused' : '');
        _v2UpdateHeader(
          `REFEREE · ${refFmt}`,
          false,
          st.running ? `${Number(st.fps || 0).toFixed(1)} FPS` : '',
          st.running,
          st.race_state || (st.running ? 'READY' : 'STANDBY'),
          refStCls,
        );

        // Dynamic 5-Card Referee KPI strip (Solo vs H2H)
        const carA = (st.cars && st.cars['Car A']) || {};
        const carB = (st.cars && st.cars['Car B']) || {};
        const l1 = document.getElementById('refKpiLbl1');
        const l2 = document.getElementById('refKpiLbl2');
        const l3 = document.getElementById('refKpiLbl3');
        const l4 = document.getElementById('refKpiLbl4');
        const l5 = document.getElementById('refKpiLbl5');
        const k1 = document.getElementById('refKpiLapsA');
        const k2 = document.getElementById('refKpiCarB');
        const k3 = document.getElementById('refKpiFouls');
        const k4 = document.getElementById('refKpiTime');
        const k5 = document.getElementById('refKpiLpm');
        const kFmt = document.getElementById('refKpiFormat');
        const aLpm = carA.final_lpm != null ? carA.final_lpm : (carA.lpm || 0);
        const fA = Number(carA.fouls ?? 0);
        const fB = Number(carB.fouls ?? 0);
        if (isSoloMode) {
          if (l1) l1.textContent = 'LAPS';
          if (l2) l2.textContent = 'FOULS';
          if (l3) l3.textContent = 'PACE (LPM)';
          if (l4) l4.textContent = 'BEST LAP';
          if (l5) l5.textContent = 'RACE TIME';
          if (k1) k1.textContent = String(carA.laps ?? 0);
          if (k2) {
            k2.textContent = String(fA);
            k2.style.color = fA > 0 ? 'var(--red)' : 'var(--green)';
          }
          if (k3) {
            k3.textContent = Number(aLpm).toFixed(2);
            k3.style.color = '';
          }
          if (k4) k4.textContent = carA.best_lap_s != null ? Number(carA.best_lap_s).toFixed(2) + 's' : '--';
          if (k5) {
            k5.textContent = Number(st.race_elapsed_s || 0).toFixed(1) + 's';
            k5.style.fontSize = '21px';
          }
          if (kFmt) kFmt.textContent = `SOLO · ${String(st.race_mode || 'shared').toUpperCase()}`;
        } else {
          if (l1) l1.textContent = 'CAR A';
          if (l2) l2.textContent = 'CAR B';
          if (l3) l3.textContent = 'FOULS (A/B)';
          if (l4) l4.textContent = 'RACE TIME';
          if (l5) l5.textContent = 'LEADER';
          if (k1) k1.textContent = `L${carA.laps ?? 0}`;
          if (k2) {
            k2.textContent = `L${carB.laps ?? 0}`;
            k2.style.color = '';
          }
          if (k3) {
            k3.textContent = `${fA} / ${fB}`;
            k3.style.color = (fA + fB) > 0 ? 'var(--red)' : 'var(--green)';
          }
          if (k4) k4.textContent = Number(st.race_elapsed_s || 0).toFixed(1) + 's';
          let leader = '—';
          if (st.winner) {
            leader = st.winner;
          } else if (refRaceState === 'RACING') {
            const la = Number(carA.laps ?? 0), lb = Number(carB.laps ?? 0);
            leader = la > lb ? 'Car A' : (lb > la ? 'Car B' : 'TIE');
          }
          if (k5) {
            k5.textContent = leader;
            k5.style.fontSize = '18px';
          }
          if (kFmt) kFmt.textContent = `H2H · ${String(st.race_mode || 'shared').toUpperCase()}`;
        }

        const rProgFill = document.getElementById('refProgFill');
        const rProgTxt = document.getElementById('refProgText');
        if (rProgFill && rProgTxt) {
          const pct = st.race_state === 'FINISHED' ? 100
            : (st.race_state === 'RACING' ? Math.min(100, (Number(st.race_elapsed_s || 0) / 60.0) * 100) : 0);
          rProgFill.style.width = pct.toFixed(1) + '%';
          rProgTxt.textContent = `${st.race_state || 'IDLE'} · ${Number(st.race_elapsed_s || 0).toFixed(1)}s`;
        }

        const msgEl = document.getElementById('refStatusMsg');
        if (msgEl) msgEl.textContent = st.last_message || 'Ready';

        const expEl = document.getElementById('refExportBadge');
        const btnStickyZip = document.getElementById('btnRefDownloadZipSticky');
        const cleanExportId = st.last_export_id
          ? String(st.last_export_id).split(/[\\/]/).pop()
          : null;
        if (cleanExportId !== refLastExportId) {
          const hadPrev = refLastExportId !== null;
          refLastExportId = cleanExportId;
          if (btnStickyZip) btnStickyZip.disabled = !cleanExportId;
          if (expEl) {
            if (cleanExportId) {
              expEl.innerHTML = `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">📁 ${cleanExportId}</span>` +
                `<button id="btnRefDownloadZip" class="v2-btn accent" style="flex:0 0 auto;padding:0 8px;height:24px;" onclick="refDownloadExport()">⬇ ZIP</button>`;
              expEl.style.display = 'none';
            } else {
              expEl.innerHTML = '';
              expEl.style.display = 'none';
            }
          }
          if (cleanExportId && (hadPrev || refRaceState === 'FINISHED')) {
            _v2Toast('Race finished — ZIP ready to download');
          }
        } else if (btnStickyZip) {
          btnStickyZip.disabled = !cleanExportId;
        }

        // Guided 4-Step Calibration Wizard highlights
        const stepsDone = [
          !!st.has_bg,
          !!st.has_homography,
          !!st.has_mask,
          (st.sector_count || 0) >= 3 || !!st.has_shared_line,
        ];
        const firstIncomplete = stepsDone.findIndex(d => !d);
        for (let i = 0; i < 4; i++) {
          const rowEl = document.getElementById('calStep' + (i + 1));
          const stSpan = document.getElementById('calStep' + (i + 1) + 'St');
          if (rowEl) {
            rowEl.classList.toggle('done-step', stepsDone[i]);
            rowEl.classList.toggle('next-step', i === firstIncomplete);
          }
          if (stSpan) stSpan.textContent = stepsDone[i] ? '✓' : '○';
        }

        // Auto-hide sticker sampling & hue tolerance when FG-Only is checked
        const fgChk = document.getElementById('chkFgOnly');
        const fgOn = fgChk ? fgChk.checked : false;
        const stickerRow = document.getElementById('refStickerRow');
        const hueTolRow = document.getElementById('refHueTolRow');
        if (stickerRow) stickerRow.style.display = fgOn ? 'none' : 'grid';
        if (hueTolRow) hueTolRow.style.display = fgOn ? 'none' : 'flex';

        // Mutually exclusive Auto vs Manual mode highlights (skip while Auto request is in-flight)
        const btnAuto4c = document.getElementById('btnAutoCorners');
        const btnMan4c = document.getElementById('toolCorners');
        const btnAutoM = document.getElementById('btnAutoMask');
        const btnManM = document.getElementById('toolWand');
        if (!refAutoBusy.corners) {
          if (btnAuto4c) btnAuto4c.classList.toggle('mode-applied', st.corners_mode === 'auto');
          if (btnMan4c) btnMan4c.classList.toggle('mode-applied', st.corners_mode === 'manual');
        }
        if (!refAutoBusy.mask) {
          if (btnAutoM) btnAutoM.classList.toggle('mode-applied', st.mask_mode === 'auto');
          if (btnManM) btnManM.classList.toggle('mode-applied', st.mask_mode === 'manual');
        }

        // Update compact calibration readiness chips
        const setDot = (id, ok) => {
          const el = document.getElementById(id);
          if (el) {
            el.style.color = ok ? 'var(--green)' : 'var(--text-muted)';
            el.style.borderColor = ok ? 'rgba(0, 230, 118, 0.42)' : '';
            el.style.background = ok ? 'rgba(0, 230, 118, 0.09)' : '';
          }
        };
        setDot('rdBg', !!st.has_bg);
        setDot('rd4c', !!st.has_homography);
        setDot('rdMask', !!st.has_mask);
        setDot('rdCl', !!st.has_centerline);
        setDot('rdSec', (st.sector_count || 0) >= 3);
        setDot('rdCol', (st.sampled_cars || []).length > 0 || st.participant_mode === 'solo');

        const winEl = document.getElementById('refWinnerBanner');
        if (st.winner) {
          winEl.textContent = `🏆 ${st.win_reason || ('Winner: ' + st.winner)}`;
          winEl.classList.add('show');
        } else {
          winEl.classList.remove('show');
        }

        const board = document.getElementById('refScoreboard');
        const cars = st.cars || {};
        const isSolo = (st.participant_mode || 'head_to_head') === 'solo';
        const toolB = document.getElementById('toolSampleB');
        if (toolB) toolB.style.display = isSolo ? 'none' : '';
        const ids = Object.keys(cars).sort().filter(cid => !isSolo || cid === 'Car A');
        if (ids.length > 0) {
          board.innerHTML = ids.map(cid => {
            const c = cars[cid];
            const best = c.best_lap_s != null ? c.best_lap_s.toFixed(2) + 's' : '--';
            const last = c.last_lap_s != null ? c.last_lap_s.toFixed(2) + 's' : '--';
            const lpmVal = c.final_lpm != null ? c.final_lpm : (c.lpm || 0);
            const lpmTxt = Number(lpmVal).toFixed(2);
            const offPct = Math.round((c.off_track_pct || 0) * 100);
            const evs = c.foul_events || [];
            const lastFoul = evs.length ? evs[evs.length - 1] : null;
            const foulSub = lastFoul
              ? `Last: ${lastFoul.foul_type} @${Number(lastFoul.race_elapsed_s).toFixed(1)}s`
              : `${c.status} (${offPct}% out)`;
            return `<div class="ref-car-card ${c.is_off_track ? 'offtrack' : ''}">
              <div>
                <div class="ref-car-title">${cid} · L${c.laps} · ${lpmTxt} LPM</div>
                <div class="ref-car-meta">Last: ${last} | Best: ${best} | S:${c.sectors_visited}/3</div>
              </div>
              <div style="text-align:right">
                <div style="font-weight:700; color:${c.fouls > 0 ? 'var(--danger)' : 'var(--accent)'}">Fouls: ${c.fouls}</div>
                <div class="ref-car-meta">${foulSub}</div>
              </div>
            </div>`;
          }).join('');
        }

        const sel = document.getElementById('refProfileList');
        const profs = st.profiles || [];
        if (sel && sel.options.length !== profs.length) {
          sel.innerHTML = profs.length
            ? profs.map(p => `<option value="${p}">${p}</option>`).join('')
            : '<option value="">(no saved profiles)</option>';
        }

        // Populate Synthetic, discovered USB cameras, and user-uploaded videos (no pre-loaded samples)
        const srcSel = document.getElementById('refSource');
        const vids = st.videos || [];
        const cams = refDiscoveredCams || [
          { index: 0, name: 'USB Webcam 0' },
          { index: 1, name: 'USB Webcam 1' },
        ];
        const sig = cams.map(c => `${c.index}:${c.name}`).join(',') + '||' + vids.join('|');
        if (srcSel && srcSel.dataset.vids !== sig) {
          const prevVal = srcSel.value;
          srcSel.dataset.vids = sig;
          let opts = '<option value="synthetic">Synthetic Overhead Sim</option>';
          cams.forEach(c => {
            opts += `<option value="usb:${c.index}">${c.name} (${c.index})</option>`;
          });
          vids.forEach(v => {
            opts += `<option value="upload:${v}">Uploaded: ${v}</option>`;
          });
          srcSel.innerHTML = opts;
          if (st.running && st.source && Array.from(srcSel.options).some(o => o.value === st.source)) {
            srcSel.value = st.source;
          } else if (prevVal && Array.from(srcSel.options).some(o => o.value === prevVal)) {
            srcSel.value = prevVal;
          }
        }

        const vidCtrls = document.getElementById('refVideoCtrls');
        if (vidCtrls) {
          const isVid = !!(st.running && st.source && (st.source.startsWith('upload:') || st.source.startsWith('video:')));
          vidCtrls.style.display = isVid ? 'flex' : 'none';
          const pBtn = document.getElementById('btnRefPause');
          if (pBtn) pBtn.textContent = st.video_paused ? '▶ Play' : '⏸ Pause';
          const seekEl = document.getElementById('refVideoSeek');
          const lblEl = document.getElementById('refVideoFrameLbl');
          const tot = Math.max(1, Number(st.video_total_frames || 0));
          const cur = Math.max(0, Number(st.video_frame || 0));
          if (seekEl && !refSeekDragging) {
            seekEl.max = String(Math.max(0, tot - 1));
            seekEl.value = String(Math.min(cur, Math.max(0, tot - 1)));
          }
          if (lblEl && !refSeekDragging) {
            lblEl.textContent = `${cur}/${tot}`;
          }
        }
      } catch (e) {} finally {
        refStatusInFlight = false;
      }
    }
    setInterval(refreshRefereeStatus, 300);

    // ------------------------------------------------------------------
    // Overhead Drive Tab Logic (Issue #3 — Cockpit & PiP)
    // ------------------------------------------------------------------
    let odIsRunning = false;
    let odMode = 'sim';
    let odFsmState = 'IDLE';
    let odDirection = 'cw';
    let odGear = 'D';
    let odSimMult = 1;
    let odLastExportId = null;
    let odPrevExportId = null;
    let odExportReady = false;
    let odStatusInFlight = false;
    let odUserFpvPrefInD = true;

    function _odResetStandbyUi() {
      _setOdStreamVisible(false);
      const setTxt = (id, t) => { const el = document.getElementById(id); if (el) el.textContent = t; };
      setTxt('odLapsVal', '0');
      setTxt('odOffVal', '0');
      setTxt('odTimeVal', '0.0s');
      setTxt('odWheelVal', '50%');
      setTxt('odSpeedVal', '0%');
      setTxt('odProgText', '0.0s · 0.0 LPM');
      setTxt('odPerfMeta', 'OFFLINE');
      const fill = document.getElementById('odProgFill');
      if (fill) fill.style.width = '0%';
      const stage = document.getElementById('odStage');
      if (stage) stage.classList.remove('state-pause', 'state-estop', 'state-rev');
      const banner = document.getElementById('odSafetyBanner');
      if (banner) {
        banner.className = 'od-safety-banner';
        banner.textContent = '';
      }
    }

    function _odFormatFpvStatus(rawStatus, isRecording, streamEnabled) {
      if (!streamEnabled && !isRecording) {
        return { label: odGear === 'R' ? 'FPV: Off (REV)' : 'FPV: Standby', offline: false, standbyLabel: odGear === 'R' ? 'FPV OFF (REV)' : 'FPV STANDBY' };
      }
      const s = String(rawStatus || 'OFF').trim();
      const lower = s.toLowerCase();
      if (lower.includes('unreachable') || lower.includes('fail') || lower.includes('timeout') || lower.includes('error') || lower.includes('offline')) {
        return { label: 'FPV: Offline', offline: true, standbyLabel: 'FPV OFFLINE' };
      }
      if (isRecording) {
        return { label: 'FPV: Rec', offline: false, standbyLabel: 'FPV STANDBY' };
      }
      if (lower === 'off' || lower === 'idle' || lower === 'standby') {
        return { label: streamEnabled && odIsRunning ? 'FPV: Live' : 'FPV: Standby', offline: false, standbyLabel: 'FPV STANDBY' };
      }
      return { label: 'FPV: Live', offline: false, standbyLabel: 'FPV STANDBY' };
    }

    function _setOdStreamVisible(live, fpvOffline = false, standbyLabel = 'FPV STANDBY') {
      const img = document.getElementById('odVideo');
      const pipImg = document.getElementById('odFpvPipImg');
      const pipStandby = document.getElementById('odPipStandby');
      const ov = document.getElementById('odOfflineOverlay');
      const fpvStreamOn = !!(document.getElementById('odChkFpvStream') && document.getElementById('odChkFpvStream').checked);
      if (img) {
        img.classList.toggle('live', !!live);
        if (live) {
          if (window.activeTab === 'overhead-drive' && !String(img.getAttribute('src') || '').includes('/overhead_drive/video_feed')) {
            img.src = '/overhead_drive/video_feed?t=' + Date.now();
          }
        } else {
          _detachMjpeg(img);
        }
      }
      const showPipImg = !!(live && window.activeTab === 'overhead-drive' && fpvStreamOn && !fpvOffline);
      if (pipImg) {
        if (showPipImg) {
          pipImg.style.display = 'block';
          if (!String(pipImg.getAttribute('src') || '').includes('/overhead_drive/fpv_pip_feed')) {
            pipImg.src = '/overhead_drive/fpv_pip_feed?t=' + Date.now();
          }
        } else {
          pipImg.style.display = 'none';
          _detachMjpeg(pipImg);
        }
      }
      if (pipStandby) {
        pipStandby.classList.toggle('show', !showPipImg);
        const span = pipStandby.querySelector('span');
        if (span) span.textContent = standbyLabel;
      }
      if (ov) ov.classList.toggle('hidden', !!live);
    }

    function odTogglePip() {
      const box = document.getElementById('odPipBox');
      const btn = document.getElementById('odPipToggle');
      if (!box) return;
      const min = box.classList.toggle('minimized');
      if (btn) btn.textContent = min ? '+' : '—';
    }

    async function odPost(url, body) {
      try {
        const res = await fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body || {}),
        });
        const data = await res.json();
        setTimeout(refreshOverheadDriveStatus, 100);
        return data;
      } catch (e) {
        return { ok: false };
      }
    }

    function odSyncModeUi(modeOverride) {
      const mode = modeOverride || odMode;
      odMode = mode;
      const isLive = mode === 'live';
      const bSim = document.getElementById('odBtnModeSim');
      const bLive = document.getElementById('odBtnModeLive');
      const bMult = document.getElementById('odBtnSpeedMult');
      if (bSim) {
        bSim.classList.toggle('mode-applied', !isLive);
        bSim.classList.toggle('active', !isLive);
      }
      if (bLive) {
        bLive.classList.toggle('mode-applied', isLive);
        bLive.classList.toggle('active', isLive);
      }
      const simSpeedRow = document.getElementById('odSimSpeedRow');
      const simScenarioBox = document.getElementById('odSimScenarioBox');
      if (simSpeedRow) simSpeedRow.style.display = isLive ? 'none' : 'flex';
      if (simScenarioBox) simScenarioBox.style.display = isLive ? 'none' : 'flex';
      if (bMult) {
        bMult.style.display = isLive ? 'none' : 'flex';
        const valSpan = bMult.querySelector('.val');
        if (valSpan) {
          valSpan.textContent = `${odSimMult}x`;
        } else {
          bMult.textContent = `[X] ${odSimMult}x`;
        }
        bMult.classList.toggle('mode-applied', !isLive && odSimMult >= 2);
      }
      const camRow = document.getElementById('odCamRow');
      const calBar = document.getElementById('odCalBar');
      if (camRow) camRow.style.display = isLive ? 'flex' : 'none';
      if (calBar) calBar.style.display = isLive ? 'flex' : 'none';
      if (isLive) odPopulateCameras();
      const row = document.getElementById('odLatencyRow');
      const sl = document.getElementById('odSlLatency');
      if (row) {
        row.style.display = isLive ? 'none' : 'flex';
      }
      if (sl) sl.disabled = isLive;
    }

    let _odAllScenarioOpts = null;
    const _OD_REV_SCENARIOS = new Set(['clean', 'parking_bay']);

    function odSyncScenarioOptionsForGear(gear, activeScenarioId) {
      const sel = document.getElementById('odScenarioSel');
      if (!sel) return;
      if (!_odAllScenarioOpts) {
        _odAllScenarioOpts = Array.from(sel.options).map(o => ({ value: o.value, text: o.textContent }));
      }
      const isRev = String(gear || odGear).toUpperCase() === 'R';
      const wantMode = isRev ? 'R' : 'D';
      const curVal = activeScenarioId || sel.value || 'clean';
      if (sel.dataset.gearFilter !== wantMode) {
        const filtered = isRev
          ? _odAllScenarioOpts.filter(o => _OD_REV_SCENARIOS.has(o.value))
          : _odAllScenarioOpts;
        sel.innerHTML = filtered.map(o => `<option value="${o.value}">${o.text}</option>`).join('');
        sel.dataset.gearFilter = wantMode;
      }
      const validVal = (isRev && !_OD_REV_SCENARIOS.has(curVal)) ? 'clean' : curVal;
      if (document.activeElement !== sel && sel.value !== validVal) {
        sel.value = validVal;
      }
    }

    function odSyncGearUi(gearOverride, fsmOverride) {
      const g = (String(gearOverride || odGear).toUpperCase() === 'R') ? 'R' : 'D';
      odGear = g;
      const isRev = g === 'R';
      const fsm = fsmOverride || odFsmState;
      const locked = fsm === 'DRIVING' || fsm === 'SAFETY_PAUSE';
      const sh = document.getElementById('odGearShifter');
      const bD = document.getElementById('odBtnGearD');
      const bR = document.getElementById('odBtnGearR');
      const revBadge = document.getElementById('odRevBadge');
      if (sh) {
        sh.classList.toggle('gear-d', !isRev);
        sh.classList.toggle('gear-r', isRev);
        sh.classList.toggle('locked', locked);
      }
      if (bD) bD.classList.toggle('active-d', !isRev);
      if (bR) bR.classList.toggle('active-r', isRev);
      if (revBadge) revBadge.style.display = isRev ? 'inline-block' : 'none';
      odSyncScenarioOptionsForGear(g);
    }

    function odSyncSlidersFromCfg(cfg) {
      if (!cfg) return;
      const slCap = document.getElementById('odSlSpeedCap');
      const slLa = document.getElementById('odSlLookahead');
      const slGain = document.getElementById('odSlGain');
      const slLat = document.getElementById('odSlLatency');
      if (slCap && cfg.speed_cap != null) {
        const cap = Math.round(Number(cfg.speed_cap));
        slCap.value = String(cap);
        document.getElementById('odValSpeedCap').textContent = cap + '%';
        document.getElementById('odCapSub').textContent = 'Cap ' + cap + '%';
      }
      if (slLa && cfg.lookahead_px != null) {
        const la = Math.round(Number(cfg.lookahead_px));
        slLa.value = String(la);
        document.getElementById('odValLookahead').textContent = la + ' px';
      }
      if (slGain && cfg.steering_gain != null) {
        const gn = Number(cfg.steering_gain);
        slGain.value = gn.toFixed(2);
        document.getElementById('odValGain').textContent = gn.toFixed(2);
      }
      if (slLat && cfg.sim_latency_ms != null) {
        const lat = Math.round(Number(cfg.sim_latency_ms));
        slLat.value = String(lat);
        document.getElementById('odValLatency').textContent = lat + ' ms';
      }
    }

    async function odSetScenario(val) {
      const data = await odPost('/api/overhead_drive/config', { config: { scenario_id: val } });
      if (data && data.rejected) {
        _v2Toast(data.message || 'Change scenario only while stopped (IDLE/E-STOP)');
        const sel = document.getElementById('odScenarioSel');
        if (sel && data.config && data.config.scenario_id) sel.value = data.config.scenario_id;
        return data;
      }
      return data;
    }

    async function odSetGear(gear) {
      const prevGear = odGear;
      const target = String(gear).toUpperCase() === 'R' ? 'R' : 'D';
      const chkFpv = document.getElementById('odChkFpvStream');
      const payload = { gear: target };
      if (prevGear === 'D' && target === 'R' && chkFpv) {
        odUserFpvPrefInD = !!chkFpv.checked;
        payload.fpv_stream_enabled = false;
      } else if (prevGear === 'R' && target === 'D' && chkFpv) {
        payload.fpv_stream_enabled = !!odUserFpvPrefInD;
      }
      const data = await odPost('/api/overhead_drive/config', { config: payload });
      if (data && data.rejected) {
        const msgEl = document.getElementById('odStatusMsg');
        if (msgEl && data.message) {
          msgEl.textContent = data.message;
          msgEl.className = 'v2-status-line warn';
        }
        _v2Toast(data.message || 'Shift gear only while stopped');
        return data;
      }
      if (data && data.config) {
        odSyncGearUi(data.config.gear || target, odFsmState);
        odSyncScenarioOptionsForGear(data.config.gear || target, data.config.scenario_id || 'clean');
        _v2FormatGtPill(document.getElementById('odScenarioGtPill'), data.config.scenario_id || 'clean', null);
        if (chkFpv && payload.fpv_stream_enabled !== undefined) {
          chkFpv.checked = !!payload.fpv_stream_enabled;
          if (!chkFpv.checked) {
            _setOdStreamVisible(odIsRunning, false, odGear === 'R' ? 'FPV OFF (REV)' : 'FPV STANDBY');
          } else if (odIsRunning) {
            _setOdStreamVisible(true);
          }
        }
        if (data.config.direction) {
          odDirection = data.config.direction === 'ccw' ? 'ccw' : 'cw';
          const btnCw = document.getElementById('odBtnCw');
          const btnCcw = document.getElementById('odBtnCcw');
          if (btnCw) btnCw.classList.toggle('mode-applied', odDirection === 'cw');
          if (btnCcw) btnCcw.classList.toggle('mode-applied', odDirection === 'ccw');
        }
        odSyncSlidersFromCfg(data.config);
      }
      return data;
    }

    function odResetDefaults() {
      const isSim = odMode === 'sim';
      const isRev = odGear === 'R';
      if (isSim) {
        document.getElementById('odSlSpeedCap').value = isRev ? '46' : '56';
        document.getElementById('odSlLookahead').value = isRev ? '34' : '44';
        document.getElementById('odSlGain').value = isRev ? '1.05' : '1.70';
        document.getElementById('odSlLatency').value = '150';
      } else {
        document.getElementById('odSlSpeedCap').value = isRev ? '17' : '16';
        document.getElementById('odSlLookahead').value = isRev ? '70' : '75';
        document.getElementById('odSlGain').value = isRev ? '0.60' : '0.65';
        document.getElementById('odSlLatency').value = '150';
      }
      odApplyConfig();
    }

    async function odPopulateCameras() {
      const sel = document.getElementById('odCamSel');
      if (!sel) return;
      await loadRefereeCameras();
      const cams = refDiscoveredCams || [
        { index: 0, name: 'USB Webcam 0' },
        { index: 1, name: 'USB Webcam 1' },
      ];
      const sig = cams.map(c => `${c.index}:${c.name}`).join(',');
      if (sel.dataset.cams !== sig) {
        sel.dataset.cams = sig;
        sel.innerHTML = cams.map(c => `<option value="${c.index}">Cam ${c.index}: ${c.name}</option>`).join('');
      }
    }

    function odSwitchLiveCamera(idx) {
      odPost('/api/overhead_drive/camera', { camera_index: Number(idx) });
    }

    async function odSwitchMode(mode) {
      odSyncModeUi(mode);
      const data = await odPost('/api/overhead_drive/connect', { mode });
      if (data.ok) {
        odIsRunning = true;
        _setOdStreamVisible(true);
        const cfg = data.config || {};
        odSyncGearUi(cfg.gear || 'D', 'IDLE');
        const slCap = document.getElementById('odSlSpeedCap');
        const slLa = document.getElementById('odSlLookahead');
        const slGain = document.getElementById('odSlGain');
        const slLat = document.getElementById('odSlLatency');
        if (slCap) slCap.value = mode === 'sim' ? '56' : '16';
        if (slLa && cfg.lookahead_px != null) slLa.value = String(Math.round(Number(cfg.lookahead_px)));
        if (slGain && cfg.steering_gain != null) slGain.value = Number(cfg.steering_gain).toFixed(2);
        if (slLat && cfg.sim_latency_ms != null) slLat.value = String(Math.round(Number(cfg.sim_latency_ms)));
        await odApplyConfig();
      }
    }

    function odToggleSimSpeed() {
      if (odMode !== 'sim') return;
      odSimMult = odSimMult >= 2 ? 1 : 2;
      odSyncModeUi('sim');
      odApplyConfig();
    }

    function odBumpSpeedCap(delta) {
      const sl = document.getElementById('odSlSpeedCap');
      if (!sl) return;
      const cur = Number(sl.value || 16);
      const next = Math.max(10, Math.min(100, Math.round(cur + delta)));
      sl.value = String(next);
      odApplyConfig();
    }

    async function odStartDrive() {
      if (!odIsRunning) {
        await odSwitchMode(odMode);
      }
      await odPost('/api/overhead_drive/start', {});
    }

    function odToggleEstop() {
      if (odFsmState === 'E_STOP') {
        odPost('/api/overhead_drive/clear_estop', {});
      } else {
        odPost('/api/overhead_drive/estop', { reason: 'Manual E-STOP' });
      }
    }

    async function odFinishRun() {
      await odPost('/api/overhead_drive/finish', {});
    }

    async function odDownloadZip() {
      if (!odExportReady || !odLastExportId) return;
      const safeId = String(odLastExportId).split(/[\\/]/).pop();
      const btn = document.getElementById('odBtnDownloadZip');
      const msgEl = document.getElementById('odStatusMsg');
      if (btn) btn.disabled = true;
      try {
        const res = await fetch(`/api/overhead_drive/exports/${encodeURIComponent(safeId)}/download`);
        if (!res.ok) {
          let detail = `HTTP ${res.status}`;
          try { const j = await res.json(); if (j && j.detail) detail += `: ${j.detail}`; } catch (_) {}
          if (msgEl) msgEl.textContent = `Download ZIP failed (${detail})`;
          return;
        }
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${safeId}.zip`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1500);
        if (msgEl) msgEl.textContent = `Downloaded ${safeId}.zip`;
      } catch (e) {
        if (msgEl) msgEl.textContent = `Download ZIP failed: ${e}`;
      } finally {
        if (btn) btn.disabled = !(odExportReady && odLastExportId);
      }
    }

    function odSetDirection(dir) {
      odDirection = dir === 'ccw' ? 'ccw' : 'cw';
      odApplyConfig();
    }

    function odJumpToCalibration() {
      const refTabBtn = document.getElementById('navTabRef');
      if (refTabBtn) showTab('referee', refTabBtn);
      const calBtn = document.getElementById('btnRefSubCal');
      if (calBtn) showRefSubtab('cal', calBtn);
    }

    function odReturnFromCalibration() {
      const odTabBtn = document.getElementById('navTabOd');
      if (odTabBtn) showTab('overhead-drive', odTabBtn);
    }

    function odApplyConfig() {
      const cap = Number(document.getElementById('odSlSpeedCap').value);
      const la = Number(document.getElementById('odSlLookahead').value);
      const gain = Number(document.getElementById('odSlGain').value);
      const lat = Number(document.getElementById('odSlLatency').value);
      const recFpv = !!document.getElementById('odChkRecFpv').checked;
      const fpvStream = !!(document.getElementById('odChkFpvStream') && document.getElementById('odChkFpvStream').checked);
      const aebOn = !!(document.getElementById('odChkAeb') ? document.getElementById('odChkAeb').checked : true);
      const ovtOn = !!(document.getElementById('odChkOvt') ? document.getElementById('odChkOvt').checked : true);
      const accOn = !!(document.getElementById('odChkAcc') ? document.getElementById('odChkAcc').checked : true);
      if (odGear === 'D') {
        odUserFpvPrefInD = fpvStream;
      }
      if (!fpvStream) {
        _setOdStreamVisible(odIsRunning, false, odGear === 'R' ? 'FPV OFF (REV)' : 'FPV STANDBY');
      } else if (odIsRunning && window.activeTab === 'overhead-drive') {
        _setOdStreamVisible(true);
      }

      document.getElementById('odValSpeedCap').textContent = cap + '%';
      document.getElementById('odValLookahead').textContent = la + ' px';
      document.getElementById('odValGain').textContent = gain.toFixed(2);
      document.getElementById('odValLatency').textContent = lat + ' ms';
      document.getElementById('odCapSub').textContent = 'Cap ' + cap + '%';

      return odPost('/api/overhead_drive/config', {
        config: {
          speed_cap: cap,
          lookahead_px: la,
          steering_gain: gain,
          direction: odDirection,
          sim_latency_ms: lat,
          sim_speed_mult: odMode === 'sim' ? odSimMult : 1,
          record_fpv_video: recFpv,
          fpv_stream_enabled: fpvStream,
          aeb_enabled: aebOn,
          overtake_enabled: ovtOn,
          acc_enabled: accOn,
        },
      });
    }

    async function refreshOverheadDriveStatus() {
      if (window.activeTab !== 'overhead-drive' || odStatusInFlight) return;
      odStatusInFlight = true;
      try {
        const res = await fetch('/api/overhead_drive/status');
        const st = await res.json();
        odIsRunning = !!st.running;
        odFsmState = st.fsm_state || 'IDLE';
        odDirection = st.direction || 'cw';
        odSyncGearUi(st.gear || (st.config && st.config.gear) || 'D', odFsmState);
        if (st.running && st.mode) {
          odSimMult = Number(st.sim_speed_mult || 1);
          odSyncModeUi(st.mode);
        }
        const fpvStreamOn = !!(document.getElementById('odChkFpvStream') && document.getElementById('odChkFpvStream').checked);
        const fpvInfo = _odFormatFpvStatus(st.fpv_recording_status || st.fpv_status, !!st.fpv_recording, fpvStreamOn);
        _setOdStreamVisible(odIsRunning, fpvInfo.offline, fpvInfo.standbyLabel);

        const meta = document.getElementById('odPerfMeta');
        const cteTxt = Number(st.cte_px ?? 0).toFixed(1);
        meta.textContent = st.running
          ? `${st.mode.toUpperCase()} · ${odGear} · CTE ${cteTxt}px · ${Number(st.vision_latency_ms || 0).toFixed(0)}ms · ${st.control_fps} Hz`
          : 'OFFLINE';

        // Viewport border glow + prominent top safety banner for SAFETY_PAUSE / E_STOP / REV
        const isRevGear = odGear === 'R';
        const stageEl = document.getElementById('odStage');
        const bannerEl = document.getElementById('odSafetyBanner');
        if (stageEl) {
          stageEl.classList.toggle('state-pause', st.fsm_state === 'SAFETY_PAUSE');
          stageEl.classList.toggle('state-estop', st.fsm_state === 'E_STOP');
          stageEl.classList.toggle('state-rev', isRevGear && st.running && st.fsm_state !== 'E_STOP' && st.fsm_state !== 'SAFETY_PAUSE');
        }
        if (bannerEl) {
          if (st.fsm_state === 'SAFETY_PAUSE') {
            bannerEl.className = 'od-safety-banner show pause';
            bannerEl.textContent = `⚠ SAFETY PAUSE — ${st.stop_reason || 'Tracking lost'} · Auto-resuming...`;
          } else if (st.fsm_state === 'E_STOP') {
            bannerEl.className = 'od-safety-banner show estop';
            bannerEl.textContent = `🛑 E-STOP LATCHED — ${st.stop_reason || 'Emergency stop'} · Press SPACE to clear`;
          } else {
            bannerEl.className = 'od-safety-banner';
            bannerEl.textContent = '';
          }
        }

        // Sync Pit-Wall top header for Overhead Drive
        const hdrStatusCls = st.fsm_state === 'DRIVING' ? 'running'
          : (st.fsm_state === 'SAFETY_PAUSE' ? 'paused'
            : (st.fsm_state === 'E_STOP' ? 'estop' : ''));
        const modePipeTxt = st.mode === 'sim' ? 'SIM · OH+FPV' : 'LIVE';
        _v2UpdateHeader(
          `${modePipeTxt} · ${odGear} · ${odDirection.toUpperCase()}`,
          isRevGear,
          st.running ? `${st.control_fps} Hz` : '',
          st.running && st.fsm_state === 'DRIVING',
          st.fsm_state || 'IDLE',
          hdrStatusCls,
        );

        // Sync Overhead Drive Simulator Scenario dropdown & compact Ground-Truth pill
        const odScSel = document.getElementById('odScenarioSel');
        const odScPill = document.getElementById('odScenarioGtPill');
        if (odScSel) {
          if (st.scenario_id && document.activeElement !== odScSel) {
            odScSel.value = st.scenario_id;
          }
          odScSel.disabled = (st.fsm_state === 'DRIVING' || st.fsm_state === 'SAFETY_PAUSE');
        }
        _v2FormatGtPill(odScPill, st.scenario_id, st.scenario_metrics);
        const odAebChk = document.getElementById('odChkAeb');
        if (odAebChk && typeof st.aeb_enabled === 'boolean' && document.activeElement !== odAebChk) {
          odAebChk.checked = st.aeb_enabled;
        }
        _v2FormatAebPill(document.getElementById('odAebPill'), st.aeb_enabled !== false, st.aeb_state);
        const odOvtChk = document.getElementById('odChkOvt');
        if (odOvtChk && typeof st.overtake_enabled === 'boolean' && document.activeElement !== odOvtChk) {
          odOvtChk.checked = st.overtake_enabled;
        }
        _v2FormatOvtPill(document.getElementById('odOvtPill'), st.overtake_enabled !== false, st.overtake_state, st.overtake_side);
        const odAccChk = document.getElementById('odChkAcc');
        if (odAccChk && typeof st.acc_enabled === 'boolean' && document.activeElement !== odAccChk) {
          odAccChk.checked = st.acc_enabled;
        }
        _v2FormatAccPill(document.getElementById('odAccPill'), st.acc_enabled !== false, st.acc_state);

        const hint = document.getElementById('odStageHint');
        if (hint) {
          hint.textContent = st.fsm_state === 'DRIVING'
            ? `DRIVING [${odGear}] (${odDirection.toUpperCase()}) | ${Number(st.lpm || 0).toFixed(1)} LPM | Owner: ${st.control_owner}`
            : st.stop_reason
              ? `${st.fsm_state}: ${st.stop_reason}`
              : `Mode: ${st.fsm_state} [${odGear}] — Verify ${odDirection.toUpperCase()} arrows, press Enter to Start`;
        }

        // Progress bar
        const odProgFill = document.getElementById('odProgFill');
        const odProgText = document.getElementById('odProgText');
        if (odProgFill) {
          const pct = Math.min(100, (Number(st.elapsed_s || 0) / 60.0) * 100);
          odProgFill.style.width = pct.toFixed(1) + '%';
          odProgFill.classList.toggle('rev', isRevGear);
        }
        if (odProgText) {
          odProgText.textContent = `${Number(st.elapsed_s || 0).toFixed(1)}s · ${Number(st.lpm || 0).toFixed(2)} LPM`;
        }

        // 5 KPIs: Flat-Bottom GT Steering Wheel, Laps, Off-Track, Time, 240-deg GT Speedometer
        const whl = Number(st.commanded_wheel ?? 50);
        const spd = Number(st.commanded_speed ?? 0);
        const deg = ((whl - 50.0) / 50.0) * 65.0;
        const wg = document.getElementById('odSteerWheelG');
        if (wg) wg.style.transform = `rotate(${deg.toFixed(1)}deg)`;
        document.getElementById('odWheelVal').textContent = Math.round(whl) + '%';

        const spdMag = Math.max(0, Math.min(100, Math.abs(spd)));
        const ndl = document.getElementById('odSpeedNeedle');
        if (ndl) {
          const ndeg = -120.0 + (spdMag / 100.0) * 240.0;
          ndl.setAttribute('transform', `rotate(${ndeg.toFixed(1)} 100 92)`);
        }
        const progArc = document.getElementById('odSpdProgArc');
        if (progArc) {
          const endDeg = 150.0 + (spdMag / 100.0) * 240.0;
          progArc.setAttribute('d', spdMag > 0.5 ? _odArcPath(100, 92, 62, 150, endDeg) : '');
          progArc.setAttribute('stroke', isRevGear ? 'url(#odRevProgGrad)' : 'url(#speedProgGrad)');
        }
        const spdCard = document.getElementById('odSpeedCard');
        if (spdCard) spdCard.classList.toggle('rev-card', isRevGear);

        const spdEl = document.getElementById('odSpeedVal');
        if (spdEl) {
          const capNow = st.config && st.config.speed_cap != null ? Math.round(Number(st.config.speed_cap)) : null;
          if (isRevGear) {
            spdEl.textContent = (spd < 0 ? spd.toFixed(1) : '0.0') + '%';
            spdEl.setAttribute('fill', '#ffb020');
          } else {
            spdEl.textContent = Math.round(spd) + '%';
            spdEl.setAttribute('fill', '#eef2f7');
          }
          if (capNow !== null) {
            const capEl = document.getElementById('odCapSub');
            if (capEl) {
              capEl.textContent = (isRevGear ? 'REV Cap ' : 'Cap ') + capNow + '%';
              capEl.setAttribute('fill', isRevGear ? '#ffb020' : '#00d4ff');
            }
          }
        }

        document.getElementById('odLapsVal').textContent = String(st.laps ?? 0);
        const offEl = document.getElementById('odOffVal');
        if (offEl) {
          const offCnt = Number(st.off_track_events ?? 0);
          offEl.textContent = String(offCnt);
          offEl.style.color = offCnt > 0 ? 'var(--red)' : 'var(--green)';
        }
        document.getElementById('odTimeVal').textContent = Number(st.elapsed_s ?? 0).toFixed(1) + 's';

        const badge = document.getElementById('odFsmBadge');
        if (badge) {
          const fsmTxt = st.fsm_state || 'IDLE';
          badge.textContent = fsmTxt === 'IDLE' ? 'READY' : fsmTxt;
          badge.className = 'fsm-chip' + (
            fsmTxt === 'DRIVING' ? ' live'
            : fsmTxt === 'SAFETY_PAUSE' ? ' paused'
            : fsmTxt === 'E_STOP' ? ' estop' : ''
          );
        }

        // Action button states
        const btnStart = document.getElementById('odBtnStart');
        const btnEstop = document.getElementById('odBtnEstop');
        const btnDl = document.getElementById('odBtnDownloadZip');
        if (btnStart) btnStart.disabled = st.fsm_state === 'DRIVING' || st.fsm_state === 'E_STOP';
        if (btnEstop) {
          const isEstop = st.fsm_state === 'E_STOP';
          btnEstop.classList.toggle('latched', isEstop);
          btnEstop.innerHTML = isEstop ? '<span>↺ CLEAR E-STOP (SPACE)</span>' : '<span>🛑 E-STOP (SPACE)</span>';
        }

        odExportReady = !!st.export_ready;
        odLastExportId = st.last_export_id || null;
        if (btnDl) btnDl.disabled = !(odExportReady && odLastExportId);
        if (odExportReady && odLastExportId && odLastExportId !== odPrevExportId) {
          odPrevExportId = odLastExportId;
          _v2Toast('Run saved — ZIP ready to download');
        }

        const btnCw = document.getElementById('odBtnCw');
        const btnCcw = document.getElementById('odBtnCcw');
        if (btnCw) btnCw.classList.toggle('mode-applied', odDirection === 'cw');
        if (btnCcw) btnCcw.classList.toggle('mode-applied', odDirection === 'ccw');

        const calPill = document.getElementById('odCalPill');
        if (calPill) {
          calPill.textContent = st.has_calibration ? '● Cal: Ready' : '● Cal: Required';
          calPill.style.color = st.has_calibration ? 'var(--green)' : 'var(--amber)';
        }

        const fpvEl = document.getElementById('odFpvStatus');
        if (fpvEl) {
          fpvEl.textContent = fpvInfo.label;
          fpvEl.style.color = st.fpv_recording ? 'var(--green)'
            : (fpvInfo.offline ? 'var(--amber)' : 'var(--text-secondary)');
        }

        const msgEl = document.getElementById('odStatusMsg');
        if (msgEl) {
          msgEl.textContent = st.last_message || 'Ready';
          msgEl.className = 'v2-status-line' + (
            st.fsm_state === 'E_STOP' || st.fsm_state === 'SAFETY_PAUSE' ? ' warn'
            : st.fsm_state === 'DRIVING' ? ' ok' : ''
          );
        }
      } catch (e) {} finally {
        odStatusInFlight = false;
      }
    }
    setInterval(refreshOverheadDriveStatus, 260);

    // Full scoped keyboard shortcuts strictly for Overhead Drive tab + Escape closes Quick Guide
    window.addEventListener('keydown', (e) => {
      const helpModal = document.getElementById('v2HelpModal');
      if (helpModal && !helpModal.classList.contains('hidden') && (e.code === 'Escape' || e.key === 'Escape')) {
        e.preventDefault();
        e.stopPropagation();
        v2ToggleHelpModal(false);
        return;
      }
      if (window.activeTab !== 'overhead-drive') return;
      if (e.ctrlKey || e.altKey || e.metaKey) return;
      const tag = (document.activeElement && document.activeElement.tagName || '').toUpperCase();
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      const code = e.code || '';
      const key = (e.key || '').toLowerCase();
      if (code === 'Space' || key === ' ') {
        e.preventDefault();
        e.stopPropagation();
        if (document.activeElement && document.activeElement.blur) document.activeElement.blur();
        odToggleEstop();
      } else if (code === 'Enter' || key === 'enter') {
        e.preventDefault();
        e.stopPropagation();
        if (document.activeElement && document.activeElement.blur) document.activeElement.blur();
        // Enter starts ONLY from IDLE (never bypasses latched E_STOP!)
        if (odFsmState === 'IDLE') odStartDrive();
      } else if (code === 'KeyR' || key === 'r') {
        e.preventDefault();
        e.stopPropagation();
        odPost('/api/overhead_drive/reset', {});
      } else if (code === 'Escape' || key === 'escape') {
        e.preventDefault();
        e.stopPropagation();
        odFinishRun();
      } else if (key === '+' || key === '=' || code === 'NumpadAdd') {
        e.preventDefault();
        e.stopPropagation();
        odBumpSpeedCap(+1);
      } else if (key === '-' || key === '_' || code === 'NumpadSubtract') {
        e.preventDefault();
        e.stopPropagation();
        odBumpSpeedCap(-1);
      } else if (code === 'KeyX' || key === 'x') {
        e.preventDefault();
        e.stopPropagation();
        if (odMode === 'sim') odToggleSimSpeed();
      } else if (code === 'KeyD' || key === 'd') {
        e.preventDefault();
        e.stopPropagation();
        if (odFsmState === 'IDLE' || odFsmState === 'E_STOP') {
          odSetDirection(odDirection === 'cw' ? 'ccw' : 'cw');
        }
      } else if (code === 'KeyG' || key === 'g') {
        e.preventDefault();
        e.stopPropagation();
        odSetGear(odGear === 'R' ? 'D' : 'R');
      }
    }, true);

