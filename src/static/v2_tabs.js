/* V2 Extension Tabs: Overhead Smart Referee & Overhead Autonomous Drive */

    function _detachMjpeg(img) {
      if (!img) return;
      if (img.getAttribute('src')) {
        img.src = '';
        img.removeAttribute('src');
      }
    }

    window.activeTab = 'live';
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
    if (typeof refreshStatus === 'function') refreshStatus();
  } else {
    _detachMjpeg(mainImg);
    if (name === 'referee') {
      _detachMjpeg(odImg);
      _detachMjpeg(pipImg);
      loadRefereeCameras();
      refreshRefereeStatus();
    } else if (name === 'overhead-drive') {
      _detachMjpeg(refImg);
      if (odIsRunning) _setOdStreamVisible(true);
      refreshOverheadDriveStatus();
    }
  }
}

function showRefSubtab(name, btn) {
      document.querySelectorAll('.ref-subpanel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.ref-subbtn').forEach(b => b.classList.remove('active'));
      document.getElementById('ref-sub-' + name).classList.add('active');
      btn.classList.add('active');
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

    function refOnSourceChange() {
      if (refIsRunning) {
        refStartWorker();
      }
    }

    async function refStartWorker() {
      const src = document.getElementById('refSource').value;
      document.getElementById('refPerfMeta').textContent = 'CONNECTING...';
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
        } else {
          refIsRunning = true;
          _setRefStreamVisible(true);
          const srcSel = document.getElementById('refSource');
          if (srcSel) {
            srcSel.dataset.vids = '';
          }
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
        document.getElementById('refToolHint').textContent = 'Mode: Passive Monitor';
        refPost('/api/referee/view_mode', { view_mode: 'topdown' });
      }
    }

    function _sendBrushEvent(ev) {
      const now = performance.now();
      if (now - refLastBrushTs < 45) return;
      refLastBrushTs = now;
      const stage = document.getElementById('refStage');
      const rect = stage.getBoundingClientRect();
      const x = ((ev.clientX - rect.left) / rect.width) * 640.0;
      const y = ((ev.clientY - rect.top) / rect.height) * 360.0;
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
      const stage = document.getElementById('refStage');
      const rect = stage.getBoundingClientRect();
      const x = ((ev.clientX - rect.left) / rect.width) * 640.0;
      const y = ((ev.clientY - rect.top) / rect.height) * 360.0;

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
      const toolB = document.getElementById('toolSampleB');
      if (toolB) toolB.style.display = participantMode === 'solo' ? 'none' : '';
      const cfg = {
        participant_mode: participantMode,
        race_mode: raceMode,
        win_condition: winCond,
        target_laps: winCond === 'laps' ? Number(winVal) : 3,
        race_duration_s: winCond === 'timed' ? Number(winVal) : 60.0,
        off_track_threshold_pct: offPct / 100.0,
        parallax_margin_px: parallax,
        off_track_debounce_frames: debounce,
        fg_only_single_car: fgOnlyEl ? fgOnlyEl.checked : false,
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
        _setRefStreamVisible(refIsRunning);
        const meta = document.getElementById('refPerfMeta');
        const stateTag = st.race_state && st.race_state !== 'IDLE' ? ` | ${st.race_state}` : '';
        meta.textContent = st.running
          ? `${st.source} | ${st.fps} FPS (${st.proc_ms}ms) | ${st.race_elapsed_s.toFixed(1)}s${stateTag}`
          : 'OFFLINE';

        const msgEl = document.getElementById('refStatusMsg');
        if (msgEl) msgEl.textContent = st.last_message || 'Ready';

        const expEl = document.getElementById('refExportBadge');
        const cleanExportId = st.last_export_id
          ? String(st.last_export_id).split(/[\\/]/).pop()
          : null;
        if (expEl && cleanExportId !== refLastExportId) {
          refLastExportId = cleanExportId;
          if (cleanExportId) {
            expEl.innerHTML = `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">📁 ${cleanExportId}</span>` +
              `<button id="btnRefDownloadZip" class="ref-btn accent" style="flex:0 0 auto;padding:4px 8px;" onclick="refDownloadExport()">⬇ Download ZIP</button>`;
            expEl.style.display = 'flex';
          } else {
            expEl.innerHTML = '';
            expEl.style.display = 'none';
          }
        }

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

        // Update compact calibration readiness dots
        const setDot = (id, ok) => {
          const el = document.getElementById(id);
          if (el) el.style.color = ok ? 'var(--accent)' : 'var(--muted)';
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
    let odExportReady = false;
    let odStatusInFlight = false;

    function _setOdStreamVisible(live) {
      const img = document.getElementById('odVideo');
      const pipImg = document.getElementById('odFpvPipImg');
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
      if (pipImg) {
        if (live && window.activeTab === 'overhead-drive' && fpvStreamOn) {
          if (!String(pipImg.getAttribute('src') || '').includes('/overhead_drive/fpv_pip_feed')) {
            pipImg.src = '/overhead_drive/fpv_pip_feed?t=' + Date.now();
          }
        } else {
          _detachMjpeg(pipImg);
        }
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
      if (bSim) bSim.classList.toggle('mode-applied', !isLive);
      if (bLive) bLive.classList.toggle('mode-applied', isLive);
      if (bMult) {
        bMult.style.display = isLive ? 'none' : '';
        bMult.textContent = `[X] ${odSimMult}x`;
        bMult.classList.toggle('mode-applied', !isLive && odSimMult >= 2);
      }
      const camRow = document.getElementById('odCamRow');
      if (camRow) camRow.style.display = isLive ? 'flex' : 'none';
      if (isLive) odPopulateCameras();
      const row = document.getElementById('odLatencyRow');
      const sl = document.getElementById('odSlLatency');
      if (row) {
        row.style.opacity = isLive ? '0.38' : '1';
        row.style.pointerEvents = isLive ? 'none' : '';
      }
      if (sl) sl.disabled = isLive;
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

    async function odSetGear(gear) {
      const target = String(gear).toUpperCase() === 'R' ? 'R' : 'D';
      const data = await odPost('/api/overhead_drive/config', { config: { gear: target } });
      if (data && data.rejected) {
        const msgEl = document.getElementById('odStatusMsg');
        if (msgEl && data.message) {
          msgEl.textContent = data.message;
          msgEl.className = 'ref-cal-feedback warn';
        }
        return data;
      }
      if (data && data.config) {
        odSyncGearUi(data.config.gear || target, odFsmState);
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
      const refTabBtn = Array.from(document.querySelectorAll('.v2-tab-btn')).find(b => b.textContent.includes('Overhead Referee'));
      if (refTabBtn) showTab('referee', refTabBtn);
      const calBtn = document.getElementById('btnRefSubCal');
      if (calBtn) showRefSubtab('cal', calBtn);
    }

    function odApplyConfig() {
      const cap = Number(document.getElementById('odSlSpeedCap').value);
      const la = Number(document.getElementById('odSlLookahead').value);
      const gain = Number(document.getElementById('odSlGain').value);
      const lat = Number(document.getElementById('odSlLatency').value);
      const recFpv = !!document.getElementById('odChkRecFpv').checked;
      const fpvStream = !!(document.getElementById('odChkFpvStream') && document.getElementById('odChkFpvStream').checked);
      if (!fpvStream) {
        _detachMjpeg(document.getElementById('odFpvPipImg'));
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
        _setOdStreamVisible(odIsRunning);

        const meta = document.getElementById('odPerfMeta');
        meta.textContent = st.running
          ? `${st.mode.toUpperCase()} | ${odGear} | ${st.control_fps} Hz | ${Number(st.vision_latency_ms || 0).toFixed(0)}ms`
          : 'OFFLINE';

        const hint = document.getElementById('odStageHint');
        if (hint) {
          hint.textContent = st.fsm_state === 'DRIVING'
            ? `DRIVING [${odGear}] (${odDirection.toUpperCase()}) | ${Number(st.lpm || 0).toFixed(1)} LPM | Owner: ${st.control_owner}`
            : st.stop_reason
              ? `${st.fsm_state}: ${st.stop_reason}`
              : `Mode: ${st.fsm_state} [${odGear}] — Verify ${odDirection.toUpperCase()} arrows, press Enter to Start`;
        }

        // 5 KPIs: Steering, Laps, Off-Track, Time, Speed
        const whl = Number(st.commanded_wheel ?? 50);
        const spd = Number(st.commanded_speed ?? 0);
        const deg = ((whl - 50.0) / 50.0) * 65.0;
        const wg = document.getElementById('odSteerWheelG');
        if (wg) wg.style.transform = `rotate(${deg.toFixed(1)}deg)`;
        document.getElementById('odWheelVal').textContent = Math.round(whl) + '%';

        const ndl = document.getElementById('odSpeedNeedle');
        if (ndl) {
          const ndeg = -90.0 + (Math.max(0, Math.min(100, Math.abs(spd))) / 100.0) * 180.0;
          ndl.style.transform = `rotate(${ndeg.toFixed(1)}deg)`;
        }
        const spdEl = document.getElementById('odSpeedVal');
        if (spdEl) {
          const capNow = st.config && st.config.speed_cap != null ? Math.round(Number(st.config.speed_cap)) : null;
          if (odGear === 'R') {
            spdEl.textContent = (spd < 0 ? spd.toFixed(1) : '0.0') + '%';
            spdEl.style.color = '#fbbf24';
          } else {
            spdEl.textContent = Math.round(spd) + '%';
            spdEl.style.color = '';
          }
          if (capNow !== null) {
            document.getElementById('odCapSub').textContent = (odGear === 'R' ? 'REV Cap ' : 'Cap ') + capNow + '%';
          }
        }

        document.getElementById('odLapsVal').textContent = String(st.laps ?? 0);
        document.getElementById('odOffVal').textContent = String(st.off_track_events ?? 0);
        document.getElementById('odTimeVal').textContent = Number(st.elapsed_s ?? 0).toFixed(1) + 's';

        const badge = document.getElementById('odFsmBadge');
        if (badge) {
          badge.textContent = st.fsm_state || 'IDLE';
          badge.className = 'badge' + (
            st.fsm_state === 'DRIVING' ? ' live'
            : st.fsm_state === 'SAFETY_PAUSE' ? ' paused' : ''
          );
          if (st.fsm_state === 'E_STOP') {
            badge.style.color = '#fecaca';
            badge.style.borderColor = 'var(--danger)';
            badge.style.background = 'rgba(239,68,68,0.22)';
          } else {
            badge.style.color = '';
            badge.style.borderColor = '';
            badge.style.background = '';
          }
        }

        // Action button states
        const btnStart = document.getElementById('odBtnStart');
        const btnEstop = document.getElementById('odBtnEstop');
        const btnDl = document.getElementById('odBtnDownloadZip');
        if (btnStart) btnStart.disabled = st.fsm_state === 'DRIVING' || st.fsm_state === 'E_STOP';
        if (btnEstop) btnEstop.textContent = st.fsm_state === 'E_STOP' ? 'Clear E-STOP' : 'E-STOP';

        odExportReady = !!st.export_ready;
        odLastExportId = st.last_export_id || null;
        if (btnDl) btnDl.disabled = !(odExportReady && odLastExportId);

        const btnCw = document.getElementById('odBtnCw');
        const btnCcw = document.getElementById('odBtnCcw');
        if (btnCw) btnCw.classList.toggle('mode-applied', odDirection === 'cw');
        if (btnCcw) btnCcw.classList.toggle('mode-applied', odDirection === 'ccw');

        const calPill = document.getElementById('odCalPill');
        if (calPill) {
          calPill.textContent = st.has_calibration ? '● Cal: Ready' : '● Cal: Required';
          calPill.style.color = st.has_calibration ? 'var(--accent)' : 'var(--warn)';
        }

        const fpvEl = document.getElementById('odFpvStatus');
        if (fpvEl) {
          const fpvTxt = st.fpv_recording_status || st.fpv_status || 'OFF';
          fpvEl.textContent = fpvTxt;
          fpvEl.style.color = st.fpv_recording ? 'var(--accent)'
            : (fpvTxt !== 'OFF' ? 'var(--warn)' : 'var(--muted)');
        }

        const msgEl = document.getElementById('odStatusMsg');
        if (msgEl) {
          msgEl.textContent = st.last_message || 'Ready';
          msgEl.className = 'ref-cal-feedback' + (
            st.fsm_state === 'E_STOP' || st.fsm_state === 'SAFETY_PAUSE' ? ' warn'
            : st.fsm_state === 'DRIVING' ? ' ok' : ''
          );
        }
      } catch (e) {} finally {
        odStatusInFlight = false;
      }
    }
    setInterval(refreshOverheadDriveStatus, 260);

    // Full scoped keyboard shortcuts strictly for Overhead Drive tab
    window.addEventListener('keydown', (e) => {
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

