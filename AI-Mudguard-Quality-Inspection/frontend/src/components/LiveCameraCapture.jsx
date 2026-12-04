import React, { useEffect, useRef, useState } from 'react';
import { Camera, Circle, Radio, RefreshCw, Square, Video, X } from 'lucide-react';
import { CAMERA_VIEWS } from '../data/mockParts';

const VIEW_LABELS = { side: 'Side', front: 'Front', top: 'Top' };

function stopStreams(streams) {
  Object.values(streams).forEach((stream) => stream?.getTracks().forEach((track) => track.stop()));
}

function captureFrame(video, partId, view) {
  if (!video?.videoWidth || !video?.videoHeight) {
    throw new Error(`${VIEW_LABELS[view]} camera is still preparing a frame. Try again in a moment.`);
  }

  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);

  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error(`Could not capture the ${VIEW_LABELS[view]} camera frame.`));
        return;
      }
      resolve(new File([blob], `part_${partId}_cam_${view}.png`, { type: 'image/png' }));
    }, 'image/png');
  });
}

function sampleFrame(video) {
  if (!video?.videoWidth || !video?.videoHeight) return null;
  const canvas = document.createElement('canvas');
  canvas.width = 32;
  canvas.height = 24;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data;
  const sample = new Uint8Array(canvas.width * canvas.height);
  for (let index = 0; index < sample.length; index += 1) {
    const offset = index * 4;
    sample[index] = Math.round((rgba[offset] * 0.299) + (rgba[offset + 1] * 0.587) + (rgba[offset + 2] * 0.114));
  }
  return sample;
}

function baselineDelta(video, baseline) {
  const current = sampleFrame(video);
  if (!current || !baseline || current.length !== baseline.length) return 0;
  let difference = 0;
  for (let index = 0; index < current.length; index += 1) difference += Math.abs(current[index] - baseline[index]);
  return difference / current.length / 255;
}

export function LiveCameraCapture({ partId, onInspect, isInspecting, onClose, canInspect = true }) {
  const [devices, setDevices] = useState([]);
  const [selectedDevices, setSelectedDevices] = useState({ side: '', front: '', top: '' });
  const [mode, setMode] = useState('multi');
  const [streams, setStreams] = useState({});
  const [captures, setCaptures] = useState({});
  const [currentViewIndex, setCurrentViewIndex] = useState(0);
  const [isDiscovering, setIsDiscovering] = useState(false);
  const [error, setError] = useState('');
  const [continuousEnabled, setContinuousEnabled] = useState(false);
  const [emptyBaselineReady, setEmptyBaselineReady] = useState(false);
  const [frameDelta, setFrameDelta] = useState(0);
  const [motionThreshold, setMotionThreshold] = useState(0.08);
  const [stabilizationMs, setStabilizationMs] = useState(300);
  const [cooldownMs, setCooldownMs] = useState(10000);
  const [scanIntervalMs, setScanIntervalMs] = useState(500);
  const [cameraDiagnostics, setCameraDiagnostics] = useState({});
  const [dryRunResult, setDryRunResult] = useState('');
  const [autoState, setAutoState] = useState('IDLE_SCANNING');
  const [partsPerMinute, setPartsPerMinute] = useState(0);
  const baselineRef = useRef({});
  const autoRef = useRef({ state: 'IDLE_SCANNING', since: 0, absentFrames: 0, busy: false, recentParts: [], awaitingExit: false });
  const autoPartCounter = useRef(0);
  const videoRefs = useRef({});
  const viewsComplete = CAMERA_VIEWS.every((view) => captures[view]);
  const currentView = CAMERA_VIEWS[currentViewIndex];
  const isConnected = Object.keys(streams).length > 0;

  const setMachineState = (state) => {
    autoRef.current.state = state;
    autoRef.current.since = Date.now();
    setAutoState(state);
  };

  const captureEmptyBaseline = () => {
    if (mode !== 'multi' || !isConnected) return;
    const baseline = Object.fromEntries(CAMERA_VIEWS.map((view) => [view, sampleFrame(videoRefs.current[view])]));
    if (CAMERA_VIEWS.some((view) => !baseline[view])) {
      setError('Wait for all three camera streams before recording the empty-fixture baseline.');
      return;
    }
    baselineRef.current = baseline;
    setEmptyBaselineReady(true);
    setError('');
  };

  useEffect(() => {
    if (!continuousEnabled || !emptyBaselineReady || !isConnected || mode !== 'multi' || !canInspect) return undefined;
    const timer = window.setInterval(async () => {
      if (autoRef.current.busy) return;
      const deltas = CAMERA_VIEWS.map((view) => baselineDelta(videoRefs.current[view], baselineRef.current[view]));
      const delta = Math.max(...deltas);
      setFrameDelta(delta);
      const occupied = delta >= motionThreshold;
      const now = Date.now();
      const machine = autoRef.current;

      if (machine.state === 'IDLE_SCANNING' && occupied && !machine.awaitingExit) {
        machine.absentFrames = 0;
        setMachineState('STABILIZING');
      } else if (machine.state === 'STABILIZING') {
        if (!occupied) setMachineState('IDLE_SCANNING');
        else if (now - machine.since >= stabilizationMs) setMachineState('CAPTURING_AND_INSPECTING');
      } else if (machine.state === 'CAPTURING_AND_INSPECTING') {
        machine.busy = true;
        try {
          const sequence = ++autoPartCounter.current;
          const autoId = `${partId}-AUTO-${String(sequence).padStart(4, '0')}`;
          const captures = Object.fromEntries(await Promise.all(CAMERA_VIEWS.map(async (view) => [
            view, await captureFrame(videoRefs.current[view], autoId, view),
          ])));
          const succeeded = await onInspect({ partId: autoId, files: captures });
          if (succeeded === false) throw new Error('Automatic inspection failed; line auto-trigger paused for review.');
          machine.recentParts = [...machine.recentParts.filter((at) => now - at < 60000), now];
          setPartsPerMinute(machine.recentParts.length);
          machine.absentFrames = 0;
          machine.awaitingExit = true;
          setMachineState('COOLDOWN');
        } catch (cause) {
          setError(cause.message || 'Automatic capture failed.');
          setContinuousEnabled(false);
          setMachineState('IDLE_SCANNING');
        } finally {
          machine.busy = false;
        }
      } else if (machine.state === 'COOLDOWN') {
        machine.absentFrames = occupied ? 0 : machine.absentFrames + 1;
        if (machine.absentFrames >= 3) {
          machine.awaitingExit = false;
          setMachineState('IDLE_SCANNING');
        } else if (now - machine.since >= cooldownMs) {
          // Release the cooldown timer but retain the exit lock so one parked part cannot retrigger.
          setMachineState('IDLE_SCANNING');
        }
      }
    }, scanIntervalMs);
    return () => window.clearInterval(timer);
  }, [continuousEnabled, emptyBaselineReady, isConnected, mode, canInspect, motionThreshold, stabilizationMs, cooldownMs, scanIntervalMs, streams, partId, onInspect]);

  useEffect(() => {
    CAMERA_VIEWS.forEach((view) => {
      const video = videoRefs.current[view];
      const stream = mode === 'single' ? streams.single : streams[view];
      if (video && stream && video.srcObject !== stream) {
        video.srcObject = stream;
        video.play().catch(() => {});
      }
    });
  }, [streams, mode]);

  useEffect(() => () => stopStreams(streams), [streams]);

  useEffect(() => {
    if (!isConnected) { setCameraDiagnostics({}); return undefined; }
    let animationFrame = 0;
    const counters = Object.fromEntries(CAMERA_VIEWS.map((view) => [view, { lastTime: -1, frames: 0, startedAt: performance.now() }]));
    let lastPublish = performance.now();
    const sample = (now) => {
      const next = {};
      CAMERA_VIEWS.forEach((view) => {
        const video = videoRefs.current[mode === 'single' ? 'side' : view];
        const stream = mode === 'single' ? streams.single : streams[view];
        const track = stream?.getVideoTracks?.()[0];
        const deviceId = track?.getSettings?.().deviceId;
        const frame = sampleFrame(video);
        const counter = counters[view];
        if (video?.currentTime && video.currentTime !== counter.lastTime) {
          counter.frames += 1;
          counter.lastTime = video.currentTime;
        }
        const settings = track?.getSettings?.() || {};
        const mean = frame?.length ? frame.reduce((sum, value) => sum + value, 0) / frame.length : null;
        const histogram = frame ? Array.from({ length: 8 }, (_, bin) => frame.filter((value) => Math.min(7, Math.floor(value / 32)) === bin).length) : [];
        next[view] = {
          label: devices.find((device) => device.deviceId === deviceId)?.label || track?.label || 'Camera label unavailable',
          width: video?.videoWidth || settings.width || 0,
          height: video?.videoHeight || settings.height || 0,
          fps: Math.round((counter.frames * 1000) / Math.max(1, now - counter.startedAt)),
          mean,
          histogram,
        };
      });
      if (now - lastPublish >= 500) { setCameraDiagnostics(next); lastPublish = now; }
      animationFrame = requestAnimationFrame(sample);
    };
    animationFrame = requestAnimationFrame(sample);
    return () => cancelAnimationFrame(animationFrame);
  }, [isConnected, mode, streams, devices]);

  const runTriggerDryRun = async () => {
    const started = performance.now();
    setDryRunResult('Stabilizing fixture and capturing sample frames…');
    await new Promise((resolve) => window.setTimeout(resolve, stabilizationMs));
    try {
      const entries = await Promise.all(CAMERA_VIEWS.map(async (view) => [
        view, await captureFrame(videoRefs.current[mode === 'single' ? 'side' : view], `DRY-RUN-${Date.now()}`, view),
      ]));
      const elapsed = Math.round(performance.now() - started);
      const message = `Dry run complete: ${entries.length} frame(s), ${elapsed} ms total latency. Nothing was submitted to the inspection API.`;
      console.info('[camera dry run]', { elapsedMs: elapsed, frames: entries.length, submitted: false });
      setDryRunResult(message);
    } catch (cause) {
      setDryRunResult(`Dry run failed: ${cause.message || 'camera frame unavailable'}`);
    }
  };

  const discoverCameras = async () => {
    setError('');
    if (!navigator.mediaDevices?.getUserMedia || !navigator.mediaDevices?.enumerateDevices) {
      setError('Live camera access is unavailable in this browser. Use HTTPS or localhost in a supported browser.');
      return;
    }
    setIsDiscovering(true);
    try {
      // Request permission from this user action so camera names can be listed.
      const permissionStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      permissionStream.getTracks().forEach((track) => track.stop());
      const cameraDevices = (await navigator.mediaDevices.enumerateDevices()).filter(
        (device) => device.kind === 'videoinput'
      );
      if (!cameraDevices.length) throw new Error('No camera was found. Connect a camera and try again.');
      const seeded = {};
      CAMERA_VIEWS.forEach((view, index) => {
        seeded[view] = cameraDevices[Math.min(index, cameraDevices.length - 1)].deviceId;
      });
      setDevices(cameraDevices);
      setSelectedDevices(seeded);
      setMode(cameraDevices.length >= 3 ? 'multi' : 'single');
    } catch (cause) {
      setError(cause.name === 'NotAllowedError'
        ? 'Camera access was blocked. Allow camera access in the browser, then try again.'
        : cause.message || 'Could not find the camera.');
    } finally {
      setIsDiscovering(false);
    }
  };

  const connectCameras = async () => {
    setError('');
    setCaptures({});
    setCurrentViewIndex(0);
    stopStreams(streams);
    setStreams({});
    const nextStreams = {};
    try {
      if (mode === 'single') {
        nextStreams.single = await navigator.mediaDevices.getUserMedia({
          video: { deviceId: { exact: selectedDevices.side || devices[0]?.deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
      } else {
        const selectedIds = CAMERA_VIEWS.map((view) => selectedDevices[view]);
        if (new Set(selectedIds).size !== CAMERA_VIEWS.length) {
          throw new Error('Select three different camera devices, or choose one-camera capture.');
        }
        for (const view of CAMERA_VIEWS) {
          nextStreams[view] = await navigator.mediaDevices.getUserMedia({
            video: { deviceId: { exact: selectedDevices[view] }, width: { ideal: 1280 }, height: { ideal: 720 } },
            audio: false,
          });
        }
      }
      setStreams(nextStreams);
    } catch (cause) {
      stopStreams(nextStreams);
      setError(cause.name === 'NotReadableError'
        ? 'A camera is already in use or could not start. Close other camera apps and try again.'
        : cause.message || 'Could not start the selected cameras.');
    }
  };

  const disconnectCameras = () => {
    setContinuousEnabled(false);
    setEmptyBaselineReady(false);
    baselineRef.current = {};
    setMachineState('IDLE_SCANNING');
    stopStreams(streams);
    setStreams({});
  };

  const captureView = async (view) => {
    try {
      setError('');
      const file = await captureFrame(videoRefs.current[view], partId, view);
      setCaptures((previous) => ({ ...previous, [view]: file }));
      if (mode === 'single' && currentViewIndex < CAMERA_VIEWS.length - 1) {
        setCurrentViewIndex((index) => index + 1);
      }
    } catch (cause) {
      setError(cause.message);
    }
  };

  const captureAll = async () => {
    try {
      setError('');
      const entries = await Promise.all(
        CAMERA_VIEWS.map(async (view) => [view, await captureFrame(videoRefs.current[view], partId, view)])
      );
      setCaptures(Object.fromEntries(entries));
    } catch (cause) {
      setError(cause.message);
    }
  };

  const runInspection = async () => {
    if (!viewsComplete || !canInspect) return;
    try {
      const succeeded = await onInspect({ partId, files: captures });
      if (succeeded === false) return;
      disconnectCameras();
      onClose();
    } catch (cause) {
      setError(cause.message || 'Inspection failed.');
    }
  };

  const chooseDevice = (view, deviceId) => {
    setSelectedDevices((previous) => ({ ...previous, [view]: deviceId }));
  };

  return (
    <section className="bg-white border border-[#E2E8F0] rounded-md p-4 space-y-4" aria-label="Live camera inspection">
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <span className="w-8 h-8 rounded border border-[#E2E8F0] bg-[#F8FAFC] flex items-center justify-center text-[#0F172A]">
            <Video className="w-4 h-4" />
          </span>
          <div>
            <h3 className="text-sm font-semibold text-[#0F172A]">Live camera inspection</h3>
            <p className="text-xs text-[#64748B] mt-0.5">Capture side, front, and top views, then run one fused part inspection.</p>
          </div>
        </div>
        <button type="button" onClick={() => { disconnectCameras(); onClose(); }} aria-label="Close live camera" className="p-1 text-[#64748B] hover:text-[#0F172A]">
          <X className="w-4 h-4" />
        </button>
      </div>

      {!devices.length && (
        <div className="rounded border border-[#E2E8F0] bg-[#F8FAFC] p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="text-xs text-[#475569]">Camera preview stays off until you start it. Allow camera access when your browser asks.</div>
          <button type="button" onClick={discoverCameras} disabled={isDiscovering} className="inline-flex items-center justify-center gap-2 px-3 py-2 rounded bg-[#0F172A] text-white text-xs font-medium disabled:opacity-50">
            <Camera className="w-3.5 h-3.5" /> {isDiscovering ? 'Finding cameras…' : 'Find cameras'}
          </button>
        </div>
      )}

      {devices.length > 0 && !isConnected && (
        <div className="space-y-3">
          <div className="flex flex-wrap gap-2">
            <button type="button" onClick={() => setMode('multi')} disabled={devices.length < 3} title={devices.length < 3 ? 'Connect three cameras to use simultaneous capture' : undefined} className={`px-3 py-2 border rounded text-xs font-medium disabled:opacity-40 ${mode === 'multi' ? 'bg-[#0F172A] text-white border-[#0F172A]' : 'border-[#E2E8F0] text-[#475569]'}`}>
              Three-camera capture
            </button>
            <button type="button" onClick={() => setMode('single')} className={`px-3 py-2 border rounded text-xs font-medium ${mode === 'single' ? 'bg-[#0F172A] text-white border-[#0F172A]' : 'border-[#E2E8F0] text-[#475569]'}`}>
              One camera, reposition part
            </button>
          </div>
          {mode === 'multi' ? (
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              {CAMERA_VIEWS.map((view) => (
                <label key={view} className="text-[11px] font-medium text-[#64748B] uppercase tracking-wide">
                  {VIEW_LABELS[view]} camera
                  <select value={selectedDevices[view]} onChange={(event) => chooseDevice(view, event.target.value)} className="mt-1 block w-full text-xs normal-case font-normal border border-[#E2E8F0] bg-white rounded px-2.5 py-2 text-[#0F172A]">
                    {devices.map((device, index) => <option key={device.deviceId} value={device.deviceId}>{device.label || `Camera ${index + 1}`}</option>)}
                  </select>
                </label>
              ))}
            </div>
          ) : (
            <label className="block max-w-sm text-[11px] font-medium text-[#64748B] uppercase tracking-wide">
              Camera used for all three angles
              <select value={selectedDevices.side} onChange={(event) => chooseDevice('side', event.target.value)} className="mt-1 block w-full text-xs normal-case font-normal border border-[#E2E8F0] bg-white rounded px-2.5 py-2 text-[#0F172A]">
                {devices.map((device, index) => <option key={device.deviceId} value={device.deviceId}>{device.label || `Camera ${index + 1}`}</option>)}
              </select>
            </label>
          )}
          <button type="button" onClick={connectCameras} className="inline-flex items-center gap-2 px-3 py-2 rounded bg-[#0F172A] text-white text-xs font-medium">
            <Radio className="w-3.5 h-3.5" /> Connect live camera{mode === 'multi' ? 's' : ''}
          </button>
        </div>
      )}

      {isConnected && (
        <>
          <details className="border border-slate-200 rounded p-3">
            <summary className="cursor-pointer text-xs font-semibold text-slate-800">Hardware Setup &amp; Calibration</summary>
            <div className="mt-3 space-y-3">
              <p className="text-[11px] text-slate-500">Check negotiated camera modes and fixture lighting before enabling continuous inspection.</p>
              <div className="grid gap-2 md:grid-cols-3">
                {CAMERA_VIEWS.map((view) => {
                  const diagnostic = cameraDiagnostics[view] || {};
                  const dark = diagnostic.mean !== null && diagnostic.mean !== undefined && diagnostic.mean < 40;
                  const glare = diagnostic.mean !== null && diagnostic.mean !== undefined && diagnostic.mean > 235;
                  const actualView = mode === 'single' ? 'side' : view;
                  return <div key={view} className="rounded border border-slate-200 p-2 text-[11px] space-y-1">
                    <strong>{VIEW_LABELS[view]}: {diagnostic.label || 'Waiting for camera…'}</strong>
                    <div>Negotiated: {diagnostic.width || 0} × {diagnostic.height || 0} · {diagnostic.fps || 0} FPS</div>
                    <div>Mean luminance: {diagnostic.mean == null ? '—' : diagnostic.mean.toFixed(1)} / 255</div>
                    {diagnostic.histogram?.length > 0 && <div className="flex h-3 items-end gap-px" aria-label={`${VIEW_LABELS[view]} luminance histogram`}>
                      {diagnostic.histogram.map((count, index) => <span key={index} title={`Luminance bin ${index + 1}: ${count}`} className={`flex-1 ${index === 0 ? 'bg-indigo-500' : index === 7 ? 'bg-amber-500' : 'bg-slate-400'}`} style={{ height: `${Math.max(8, (count / Math.max(...diagnostic.histogram, 1)) * 100)}%` }} />)}
                    </div>}
                    {dark && <div role="status" className="text-rose-700">Underexposed: mean below 40.</div>}
                    {glare && <div role="status" className="text-amber-700">Glare risk: mean above 235.</div>}
                    {!dark && !glare && diagnostic.mean != null && <div className="text-emerald-700">Mean luminance in target range.</div>}
                    {mode === 'single' && view !== actualView && <span className="sr-only">Uses the same single camera.</span>}
                  </div>;
                })}
              </div>
              <label className="block text-[11px]">Motion threshold: {(motionThreshold * 100).toFixed(0)}%
                <input aria-label="Motion threshold" className="block w-full" type="range" min="0.03" max="0.25" step="0.01" value={motionThreshold} onChange={(event) => setMotionThreshold(Number(event.target.value))} disabled={continuousEnabled} />
              </label>
              <label className="block text-[11px]">Stabilization: {stabilizationMs} ms
                <input aria-label="Stabilization time" className="block w-full" type="range" min="100" max="2000" step="50" value={stabilizationMs} onChange={(event) => setStabilizationMs(Number(event.target.value))} disabled={continuousEnabled} />
              </label>
              <label className="block text-[11px]">Cooldown: {cooldownMs} ms
                <input aria-label="Cooldown time" className="block w-full" type="range" min="1000" max="30000" step="500" value={cooldownMs} onChange={(event) => setCooldownMs(Number(event.target.value))} disabled={continuousEnabled} />
              </label>
              <div className="flex flex-wrap items-center gap-2">
                <button type="button" onClick={runTriggerDryRun} className="px-3 py-2 border rounded text-xs">Test Trigger Timing (Dry Run)</button>
                {dryRunResult && <span role="status" className="text-[11px] text-slate-600">{dryRunResult}</span>}
              </div>
            </div>
          </details>
          {mode === 'multi' && (
            <div className="border border-slate-200 rounded p-3 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <strong>Continuous line inspection</strong>
                <span className="font-mono px-2 py-1 rounded bg-slate-100">{autoState}</span>
                <span>Frame delta {(frameDelta * 100).toFixed(1)}%</span>
                <span>Parts/min {partsPerMinute}</span>
              </div>
              <label className="flex items-center gap-2 text-xs">Scan interval
                <select value={scanIntervalMs} onChange={(event) => setScanIntervalMs(Number(event.target.value))} disabled={continuousEnabled} className="border rounded px-2 py-1">
                  <option value={250}>250 ms</option><option value={500}>500 ms</option><option value={1000}>1000 ms</option>
                </select>
              </label>
              <div className="flex flex-wrap gap-2">
                <button type="button" onClick={captureEmptyBaseline} disabled={continuousEnabled} className="px-3 py-2 border rounded text-xs">Capture empty-fixture baseline</button>
                {!continuousEnabled ? (
                  <button type="button" onClick={() => { if (emptyBaselineReady && canInspect) { setError(''); setMachineState('IDLE_SCANNING'); setContinuousEnabled(true); } }} disabled={!emptyBaselineReady || !canInspect} className="px-3 py-2 rounded bg-emerald-700 text-white text-xs disabled:opacity-40">Start line auto-trigger</button>
                ) : (
                  <button type="button" onClick={() => { setContinuousEnabled(false); setMachineState('IDLE_SCANNING'); }} className="px-3 py-2 rounded bg-rose-700 text-white text-xs font-bold">Pause Line Auto-Trigger</button>
                )}
                {!canInspect && <span className="text-xs text-rose-700">Backend unavailable. Live auto-inspection is disabled.</span>}
              </div>
              <p className="text-[11px] text-slate-500">Requires three fixed cameras and a clear empty-fixture baseline. Verify the threshold on the actual station before enabling.</p>
            </div>
          )}
          <div className={`grid gap-3 ${mode === 'multi' ? 'grid-cols-1 md:grid-cols-3' : 'grid-cols-1'}`}>
            {mode === 'multi' ? CAMERA_VIEWS.map((view) => (
              <div key={view} className="overflow-hidden border border-[#E2E8F0] rounded">
                <div className="flex items-center justify-between px-3 py-2 bg-[#F8FAFC] border-b border-[#E2E8F0]">
                  <span className="text-xs font-semibold text-[#0F172A]">{VIEW_LABELS[view]}</span>
                  <span className={`text-[10px] font-mono ${captures[view] ? 'text-[#10B981]' : 'text-[#64748B]'}`}>{captures[view] ? 'FRAME READY' : 'LIVE'}</span>
                </div>
                <video ref={(element) => { videoRefs.current[view] = element; }} muted playsInline className="w-full aspect-video bg-[#0F172A] object-contain" />
              </div>
            )) : (
              <div className="max-w-2xl overflow-hidden border border-[#E2E8F0] rounded">
                <div className="flex items-center justify-between px-3 py-2 bg-[#F8FAFC] border-b border-[#E2E8F0]">
                  <span className="text-xs font-semibold text-[#0F172A]">Live single camera</span>
                  <span className="text-[10px] font-mono text-[#64748B]">ANGLE {currentViewIndex + 1} OF 3</span>
                </div>
                <video ref={(element) => { videoRefs.current.side = element; }} muted playsInline className="w-full aspect-video bg-[#0F172A] object-contain" />
              </div>
            )}
          </div>

          {mode === 'single' && (
            <div className="flex flex-wrap items-center gap-2">
              {CAMERA_VIEWS.map((view, index) => (
                <span key={view} className={`inline-flex items-center gap-1.5 px-2 py-1 rounded border text-[11px] ${captures[view] ? 'bg-emerald-50 border-emerald-200 text-emerald-800' : index === currentViewIndex ? 'bg-amber-50 border-amber-200 text-amber-800' : 'bg-white border-[#E2E8F0] text-[#64748B]'}`}>
                  {captures[view] ? '✓' : `${index + 1}.`} {VIEW_LABELS[view]}
                </span>
              ))}
              {!viewsComplete && <span className="text-xs text-[#64748B]">Position the part for {VIEW_LABELS[currentView]} before capture.</span>}
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex gap-2">
              {mode === 'multi' ? (
                <button type="button" onClick={captureAll} disabled={isInspecting} className="inline-flex items-center gap-1.5 px-3 py-2 border border-[#E2E8F0] rounded text-xs font-medium text-[#0F172A] hover:bg-[#F8FAFC] disabled:opacity-50">
                  <Circle className="w-3.5 h-3.5 text-[#E11D48]" /> Capture all views
                </button>
              ) : (
                <button type="button" onClick={() => captureView(currentView)} disabled={isInspecting || viewsComplete} className="inline-flex items-center gap-1.5 px-3 py-2 border border-[#E2E8F0] rounded text-xs font-medium text-[#0F172A] hover:bg-[#F8FAFC] disabled:opacity-50">
                  <Circle className="w-3.5 h-3.5 text-[#E11D48]" /> Capture {VIEW_LABELS[currentView]}
                </button>
              )}
              <button type="button" onClick={connectCameras} disabled={isInspecting} className="inline-flex items-center gap-1.5 px-3 py-2 border border-[#E2E8F0] rounded text-xs text-[#475569] disabled:opacity-50">
                <RefreshCw className="w-3.5 h-3.5" /> Reconnect
              </button>
              <button type="button" onClick={disconnectCameras} disabled={isInspecting} className="inline-flex items-center gap-1.5 px-3 py-2 border border-[#E2E8F0] rounded text-xs text-[#475569] disabled:opacity-50">
                <Square className="w-3 h-3" /> Stop cameras
              </button>
            </div>
            <button type="button" onClick={runInspection} disabled={!viewsComplete || isInspecting || !canInspect} className="px-4 py-2 rounded bg-[#0F172A] text-white text-xs font-medium disabled:opacity-40">
              {isInspecting ? 'Inspecting frames…' : 'Inspect 3 captured views'}
            </button>
          </div>
        </>
      )}

      {error && <div role="alert" className="px-3 py-2 rounded border border-rose-200 bg-rose-50 text-xs text-rose-800">{error}</div>}
      <p className="text-[11px] text-[#64748B]">Captured frames are sent to the configured inspection API. If the backend is unavailable, no live verdict is generated.</p>
    </section>
  );
}
