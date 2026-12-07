async function fetchJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

async function refreshAll() {
  try {
    const [health, signals, simStatus, simMetrics, detStatus, density] = await Promise.all([
      fetchJson("/health"),
      fetchJson("/api/signals/"),
      fetchJson("/api/simulation/status"),
      fetchJson("/api/simulation/metrics"),
      fetchJson("/api/detection/status"),
      fetchJson("/api/density/current"),
    ]);

    document.getElementById("badge-sim").textContent = `SUMO: ${health.simulation_mode}`;
    document.getElementById("badge-yolo").textContent = `YOLO: ${health.detection_mode}`;

    const st = signals.state || {};
    document.getElementById("phase-pill").textContent = st.phase_name || st.phase_state || "--";
    document.getElementById("ctrl-name").textContent = signals.active_controller || "--";
    document.getElementById("phase-timer").textContent = `${st.phase_elapsed_s ?? 0} s`;

    const appStates = st.approach_states || {};
    const perAppDensity = density.per_approach || {};
    for (const dir of ["North", "South", "East", "West"]) {
      const lightEl = document.getElementById(`light-${dir}`);
      const color = appStates[dir] || "RED";
      lightEl.className = `light ${color}`;

      const dInfo = perAppDensity[dir] || {};
      const cnt = dInfo.vehicle_count ?? 0;
      const cat = dInfo.density_category ?? "LOW";
      document.getElementById(`stat-${dir}`).textContent = `Count: ${cnt} | Density: ${cat}`;
    }

    const live = simStatus.live || {};
    document.getElementById("sim-status-pill").textContent = live.running
      ? `RUNNING (${live.active_scenario} / ${live.active_controller})`
      : "IDLE";

    const latest = simMetrics.latest_step;
    const lastRes = simMetrics.last_result;
    if (latest) {
      document.getElementById("m-step").textContent = latest.step;
      document.getElementById("m-veh").textContent = latest.vehicle_count;
      document.getElementById("m-wait").textContent = Number(latest.mean_waiting_time).toFixed(2);
      const qVals = Object.values(latest.queue_lengths || {});
      const avgQ = qVals.length ? qVals.reduce((a, b) => a + b, 0) / qVals.length : 0;
      document.getElementById("m-queue").textContent = avgQ.toFixed(2);
      document.getElementById("m-speed").textContent = Number(latest.mean_speed).toFixed(2);
      document.getElementById("m-tp").textContent = latest.throughput_so_far;
    } else if (lastRes) {
      document.getElementById("m-step").textContent = lastRes.duration_steps;
      document.getElementById("m-veh").textContent = lastRes.total_vehicles_inserted;
      document.getElementById("m-wait").textContent = Number(lastRes.mean_waiting_time_s).toFixed(2);
      document.getElementById("m-queue").textContent = Number(lastRes.mean_queue_length).toFixed(2);
      document.getElementById("m-speed").textContent = Number(lastRes.mean_speed_ms).toFixed(2);
      document.getElementById("m-tp").textContent = lastRes.total_throughput;
    }

    // M7.2 Before/After comparison vs fixed-time from M5 experiments (fallback to baseline_comparison)
    const m5 = simMetrics.m5_experiments;
    const baBody = document.querySelector("#before-after-table tbody");
    if (baBody && m5 && m5.comparison) {
      baBody.innerHTML = "";
      for (const [scen, ctrls] of Object.entries(m5.comparison)) {
        const fw = ctrls.fixed_time?.mean_waiting_time_s?.mean ?? 0;
        const aw = ctrls.adaptive?.mean_waiting_time_s?.mean ?? 0;
        const pct = fw > 0 ? ((fw - aw) / fw) * 100 : null;
        const redText = pct === null ? "-" : (pct >= 0 ? `-${pct.toFixed(1)}%` : `+${Math.abs(pct).toFixed(1)}%`);
        const fe = ctrls.fixed_time?.emergency_delay_s?.mean ?? 0;
        const ae = ctrls.adaptive?.emergency_delay_s?.mean ?? 0;
        const emgText = (fe > 0 || ae > 0) ? `${fe.toFixed(2)}s -> ${ae.toFixed(2)}s` : "N/A";
        const tr = document.createElement("tr");
        tr.innerHTML = `<td>${scen}</td><td>${fw.toFixed(2)}</td><td>${aw.toFixed(2)}</td><td><strong>${redText}</strong></td><td>${emgText}</td>`;
        baBody.appendChild(tr);
      }
    }

    document.getElementById("det-status-pill").textContent = detStatus.model_loaded
      ? `YOLOv8n Ready (conf=${detStatus.conf_threshold})`
      : "Stub Mode (no weights)";

    const dBody = document.querySelector("#density-table tbody");
    dBody.innerHTML = "";
    for (const dir of ["North", "South", "East", "West"]) {
      const info = perAppDensity[dir] || {};
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${dir}</td>
        <td>${info.sumo_edge || "-"}</td>
        <td>${info.vehicle_count ?? 0}</td>
        <td>${info.density_veh_per_100m ?? 0}</td>
        <td>${info.queue_approx ?? 0}</td>
        <td>${info.density_category || "LOW"}</td>
        <td>${info.mean_confidence ?? "-"}</td>`;
      dBody.appendChild(tr);
    }
  } catch (err) {
    console.error("Dashboard refresh error:", err);
  }
}

async function switchController() {
  const name = document.getElementById("ctrl-select").value;
  await fetchJson(`/api/signals/controller?name=${encodeURIComponent(name)}`, { method: "POST" });
  refreshAll();
}

async function advanceSignal(seconds) {
  await fetchJson(`/api/signals/advance?seconds=${seconds}`, { method: "POST" });
  refreshAll();
}

async function resetSignal() {
  await fetchJson("/api/signals/reset", { method: "POST" });
  refreshAll();
}

async function startSimulation() {
  const scenario = document.getElementById("scenario-select").value;
  const controller = document.getElementById("ctrl-select").value;
  const max_steps = Number(document.getElementById("sim-steps").value) || 300;
  const fb = document.getElementById("sim-feedback");
  try {
    await fetchJson("/api/simulation/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario, controller, max_steps, log_every: 10, gui: false }),
    });
    fb.textContent = `Started ${scenario} with ${controller} (${max_steps} steps).`;
  } catch (err) {
    fb.textContent = `Simulation error: ${err.message}`;
  }
  refreshAll();
}

async function stopSimulation() {
  const fb = document.getElementById("sim-feedback");
  try {
    const res = await fetchJson("/api/simulation/stop", { method: "POST" });
    fb.textContent = res.message || "Stop requested.";
  } catch (err) {
    fb.textContent = `Stop error: ${err.message}`;
  }
  refreshAll();
}

async function runVideoDetection() {
  const video_path = document.getElementById("video-path").value.trim();
  const noise_level = document.getElementById("noise-level").value;
  const fb = document.getElementById("det-feedback");
  if (!video_path) {
    fb.textContent = "Please enter a valid video file path or webcam index ('0').";
    return;
  }
  fb.textContent = "Processing video...";
  try {
    const res = await fetchJson("/api/detection/video", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_path, noise_level, max_frames: 200, use_bytetrack: true }),
    });
    fb.textContent = `Processed ${res.summary.frames_processed} frames. Total unique tracked: ${res.summary.total_unique_tracked}`;
    refreshAll();
  } catch (err) {
    fb.textContent = `Error: ${err.message}`;
  }
}

refreshAll();
setInterval(refreshAll, 2500);
