async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status}: ${txt}`);
  }
  return res.json();
}

function selectedModel() {
  return document.getElementById("model-select").value;
}

function renderAlerts(alerts) {
  const body = document.getElementById("alerts-body");
  if (!alerts.length) {
    body.innerHTML = '<tr><td colspan="4" style="color:var(--muted);">No alerts opened yet. Seek near F1/F3 or advance replay.</td></tr>';
    return;
  }
  body.innerHTML = alerts.map((a) => `
    <tr>
      <td>
        <div><strong>${a.opened_at}</strong></div>
        <div style="color:var(--muted);font-size:11px;">Last: ${a.last_seen_at} (${a.hit_count} hits)</div>
        <span class="badge b-${a.zone_label}">${a.zone_label}${a.matched_episode_id ? " · " + a.matched_episode_id : ""}</span>
      </td>
      <td>${a.peak_score.toFixed(3)} / ${a.threshold.toFixed(3)}</td>
      <td>
        <div>${a.explanation}</div>
        <div style="color:var(--muted);font-size:11px;margin-top:3px;">Sensors: ${a.top_sensors.join(", ")}</div>
        ${a.reviewer_note ? `<div style="color:#7dd3fc;font-size:11px;margin-top:3px;">Note (${a.reviewed_by}): ${a.reviewer_note}</div>` : ""}
      </td>
      <td>
        <span class="badge b-${a.status}">${a.status}</span>
        <div class="mini-actions">
          <button onclick="reviewAlert('${a.alert_id}', 'confirmed_fault')">Confirm Fault</button>
          <button onclick="reviewAlert('${a.alert_id}', 'false_positive')">False Positive</button>
          <button onclick="draftWorkOrder('${a.alert_id}', '${a.dedup_key}', '${a.top_sensors.join(",")}')">Draft WO</button>
        </div>
      </td>
    </tr>
  `).join("");
}

function renderWorkOrders(wos, hist) {
  const woBody = document.getElementById("wo-body");
  if (!wos.length) {
    woBody.innerHTML = '<tr><td colspan="3" style="color:var(--muted);">No simulated work orders drafted yet.</td></tr>';
  } else {
    woBody.innerHTML = wos.map((w) => `
      <tr>
        <td><strong>${w.title}</strong><div style="font-size:11px;color:var(--muted);">${w.work_order_id} · ${w.advisory_notice}</div></td>
        <td><span class="badge b-${w.status}">${w.priority} / ${w.status}</span></td>
        <td>
          <div>${w.recommended_action}</div>
          <div class="mini-actions">
            <button onclick="setWoStatus('${w.work_order_id}', 'approved')">Approve</button>
            <button onclick="setWoStatus('${w.work_order_id}', 'completed')">Complete</button>
          </div>
        </td>
      </tr>
    `).join("");
  }

  const hBody = document.getElementById("history-body");
  hBody.innerHTML = hist.slice(0, 20).map((h) => `
    <tr>
      <td style="font-size:11px;color:var(--muted);">${h.created_at}</td>
      <td><code>${h.event_type}</code></td>
      <td>${h.summary}</td>
    </tr>
  `).join("");
}

function renderBenchmark(bench) {
  const body = document.getElementById("benchmark-body");
  if (!bench.available) {
    body.innerHTML = '<tr><td colspan="8" style="color:var(--muted);">Benchmark report not generated yet.</td></tr>';
    return;
  }
  const order = ["zscore", "isolation_forest", "autoencoder"];
  body.innerHTML = order.filter((k) => bench.models[k]).map((k) => {
    const m = bench.models[k];
    return `
      <tr>
        <td><strong>${m.model_name}</strong></td>
        <td>${m.episodes_detected_confirmed}/${m.total_episodes} (${(m.episode_recall_confirmed * 100).toFixed(0)}%)</td>
        <td>${m.episodes_detected_with_precursor}/${m.total_episodes}</td>
        <td>${m.false_alarms_per_day_outside_buffer.toFixed(3)} / day</td>
        <td>${m.time_under_alarm_pct.toFixed(2)}% (${m.time_under_alarm_hours.toFixed(1)}h)</td>
        <td>${m.alerts_opened_after_hysteresis_dedup} (${m.raw_above_threshold_windows})</td>
        <td>${m.p50_scoring_latency_ms.toFixed(3)} / ${m.p95_scoring_latency_ms.toFixed(3)} ms</td>
        <td>${m.replay_throughput_windows_per_sec.toFixed(0)} win/s</td>
      </tr>
    `;
  }).join("");
}

function renderCharts(tsData) {
  const windows = tsData.windows || [];
  const episodes = tsData.failure_episodes || [];
  if (!windows.length) {
    Plotly.newPlot("health-chart", [], {
      title: { text: "Advance replay to populate asset health timeline", font: { color: "#92a4bf", size: 13 } },
      paper_bgcolor: "#131c2b", plot_bgcolor: "#0b111b",
    }, { responsive: true });
    Plotly.purge("sensor-chart");
    return;
  }

  const x = windows.map((w) => w.end_time);
  const scores = windows.map((w) => w.score);
  const thr = windows.map((w) => w.threshold);

  const shapes = [];
  const minX = x[0];
  const maxX = x[x.length - 1];
  for (const ep of episodes) {
    if (ep.end_time >= minX && ep.start_time <= maxX) {
      shapes.push({
        type: "rect", xref: "x", yref: "paper",
        x0: ep.start_time < minX ? minX : ep.start_time,
        x1: ep.end_time > maxX ? maxX : ep.end_time,
        y0: 0, y1: 1,
        fillcolor: "rgba(248, 113, 113, 0.18)", line: { width: 1, color: "#f87171" },
      });
    }
  }

  Plotly.newPlot("health-chart", [
    { x, y: scores, type: "scatter", mode: "lines", name: "Anomaly Score", line: { color: "#38bdf8", width: 2 } },
    { x, y: thr, type: "scatter", mode: "lines", name: "Calibrated Threshold", line: { color: "#fbbf24", dash: "dash", width: 1.5 } },
  ], {
    margin: { t: 28, r: 20, b: 32, l: 48 },
    paper_bgcolor: "#131c2b", plot_bgcolor: "#0b111b",
    font: { color: "#cbd5e1", size: 11 },
    xaxis: { gridcolor: "#1f2c42", range: [minX, maxX] },
    yaxis: { title: "Score", gridcolor: "#1f2c42" },
    shapes,
    legend: { orientation: "h", y: 1.12 },
  }, { responsive: true });

  const tp2 = windows.map((w) => w.sensor_means.TP2);
  const dv = windows.map((w) => w.sensor_means.DV_pressure);
  const oil = windows.map((w) => w.sensor_means.Oil_temperature);
  Plotly.newPlot("sensor-chart", [
    { x, y: tp2, type: "scatter", mode: "lines", name: "TP2 (bar)", line: { color: "#34d399" } },
    { x, y: dv, type: "scatter", mode: "lines", name: "DV_pressure (bar)", line: { color: "#f472b6" } },
    { x, y: oil, type: "scatter", mode: "lines", name: "Oil_temperature (degC)", yaxis: "y2", line: { color: "#fb923c" } },
  ], {
    margin: { t: 24, r: 48, b: 32, l: 48 },
    paper_bgcolor: "#131c2b", plot_bgcolor: "#0b111b",
    font: { color: "#cbd5e1", size: 11 },
    xaxis: { gridcolor: "#1f2c42" },
    yaxis: { title: "Pressure (bar)", gridcolor: "#1f2c42" },
    yaxis2: { title: "Oil Temp (degC)", overlaying: "y", side: "right" },
    legend: { orientation: "h", y: 1.14 },
  }, { responsive: true });
}

async function refreshAll() {
  const [health, ov, ts, alerts, wos, hist, bench] = await Promise.all([
    api("/api/health"),
    api("/api/overview"),
    api("/api/timeseries?limit=240"),
    api("/api/alerts"),
    api("/api/work-orders"),
    api("/api/history"),
    api("/api/benchmark"),
  ]);

  document.getElementById("health-pill").textContent = health.model_bundle_ready ? "Model Bundle Ready" : "Training Required";
  const rs = ov.replay_state;
  document.getElementById("kpi-cursor").textContent = `Win #${rs.cursor_window_index} (${rs.total_windows_replayed} replayed)`;
  document.getElementById("kpi-cursor-ts").textContent = rs.last_timestamp || "Not started";
  document.getElementById("kpi-alerts").textContent = `${rs.total_alerts_opened} / ${rs.total_alerts_deduplicated}`;
  document.getElementById("kpi-active-alert").textContent = rs.active_alert_id ? `Active: ${rs.active_alert_id}` : "No active alert";
  document.getElementById("kpi-wo").textContent = String(ov.counts.work_orders_total);
  if (ov.ingestion_summary) {
    const jit = ov.ingestion_summary.jitter_stats;
    document.getElementById("kpi-data").textContent = `${ov.ingestion_summary.clean_row_count.toLocaleString()} rows`;
    document.getElementById("kpi-jitter").textContent = `p50=${jit.dt_p50_s}s (${jit.nominal_hz} Hz) · ${jit.gap_count_gt_max} gaps`;
  }

  renderCharts(ts);
  renderAlerts(alerts);
  renderWorkOrders(wos, hist);
  renderBenchmark(bench);
}

window.reviewAlert = async (alertId, status) => {
  await api(`/api/alerts/${alertId}/review`, {
    method: "POST",
    body: JSON.stringify({ status, reviewer: "operator-ui", note: `Marked ${status} from console` }),
  });
  await refreshAll();
};

window.draftWorkOrder = async (alertId, dedupKey, sensors) => {
  await api("/api/work-orders", {
    method: "POST",
    body: JSON.stringify({
      alert_id: alertId,
      idempotency_key: `manual-wo:${dedupKey}`,
      title: `Manual APU Inspection (${sensors})`,
      priority: "high",
      subsystem: "APU Air Compressor",
      recommended_action: `Operator-initiated inspection for ${sensors} alert ${alertId}.`,
      created_by: "operator-ui",
    }),
  });
  await refreshAll();
};

window.setWoStatus = async (woId, status) => {
  await api(`/api/work-orders/${woId}/status`, {
    method: "POST",
    body: JSON.stringify({ status, note: "Updated via dashboard" }),
  });
  await refreshAll();
};

document.getElementById("btn-step-25").onclick = async () => {
  await api("/api/replay/run", { method: "POST", body: JSON.stringify({ steps: 25, model_name: selectedModel() }) });
  await refreshAll();
};
document.getElementById("btn-step-100").onclick = async () => {
  await api("/api/replay/run", { method: "POST", body: JSON.stringify({ steps: 100, model_name: selectedModel() }) });
  await refreshAll();
};
document.getElementById("btn-seek-f1").onclick = async () => {
  await api(`/api/replay/seek/F1?hours_before=6&model_name=${selectedModel()}`, { method: "POST" });
  await api("/api/replay/run", { method: "POST", body: JSON.stringify({ steps: 80, model_name: selectedModel() }) });
  await refreshAll();
};
document.getElementById("btn-seek-f3").onclick = async () => {
  await api(`/api/replay/seek/F3?hours_before=6&model_name=${selectedModel()}`, { method: "POST" });
  await api("/api/replay/run", { method: "POST", body: JSON.stringify({ steps: 80, model_name: selectedModel() }) });
  await refreshAll();
};
document.getElementById("btn-reset").onclick = async () => {
  await api(`/api/replay/reset?model_name=${selectedModel()}`, { method: "POST" });
  await refreshAll();
};

refreshAll().catch((e) => {
  document.getElementById("health-pill").textContent = "Error: " + e.message;
});
