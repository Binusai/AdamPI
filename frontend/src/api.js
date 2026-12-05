const JSON_HEADERS = { "Content-Type": "application/json" };

async function request(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (body.detail && typeof body.detail === "object") {
        detail = body.detail.reason || JSON.stringify(body.detail);
      } else {
        detail = JSON.stringify(body);
      }
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return res.json();
}

export function fetchHealth() {
  return request("/api/health");
}

export function executeQuery(payload) {
  return request("/api/execute", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });
}

export function fetchRecentTelemetry(limit = 25) {
  return request(`/api/telemetry/recent?limit=${limit}`);
}

export function fetchPolicyState() {
  return request("/api/policy/state");
}

export function resetPolicyAndCache() {
  return request("/api/policy/reset", { method: "POST" });
}

export function fetchLatestBenchmark() {
  return request("/api/benchmark/latest");
}

export function runBenchmark(payload) {
  return request("/api/benchmark/run", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });
}

export function fetchLatestVqibcBenchmark() {
  return request("/api/benchmark/vqibc/latest");
}

export function runVqibcBenchmark(payload) {
  return request("/api/benchmark/vqibc", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });
}

export function runLiveProbe(payload) {
  return request("/api/benchmark/live-probe", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });
}

export function executeRawQuery(payload) {
  return request("/api/execute/raw", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });
}

export function fetchTokensSummary(limit = 50) {
  return request(`/api/tokens/summary?limit=${limit}`);
}

export function fetchKbInfo() {
  return request("/api/kb/info");
}

export function uploadKbDoc(payload) {
  return request("/api/kb/upload", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });
}
