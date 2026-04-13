/**
 * frontend/src/api/client.js
 * API client for the Omni-Engine Python backend.
 * Base URL defaults to the Dash/Flask server on port 8050.
 */

const BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8050";

/**
 * Fetch the full dashboard payload.
 * @returns {Promise<DashboardData>}
 */
export async function fetchDashboardData() {
  const res = await fetch(`${BASE_URL}/api/dashboard`);
  if (!res.ok) {
    throw new Error(`Dashboard API error: ${res.status} ${res.statusText}`);
  }
  return res.json();
}

/**
 * Lightweight health check.
 * @returns {Promise<boolean>}
 */
export async function checkHealth() {
  try {
    const res = await fetch(`${BASE_URL}/api/dashboard`);
    return res.ok;
  } catch {
    return false;
  }
}
