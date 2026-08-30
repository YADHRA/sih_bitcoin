// Thin axios wrapper for the FastAPI backend (Contract D + /map).
// baseURL defaults to /api, which the Vite dev server proxies to :8000.
// Every request carries the static bearer token from VITE_API_KEY.

import axios from 'axios';

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE || '/api',
  timeout: 20000,
});

api.interceptors.request.use((config) => {
  const key = import.meta.env.VITE_API_KEY;
  if (key) config.headers.Authorization = `Bearer ${key}`;
  return config;
});

// Normalise every failure to { status, message } so pages can render one path.
function wrap(promise) {
  return promise.then((r) => r.data).catch((err) => {
    const status = err.response?.status ?? 0;
    const detail = err.response?.data?.detail;
    const message =
      detail ||
      (status === 401
        ? 'Unauthorized - set VITE_API_KEY in frontend/.env to the backend API_KEY.'
        : status === 0
          ? 'Cannot reach the API. Is the backend running on :8000?'
          : err.message);
    throw { status, message };
  });
}

export const getAlerts = () => wrap(api.get('/alerts'));
export const getEntity = (id) => wrap(api.get(`/entity/${encodeURIComponent(id)}`));
export const getGraph = (id) => wrap(api.get(`/graph/${encodeURIComponent(id)}`));
export const getMap = () => wrap(api.get('/map'));
export const getEvaluation = () => wrap(api.get('/evaluation'));

export default api;
