/**
 * websocket.js — manages the single WebSocket connection to the backend.
 * Supports token-by-token streaming and structured agent_update messages.
 */
import { WS_URL, WS_PATH } from "./config.js";

class WebSocketManager {
  constructor() {
    this._ws       = null;
    this._clientId = `client_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    this._handlers = new Map(); // type → [callbacks]
    this._reconnectTimer = null;
  }

  get clientId() { return this._clientId; }

  connect() {
    if (this._ws && this._ws.readyState <= WebSocket.OPEN) return;
    this._ws = new WebSocket(`${WS_URL}${WS_PATH}/${this._clientId}`);

    this._ws.onopen = () => {
      clearTimeout(this._reconnectTimer);
      this._emit("__connected__", {});
    };

    this._ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        this._emit(msg.type, msg);
        this._emit("*", msg); // wildcard — catch-all listeners
      } catch {}
    };

    this._ws.onclose = () => {
      this._emit("__disconnected__", {});
      // Reconnect after 3 seconds
      this._reconnectTimer = setTimeout(() => this.connect(), 3000);
    };

    this._ws.onerror = () => {
      this._emit("__error__", {});
    };
  }

  disconnect() {
    clearTimeout(this._reconnectTimer);
    if (this._ws) { this._ws.close(); this._ws = null; }
  }

  send(payload) {
    if (this._ws && this._ws.readyState === WebSocket.OPEN) {
      this._ws.send(JSON.stringify(payload));
      return true;
    }
    return false;
  }

  on(type, callback) {
    if (!this._handlers.has(type)) this._handlers.set(type, []);
    this._handlers.get(type).push(callback);
    return () => this.off(type, callback); // returns unsubscribe fn
  }

  off(type, callback) {
    const arr = this._handlers.get(type);
    if (arr) this._handlers.set(type, arr.filter(cb => cb !== callback));
  }

  _emit(type, data) {
    (this._handlers.get(type) || []).forEach(cb => { try { cb(data); } catch {} });
  }

  get isConnected() {
    return this._ws && this._ws.readyState === WebSocket.OPEN;
  }
}

// Singleton
export const wsManager = new WebSocketManager();
