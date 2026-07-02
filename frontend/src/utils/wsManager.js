/**
 * Module-level WebSocket singleton.
 * Created once on import — survives React StrictMode double-invoke and
 * multiple useWebSocket() callers without creating duplicate sockets.
 */

// Use the same host as the page — Vite's dev proxy forwards /ws → ws://localhost:8000
const WS_URL = import.meta.env.VITE_WS_URL || `ws://${window.location.host}`
export const CLIENT_ID = `client_${Date.now()}`

let _ws = null
let _reconnectTimer = null
let _reconnectDelay = 1000   // ms — doubles on each failure, resets on success
const _listeners = new Set()

function _notify(event, payload) {
  _listeners.forEach(fn => { try { fn(event, payload) } catch {} })
}

export function subscribe(fn) {
  _listeners.add(fn)
  return () => _listeners.delete(fn)
}

export function getReadyState() {
  return _ws?.readyState ?? WebSocket.CLOSED
}

export function connect() {
  if (_ws?.readyState === WebSocket.CONNECTING || _ws?.readyState === WebSocket.OPEN) return
  clearTimeout(_reconnectTimer)

  _ws = new WebSocket(`${WS_URL}/ws/${CLIENT_ID}`)

  _ws.onopen = () => {
    _reconnectDelay = 1000   // reset backoff on successful connection
    _notify('open', null)
  }
  _ws.onerror = () => _notify('error', null)
  _ws.onclose = () => {
    _notify('close', null)
    // Exponential backoff: 1s → 2s → 4s → 8s → 16s → max 30s
    _reconnectTimer = setTimeout(connect, _reconnectDelay)
    _reconnectDelay = Math.min(_reconnectDelay * 2, 30000)
  }
  _ws.onmessage = (e) => {
    try { _notify('message', JSON.parse(e.data)) } catch {}
  }
}

export function send(msg) {
  if (_ws?.readyState === WebSocket.OPEN) {
    _ws.send(JSON.stringify(msg))
    return true
  }
  return false
}

// Boot the socket immediately on module load
connect()
