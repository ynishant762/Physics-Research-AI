import { useEffect, useRef, useCallback } from 'react'
import type { WSMessage } from '@/types'

type Handler = (msg: WSMessage) => void

const WS_URL = `ws://${window.location.host}/ws`

let globalSocket: WebSocket | null = null
const handlers = new Map<string, Set<Handler>>()
let reconnectTimer: ReturnType<typeof setTimeout> | null = null

function getClientId() {
  let id = sessionStorage.getItem('pai-client-id')
  if (!id) {
    id = `client_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`
    sessionStorage.setItem('pai-client-id', id)
  }
  return id
}

function dispatch(msg: WSMessage) {
  handlers.get(msg.type)?.forEach((h) => h(msg))
  handlers.get('*')?.forEach((h) => h(msg))
}

function connect() {
  if (globalSocket?.readyState === WebSocket.OPEN) return
  const clientId = getClientId()
  globalSocket = new WebSocket(`${WS_URL}/${clientId}`)

  globalSocket.onmessage = (ev) => {
    try { dispatch(JSON.parse(ev.data)) } catch { /* ignore */ }
  }

  globalSocket.onclose = () => {
    if (reconnectTimer) clearTimeout(reconnectTimer)
    reconnectTimer = setTimeout(connect, 3000)
  }
}

// Initialize connection eagerly
connect()

export function useWebSocket(type: string | string[], handler: Handler) {
  const handlerRef = useRef(handler)
  handlerRef.current = handler

  const stable = useCallback((msg: WSMessage) => handlerRef.current(msg), [])

  useEffect(() => {
    const types = Array.isArray(type) ? type : [type]
    types.forEach((t) => {
      if (!handlers.has(t)) handlers.set(t, new Set())
      handlers.get(t)!.add(stable)
    })
    return () => {
      types.forEach((t) => handlers.get(t)?.delete(stable))
    }
  }, [type, stable])
}

export function wsSend(payload: unknown) {
  if (globalSocket?.readyState === WebSocket.OPEN) {
    globalSocket.send(JSON.stringify(payload))
    return true
  }
  return false
}
