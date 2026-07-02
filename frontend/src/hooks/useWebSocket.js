import { useEffect, useCallback } from 'react'
import { subscribe, send as wsSend, connect, CLIENT_ID } from '../utils/wsManager'
import { useStore } from '../utils/store'
import toast from 'react-hot-toast'

/**
 * Subscribe to the shared WS singleton and expose a send() helper.
 * Multiple callers share the same socket — no duplicate connections.
 */
export function useWebSocket() {
  const {
    setWsConnected,
    addAgentLog, setAgentStatus,
    appendStream, setStreaming,
    setResults,
    addThinkingEvent,
  } = useStore()

  useEffect(() => {
    const unsub = subscribe((event, payload) => {
      if (event === 'open')  { setWsConnected(true);  return }
      if (event === 'close') { setWsConnected(false); return }
      if (event === 'error') { setWsConnected(false); return }
      if (event === 'message') handleMessage(payload)
    })
    return unsub
  // Only run once per component mount — store actions are stable refs
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  function handleMessage(msg) {
    const { type, agent, status, message, data, token, done } = msg

    if (type === 'agent_update') {
      addAgentLog({ agent, status, message, data, ts: Date.now() })
      setAgentStatus(agent, status)
      addThinkingEvent(agent, status, message, data)

      if (status === 'done' && agent === 'director') {
        setResults(data)
        toast.success('Research complete!')
      }
      if (status === 'error') {
        toast.error(`${agent}: ${message}`)
      }
    }

    if (type === 'stream_token') {
      if (done) {
        setStreaming(false)
      } else {
        setStreaming(true)
        appendStream(token)
      }
    }
  }

  const send = useCallback((message) => {
    const ok = wsSend(message)
    if (!ok) {
      toast.error('Not connected to server. Retrying...')
      connect()
    }
    return ok
  }, [])

  return { send, clientId: CLIENT_ID }
}
