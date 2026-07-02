/**
 * Research Chat page — runs multi-agent research via WebSocket streaming.
 */
import { wsManager }    from "../js/websocket.js";
import { escHtml }      from "../js/app.js";
import { research }     from "../js/api.js";

const MODES = [
  { id: "literature_review",  icon: "bi-book",            label: "Literature review",   desc: "Search, read, and synthesize papers" },
  { id: "generate_paper",     icon: "bi-file-earmark-text", label: "Write research paper", desc: "Full structured paper from findings" },
  { id: "generate_hypotheses",icon: "bi-lightbulb",        label: "Generate hypotheses", desc: "Bridge concepts and find frontiers" },
];

let selectedMode   = "literature_review";
let streamingBubble = null;
let streamBuffer   = "";
let unsubscribers  = [];

export function render(container, { projectId }) {
  container.innerHTML = `
<div style="display:flex; gap:24px; height:calc(100vh - 112px)">

  <!-- Left panel: mode + input -->
  <div style="width:300px; flex-shrink:0; display:flex; flex-direction:column; gap:16px">

    <!-- Mode cards -->
    <div>
      <p class="form-label mb-2">Research mode</p>
      <div class="d-flex flex-column gap-2" id="mode-cards">
        ${MODES.map(m => `
        <div class="mode-card ${m.id === selectedMode ? "selected" : ""}" data-mode="${m.id}">
          <i class="bi ${m.icon} mode-icon"></i>
          <h6>${m.label}</h6>
          <p>${m.desc}</p>
        </div>`).join("")}
      </div>
    </div>

    <!-- Topic input -->
    <div>
      <label class="form-label" for="research-topic">Research topic</label>
      <textarea class="form-control" id="research-topic" rows="3"
        placeholder="e.g. quantum error correction in topological qubits"></textarea>
    </div>

    <!-- Max results -->
    <div>
      <label class="form-label" for="max-results">Max papers</label>
      <select class="form-select" id="max-results">
        <option value="5">5</option>
        <option value="10">10</option>
        <option value="20" selected>20</option>
        <option value="50">50</option>
      </select>
    </div>

    <button class="btn btn-primary" id="run-btn">
      <i class="bi bi-play-fill me-2"></i>Run research
    </button>

    <div id="run-error"></div>

    <!-- Recent tasks -->
    <div id="tasks-panel" style="flex:1; overflow-y:auto"></div>
  </div>

  <!-- Right panel: chat thread -->
  <div style="flex:1; display:flex; flex-direction:column; overflow:hidden">
    <div id="chat-thread" class="chat-thread" style="flex:1; overflow-y:auto; padding-right:4px">
      <!-- Empty state -->
      <div class="empty-state" id="chat-empty">
        <div class="empty-icon"><i class="bi bi-chat-dots"></i></div>
        <h5 class="serif">Start a research session</h5>
        <p>Choose a mode, enter a topic, and press Run research. Agents will stream their findings here in real time.</p>
      </div>
    </div>
  </div>

</div>`;

  // Mode card selection
  container.querySelectorAll(".mode-card").forEach(card => {
    card.addEventListener("click", () => {
      container.querySelectorAll(".mode-card").forEach(c => c.classList.remove("selected"));
      card.classList.add("selected");
      selectedMode = card.dataset.mode;
    });
  });

  // Run button
  container.querySelector("#run-btn").addEventListener("click", () => runResearch(container, projectId));

  // Load recent tasks
  loadRecentTasks(container, projectId);

  // Wire up WebSocket handlers
  wireWebSocket(container);

  return () => { unsubscribers.forEach(fn => fn()); unsubscribers = []; };
}

function wireWebSocket(container) {
  // Clear old subscriptions
  unsubscribers.forEach(fn => fn());
  unsubscribers = [];

  unsubscribers.push(
    wsManager.on("stream_token", msg => {
      hideEmpty(container);
      if (!streamingBubble) {
        streamingBubble = addBubble(container, "agent", "", true);
      }
      streamBuffer += msg.token || "";
      streamingBubble.innerHTML = escHtml(streamBuffer);
      if (msg.done) { streamingBubble.classList.remove("streaming"); streamingBubble = null; streamBuffer = ""; }
      scrollThread(container);
    }),

    wsManager.on("agent_update", msg => {
      hideEmpty(container);
      const text = `[${msg.agent || "agent"}] ${msg.message || msg.status || ""}`;
      addBubble(container, "system", text);
      scrollThread(container);
    }),

    wsManager.on("progress", msg => {
      const pct = msg.total ? Math.round((msg.progress / msg.total) * 100) : 0;
      const bar = container.querySelector("#progress-bar");
      if (bar) { bar.style.width = `${pct}%`; bar.textContent = `${pct}%`; }
    })
  );
}

async function runResearch(container, projectId) {
  const topic  = container.querySelector("#research-topic").value.trim();
  const maxRes = parseInt(container.querySelector("#max-results").value);
  const errEl  = container.querySelector("#run-error");
  errEl.innerHTML = "";

  if (!topic) {
    errEl.innerHTML = `<div class="inline-error mt-1"><i class="bi bi-exclamation-triangle"></i>Please enter a research topic.</div>`;
    return;
  }

  hideEmpty(container);
  addBubble(container, "user", topic);

  // Progress bar
  const progressHtml = `<div class="progress mb-2" style="height:4px; background:var(--surface-2)">
    <div class="progress-bar bg-accent" id="progress-bar" role="progressbar" style="width:0%"></div>
  </div>`;
  container.querySelector("#chat-thread").insertAdjacentHTML("beforeend", progressHtml);

  // Thinking indicator
  const thinkEl = document.createElement("div");
  thinkEl.className = "chat-msg agent";
  thinkEl.innerHTML = `<div class="chat-avatar"><i class="bi bi-robot"></i></div>
    <div class="chat-bubble">
      <span class="text-secondary" style="font-size:.8rem">Agents thinking…</span>
      <div class="thinking-dots mt-1"><span></span><span></span><span></span></div>
    </div>`;
  container.querySelector("#chat-thread").appendChild(thinkEl);
  scrollThread(container);

  // Send over WebSocket
  const sent = wsManager.send({
    action:      selectedMode,
    topic,
    project_id:  projectId,
    max_results: maxRes,
  });

  if (!sent) {
    thinkEl.remove();
    errEl.innerHTML = `<div class="inline-error mt-1"><i class="bi bi-exclamation-triangle"></i>Not connected to backend. Check that the server is running.</div>`;
    return;
  }

  // Remove thinking bubble when first token arrives (handled by stream_token listener)
  const removeThinker = wsManager.on("stream_token", () => {
    thinkEl.remove();
    container.querySelector(".progress")?.remove();
    removeThinker(); // self-unsubscribe
  });
  unsubscribers.push(removeThinker);

  // Also remove on agent_update if no streaming comes
  const removeOnUpdate = wsManager.on("agent_update", () => {
    if (thinkEl.parentNode) thinkEl.remove();
  });
  unsubscribers.push(removeOnUpdate);
}

function addBubble(container, role, text, streaming = false) {
  const thread = container.querySelector("#chat-thread");
  const div = document.createElement("div");
  div.className = `chat-msg ${role}`;
  const avatar = role === "user" ? "U" : role === "system" ? `<i class="bi bi-cpu"></i>` : `<i class="bi bi-robot"></i>`;
  const bubble = document.createElement("div");
  bubble.className = `chat-bubble${streaming ? " streaming" : ""}`;
  bubble.textContent = text;
  div.innerHTML = `<div class="chat-avatar">${avatar}</div>`;
  div.appendChild(bubble);
  thread.appendChild(div);
  return bubble;
}

function hideEmpty(container) {
  const empty = container.querySelector("#chat-empty");
  if (empty) empty.style.display = "none";
}

function scrollThread(container) {
  const thread = container.querySelector("#chat-thread");
  if (thread) thread.scrollTop = thread.scrollHeight;
}

async function loadRecentTasks(container, projectId) {
  const panel = container.querySelector("#tasks-panel");
  if (!panel) return;
  try {
    const tasks = await research.tasks(projectId, 5);
    if (!tasks.length) return;
    panel.innerHTML = `<p class="form-label mt-3 mb-1">Recent sessions</p>` +
      tasks.map(t => `
      <div class="card mb-2 p-2" style="font-size:.78rem">
        <span class="text-secondary">${escHtml(t.task_type || "")}</span>
        <span class="badge-accent mt-1 d-inline-block">${t.status || ""}</span>
      </div>`).join("");
  } catch { /* non-critical */ }
}
