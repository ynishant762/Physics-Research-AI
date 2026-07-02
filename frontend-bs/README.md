# PhysicsAI — Bootstrap Frontend

Zero-build, plug-and-play frontend for the PhysicsAI research platform.
Runs by serving static files — no npm, no webpack, no PostCSS.

## Quick start

1. Make sure the backend is running:
   ```
   cd backend
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

2. Serve this folder with any static file server. Options:

   **Python (built-in)**
   ```
   cd frontend-bs
   python -m http.server 4000
   # Open http://localhost:4000
   ```

   **Node `serve`**
   ```
   npx serve frontend-bs -p 4000
   ```

   **VS Code Live Server** — right-click `index.html` → Open with Live Server.

3. Open `http://localhost:4000` for the landing page, or `http://localhost:4000/app.html` for the app.

## Configuration

Edit `js/config.js` to point at a different backend:

```js
export const BASE_URL = "http://localhost:8000";   // change this
export const WS_URL   = "ws://localhost:8000";     // change this
```

That is the **only** file you need to edit for backend wiring.

## File structure

```
frontend-bs/
├── index.html          Landing page
├── app.html            App shell (all app pages)
├── styles/
│   └── main.css        Design tokens + all component styles
├── js/
│   ├── config.js       BASE_URL, WS_URL (one-line backend swap)
│   ├── api.js          All REST API calls
│   ├── websocket.js    WebSocket singleton (auto-reconnects)
│   └── app.js          Sidebar, router, project switcher, health check
└── pages/
    ├── research.js     Research chat (WebSocket streaming)
    ├── papers.js       Papers library
    ├── teaching.js     Teaching agent
    ├── math.js         Math solver (text + image upload)
    ├── simulation.js   Physics simulations + Chart.js visualization
    ├── verification.js Claim verification
    ├── hypotheses.js   Hypothesis generation + library
    ├── notebook.js     Persistent research notebook
    ├── upload.js       Paper + experimental data upload
    └── dashboard.js    System dashboard
```

## Tech stack

| Concern | Library | How loaded |
|---------|---------|-----------|
| CSS framework | Bootstrap 5.3 | CDN |
| Icons | Bootstrap Icons 1.11 | CDN |
| Fonts | Source Serif 4 + Inter | Google Fonts CDN |
| Charts | Chart.js 4.4 | CDN (lazy-loaded on Simulation page) |
| JavaScript | Vanilla ES modules | No bundler |

## Backend API

- REST base: `http://localhost:8000`
- WebSocket: `ws://localhost:8000/ws/{clientId}`
- No authentication required
- Health check: `GET /health`

All endpoints are documented at `http://localhost:8000/docs` (FastAPI Swagger UI).
