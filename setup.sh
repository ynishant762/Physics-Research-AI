#!/usr/bin/env bash
# setup.sh — one-shot setup for PhysicsResearch AI
set -e

BOLD='\033[1m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BOLD}⚛️  PhysicsResearch AI — Setup${NC}\n"

# ── Check Ollama ──────────────────────────────────────────────────────
if ! command -v ollama &>/dev/null; then
  echo -e "${RED}✗ Ollama not found.${NC}"
  echo "  Install from https://ollama.ai then re-run this script."
  exit 1
fi
echo -e "${GREEN}✓ Ollama found${NC}"

# ── Pull models ───────────────────────────────────────────────────────
echo -e "\n${BOLD}Pulling LLM models (this may take a while on first run)...${NC}"

echo -e "${YELLOW}→ Pulling primary model: qwen2.5:7b-instruct-q4_K_M${NC}"
ollama pull qwen2.5:7b-instruct-q4_K_M

echo -e "${YELLOW}→ Pulling reasoning model: deepseek-r1:14b-qwen-distill-q4_K_M${NC}"
echo "  (If this is too large, edit .env and set REASONING_MODEL=qwen2.5:7b-instruct-q4_K_M)"
ollama pull deepseek-r1:14b-qwen-distill-q4_K_M || {
  echo -e "${YELLOW}  ⚠ Reasoning model pull failed — falling back to primary model${NC}"
  sed -i 's/REASONING_MODEL=.*/REASONING_MODEL=qwen2.5:7b-instruct-q4_K_M/' .env 2>/dev/null || true
}

echo -e "${YELLOW}→ Pulling embedding model: bge-m3${NC}"
ollama pull bge-m3

echo -e "${GREEN}✓ Models ready${NC}"

# ── Copy .env ─────────────────────────────────────────────────────────
if [ ! -f .env ]; then
  cp .env.example .env
  echo -e "${GREEN}✓ .env created from .env.example${NC}"
else
  echo -e "${GREEN}✓ .env already exists${NC}"
fi

# ── Check Docker ──────────────────────────────────────────────────────
if ! command -v docker &>/dev/null; then
  echo -e "${RED}✗ Docker not found. Install Docker Desktop and retry.${NC}"
  exit 1
fi
echo -e "${GREEN}✓ Docker found${NC}"

# ── Start services ────────────────────────────────────────────────────
echo -e "\n${BOLD}Starting services...${NC}"
docker compose up -d --build

echo -e "\n${GREEN}${BOLD}✅ PhysicsResearch AI is starting up!${NC}"
echo ""
echo -e "  Frontend: ${BOLD}http://localhost:3000${NC}"
echo -e "  Backend:  ${BOLD}http://localhost:8000${NC}"
echo -e "  API docs: ${BOLD}http://localhost:8000/docs${NC}"
echo -e "  Neo4j:    ${BOLD}http://localhost:7474${NC} (neo4j / research123)"
echo ""
echo "  Wait ~30s for all services to initialize, then open the frontend."
echo -e "  Logs: ${BOLD}docker compose logs -f backend${NC}"
