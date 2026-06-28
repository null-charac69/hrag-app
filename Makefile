.PHONY: help up down build logs clean shell-backend shell-frontend ingest eval

# ─────────────────────────────────────────────────────────────────────────────
#  Hybrid RAG — Makefile
# ─────────────────────────────────────────────────────────────────────────────

COMPOSE = docker compose
BACKEND = $(COMPOSE) exec backend
FRONTEND = $(COMPOSE) exec frontend

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

setup: ## First-time setup: copy .env.example if .env doesn't exist
	@[ -f .env ] || (cp .env.example .env && echo "✅ .env created. Add your GROQ_API_KEY before starting.")

up: setup ## Start all services (builds if needed)
	$(COMPOSE) up --build -d
	@echo "✅ Services started:"
	@echo "   Frontend : http://localhost:8501"
	@echo "   Backend  : http://localhost:8000"
	@echo "   API Docs : http://localhost:8000/docs"
	@echo "   Qdrant   : http://localhost:6333/dashboard"

up-logs: setup ## Start all services and follow logs
	$(COMPOSE) up --build

down: ## Stop all services
	$(COMPOSE) down

build: ## Rebuild all Docker images
	$(COMPOSE) build --no-cache

logs: ## Follow logs from all services
	$(COMPOSE) logs -f

logs-backend: ## Follow backend logs only
	$(COMPOSE) logs -f backend

logs-frontend: ## Follow frontend logs only
	$(COMPOSE) logs -f frontend

shell-backend: ## Open a shell in the backend container
	$(BACKEND) bash

shell-frontend: ## Open a shell in the frontend container
	$(FRONTEND) bash

ingest: ## Ingest sample documents (runs after services are up)
	$(BACKEND) python scripts/ingest_sample.py

eval: ## Run evaluation on sample questions
	$(BACKEND) python scripts/generate_eval_dataset.py

clean: ## Remove all containers, volumes, and model caches
	$(COMPOSE) down -v
	@echo "⚠️  All volumes removed (Qdrant data + SQLite + model cache)"

ps: ## Show running container status
	$(COMPOSE) ps

restart-backend: ## Restart only the backend service
	$(COMPOSE) restart backend

health: ## Check health of all services
	@echo "── Qdrant ──────────────────────────────"
	@curl -s http://localhost:6333/health | python3 -m json.tool || echo "❌ Qdrant not reachable"
	@echo "\n── Backend ─────────────────────────────"
	@curl -s http://localhost:8000/health | python3 -m json.tool || echo "❌ Backend not reachable"
