# Muse operator & developer Makefile
SHELL := /bin/bash
PYTHON ?= python3
MUSE = "$(PYTHON)" -m muse.cli
SERVICE ?= muse-local.service
SERVICE_TOOL = "$(PYTHON)" scripts/muse_service.py "$(SERVICE)"

# Only explicit make arguments (HOST=..., PORT=...) override config or probe URLs.
BIND_ARGS = $(foreach v,HOST PORT,$(if $(filter command,$(origin $(v))),$(v)))
URL ?= $$($(SERVICE_TOOL) url $(BIND_ARGS))

.DEFAULT_GOAL := help

.PHONY: help start-dev test test-all preflight \
        config service-install service-remove check-service \
        start stop restart status logs update \
        health llms gpu doctor

help: ## Show available targets
	@echo 'Usage: make <target> [HOST=...] [PORT=...] [URL=...]'
	@awk 'BEGIN {FS = ":.*## "} \
		/^##@/ {printf "\n%s\n", substr($$0, 5)} \
		/^[a-zA-Z0-9_-]+:.*## / {printf "  %-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

##@ Development
start-dev: HOST ?= 127.0.0.1
start-dev: ## Run locally with debug logs (Ctrl+C to stop)
	$(MUSE) --log-level DEBUG serve --host "$(HOST)" $(if $(PORT),--port "$(PORT)")

test: ## Run fast tests
	"$(PYTHON)" -m pytest -m "not slow" -q

test-all: ## Run full test suite
	"$(PYTHON)" -m pytest tests/ -q

preflight: ## Run dependency check and release gate
	"$(PYTHON)" scripts/preflight.py

##@ Service (systemd)
config: ## Show binding or save HOST=... PORT=... to config
	@$(SERVICE_TOOL) config $(BIND_ARGS)

service-install: ## Install and enable the user service at login
	@$(SERVICE_TOOL) install $(BIND_ARGS)
	systemctl --user daemon-reload
	systemctl --user enable "$(SERVICE)"

service-remove: ## Stop, disable, and remove the unit (keeps data)
	@$(SERVICE_TOOL) remove

check-service:
	@$(SERVICE_TOOL) check

start stop restart update: check-service

start: ## Start the installed service
	systemctl --user start "$(SERVICE)"

stop: ## Stop the installed service
	systemctl --user stop "$(SERVICE)"

restart: ## Restart the service and wait for /health
	systemctl --user restart "$(SERVICE)"
	@url="$(URL)" || exit 1; \
	for _ in $$(seq 1 30); do \
		if curl -fsS "$$url/health" >/dev/null 2>&1; then \
			echo "Muse healthy at $$url"; exit 0; \
		fi; \
		sleep 0.5; \
	done; \
	echo "Timed out waiting for $$url/health" >&2; exit 1

status: ## Show systemd status and gateway overview
	@systemctl --user status "$(SERVICE)" --no-pager || true
	@echo "---"
	@url="$(URL)" || exit 1; \
	auth=(); \
	if [ -n "$${MUSE_TOKEN:-}" ]; then auth=(-H "Authorization: Bearer $$MUSE_TOKEN"); fi; \
	if ! curl -fsS "$$url/health" >/dev/null 2>&1; then \
		echo "Server not reachable at $$url"; \
	elif body="$$(curl -fsS "$${auth[@]}" "$$url/" 2>/dev/null)"; then \
		printf '%s\n' "$$body" | "$(PYTHON)" -m json.tool; \
	else \
		echo "Server healthy at $$url, but GET / requires MUSE_TOKEN"; \
	fi

logs: ## Tail recent service logs
	journalctl --user -u "$(SERVICE)" -n 80 -f

update: ## Fast-forward pull origin/main and restart service
	git pull --ff-only origin main
	$(MAKE) restart

##@ Checks
health: ## Check gateway and worker health
	@curl -fsS "$(URL)/health" | "$(PYTHON)" -m json.tool

llms: ## Print the live /llms.txt guide
	@url="$(URL)" || exit 1; \
	auth=(); \
	if [ -n "$${MUSE_TOKEN:-}" ]; then auth=(-H "Authorization: Bearer $$MUSE_TOKEN"); fi; \
	curl -fsS "$${auth[@]}" "$$url/llms.txt"

gpu: ## Show GPU VRAM usage and active compute processes
	@nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv
	@echo "---"
	@nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

doctor: ## Run resource and storage health checks
	@url="$(URL)" || exit 1; \
	rc=0; \
	MUSE_SERVER="$$url" $(MUSE) doctor resources || rc=$$?; \
	MUSE_SERVER="$$url" $(MUSE) doctor storage   || rc=$$?; \
	exit $$rc
