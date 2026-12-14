# Muse operator & developer Makefile
SHELL := /bin/bash
PYTHON ?= python3
MUSE = "$(PYTHON)" -m muse.cli
SERVICE ?= muse-local.service
SERVICE_TOOL = "$(PYTHON)" scripts/muse_service.py "$(SERVICE)"
# Only explicit make arguments may change the saved configuration.
BIND_ARGS = $(foreach v,HOST PORT,$(if $(filter command,$(origin $(v))),$(v)))
URL ?= $$($(SERVICE_TOOL) url)
# Management commands are clients of the running server at $(URL).
MUSE_CLIENT = MUSE_SERVER="$(URL)" $(MUSE)

.DEFAULT_GOAL := help

.PHONY: help start-dev config start stop restart status logs health models llms gpu \
        gpu-stability gpu-stability-undo \
        doctor storage dedupe telemetry test test-all preflight \
        service-install service-remove check-service update

help: ## Show available targets
	@echo 'make <target>'
	@awk -F ':.*## ' '/^[a-zA-Z0-9_-]+:.*## / {printf "  %-20s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

start-dev: HOST ?= 127.0.0.1
start-dev: ## Run locally with debug logs in this terminal (Ctrl+C to stop)
	$(MUSE) --log-level DEBUG serve --host "$(HOST)" $(if $(PORT),--port "$(PORT)")

config: ## Show the binding or save HOST=... PORT=... to Muse config
	@$(SERVICE_TOOL) config $(BIND_ARGS)

service-install: ## Install and enable the user service at login
	@$(SERVICE_TOOL) install $(BIND_ARGS)
	systemctl --user daemon-reload
	systemctl --user enable "$(SERVICE)"

service-remove: ## Stop, disable and remove the unit, keeping models and config
	@$(SERVICE_TOOL) remove

check-service:
	@$(SERVICE_TOOL) check

start stop restart: check-service

start: ## Start the installed service
	systemctl --user start "$(SERVICE)"

stop: ## Stop the installed service
	systemctl --user stop "$(SERVICE)"

restart: ## Restart the user systemd service and wait for /health
	systemctl --user restart "$(SERVICE)"
	@url="$(URL)" || exit 1; for i in $$(seq 1 30); do \
		if curl -fsS "$$url/health" >/dev/null 2>&1; then \
			echo "Muse healthy at $$url"; exit 0; \
		fi; \
		sleep 0.5; \
	done; \
	echo "Timed out waiting for $$url/health" >&2; exit 1

status: ## Show systemd status and the gateway overview
	@systemctl --user status $(SERVICE) --no-pager || true
	@echo "---"
	@curl -fsS "$(URL)/" | "$(PYTHON)" -m json.tool 2>/dev/null || echo "Server not reachable at $(URL)"

logs: ## Tail recent logs from the systemd service
	journalctl --user -u $(SERVICE) -n 80 -f

health: ## Check gateway and worker health
	@curl -fsS "$(URL)/health" | "$(PYTHON)" -m json.tool

models: ## List the local model catalog
	@$(MUSE_CLIENT) models list

llms: ## Print the live /llms.txt guide
	@curl -fsS "$(URL)/llms.txt"

gpu: ## Show GPU VRAM usage and active Muse compute processes
	@nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv
	@echo "---"
	@nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

POWER_LIMIT ?= 135

gpu-stability: ## Enable pcie_aspm=off + NVIDIA persistence mode + power cap (uses sudo)
	bash scripts/setup_nvidia_stability.sh --power-limit $(POWER_LIMIT)

gpu-stability-undo: ## Undo pcie_aspm=off and remove nvidia-stability.service (uses sudo)
	bash scripts/setup_nvidia_stability.sh --undo

doctor: ## Run resource and storage health checks
	$(MUSE_CLIENT) doctor resources
	$(MUSE_CLIENT) doctor storage

storage: ## Show owned storage usage
	$(MUSE_CLIENT) doctor storage

dedupe: ## Deduplicate installed packages and model weights
	$(MUSE_CLIENT) storage dedupe

telemetry: ## Show live status and 24h telemetry report
	$(MUSE_CLIENT) status
	$(MUSE_CLIENT) telemetry report --window 24h

test: ## Run fast tests
	"$(PYTHON)" -m pytest -m "not slow" -q

test-all: ## Run all tests
	"$(PYTHON)" -m pytest tests/ -q

preflight: ## Run dependency check and release gate
	"$(PYTHON)" scripts/preflight.py

update: ## Fast-forward pull origin/main and restart Muse
	git pull --ff-only origin main
	$(MAKE) restart
