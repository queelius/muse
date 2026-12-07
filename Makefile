# Muse operator & developer Makefile
SHELL := /bin/bash
PYTHON ?= /home/spinoza/miniforge3/bin/python
SERVICE ?= muse-local.service
HOST ?= 0.0.0.0
PORT ?= 8000
URL ?= http://127.0.0.1:$(PORT)

.DEFAULT_GOAL := help

.PHONY: help start stop restart status logs health models llms gpu \
        gpu-stability gpu-stability-undo \
        doctor storage dedupe telemetry test test-all preflight \
        service-install update

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n\nTargets:\n"} /^[a-zA-Z0-9_-]+:.*?##/ { printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2 } END { print "" }' $(MAKEFILE_LIST)

start: ## Start the user systemd service
	systemctl --user start $(SERVICE)

stop: ## Stop the user systemd service
	systemctl --user stop $(SERVICE)

restart: ## Restart the user systemd service and wait for /health
	systemctl --user restart $(SERVICE)
	@for i in $$(seq 1 30); do \
		if curl -fsS $(URL)/health >/dev/null 2>&1; then \
			echo "Muse healthy at $(URL)"; exit 0; \
		fi; \
		sleep 0.5; \
	done; \
	echo "Timed out waiting for $(URL)/health" >&2; exit 1

status: ## Show systemd service status and live /health summary
	@systemctl --user status $(SERVICE) --no-pager || true
	@echo "---"
	@curl -fsS $(URL)/ | $(PYTHON) -m json.tool 2>/dev/null || echo "Server not reachable at $(URL)"

logs: ## Tail recent logs from the systemd service
	journalctl --user -u $(SERVICE) -n 80 -f

health: ## Query live /health endpoint
	@curl -fsS $(URL)/health | $(PYTHON) -m json.tool

models: ## List loaded and enabled models
	@$(PYTHON) -m muse.cli models list

llms: ## Print live /llms.txt agent index
	@curl -fsS $(URL)/llms.txt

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
	$(PYTHON) -m muse.cli doctor resources
	$(PYTHON) -m muse.cli doctor storage

storage: ## Show owned storage usage
	$(PYTHON) -m muse.cli doctor storage

dedupe: ## Deduplicate package files across venvs and SHA-256 weight blobs across repos
	$(PYTHON) -m muse.cli storage dedupe

telemetry: ## Show telemetry status and 24h request summary
	$(PYTHON) -m muse.cli telemetry status
	$(PYTHON) -m muse.cli telemetry summary --since 24h

test: ## Run fast pytest lane (excludes @pytest.mark.slow)
	$(PYTHON) -m pytest -m "not slow" -q

test-all: ## Run full pytest suite including slow subprocess tests
	$(PYTHON) -m pytest tests/ -q

preflight: ## Run dependency check and release gate
	$(PYTHON) scripts/preflight.py

service-install: ## Install/update persistent user systemd service
	mkdir -p ~/.config/systemd/user
	@printf '[Unit]\nDescription=Muse local multi-modality AI server\nAfter=network-online.target\n\n[Service]\nType=simple\nWorkingDirectory=%s\nExecStart=%s -m muse.cli serve --host %s --port %s\nRestart=on-failure\nRestartSec=3s\nTimeoutStopSec=45s\nKillMode=control-group\n\n[Install]\nWantedBy=default.target\n' \
		"$$(pwd)" "$(PYTHON)" "$(HOST)" "$(PORT)" > ~/.config/systemd/user/$(SERVICE)
	systemctl --user daemon-reload
	systemctl --user enable $(SERVICE)
	@echo "Installed ~/.config/systemd/user/$(SERVICE)"

update: ## Fast-forward pull origin/main and restart Muse
	git pull --ff-only origin main
	$(MAKE) restart
