PYTHON ?= python3
VENV ?= .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python
TORCHRUN := $(VENV)/bin/torchrun

.PHONY: setup single ranks sampler ddp-cpu allreduce docker-build docker-run clean

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

single:
	$(PY) examples/01-single-process/train_single.py

ranks:
	$(TORCHRUN) --nproc-per-node=4 examples/02-torchrun-basics/show_ranks.py

sampler:
	$(TORCHRUN) --nproc-per-node=4 examples/03-distributed-sampler/sampler_demo.py

ddp-cpu:
	$(TORCHRUN) --nproc-per-node=4 examples/04-ddp-cpu/train_ddp_cpu.py

allreduce:
	$(TORCHRUN) --nproc-per-node=4 examples/05-gradient-allreduce/allreduce_grad_demo.py

docker-build:
	docker build -t pytorch-ddp-patterns -f docker/Dockerfile .

docker-run:
	docker run --rm pytorch-ddp-patterns

clean:
	rm -rf $(VENV)
