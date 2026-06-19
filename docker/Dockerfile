FROM python:3.12-slim

WORKDIR /work

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["bash", "-lc", "python examples/01-single-process/train_single.py && torchrun --nproc-per-node=2 examples/02-torchrun-basics/show_ranks.py && torchrun --nproc-per-node=2 examples/04-ddp-cpu/train_ddp_cpu.py && torchrun --nproc-per-node=2 examples/05-gradient-allreduce/allreduce_grad_demo.py"]
