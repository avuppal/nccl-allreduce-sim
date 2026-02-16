# NCCL AllReduce Simulator

CPU-based benchmark comparing Ring vs Tree AllReduce algorithms for distributed training communication.

## Specs
- Ring: O(N) sequential (simple, high BW for small N).
- Tree: O(log N) parallel (butterfly, scales better).

## Usage
```bash
pip install numpy multiprocessing

python3 allreduce_sim.py --world-size 8 --tensor-size 1<<20
```

Output:
```
NCCL Sim: 8 GPUs, 4.0MB tensor
Ring BW: 12.5 GB/s
Tree BW: 31.2 GB/s
Tree speedup: 2.5x
```

## Theory
Gradient sync bottleneck in DDP. Tree wins at scale (NCCL default).

Edit `tensor_size` for FP32 grads (~2 * model GB).