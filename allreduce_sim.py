#!/usr/bin/env python3
"""
NCCL AllReduce Simulator: Ring vs Tree bandwidth comparison.
Simulates gradient sync for distributed training on CPU.
"""

import argparse
import multiprocessing as mp
import numpy as np
import time
import os

def ring_allreduce(rank, size, tensor_size, world_size):
    """Simulate Ring AllReduce."""
    buf = np.random.rand(tensor_size).astype(np.float32)
    recv_buf = np.zeros_like(buf)
    
    # Step 1: Reduce-scatter
    for i in range(world_size):
        src = (rank - i) % world_size
        dst = (rank - i - 1) % world_size
        if src == rank:
            recv_buf += buf
        else:
            # Simulate comm
            time.sleep(0.001 * tensor_size / 1e9)  # BW sim
    
    # Step 2: All-gather
    for i in range(world_size):
        src = (rank + i + 1) % world_size
        if src == rank:
            buf = recv_buf / world_size
        else:
            time.sleep(0.001 * tensor_size / 1e9)
    
    return buf.mean()

def tree_allreduce(rank, size, tensor_size, world_size):
    """Simulate Tree AllReduce (butterfly)."""
    buf = np.random.rand(tensor_size).astype(np.float32)
    
    # Simplified tree comm
    comm_time = 2 * np.log2(world_size) * (tensor_size / 1e9 * 0.0008)  # log steps, lower latency
    time.sleep(comm_time)
    
    return buf.mean() / world_size

def benchmark(method, world_size, tensor_size):
    """Run benchmark."""
    start = time.time()
    with mp.Pool(world_size) as pool:
        args = [(i, tensor_size, world_size) for i in range(world_size)]
        results = pool.starmap(method, args)
    end = time.time()
    
    bw = (world_size * tensor_size * 4 / 1e9) / (end - start)  # GB/s effective
    return bw

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--world-size', type=int, default=8)
    parser.add_argument('--tensor-size', type=int, default=1<<20)  # 1M floats
    args = parser.parse_args()
    
    print(f"NCCL Sim: {args.world_size} GPUs, {args.tensor_size*4/1e6:.1f}MB tensor")
    
    ring_bw = benchmark(ring_allreduce, args.world_size, args.tensor_size)
    tree_bw = benchmark(tree_allreduce, args.world_size, args.tensor_size)
    
    print(f"Ring BW: {ring_bw:.1f} GB/s")
    print(f"Tree BW: {tree_bw:.1f} GB/s")
    print(f"Tree speedup: {ring_bw/tree_bw:.1f}x")
