
# common.py  (copy as is)
import csv, os, statistics, time
import torch, torch.nn as nn, torch.distributed as dist

BATCH, SEQ, D_MODEL, CHUNKS = 32, 128, 512, 4

def make_layers():
    # dropout=0 so every schedule gives exactly the same numbers
    return [nn.TransformerEncoderLayer(d_model=512, nhead=8, dim_feedforward=2048,
            dropout=0.0, batch_first=True) for _ in range(12)]

def init_dist():
    use_cuda = torch.cuda.is_available() and torch.cuda.device_count() >= 2
    dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if use_cuda:
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
    else:
        device = torch.device("cpu")
    return rank, world, device

def build_stage(rank, device):
    """Rank 0 gets layers 1-6, rank 1 gets layers 7-12. Same seed = same weights every run."""
    torch.manual_seed(0)
    layers = make_layers()
    half = layers[:6] if rank == 0 else layers[6:]
    return nn.Sequential(*half).to(device)

def make_batch(device, batch=BATCH, seq=SEQ):
    g = torch.Generator().manual_seed(1)
    return torch.randn(batch, seq, D_MODEL, generator=g).to(device)

def loss_fn(out):
    return out.pow(2).mean()   # made-up loss: we only care about timing and plumbing

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def time_step(fn, warmup=3, runs=5):
    """Wall time of one full pipeline step, measured barrier to barrier (ms)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        sync(); dist.barrier()
        t0 = time.perf_counter()
        fn()
        sync(); dist.barrier()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.mean(times), statistics.stdev(times)

def peak_mem_all(fn, device):
    """Run fn once with a fresh peak counter. Returns [peak MB on rank 0, peak MB on rank 1]."""
    torch.cuda.reset_peak_memory_stats(device)
    fn()
    sync()
    mine = torch.cuda.max_memory_allocated(device) / 1e6
    out = [None, None]
    dist.all_gather_object(out, mine)
    return out

def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
