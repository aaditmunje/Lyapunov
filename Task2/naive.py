
from common import *

rank, world, device = init_dist()
stage = build_stage(rank, device)
opt = torch.optim.SGD(stage.parameters(), lr=1e-3)
x = make_batch(device)                 # only rank 0 uses the input
last = {}

def step():
    opt.zero_grad(set_to_none=True)
    if rank == 0:
        out = stage(x)
        # TODO 1: send a detached, contiguous copy of `out` to rank 1        
        # out is part of rank 0's autograph graph.
        # We dont want the comm itself to try to carry out tht graph across GPU's so we detatch it.
        dist.send(out.detach().contiguous(), dst=1)        
        grad = torch.empty_like(out) # torch.empty_like(out) creates a new tensor with the exact same shape, dtype, and device as out, but its values are uninitialized.
        
        # TODO 2: receive the gradient from rank 1 into `grad`
        dist.recv(grad, src=1) # uninitialised empty tensor is recv which is then filled
        out.backward(grad)
        
    else:
        buf = torch.empty(BATCH, SEQ, D_MODEL, device=device)
        # TODO 3: receive the activations from rank 0 into `buf`
        dist.recv(buf, src=0)
        
        # TODO 4: make `buf` track gradients, so backward fills in buf.grad
        buf.requires_grad_() # _ TO MAKE IT MODIFY (IN PLACE)   
        
        out = stage(buf)
        loss = loss_fn(out)
        loss.backward()
        
        # TODO 5: send the gradient of `buf` back to rank 0
        dist.send(buf.grad, dst=0)
        
        last["loss"] = loss.detach()
    opt.step()

step()
if rank == 1:
    print("first-step loss:", last["loss"].item())   # write this number down
mean, std = time_step(step)
peaks = peak_mem_all(step, device)
if rank == 0:
    append_row("pipeline_results.csv", dict(schedule="naive", step_ms_mean=mean,
               step_ms_std=std, peak_mem_gpu0_mb=peaks[0], peak_mem_gpu1_mb=peaks[1]))
    print(mean, std, peaks)
dist.destroy_process_group()
