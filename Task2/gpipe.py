
from common import *

rank, world, device = init_dist()
stage = build_stage(rank, device)
opt = torch.optim.SGD(stage.parameters(), lr=1e-3)
x = make_batch(device)
last = {}

def step():
    opt.zero_grad(set_to_none=True)

    if rank == 0:
        micro_batches = x.chunk(CHUNKS, dim=0)
        outputs=[]
        handles=[]

        for mb in micro_batches:
            out = stage(mb)
            outputs.append(out)

            h = dist.isend(out.detach().contiguous(), dst=1)
            handles.append(h)

    else:
        buffers = []
        losses=[]

        for _ in range(CHUNKS):
            buf = torch.empty(8, SEQ, D_MODEL, device=device)
            dist.recv(buf, src=0)

            buf.requires_grad_()

            out = stage(buf)
            loss = loss_fn(out) / CHUNKS

            buffers.append(buf)
            losses.append(loss)

    # Phase 2: all backwards, in reverse order

    if rank == 0:
        for i in range(CHUNKS - 1, -1, -1): # range(start, stop, step) = (3,-1,-1)
            grad = torch.empty_like(outputs[i])

            dist.recv(grad, src=1)

            outputs[i].backward(grad) # bp thru rank0's stage, starting with the grad frm rank1

    else:
        for i in range(CHUNKS - 1, -1, -1):
            losses[i].backward()

            dist.send(buffers[i].grad, dst=0)

        #.detach() removes this tensor from the autograd graph.
        # last is the dict we made to store the loss in it
        last["loss"] = sum(losses).detach()
        

    # Wait for all the sends to finish
    if rank==0:
        for h in handles:
            h.wait() # make sure that send has actually finished

    opt.step() # updates the model once, after all 4 micro-batches have contributed their gradients


step()

if rank == 1:
    print("first-step loss:", last["loss"].item())

mean, std = time_step(step)
peaks = peak_mem_all(step, device)

if rank == 0:
    append_row("pipeline_results.csv", dict(schedule="gpipe", step_ms_mean=mean,
               step_ms_std=std, peak_mem_gpu0_mb=peaks[0], peak_mem_gpu1_mb=peaks[1]))
    print(mean, std, peaks)

dist.destroy_process_group()
