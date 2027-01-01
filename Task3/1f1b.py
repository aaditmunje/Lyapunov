
import torch
import torch.distributed as dist

from common import (
    BATCH,
    CHUNKS,
    init_dist,
    build_stage,
    make_batch,
    loss_fn,
    time_step,
    peak_mem_all,
    append_row,
)

from schedules import onef1b_schedule


def main():
    rank, world, device = init_dist()

    if world != 2:
        raise RuntimeError(f"Expected 2 processes, got {world}")

    # Separate communication groups for the two directions.
    act_group = dist.new_group([0, 1])
    grad_group = dist.new_group([0, 1])

    stage = build_stage(rank, device)
    stage.train()

    optimizer = torch.optim.Adam(stage.parameters(), lr=1e-3)

    # Rank 0 creates the full batch and splits it into micro-batches.
    if rank == 0:
        batch = make_batch(device)
        micro_batches = list(batch.chunk(CHUNKS, dim=0))

        print("Micro batch shapes:")
        for i, mb in enumerate(micro_batches):
            print(f" MB{i}: {tuple(mb.shape)}")

    # Get the 1F1B schedule.
    schedule = onef1b_schedule(rank, world, CHUNKS)
    print(f"Rank {rank} schedule: {schedule}")

    # ---------------------------------------------------------
    # One complete training step
    # ---------------------------------------------------------
    def run_step(record_loss=False):

        # Fresh dictionaries for every step.
        outputs = {}
        send_handles = {}
        send_tensors = {}

        inputs = {}
        outputs1 = {}
        grad_handles = {}
        grad_tensors = {}

        total_loss = 0.0

        optimizer.zero_grad(set_to_none=True)

        for op, i in schedule:

            # -------------------------
            # FORWARD
            # -------------------------
            if op == "F":

                if rank == 0:

                    mb = micro_batches[i]

                    # Run micro-batch through Stage 0.
                    out = stage(mb)

                    # Keep original output for backward.
                    # This is the activation that must remain alive.
                    outputs[i] = out

                    # Send detached copy to Rank 1.
                    send_tensor = out.detach().contiguous()

                    # Keep tensor alive until send completes.
                    send_tensors[i] = send_tensor

                    # Asynchronous activation send.
                    req = dist.isend(
                        send_tensor,
                        dst=1,
                        group=act_group,
                        tag=i
                    )

                    # Keep send handle alive.
                    send_handles[i] = req

                else:

                    # Receive activation from Rank 0.
                    recv = torch.empty(
                        (BATCH // CHUNKS, 128, 512),
                        device=device
                    )

                    req = dist.irecv(
                        recv,
                        src=0,
                        group=act_group,
                        tag=i
                    )

                    req.wait()

                    # Need gradient with respect to this input.
                    recv.requires_grad_(True)

                    # Run through Stage 1.
                    out = stage(recv)

                    # Save for backward.
                    inputs[i] = recv
                    outputs1[i] = out

            # -------------------------
            # BACKWARD
            # -------------------------
            elif op == "B":

                if rank == 1:

                    out = outputs1[i]

                    # Divide by number of micro-batches so that
                    # the accumulated gradient matches full-batch loss.
                    loss = loss_fn(out) / CHUNKS

                    if record_loss:
                        total_loss += loss_fn(out).item() / CHUNKS

                    # Backward through Stage 1.
                    loss.backward()

                    # Gradient with respect to Stage 1 input.
                    grad = inputs[i].grad

                    grad_tensor = grad.contiguous()

                    # Keep gradient alive until send completes.
                    grad_tensors[i] = grad_tensor

                    # Send gradient back to Rank 0.
                    req = dist.isend(
                        grad_tensor,
                        dst=0,
                        group=grad_group,
                        tag=100 + i
                    )

                    grad_handles[i] = req

                    # These autograd objects are no longer needed.
                    del inputs[i]
                    del outputs1[i]

                else:

                    # Receive gradient from Rank 1.
                    grad = torch.empty_like(outputs[i])

                    req = dist.irecv(
                        grad,
                        src=1,
                        group=grad_group,
                        tag=100 + i
                    )

                    req.wait()

                    # Continue backward through Stage 0.
                    outputs[i].backward(grad)

                    # Free activation/autograd graph.
                    del outputs[i]

        # Wait for all communication to finish.
        for handle in send_handles.values():
            handle.wait()

        for handle in grad_handles.values():
            handle.wait()

        # Update parameters once at the end.
        optimizer.step()

        return total_loss

    # =========================================================
    # First step: correctness check
    # =========================================================

    first_loss = run_step(record_loss=True)

    dist.barrier()

    if rank == 1:
        reference_loss = 0.9999903440475464
        diff = abs(first_loss - reference_loss)

        print(f"\n1F1B first-step loss: {first_loss:.10f}")
        print(f"Task 2 reference loss: {reference_loss:.10f}")
        print(f"Loss difference: {diff:.10e}")

    # =========================================================
    # Timing
    # =========================================================

    mean_ms, std_ms = time_step(
        run_step,
        warmup=3,
        runs=5
    )

    # =========================================================
    # Peak memory
    # =========================================================

    peak_mem = peak_mem_all(
        run_step,
        device
    )

    dist.barrier()

    # =========================================================
    # PROFILER TRACE
    # =========================================================

    from torch.profiler import profile, ProfilerActivity

    # Warmup step
    run_step()
    
    dist.barrier()
    
    with profile(
        activities=[
            ProfilerActivity.CPU,
            ProfilerActivity.CUDA
        ]
    ) as prof:
    
        run_step()
        torch.cuda.synchronize()
    
    prof.export_chrome_trace(
        f"trace_1f1b_rank{rank}.json"
    )
    
    dist.barrier()

    # =========================================================
    # Save result
    # =========================================================

    if rank == 0:

        print("\n===== 1F1B RESULTS =====")
        print(f"Mean time : {mean_ms:.4f} ms")
        print(f"Std time  : {std_ms:.4f} ms")
        print(f"GPU 0 peak: {peak_mem[0]:.2f} MB")
        print(f"GPU 1 peak: {peak_mem[1]:.2f} MB")

        append_row(
            "pipeline_results.csv",
            {
                "schedule": "1f1b",
                "time_ms_mean": mean_ms,
                "time_ms_std": std_ms,
                "peak_mem_rank0_mb": peak_mem[0],
                "peak_mem_rank1_mb": peak_mem[1],
            }
        )

        print("\nSaved to pipeline_results.csv")

    dist.barrier()

    print(f"Rank {rank} finished.", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
