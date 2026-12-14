### First-step loss

| Schedule | First-step loss |
|---|---:|
| Naive | 0.9999903440475464 |
| GPipe | 0.9999903440475464 |

Both here are exactly the same which is what we want to show correctness. 

Naive pipeline processes the entire batch as one unit, causing GPUs to spend more time waiting. GPipe splits the batch into micro-batches, overlaps communication and computation, then accumulates gradients across the micro-batches before performing one optimizer step.

But the loss must be the same for both and that is exactly what we got.

QUESTIONS: 

Q1) In Step 2, GPU 0 sends out.detach() but keeps out. Why must it keep the original, and what does out.backward(grad) need that the detached copy does not have?

Ans - So here both the detached copy and the original have their own specific roles. The detached copy is sent frm GPU 0 to GPU 1. The loss is calculated; based on the loss, the gradients are found and sent back to GPU 0. out.backward(grad) performs backpropagation corresponding to the grad sent by GPU 1. 

We send a detached copy because we don't want the communication operation to carry GPU 0's autograd graph to GPU 1.

But GPU 0 still needs the original out because it is connected to GPU 0's computation graph. So basically we need the original out as well because it contains its own computation graph (Not there in the detached), which is needed to bp thru GPU 0's layers.

Q2) Why must the tensor that arrives on GPU 1 have requires_grad=True, and where does the gradient you send back come from?

The entire flow in step 2 is : 
- GPU 0 sends: activation out
- GPU 1 receives: buf
- requires_grad=True lets GPU 1 calculate buf.grad
- GPU 1 sends back: buf.grad
- GPU 0 uses it: out.backward(grad)

The tensor received by GPU 1 (buf) is the activation produced by GPU 0. Since the activation was sent using dist.send(), the autograd graph from GPU 0 does not continue automatically onto GPU 1.

So, requires_grad=True tells PyTorch to track operations involving buf so that, during backpropagation, it can calculate the gradient of the loss with respect to the incoming activation. dLoss/ dbuf.

PyTorch basically then calc the grad for GPU1's layers & stores the grad wrt the buf in buf.grad. THis is then sent back to GPU 0.
The gradient sent back to GPU 0 comes from buf.grad, which is produced when GPU 1 calls loss.backward().

Q3) Naive vs GPipe: with 2 stages and 4 micro-batches, the bubble formula (p - 1) / (m + p - 1) predicts an ideal speedup of about 1.6x over naive. What did you measure, and why is it lower or higher?

Ans - With 2 stages and 4 micro-batches, the bubble formula predicts an ideal speedup of about 1.6×. In our experiment, the naive pipeline took 266.52 ms, while GPipe took 187.39 ms, giving a measured speedup of about 1.42×.

The measured speedup is lower than the ideal because the formula assumes ideal pipeline execution with no communication or scheduling overhead. In the actual implementation, time is also spent transferring activations and gradients between GPUs using torch.distributed, synchronizing the two processes, and performing multiple smaller forward and backward passes. There is also some remaining idle time at the beginning and end of the pipeline.

Therefore, GPipe reduces the pipeline bubble and improves GPU overlap, but the real system cannot achieve the theoretical ideal speedup.

Measured: 1.42×
Ideal: ~1.6×
Difference: ~0.18×

Q4)While GPU 1 works on micro-batch 1 in GPipe, what is GPU 0 doing? Compare the peak memory on GPU 0 for naive and GPipe, and explain the difference.

Ans - GPU 0 does not wait for GPU 1 to finish. While GPU 1 is processing micro-batch 1 through its six layers, GPU 0 can process micro-batch 2 through its own six layers and send it to GPU 1.

This is the main advantage of micro-batching. Here both the GPUs can actually work at the same time instead of one GPU sitting idle.

GPipe used about 50.30 MB less peak memory on GPU 0.

The is beacuse, GPipe splits the batch of 32 into four micro-batches of 8. Each individual forward pass therefore creates smaller activation tensors. Although GPipe keeps activations for multiple micro-batches for the backward pass, the smaller micro-batch size reduces the peak activation memory enough that, in our measured run, GPipe's peak memory was lower than the naive pipeline.

So, in our experiment, GPipe achieved both lower execution time and lower peak GPU 0 memory.

