Q1) Why do we run the model a few times before we start the stopwatch?
- The GPU needs some time to warmup. The initial runs are slower because the GPU is still setting things up.

Q2) Why does time.time() give a wrong answer on a GPU, and what fixes it? What was the difference between the first two numbers in Step 2?
- Basically, CUDA is asynchronous in nature, ie it often finished the time when the CPU run is over. So often the CPU takes lesser time than the GPU, but instead of waiting for the GPU, the CUDA time.time() ends and we get the incorrect total time. Instead we can use torch.cuda.synchronize() and trorch.cuda.event() instead.
wrong:  10.231733322143555 ms
with synchronize:  26.708602905273438 ms

Q3) Is the backward pass about twice the forward pass in your numbers?
- No, it is NOT twice the forward pass. 
Forward only:  26.72642879486084 +/- 0.23893667595552934
Forward + Backward:  80.3907455444336 +/- 0.29008163216186583 ms

From my numbers its about 4 times

Q4) What happens to time and memory when the sequence length gets longer?
- Both as usual get much longer as the sequence length gets longer. The transformer self attention has approx O(n^2) computation. So both the time and memory significantly increase.  Eg: 512 - 1024 length increased forward time frm 132 to 308 (2.33x) while forward+backward time frm 426.43 to 1064.36ms (2.5x)

Q5) Is copying data between the GPUs cheap or expensive compared with running the model?
- This depends on the situation. In this case, we can see that if we simply split the model 6/6 compared with running it normally, the performance actually improved slightly — the 6/6 split took about 22.7 ms compared with 30.4 ms on a single GPU. Using micro-batches can further improve performance when they allow better overlap between the two GPUs. However, in our simple sequential implementation, only 2 micro-batches improved performance, while 4 and 8 added overhead.

Q6) Did splitting the model across two GPUs in Step 7 make it faster or slower than one GPU? While GPU 1 is working, what is GPU 0 doing? (We fix this in Task 2.)
- Here, it can be clearly seen that splitting the model has made it slightly faster. It is approximately 1.3 ms faster than using a single-GPU forward pass. While GPU 1 is working, GPU 0 is mostly idle and waiting for GPU 1 to finish. This means there is no proper overlap between the two GPUs in this implementation, which we fix in Task 2.

Q7) In the 10/2 split, what is GPU 1 doing most of the time? Which split is better and why? Does equal layer count always mean equal execution time?

- GPU 1 is waiting idle until the GPU 0 is done with its tasks. In this experiment, the 6/6 split is much better as both the GPU's are able to finish their tasks without the workload being significantly high for either.
Equal layer count does not necessarily mean equal execution time, as can be seen from the 6/6 split, which still has a 3.42% stage imbalance.

Q8)  How did the micro-batch count change the time? Did more micro-batches always help? What would be needed for both GPUs to work at the same time, and why might very small micro-batches add overhead?

- The time decreased from 33.04 ms with 1 micro-batch to 20.50 ms with 2 micro-batches, but then increased to 31.28 ms with 4 micro-batches and 55.56 ms with 8 micro-batches. Therefore, more micro-batches did not always improve performance.

Our current micro batch only sequentially runs the overlap. For both GPU's to work at the same time, we would need to overlap between the stages. So  GPU 0 processes the next micro batch while GPU 1 processes the prev micro batch.

Very small micro-batches can add overhead as there are more GPU operations and data transfers for very little work, outweighing the benfits of splitting the model.

Q9) What are the top operations in the profiler, and what does that tell you about where the time goes?

Here, aten::mm (matrix multi) alone accounts for almost 53% of the CUDA time.
The AddmmBackward0 layers also account for a big chunck with 45 and 43 ms, and so does the SGEMM kernel (substantial GPU time)
This indicates that the Transformer spends a large portion of its computation on the matrix multiplications used by its linear layers and attention/feed-forward operations.
