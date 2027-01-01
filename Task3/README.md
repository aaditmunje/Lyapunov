# Task 3

## Step 2 — Hand-Traced Schedules

### GPipe

| Stage | Schedule |
|---|---|
| Stage 0 | F0 F1 F2 F3 B3 B2 B1 B0 |
| Stage 1 | F0 F1 F2 F3 B3 B2 B1 B0 |

### 1F1B

| Stage | Schedule |
|---|---|
| Stage 0 | F0 F1 B0 F2 B1 F3 B2 B3 |
| Stage 1 | F0 B0 F1 B1 F2 B2 F3 B3 |

## First-Step Loss

| Schedule | First-Step Loss |
|---|---:|
| GPipe | 0.9999903440 |
| 1F1B | 0.9999903589 |

## Performance Comparison

| Schedule | Step Time (ms) | Peak GPU 0 (MB) | Peak GPU 1 (MB) |
|---|---:|---:|---:|
| Naive | 266.52 | — | — |
| GPipe | 197.90 | 797.48 | 803.77 |
| 1F1B | 185.59 | 702.73 | 528.50 |

## Step 5 — Lyapunov Hand Calculation

Given:

- `Q₀ = 2`
- `Q₁ = 0`

| Operation | Duration `d` (ms) | Extra Memory (MB) |
|---|---:|---:|
| F2 | 8 | 300 |
| F3 | 14 | 600 |

Formula:

`score(o) = (Qₛ - Qₛ') × d(o) - V × extra_memory(o)`

### V = 0.01

| Operation | Calculation | Score |
|---|---|---:|
| F2 | `(2)(8) - (0.01)(300)` | 13 |
| F3 | `(2)(14) - (0.01)(600)` | 22 |

**Winner: F3**

### V = 0.05

| Operation | Calculation | Score |
|---|---|---:|
| F2 | `(2)(8) - (0.05)(300)` | 1 |
| F3 | `(2)(14) - (0.05)(600)` | -2 |

**Winner: F2**

### Tie Point

`16 - 300V = 28 - 600V`

`V = 0.04`

## Step 6 — Simulator Results

### Uniform Costs

F = 1 ms, B = 2 ms

| Schedule | Finish Time (ms) | Stage 0 Busy (ms) | Stage 1 Busy (ms) | Stage 0 Idle (ms) | Stage 1 Idle (ms) |
|---|---:|---:|---:|---:|---:|
| GPipe | 15 | 12 | 12 | 3 | 3 |
| 1F1B | 15 | 12 | 12 | 3 | 3 |

Bubble formula:

`(p - 1) / (m + p - 1) = (2 - 1) / (4 + 2 - 1) = 20%`

Actual idle fraction = `3 / 15 = 20%`

### Unbalanced Stages

Stage 1 is twice as slow as Stage 0.

| Schedule | Finish Time (ms) | Stage 0 Idle (ms) | Stage 1 Idle (ms) |
|---|---:|---:|---:|
| GPipe | 27 | 15 | 3 |
| 1F1B | 27 | 15 | 3 |

### Uneven Micro-Batch Cost

Micro-batch 2 is 3× more expensive.

| Schedule | Finish Time (ms) | Stage 0 Idle (ms) | Stage 1 Idle (ms) |
|---|---:|---:|---:|
| GPipe | 27 | 9 | 9 |
| 1F1B | 26 | 8 | 8 |

| Schedule | Actual Idle Fraction |
|---|---:|
| GPipe | 33.3% |
| 1F1B | 30.8% |

QUESTIONS:

### a. vec_add.cu
Q: What does blockIdx.x * blockDim.x + threadIdx.x compute?
A: The global thread index. Thats basically which element of the array that CUDA thread should process. A block has multiple threads. This formula helps compute which exact block ka which thread needs to be accessed.

Q: What did launch-vs-finish timing show?
A: Kernel launch time was much smaller/variable compared to actual GPU execution, because the CPU launch is asynchronous (IT DOES NOT WAIT FOR GPU).

Q: Why was the result still correct without cudaDeviceSynchronize() before the copy?
A: The blocking cudaMemcpy from GPU → CPU waits for the kernel to finish before copying the result. The normal cudaMemcpy() from device to host is synchronous/blocking

Q: When is synchronization really needed?
A: When you want to accurately time the kernel or need the CPU to know the GPU work has finished before continuing.

---

### b. 1F1B communication
Q: Why can two ranks doing blocking dist.send first hang?
A: Both ranks can wait for the other rank to receive before either send completes. So, deadlock.

Q: What fixed it?
A: We changed the communication to non-blocking dist.isend / dist.irecv and used separate activation and gradient communication groups.

Q: Was isend alone enough?
A: No. The separate activation/gradient groups were also needed to avoid the communication deadlock.

---

### c. GPipe vs 1F1B memory
Q: Rank 0 peak memory?
A:
- GPipe: 797.48 MB
- 1F1B: 702.73 MB
So 1F1B used about 94.75 MB less.

Q: Why is 1F1B lower?
A: 1F1B performs backward passes earlier, so activations don't need to be kept around for as long. GPipe on the other hand did all F then computed all the B after. So, this made its peak memory higher.

Q: Where are the remaining bubbles in Perfetto?
A: During periods where one GPU is waiting for the other stage's computation/communication to produce the next operation it needs.

---

### d. Lyapunov score
Q: Which term pushes towards feeding a stage about to go idle?
A: (Qₛ - Qₛ') × d(o)

Q: Which term pushes towards saving memory?
A: - V × extra_memory(o)

Q: At what V did the two operations tie?
A: V = 0.04

Q: What does larger V mean?
A: Increasing V directly makes the memory term larger, which can cause a memory-heavy operation to lose even if it has a higher pipeline benefit.

---

### e. Simulator
Q: Does idle fraction match (p - 1) / (m + p - 1) when costs are equal?
A: Yes.
For p=2, m=4:

(2-1)/(4+2-1) = 20%

Simulator also gave 20%.

Q: What changed when one micro-batch cost 3× more?
A: The fixed bubble formula no longer matched. This is because it takes into consideration only fixed time steps.
- GPipe: 27 ms, idle = 33.3%
- 1F1B: 26 ms, idle = 30.8%
So uneven operation costs created additional/uneven idle time, and 1F1B performed slightly better.

---

### f. Dynamic scheduling
Q: What information would a scheduler need at runtime to choose the next operation instead of using a fixed list?

A: It would need things like:
- Which operations are ready
- Current queue/workload at each stage
- Estimated execution time
- Memory cost of each operation
- Which operation will feed the next stage
- Which operations are waiting on dependencies/communication
Then it can score the available operations and choose the best one dynamically.

Basically, all the terms from the Lyapunov score formula would matter. The queue (Q_s, Q'_s), memory cost, time taken, number of op waiting etc.



