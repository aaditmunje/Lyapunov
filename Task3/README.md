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

a. vec_add.cu
Q: What does blockIdx.x * blockDim.x + threadIdx.x compute?
A: The global thread index. Thats basically which element of the array that CUDA thread should process. A block has multiple threads. This formula helps compute which exact block ka which thread needs to be accessed.

Q: What did launch-vs-finish timing show?
A: Kernel launch time was much smaller/variable compared to actual GPU execution, because the CPU launch is asynchronous (IT DOES NOT WAIT FOR GPU).

Q: Why was the result still correct without cudaDeviceSynchronize() before the copy?
A: The blocking cudaMemcpy from GPU → CPU waits for the kernel to finish before copying the result. The normal cudaMemcpy() from device to host is synchronous/blocking

Q: When is synchronization really needed?
A: When you want to accurately time the kernel or need the CPU to know the GPU work has finished before continuing.

