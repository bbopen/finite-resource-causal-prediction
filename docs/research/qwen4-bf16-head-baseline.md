# How strong is the Qwen4 BF16 baseline on DGX Spark?

An exhaustive fused BF16 head raised single-stream greedy decode throughput by 2.6% over stock SGLang on this checkpoint. The INT8 screening path still ran 10.1% faster than that stronger BF16 control.

## Measured on 4 December 2026

| Serving path | Median decode, tok/s | Six-run range, tok/s | Median head time, ms | Median first token, ms |
| --- | ---: | ---: | ---: | ---: |
| Stock SGLang BF16 | 35.12 | 35.04–35.25 | 5.457 | 72.41 |
| Exhaustive fused BF16 | 36.03 | 35.94–36.12 | 4.777 | 71.61 |
| INT8 screen and BF16 verification | 39.68 | 39.62–39.79 | 2.210 | 71.71 |

One NVIDIA GB10 ran RadixArk/Qwen4-35B-A3B-NVFP4 in SGLang build `6df5d32`. Each path used the same loaded checkpoint, shared prefill, temperature zero, tensor parallelism of one and a batch-one decode CUDA graph. Speculative decoding was off. After one warmup per path, we ran all six permutations of the three paths on the same counting prompt, flushing the request cache each time. Throughput counts the 191 tokens after the first arrival, divided by their elapsed streaming time. All 18 measured requests produced identical sequences of 192 IDs. [Receipts, implementation patches and recomputation script](../../demos/qwen4-token-race/benchmark-evidence.zip)

The BF16 shortcut scores every vocabulary row. It rounds the accumulator to BF16 before selecting each block’s winner and breaks ties by lowest token ID. Both experimental serving paths pass the winner to the existing sampler in a full-size logits buffer. Neither requests logprobs. The fused kernel reads only BF16 weights, although the shared test fixture holds both weight formats so it can switch methods between requests. These runs do not measure standalone memory footprint.

A separate instrumented request evaluated all three heads on the same hidden state at every decode step. All 191 winning scores and IDs matched. CUDA events timed stock projection, fused BF16 and screened INT8 in that fixed order. Experimental head timing includes the sampler adapter. The stock projection returns logits for the existing sampler. The request timings include the complete path for every method.

## Direct winner microbenchmark

On the same Spark and checkpoint, a second test bypassed the SGLang adapter. Each CUDA graph returns a score and token ID. We used one all-zero hidden state to exercise ties and 31 seeded random BF16 states, with six replays per sample and rotating method order. This isolates head cost from server scheduling and sampling. The mismatch column counts disagreements with dense BF16 linear plus max on either score or ID.

| CUDA graph | Median, ms | Range, ms | Mismatched inputs out of 32 |
| --- | ---: | ---: | ---: |
| PyTorch linear + max | 5.262 | 5.250–5.347 | 0 |
| PyTorch matrix-vector product + max | 5.261 | 5.252–5.585 | 0 |
| Fused BF16, direct winner | 4.907 | 4.854–5.025 | 0 |
| INT8 screen and verify, direct winner | 2.075 | 2.066–6.767 | 0 |

The all-zero hidden state tied every row. The INT8 path took 6.767 ms on that input and 2.066–2.108 ms on the other 31 inputs. The value of screening depends on how many rows it can rule out.

## What limits a full scan

The 248,320 × 2,048 BF16 head holds 1,017,118,720 weight bytes. At the advertised 273 GB/s, a cold full scan alone would take 3.73 ms at peak bandwidth. The stock audit corresponds to about 186 GB/s of weight payload and the fused audit to about 213 GB/s. These are size-over-time calculations, not hardware-counter measurements. Writing and rereading one BF16 logit per row amounts to only 0.99 MB. Fusion removes some work around the projection, while INT8 also halves the dense weight payload of its first pass. [NVIDIA DGX Spark specifications](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)

FlashSampling describes reducing candidates inside projection tiles. Its B200 sampling experiments motivate testing fusion separately. The figures above come from a GB10 greedy-decoding test. This comparison establishes the fastest of the tested controls for this checkpoint and workload. It does not rank every GEMV implementation, quantization format, GPU, batch size or sampling mode. [FlashSampling, November 2026 revision](https://arxiv.org/abs/2603.15854)

## Which servers can use it?

Our adoption claim is a hypothesis about the ordinary greedy path. A server can consume a winner directly when it needs only the next token, provided the bounds and verifier account for every enabled operation that can change its score or eligibility. Repetition penalties, vocabulary masks and requested log probabilities can change what the head must return. Tensor-parallel vocabularies also need a global winner across ranks. SGLang and vLLM illustrate the integration points. This experiment exercised SGLang on one device. [SGLang sampler](https://github.com/sgl-project/sglang/blob/9e4452e2c9e26cda92054cbe019ab059f307e19d/python/sglang/srt/layers/sampler.py) · [vLLM logits processor](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/layers/logits_processor.py)
