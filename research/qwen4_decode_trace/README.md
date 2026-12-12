# Live Qwen4 batch-one decode on DGX Spark

The 30 DeltaNet input projections consumed 26.5–28.5% of the stock model-forward GPU time across two sustained rounds. Changing just those projections improved median paired decode throughput by **9.8%** on three short prompts and **9.1%** on a 3,072-token code prompt. Most of the gain came from the tuned dense kernel. Lossless weight packing added **1.8%** and **1.6%** respectively over that dense control. All modes used the stock vocabulary head and ran without speculative decoding.

## Live stock timing

The first survey traced 15 requests of 16 generated tokens each. The 30 input projections took 8.15 ms of a 28.66 ms forward pass. We repeated the trace over the same 96-token completions as the throughput benchmark. Each of the following rounds covered counting, prose and code, with 95 post-prefill decode steps per request. The table reports the median of 285 observed GPU intervals per row per round. The instrumentation records spans on the GPU during actual graph replay. Sum-of-medians rounding can differ from the median of the total.

| GPU time per token | First sustained round | Second sustained round |
| --- | ---: | ---: |
| DeltaNet input projections | 10.18 ms | 8.21 ms |
| Feed-forward stages including MoE | 10.33 ms | 7.30 ms |
| Logits processing including stock head | 6.74 ms | 5.35 ms |
| Full attention including projections and QSA | 3.97 ms | 2.85 ms |
| DeltaNet output projections | 2.89 ms | 2.29 ms |
| Other DeltaNet operations | 1.23 ms | 0.55 ms |
| Remaining forward work | 3.12 ms | 2.24 ms |
| **Whole forward graph** | **38.44 ms** | **28.79 ms** |

The routed-expert module accounted for 4.87 and 3.50 ms within the feed-forward spans. Those spans include other work and can contain overlapping branches. The longer-context trace measured 8.23 ms for DeltaNet inputs, 7.55 ms for feed-forward stages, and 3.70 ms for full attention in a 29.97 ms forward pass. Which stage ranks first depends on the run. At the two observed short-prompt shares, halving the input projection time in isolation would improve model-forward throughput by about 15–17%, assuming the other intervals stay fixed.

The trace copy of the stock graph writes GPU global-timer stamps immediately before and after each selected operation. The analyzer checks the interval counts, parent containment and nonoverlap of the top-level partition. Markers and any stream waits inside a region contribute to the observed duration. CPU scheduling, token delivery and sampling outside the graph are excluded. Each timed request used a separate graph without markers, auditing or per-step synchronization. [Initial trace](trace-results.json) · [Sustained trace](sustained-results.json) · [Longer-context trace and results](context-results.json)

## Paired serving test

The dense control and the packed kernel use the same layout and FP32 reduction order. The packed kernel also decodes BF16 exponents in registers. It reads 1.166 GB of input-projection weights per step, compared with 1.518 GB for dense. The fixture retains native weights for prefill. [Kernel and checkpoint verification](../qwen4_projection_codec/README.md)

| Input | Stock tok/s | Tuned dense tok/s | Packed tok/s | Dense vs stock | Packed vs stock | Packed vs dense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three short prompts, 18 comparisons | 26.33 | 28.40 | 28.88 | +7.8% | +9.8% | +1.8% |
| 3,072-token Python prompt, 6 comparisons | 25.30 | 27.20 | 27.63 | +7.5% | +9.1% | +1.6% |

Rates are per-method medians. Percentage changes are medians of comparisons matched by prompt and round. All six method orders were exercised for each prompt, with a cold prefix cache and fixed greedy settings. Throughput spans the first to last streamed token of each 96-token short-prompt response or 64-token longer-prompt response. Omitting the final interval gives the same rounded gains against stock. Prefill time is excluded.

Packed beat stock in 18/18 short-prompt comparisons and 6/6 longer-prompt comparisons. Packed beat tuned dense in 18/18 and 5/6 respectively. Absolute short-prompt stock throughput varied from 26.21 to 34.83 tok/s. Paired packed-over-stock gains ranged from +9.3% to +47.3% on short prompts and +1.1% to +9.3% on the longer prompt. All timings are retained. The cause of the change in absolute speed remains undetermined. The upper extreme would exceed the gain expected from the traced stage alone at fixed operating conditions and should not be used as a performance claim. [Short-prompt rates and ranges](serving-results.json) · [Longer-prompt rates and ranges](context-results.json)

## Preservation and isolation

Across the four audit requests, native and packed kernels received identical hidden states on 348 live steps. All **128,954,880 BF16 projection elements** matched bit for bit. All six independent counting pairs produced the same 96 tokens. Independent prose, code and longer-prompt stock/packed pairs diverged. Stock itself generated six different prose continuations, five different short-code continuations, and six different longer-code continuations. The observed projection equality establishes a narrower result than whole-server sequence equivalence. [Short audit](live-audit.jsonl.gz) · [Longer-context audit](context-audit.jsonl.gz)

The GPU was idle initially. One private, network-isolated SGLang container served all 108 requests. The monitor collected 1,006 samples covering all requests, with at most 0.752 s between samples, and found zero foreign GPU compute PIDs. The schedule log confirms the expected prompt sizes, one request at a time and zero cached tokens. The private server was stopped and the GPU returned to idle. [Validation](validation.json) · [GPU samples](gpu-processes.jsonl.gz) · [Scheduler log excerpt](schedule.log.gz)

## Reproduction

Use the [sibling serving fixture](../qwen4_projection_codec/README.md) for the pinned image, checkpoint, weight codec and graph patch. Apply `patch_runner.py` to its already-patched decode graph runner. Place `body_trace.py`, `stamp.cu`, `experiment.py`, `sustained.py` and `context_check.py` in the fresh directory mounted at `/race`. Compile the marker library inside the image with `nvcc -O3 -arch=sm_121 --shared -Xcompiler=-fPIC stamp.cu -o stamp.so`. Bind the test server to container-local 127.0.0.1 on port 25483. Use the same single-rank settings, graph batch size 1, 4,096 context cap and 8,192-token pool as the sibling fixture. Run the host-side `monitor.py CONTAINER DIRECTORY` before sending requests.

Inside the container, run `experiment.py trace`, `experiment.py serving`, `sustained.py`, and `context_check.py` in that order with Python. The GPU trace accumulates 225, 570 and 75 rows across the initial, sustained and longer-context phases. The equality audit accumulates 285 and 63 rows for the short and longer prompts. The saved raw files below separate those phases.

| Phase | Raw requests and output IDs | Raw GPU timestamps |
| --- | --- | --- |
| Short trace | [Requests](trace-requests.json.gz) | [Timestamps](trace.jsonl.gz) |
| Sustained trace | [Requests](sustained-requests.json.gz) | [Timestamps](sustained-trace.jsonl.gz) |
| Uninstrumented short-prompt serving and audit | [Requests](serving-requests.json.gz) | |
| 3,072-token input, trace, serving and audit | [Requests and input IDs](context-requests.json.gz) | [Timestamps](context-trace.jsonl.gz) |

Recompute the summaries from this directory.

```sh
python analyze_trace.py trace.jsonl.gz trace-requests.json.gz
python analyze_trace.py sustained-trace.jsonl.gz sustained-requests.json.gz
python ../qwen4_projection_codec/serving/summarize.py serving-requests.json.gz live-audit.jsonl.gz
python context_results.py .
python validate.py .
```
