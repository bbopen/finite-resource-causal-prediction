# Qwen4 TensorFold ablation on RTX Spark N1X

The stock recipe beat the combined packed DeltaNet and INT8 head in all 12 paired blocks on each engine. The combination reduced decode throughput by **24.2% on the MTP fork** and **30.5% on Mia’s DFlash2 recipe**. Each recipe ran the same 72-request schedule on one N1X with a 4,096-token context and greedy decoding. The changes below compare each treatment with its own engine’s stock path.

| Treatment | MTP fork | Mia DFlash2 |
| --- | ---: | ---: |
| INT8 verification head | −5.8% | −7.2% |
| Packed BF16 DeltaNet | −20.7% | −25.8% |
| Both | −24.2% | −30.5% |
| Dense BF16 DeltaNet control | −9.2% | −14.2% |

At 256 generated tokens, stock Mia produced 205.0 tokens/s on counting and 63.2 on prose. Stock MTP produced 98.5 and 71.7 respectively. The counting outputs agreed across engines. The prose outputs first differed at token 10. The engines also differ in target quantization, kernels and drafting policy, so these absolute rates describe the complete recipes. [Mia DFlash2 experiment](mia.md)

## Recipe sources

The [Qwen4 single-Spark recipe](https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold/tree/76bb567c8d7904be8ec5d5f2b7d0bad676ad0a9e) descends from [Mia's single-Spark Flash Next recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold). The upstream recipe targets Qwen3.8. The Qwen4 fork pins TensorFold `93a2e93ecebff8aa52b88e58c5dd222516e69c5f`, applies 17 patches, and runs the official [Qwen4-35B-A3B-FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c). Patch 0017 re-quantizes the dense body projections to MXFP8. Patch 0007 uses an affine 4-bit screen and BF16 verification for eligible greedy verification windows.

Mia also published a [separate Qwen4 recipe](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark/tree/0add00a630aededaac78fe730b6e8f410280d7b9) on December 6. It uses DFlash2 by default. The MTP results below apply to the December 4 fork.

## End-to-end MTP decode on N1X

The stock recipe won all 12 paired blocks against each replacement. In the eight longer runs, stock produced the same 1,024 counting tokens at 91.0 and 91.4 tokens/s. The combined replacement produced them at 70.0 tokens/s in both orders.

| Decode path | Counting, tok/s | Prose, tok/s | Paired change vs stock | Approx. 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Stock recipe | 98.5 | 71.7 | Reference | |
| INT8 head | 93.0 | 66.5 | −5.8% | −6.8% to −4.8% |
| Packed BF16 DeltaNet | 80.1 | 55.6 | −20.7% | −22.1% to −19.3% |
| Both replacements | 76.8 | 52.1 | −24.2% | −26.0% to −22.3% |
| Dense BF16 DeltaNet control | 89.0 | 64.6 | −9.2% | −9.7% to −8.7% |

Throughputs are medians by prompt. Each of six blocks per prompt contained both stock labels and all four replacements, each generating 256 tokens. For each block, the denominator is the geometric mean of its two stock rates. Reported changes are geometric means of the 12 paired ratios. The intervals use Student’s *t* on log ratios across those blocks and describe repeatability on these two fixed prompts. The two stock labels differed by +0.03% (−0.69% to +0.75%). TensorFold measures decode from the first token through the last and divides the remaining token count by that time. The 72 timed requests produced 18,432 tokens. The eight longer requests added 8,192 tokens. The checkpoint fetch log recorded zero traffic during those 80 requests. [Short runs](results/measure.jsonl.gz) · [Long runs](results/long.jsonl.gz) · [Launch settings](results/config.json)

The unmodified recipe binary reproduced the stock control’s token IDs in all eight independent requests (two prompts, two lengths, two repeats). At 256 tokens it delivered 86.9–89.7 tokens/s on counting and 61.4–66.0 on prose. These later rates were lower than the interleaved stock medians. The percentages in the table use contemporaneous controls within each block. [Unmodified binary runs](results/pristine.jsonl.gz) · [Server log](results/pristine-server.log.gz)

Adding the INT8 head to the packed projection reduced throughput by 4.4%. The combined throughput was 1.5% above the product of the two individual throughput ratios (approximate 95% interval +1.0% to +2.0%). The two penalties therefore overlapped slightly.

The INT8 head preserved every generated ID across all 12 paired comparisons at each DeltaNet precision. Dense and packed checkpoint BF16 also agreed in all 12. Restoring BF16 changed the prose continuation at output token 87. The counting output stayed identical even in the longer runs, although restoring BF16 changed how many MTP drafts the target accepted. These comparisons used greedy decoding, one concurrent request and a 4,096-token context on a shared N1X desktop. Absolute rates can vary with workload and clock speed.

The same-precision control isolates the cost of the packed kernel. Packing reduced the BF16 projection weight layout from 1.526 GB to 1.172 GB across 30 layers, yet reduced decode throughput by 12.7% versus dense BF16 (−14.4% to −10.9%). The stock MXFP8 layout calculates to 0.787 GB, including scales and padding. The INT8 vocabulary screen alone occupies 511 MB. The server reports 304 MB for TensorFold’s affine4 copy. These are weight layouts. The experiment keeps all treatments resident for switching and does not measure production memory savings. [Weight sizes](results/weight-bytes.json) · [TensorFold launch records](results/patched-server.log.gz)

### Projection kernel time

CUDA events measured a graph that runs all 30 DeltaNet input projections once with their distinct layer weights. Both modes used identical BF16 inputs, tile geometry and output format. Each observation averaged five graph replays. Six paired blocks alternated which mode ran first. At eight rows the dense path took 7.19–7.83 ms per graph and the packed path took 12.06–12.53 ms. This isolates the cost of fetching and unpacking this layout inside the projection, independently of which drafts the model accepts.

| Rows per projection | Dense BF16 median (ms) | Packed BF16 median (ms) |
| ---: | ---: | ---: |
| 1 | 7.20 | 12.67 |
| 4 | 7.61 | 12.95 |
| 8 | 7.34 | 12.28 |
| 16 | 7.12 | 12.24 |

[CUDA event timings](results/projection-timing.json) · [Timing harness](time_projection.py)

## Treatments

| Label | DeltaNet decode input projection | Greedy verification head |
| --- | --- | --- |
| A, B | Recipe MXFP8 | Recipe affine4 screen |
| D | Losslessly packed checkpoint BF16 | Recipe affine4 screen |
| H | Recipe MXFP8 | INT8 screen |
| J | Losslessly packed checkpoint BF16 | INT8 screen |
| F | Dense checkpoint BF16, same MMA tile as D | Recipe affine4 screen |

D versus A changes the precision of the projection weights *and* the implementation. D versus F isolates packing at the same weight precision. The custom GDN tile decodes the checkpoint weights in shared memory and retains TensorFold's MMA operations, FP32 accumulation and BF16 store. The head uses the exact-lm-head CUDA source at `d1a805abc49bd8863f36f85bacee389217047fb1`. It computes the top two BF16-rounded scores and passes the first winner to TensorFold's greedy sampler. The hook applies to windows of up to 16 rows where TensorFold already selects its two-stage head and requests one winner. Prompt, sampled and unsupported paths use normal recipe dispatch.

## Reproduction

Build the pristine engine from the recipe-pinned source with its patches, Zig 0.17.0, the Qwen4 geometry and an SM121-capable CUDA toolkit. Prepare the recipe's tokenizer-compatible checkpoint view. The following commands use experiment-local absolute paths for the engine checkout, experiment build directory, model view, compiled fatbins and exact-lm-head checkout. The host compiler must be compatible with nvcc.

```sh
PYTHONPATH="$EXACT_HEAD" python prepare_weights.py "$MODEL_VIEW" "$BUILD/weights"
python build_ops.py "$ENGINE" "$EXACT_HEAD" "$BUILD"
nvcc -arch=sm_121 -O3 -std=c++20 --expt-relaxed-constexpr -Xcompiler=-fPIC \
  --shared -I"$ENGINE/zig/kernels/cuda" "$BUILD/projection.cu" "$BUILD/head.cu" -o "$BUILD/kernels.so"
g++ -shared -O2 -fPIC -I"$CUDA_HOME/include" bridge.cpp -L"$BUILD" -Wl,-rpath,"$BUILD" \
  -l:kernels.so -L"$CUDA_HOME/lib64" -lcudart -o "$BUILD/libq4bridge.so"
python patch_engine.py "$ENGINE"
```

Build the patched engine using the same geometry and compiler options as pristine. Start it with `LD_PRELOAD=$BUILD/libq4bridge.so`, `Q4_ABLATION_WEIGHTS=$BUILD/weights` and `Q4_ABLATION_MODE=$BUILD/mode`. Initialize the mode file with the single ASCII byte `0`. The measurement process changes that byte between sequential requests. Graph keys include the arm so that a captured stock graph cannot serve a packed request. Check that the server reports both replacement launch sites during the appropriate arms.

Run `serve_bench.py pristine "$BUILD"` against the pristine binary, then `gates`, `measure` and `long` against the patched binary. The fixture uses loopback port 19347, a 4,096-token window, a single text stream, Qwen4's FP8 KV setting, greedy generation, MTP drafting and no thinking. Save the server's token IDs, throughput, accepted drafts, TTFT, and elapsed seconds. The measurement schedule assigns each of six labels to each position once for each of two prompts. Use `summarize.py` with the gzip-compressed JSONL receipts to recompute the paired results.

On local synthetic BF16 inputs, the packed port matched the pinned TensorFold CUDA kernel on 10,746,240 output elements across 30 layers and row counts 1, 4, 8 and 16. The INT8 path matched the exhaustive TensorFold head's greedy ID and winning score on 232 rows, including zero-input ties. [Projection check](results/projection-compare.json) · [Head check](results/head-compare.json)
