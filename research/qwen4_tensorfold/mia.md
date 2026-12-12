# Mia’s Qwen4 DFlash2 recipe on RTX Spark N1X

Mia’s Qwen4 release vendors TensorFold 1.3.8 and enables the RadixArk DFlash2 drafter. The target uses FP8G dense projections and an FP8G vocabulary head. At model load the engine quantizes checkpoint BF16 head weights to E4M3 with a separate FP32 scale for each group of 64 weights. DFlash2 has its own affine4 proposal head. Mia reports 79.4 tokens/s for single-stream prose on a DGX Spark with 512K context, sampling and thinking enabled. [Pinned recipe and published benchmarks](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark/tree/0add00a630aededaac78fe730b6e8f410280d7b9) · [Target vocabulary head load](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark/blob/0add00a630aededaac78fe730b6e8f410280d7b9/TensorFold/zig/src/families/flashnext/cuda_prompt.zig#L182-L190) · [Drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)

## Measured results

On the RTX Spark N1X, combining the INT8 head with the packed BF16 DeltaNet projections reduced decode throughput by 30.5% across the 12 paired blocks. The stock path generated 205.0 tokens/s on counting and 63.2 tokens/s on prose, compared with 137.8 and 42.4 for the combined treatment. [Timed requests and complete token IDs](mia-results/measure.jsonl.gz)

| Target decode path | Counting median, tok/s | Prose median, tok/s | Paired change vs stock | Approx. 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Mia stock FP8G | 205.0 | 63.2 | Reference | |
| INT8 head | 190.7 | 56.1 | −7.2% | −12.0% to −2.0% |
| Packed BF16 DeltaNet | 143.6 | 48.6 | −25.8% | −31.6% to −19.5% |
| Both replacements | 137.8 | 42.4 | −30.5% | −34.6% to −26.1% |
| Dense BF16 DeltaNet | 164.4 | 57.5 | −14.2% | −18.5% to −9.6% |

Each prompt supplied six blocks of six 256-token requests. The stock path ran twice per block. Changes use the geometric mean of within-block throughput ratios, with the geometric mean of the two stock rates as the baseline. Intervals use Student’s *t* on the 12 log ratios and describe repeatability for these fixed prompts. The stock repeats differed by +2.5% (−4.7% to +10.3%). At the same BF16 precision, the packed projection reduced throughput by 13.5% relative to the dense projection (−18.5% to −8.3%). Adding the head to the packed projection reduced throughput by another 6.3% (−10.9% to −1.5%). The interaction estimate was +0.9% (−7.0% to +9.5%). [Analysis script](summarize.py)

The stock repeats returned identical IDs in all 12 blocks, and the pristine binary matched the patched stock path in all eight checks. Every treatment matched all six 256-token counting outputs. On prose, replacing the FP8G target head first changed output token 24, and replacing the DeltaNet projection first changed token 10. Dense and packed BF16 returned identical IDs in every block. DFlash2 draft acceptance varied across requests that produced the same IDs. The integration logs confirm that each treatment invoked its intended kernels. Both binaries also probed for two optional clustered prefill symbols that this source provides only for the four-rank variant. All requests completed on the single GPU. [Pristine checks](mia-results/pristine.jsonl.gz) · [Kernel launch records](mia-results/patched-server.log.gz) · [Optional symbol lookup in Mia’s source](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark/blob/0add00a630aededaac78fe730b6e8f410280d7b9/TensorFold/zig/src/families/flashnext/cuda_batch_kernels.zig#L58-L75)

On the 1,024-token counting prompt, stock generated 208.3 and 231.8 tokens/s in the two orders. The combined path generated 163.6 and 174.3 tokens/s. All eight requests returned the same 1,024 IDs. [Long runs](mia-results/long.jsonl.gz)

The two original long head-only runs split by order. In a follow-up on the same running server, each arm first generated one untimed 1,024-token warmup. Six more blocks alternated which arm ran first. The INT8 head was slower in all six, by 4.7% on the paired geometric mean (approximate 95% interval −7.0% to −2.2%). Stock generated a median 237.2 tokens/s (range 228.9–238.5), against 224.5 (221.7–228.6) for the INT8 head. All 12 timed requests generated the same 1,024 IDs. The original two runs are excluded from the follow-up estimate. [Follow-up measurements](mia-results/long-head.jsonl.gz) · [Warmups](mia-results/long-head-warmup.jsonl.gz) · [Harness](mia-long-head.py)

## Local comparison

The local fixture uses the same counting and observatory prompts, 4,096-token context, one text stream, greedy decoding and disabled thinking as the MTP experiment. The server keeps Mia’s FP8 KV cache, DFlash2, mixed taps, target window graphs and recipe CUDA settings. The server calibrates DFlash2 window costs at startup with stock kernels. Every treatment on the switchable binary uses that calibration.

The packed and dense BF16 treatments restore the four checkpoint input projections of each DeltaNet layer. The INT8 screen computes the winning token against the checkpoint BF16 head for unmasked, greedy target verification windows of up to 16 rows. The DFlash2 proposal head stays active throughout. An INT8-head treatment can therefore change the output from Mia’s stock FP8G target head. The patched engine includes the selected treatment and greedy-head eligibility in its CUDA graph cache keys. [Engine patch](mia-ablation.patch)

## Reproduction

Build the CUDA kernels and pristine server from the pinned Mia recipe with Zig 0.17.0 and a host-compatible SM121 CUDA compiler. The patched server uses precisely those compiled kernel images plus the shared BF16/INT8 bridge from the [MTP experiment](README.md#reproduction).

```sh
cd "$MIA_RECIPE/TensorFold"
zig build fatbins native -Dnvcc="$NVCC" -Dsm=121 -Doptimize=fast --prefix "$BUILD/stock"
cd "$MIA_PATCHED_RECIPE"
git apply "$EXPERIMENT/mia-ablation.patch"
cd TensorFold
zig build native -Dfatbins="$BUILD/stock/fatbin" -Doptimize=fast --prefix "$BUILD/patched"
```

Export `MIA_RECIPE`, `MODEL_VIEW` and `DFLASH_DIR` as absolute paths. Use a fresh directory for receipts. Run the first launch in a separate terminal, then stop it when the eight pristine requests finish.

```sh
bash "$EXPERIMENT/mia-launch.sh" "$BUILD/stock/native/bin/tensorfold-native"
python "$EXPERIMENT/serve_bench.py" pristine "$RUN"
```

Initialize `$RUN/mode` with the byte `0`. Start the patched server in a separate terminal. The following paths assume that the bridge and weights have already been built as in the MTP experiment.

```sh
LD_PRELOAD="$BRIDGE_BUILD/libq4bridge.so" Q4_ABLATION_WEIGHTS="$BRIDGE_BUILD/weights" \
  Q4_ABLATION_MODE="$RUN/mode" bash "$EXPERIMENT/mia-launch.sh" "$BUILD/patched/native/bin/tensorfold-native"
python "$EXPERIMENT/serve_bench.py" gates "$RUN"
python "$EXPERIMENT/serve_bench.py" measure "$RUN"
python "$EXPERIMENT/serve_bench.py" long "$RUN"
```


Run `mia-long-head.py "$RUN"` on the patched server to repeat the 1,024-token follow-up. The 12 timed requests form six pairs. To recover the reported effect, average the six within-pair log head-to-stock throughput ratios and exponentiate. Compute the interval on that log scale with Student’s *t* on five degrees of freedom. The full measured launches and binary hashes are saved with the receipts. [Pristine launch](mia-results/pristine-config.json) · [Patched launch](mia-results/patched-config.json)
