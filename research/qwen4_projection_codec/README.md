# Preserving Qwen4 decode projections with packed BF16 weights

This experiment targets the fused Q/K/V, Z and B/A input projection in each of Qwen4-35B-A3B’s 30 Gated DeltaNet layers. Each batch-one decode step consumes 30 matrices of shape 12,352 by 2,048. Together they contain 1,517,813,760 BF16 weight bytes. The packed representation takes 1,166,158,912 bytes including its decoding metadata, a reduction of 351,654,848 bytes (23.2%). These figures describe weight payload. The comparison fixture keeps native weights for prefill and holds all three layouts for side-by-side testing.

## Serving result

On the shared DGX Spark, the packed implementation raised streamed decode throughput by a median **10.9% against stock** across 13 completed comparisons matched by prompt and round. Packed won 12 of 13. Replacing the stock kernel with the dense, arithmetic-matched implementation gave a median 7.3% gain. Packing the weights gave a further **3.4% against that dense control**. All three used the stock LM head. These rates apply to one active Qwen4 request on the benchmark server.

| Paired throughput comparison | Median change | Observed range | Faster pairs |
| --- | ---: | ---: | ---: |
| Matched dense vs stock | +7.3% | −6.7% to +21.5% | 12/13 |
| Packed vs stock | +10.9% | −16.4% to +17.3% | 12/13 |
| Packed vs matched dense | +3.4% | −22.2% to +18.4% | 10/13 |

Three short prompts covered counting, prose and code. Each request streamed 96 tokens with greedy sampling and a fixed seed. The timing spans the 95 intervals between the first and last tokens. A separate graph did the equality checks. Three warmups and three audit requests were excluded from timing.

The planned six rounds rotated through all six orders of the three methods for each prompt. Another inference workload used the same GPU during the run. A separate request then entered the benchmark server during the 40th timed request, forced a batch of two and blocked the next cache flush. Only the 13 complete three-way comparisons before that overlap are included, 39 timed requests in all. Stock ranged from 12.66 to 34.95 tok/s. Pooling the 13 rates for each arm gives medians of 34.28 stock, 32.62 dense and 29.05 packed, reversing the paired comparison as GPU load changed. The median paired packed-over-stock gains were 10.9% on counting, 10.7% on prose and 11.0% on code. On counting, stock and packed generated the same tokens and packed finished first in each of the four pairs. The reversal between pooled and paired medians limits the serving evidence. An exclusive GPU run is needed to establish a dedicated-server rate.

The audit compared both projections bit for bit on the **same hidden state** at every Gated DeltaNet layer for 285 live decode steps. All 105,609,600 BF16 outputs agreed over 8,550 projections. In independent generations, all four counting stock/packed pairs produced identical 96-token sequences. None of the five prose or four code pairs did. Stock itself produced five distinct prose continuations and four distinct code continuations on those same fixed-seed prompts. We verified the projection on the observed states. Whole-server sequence equivalence remains open.

[Computed serving statistics](serving-results.json) · [Raw token IDs and arrival times](serving-receipt.json.gz) · [Live per-step mismatch counts](live-audit.jsonl.gz) · [Server scheduling log excerpt](serving-schedule.log.gz)

## Representation and arithmetic

The sign and all seven significand bits remain literal. Within a tile of 128 weights, the encoder finds the minimum and maximum exponent. If the span fits in four bits, it stores each exponent as an offset from the minimum. Otherwise it writes all eight exponent bits for the tile. Each tile has a four-byte header covering exponent storage location, base and format. Of 5,928,960 tiles, 63,793 needed literal exponents. The encoder reversed both the layout transformation and the bit packing and checked every weight against the checkpoint.

The GPU reconstructs BF16 values in registers and accumulates products in FP32. The original exploratory kernel recovered every weight but its sum order changed some rounded BF16 outputs. Preserving the Qwen4 recurrent state also requires preserving the arithmetic at this boundary.

For the reference input shape, the Spark’s cuBLAS kernel accumulates 16 partial sums. Lane j visits columns j, j+16, j+32 and so on. Four levels of pairwise additions merge lanes at offsets 8, 4, 2 and 1. We recovered the tree from cancellation probes using two opposite powers of two and a unit value in a third position. Their final BF16 sum reveals which leaves merge first. The tree matched the expected ordering at every branch of the 2,048-column kernel in 348,204 probes. The probes also recovered the analogous 4,096-column cuBLAS tree. The serving change covers the input projection only.

On 12 probe inputs per layer, including zero and independent normal BF16 activations, each of the three matched-order launch configurations agreed with the native projection on all 4,446,720 output elements. The serving fixture is specific to batch one, the tested matrix shape, runtime and hardware. The evidence concerns the observed dispatch and tested inputs. NaNs, extreme exponents and other cuBLAS kernels need separate treatment.

The connection to the monograph is its requirement to preserve the requested output when a representation discards information. Here the following recurrent computation consumes the entire BF16 vector. In an initial test, INT8 row enclosures certified the exact rounded output for zero of 395,264 elements of a real layer’s input projection on 32 synthetic hidden vectors. Lossless exponent encoding removes redundant stored bits and makes the representation error zero. It then remains to preserve the reduction order. [Rowwise enclosure theorem](../../causal-prediction-monograph/sec7b_signed_pruning.tex)

Lossless exponent coding and fused decompression for LLM weights have prior art. DFloat11 and ZipServ are relevant comparisons. We tested a tile-local literal fallback and a reduction order checked against this Spark’s reference kernel. We have no head-to-head benchmark against either system. [DFloat11](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8e8b4449c80879215ff2ee47b6dd01a6-Abstract-Conference.html) · [ZipServ](https://home.cse.ust.hk/~weiwa/papers/zipserv-asplos26.pdf)

## Kernel timing

Median GPU time for 30 consecutive input projections, measured with CUDA events across nine rounds, each containing five batch-one CUDA graph replays. The kernels loaded all 30 distinct checkpoint matrices. Input activations were synthetic. The matched dense and packed kernels use 256 threads per block and the same arithmetic and weight order.

| Implementation | Milliseconds for 30 input projections |
| --- | ---: |
| Native BF16 projection | 10.062 |
| Matched-order dense BF16 | 7.244 |
| Matched-order packed BF16 | 6.535 |

The measured replay saved 3.527 ms against the native projection. The incremental saving attributable to packing over the matched dense implementation was 0.709 ms. The replay times omit all intervening layers, launches and serving interactions. [Raw projection timings and accuracy counts](projection-results.json)

## Reproduction

The experiment used a DGX Spark GB10, PyTorch 2.14.1+cu130 and SGLang container image ID `sha256:562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec`. In that environment run the following from this directory.

```sh
nvcc -std=c++17 -O3 -arch=sm_121 --shared -Xcompiler=-fPIC native_order.cu -o matched.so
python bench.py /models/Qwen4-35B-A3B-NVFP4 replay.json --preserve
python probe_tree.py recovered-tree.json
```

To replay the exploratory unpinned-order experiment, compile `projection.cu` to `codec.so` with the same flags and omit `--preserve`. [Exploratory results](exploratory-results.json) · [Reduction tree verification](tree-check.json)

For serving, reserve exclusive access to the GPU and to the benchmark process. The driver switches a server-wide graph selector, so the process must receive only benchmark traffic. Start with a fresh scratch directory mounted at `/race` containing `bench.py`, `matched.so`, `serving/proj_hook.py` and `serving/serving_bench.py` (the last two copied directly into the directory). Put `stock` in `/race/mode`, add `/race` to `PYTHONPATH` and apply [the serving patch](serving/sglang.patch) with `patch -p1` from the isolated SGLang checkout’s `python` directory. Launch with the normal checkpoint, TP 1, CUDA decode graph batch size 1, static memory fraction 0.55, 8,192 total-token cap and 4,096 context limit. Run with container networking disabled (`--network none`, `GLOO_SOCKET_IFNAME=lo`, `NCCL_SOCKET_IFNAME=lo`) and use `docker exec -w /race CONTAINER python serving_bench.py`. The driver connects to container-local port 30000. The driver sets a fixed sampling seed, switches pre-captured graphs and flushes the prefix cache between requests. Disabling Docker networking still leaves localhost accessible to processes running inside that container. Reserve that access as well. An earlier run on a published test port was discarded when another request entered the server. Stock and optimized graphs share the same LM head.

Recompute the published serving table from the saved data with the following command.

```sh
python serving/summarize.py serving-receipt.json.gz live-audit.jsonl.gz
```
