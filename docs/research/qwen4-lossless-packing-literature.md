# Lossless BF16 packing for Qwen4 DeltaNet projections

The [extended FP8 packing search and N1X experiments](qwen4-native-fp8-packing.md) test upstream NWC layouts on the deployed precision and evaluate CUDA hardware compression with the stock projection kernel.

I tested the register-decoded `bf16x` format from Mia’s Inkling recipe on all 30 Qwen4 DeltaNet input projections. On the N1X it beat the earlier packed and dense BF16 paths at every tested row count, while TensorFold’s stock MXFP8 decode kernel was faster throughout.

## What the authors measured

- **NyoomFloat12 (October 2026).** A per-matrix power-of-two shift puts most exponents in one 16-value window. Eight ordinary weights occupy 12 bytes. A group containing an exception uses its slot to point to eight verbatim BF16 values. The ordinary path unpacks with register byte permutations and bitwise operations. On H100 SXM 80 GB, the Llama-70B gate/up projection took 245 µs packed, 308 µs with matched BF16 and 330 µs with cuBLAS. Across H100 shapes, packed/matched speedups ranged from 0.89× to 1.26×. The fast kernel recovered weight bits exactly but could round outputs differently from cuBLAS because it summed products in a different order. [Liberman et al., §§4–5 and Appendix I](https://www.alphaxiv.org/abs/2610.nyoomfloat12.pdf)
- **NyoomFloat12 serving.** On one H100, fused Qwen3-32B batch-one decode reached 51.6 versus 42.1 tokens/s for BF16. The separate 2.54× result used buffered decompression before GEMM for concurrent shared-prefix rollouts. Packing freed space for 74,903 versus 16,759 KV tokens. Capping NF12 to the BF16 cache budget reduced throughput to 0.41× BF16 on that workload. [Liberman et al., §5.3 and Appendix I](https://www.alphaxiv.org/abs/2610.nyoomfloat12.pdf)
- **ZipServ (ASPLOS 2026).** Three bitmaps per 8×8 tile encode offsets into a window of seven consecutive exponents plus an escape to full BF16. Offline layout follows the tensor-core operand fragments. During decode, ZipGEMM reconstructs weights directly in registers. During prefill, a separate decompressor feeds dense GEMM. The authors report 1.22× average serving throughput over vLLM at batches 8 and 32 across Llama-3.1-8B on one RTX 4090, Mistral-24B on two L40S and Llama-3.1-70B on four L40S. [Fan et al., §§4–6.5](https://arxiv.org/pdf/2603.17435)
- **DFloat11 (NeurIPS 2025).** Huffman-coded exponents, literal sign and mantissa bits, small on-chip decode tables and indexed stream positions yield about 30% model-size savings. A GPU kernel reconstructs weights a transformer block at a time for ordinary inference kernels. The reported 1.9–38.8× generation-throughput advantage measures the benefit of fitting on GPU compared with offloading uncompressed weights to CPU. The separate Llama-3.1-405B demonstration used eight 80 GB A100s. [Zhang et al., evaluation](https://arxiv.org/abs/2504.11651)
- **Cloudflare Unweight (April 2026 technical report).** Unweight Huffman-codes a 16-exponent palette and stores exceptional rows verbatim. It can transcode to fixed-width palette indices on load. A persistent Hopper kernel reconstructs tiles in shared memory for WGMMA, and an autotuner chooses a pipeline per projection and batch. On Llama-3.1-8B the report gives about 30% smaller MLP weights. Its H100 SXM5 serving configuration kept the down projection dense and achieved 100 versus 168 tokens/s at batch one, and 16,520 versus 23,464 at batch 1,024. These results quantify the cost of reconstruction even with fusion. [Nikulin, §§8 and 11, Table 9](https://research.cloudflare.com/papers/unweight-2026.pdf)
- **Tile-level ANS (June 2026).** Tan et al. implemented a software range-ANS decoder on A100 and H200. Independently addressable streams follow GEMM tile boundaries. Producer warps decode into shared memory while consumer warps run tensor-core operations. They compare kernels with CUTLASS and report up to 1.6× serving throughput when the compressed model admits larger batches. Liguori’s separate 2024 work describes an AMD FPGA implementation for Llama 2 weights and an ANS hardware decoder. Its LUT count and decoder rate characterize dedicated logic. [Tan et al., §§V–VI](https://arxiv.org/pdf/2606.15789) · [Liguori, hardware design](https://arxiv.org/abs/2404.10896)

## What transfers to Qwen4

The existing GB10 path streams 30 DeltaNet input matrices of shape 12,352 × 2,048. It stores a base and format per 128 weights, with full exponents on overflow. Across all 30 projections it measured 6.535 ms packed versus 7.244 ms for the matched dense kernel. On the shared SGLang server the median paired gain was 3.4% over matched dense across 13 complete comparisons, with a wide range. The serving audit compared both projections on identical hidden states. [GB10 projection layout, timings and audit](../../research/qwen4_projection_codec/README.md)

On RTX Spark N1X with speculative decoding, the direction reversed. Relative to matched dense BF16, packing reduced serving throughput by 12.7% in the TensorFold MTP recipe and 13.5% in Mia’s DFlash2 recipe. Relative to their respective stock MXFP8 and FP8G projections, the packed-only treatments lost 20.7% and 25.8%. Those latter comparisons also change precision and can change generated tokens and draft acceptance. TensorFold’s 30 projection layouts occupy 1.526 GB dense BF16, 1.172 GB packed BF16 and an estimated 0.787 GB stock MXFP8 including scales and padding. [TensorFold measurements](../../research/qwen4_tensorfold/README.md) · [Mia measurements](../../research/qwen4_tensorfold/mia.md)

**A further BF16 candidate** is NF12’s fixed eight-weight group with an exception buffer. Count exceptional groups and total bytes on each projection before changing the kernel. Lay groups out in the lane order consumed by the matched dense kernel, unpack into registers and preserve its FP32 reduction tree and final BF16 rounding. For multi-token verification, ZipServ and tile ANS suggest matching the packed layout to the consuming matrix instruction and amortizing decode across rows. Evaluate each row count against matched dense BF16 on identical hidden states, then compare serving against the deployed quantized recipe with the same drafter and head. The published GPU measurements leave those Qwen4 comparisons open.


## Measured on the RTX Spark N1X, December 6, 2026

The Inkling recipe credits Andy Shu’s pico for its format and reader. Its 8 × 32 tiles place weights in the order needed by two consecutive Tensor Core matrix instructions. The kernel prefetches coded weights, reconstructs BF16 pairs in registers and retains FP32 accumulation. I used the recipe’s default warp tile (NT=2, TC=4) and adapted its final store for an uncapped BF16 DeltaNet output. The earlier TensorFold port expands weights into shared memory. The two kernels also differ in tiling and scheduling, so their timing measures the implementations as a whole. [Inkling patch 0042](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold/blob/3c1c460cc9e0d1aeee97060f99c76ea45c8de92d/patches/0042-inkling2-target-head-on-exactly-coded-12-bit-bf16x-w.patch)

| Input rows | Earlier packed BF16 (ms) | Dense BF16 (ms) | Register-decoded bf16x (ms) | Stock MTP MXFP8 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 11.79 | 6.45 | 5.65 | 3.36 |
| 4 | 11.64 | 6.67 | 5.71 | 3.22 |
| 8 | 11.57 | 6.74 | 5.65 | 3.29 |
| 16 | 11.76 | 6.91 | 5.78 | 3.23 |

Each time is the median of eight position-balanced blocks. CUDA events time five graph replays per observation. Each replay consumes all 30 distinct checkpoint matrices for a fixed input row count. At eight rows the observed ranges were 11.41–11.90 ms (earlier packed), 6.21–7.10 ms (dense), 5.36–5.95 ms (bf16x) and 3.15–3.63 ms (MXFP8). All 758,906,880 logical weights round-tripped bit for bit through the bf16x host encoder and decoder. Both packed kernels matched dense BF16 on all 10,746,240 output elements checked with synthetic BF16 inputs. The MXFP8 arm used the MTP fork’s compiled qmmf kernel, the recipe’s 32-wide quantization rule and the corresponding tile dispatch; its relative RMS difference from the dense output was about 2.7%. The experiment measured projection time only. [Raw CUDA event observations and checks](../../research/qwen4_tensorfold/results/bf16x-timing.json)

The bf16x layout took 1,188,476,416 bytes against 1,172,172,096 for the previous packer. The faster implementation actually used 1.4% more bytes. Across the unpadded BF16 words, the observed zero-order entropy was 10.64 bits/weight. That statistic describes independent-word coding and leaves open schemes that exploit correlations. The existing MXFP8 body projections already use about 8.29 bits per logical weight including scales and padding.

### Preserving the deployed MXFP8 values

I also encoded the quantized E4M3 bytes in their kernel order. For each eight codes the probe stores seven bit planes and assumes the top exponent bit is set in every code. A group that violates the assumption carries one extra byte. Every 32 groups share a flag bitmap and a starting offset. On all 30 padded projections, 12.88% of groups needed that extra byte. The host decoder reproduced every E4M3 byte. Including all original scale bytes, the layout shrank from 786,677,760 to 727,442,572 bytes, a **7.53% saving**. This is a storage result. At eight rows, proportional scaling of the stock 3.29 ms with weight bytes would save only about 0.25 ms before unpacking costs. A fused reader would have to beat the measured stock kernel and match its output bits to support a speed claim. [Per-layer sizes](../../research/qwen4_tensorfold/results/mxfp8-plane.json) · [Encoder and round-trip check](../../research/qwen4_tensorfold/probe_mxfp8_plane.py)

### Reproduction

Use the existing [MTP experiment build and prepared projection weights](../../research/qwen4_tensorfold/README.md#reproduction). The Inkling CUDA include directory must contain the patched `inkling2/bf16x.cuh` (SHA-256 `2d0552ded7402de9da8c7568a2af609022376b584587afd59c5407a30eb12867`). The MXFP8 fatbin used here has SHA-256 `a66adc31e3d8a496c20779c92559ca43c68c2f6ec6e92806d3586e4fcdd883b6`.

```sh
cd research/qwen4_tensorfold
python build_bf16x_probe.py "$INKLING_CUDA" "$PROBE_BUILD" --ccbin "$HOST_CXX"
python probe_bf16x.py "$RECIPE_BUILD" "$PROBE_BUILD" bf16x-timing.json
python probe_mxfp8_plane.py "$RECIPE_BUILD/weights" mxfp8-plane.json
```
