# Lossless packing of Qwen4 weights already stored in FP8

**Stock TensorFold MXFP8 remains the faster Qwen4 DeltaNet projection on the N1X.** NWC layout 1 recovered all 758,906,880 logical E4M3 bytes and reduced weight storage from 786.68 to 685.74 MB including group scales. The fastest fused NWC reader took 5.254 ms at eight verification rows, versus 3.183 ms for stock. End-to-end serving throughput was not measured. [Fused projection experiment](#fused-reader-on-the-n1x) [Upstream format](https://github.com/parda21/NWC/blob/648b35ff74f1456e9c7912aac4c044ce8cdc47d3/docs/format.md) · [Per-layer results](../../research/qwen4_tensorfold/results/nwc-storage.json)

## How much room is there?

On December 6, 2026, I built NWC revision `648b35f` for the RTX Spark N1X. I regenerated the MTP recipe’s MXFP8 codes from its prepared Qwen4 projection weights with the existing group-of-32 quantizer, inverted the stock tile permutation, and fed the original quantized bytes directly to NWC. Each matrix has 12,352 rows and 2,048 columns. NWC’s CUDA decoder reconstructed all three layouts with zero byte mismatches on every matrix. The measurement covers the projection weights. It does not exercise a grouped-scale NWC matmul. [Quantizer and stock launch](../../research/qwen4_tensorfold/probe_bf16x.py) · [Probe](../../research/qwen4_tensorfold/probe_nwc_storage.py)

| Layout | Total bytes, 30 projections | Saved vs stock |
| --- | ---: | ---: |
| TensorFold stock MXFP8, padded | 786,677,760 | Reference |
| Raw logical FP8 codes, original scale buffer | 782,745,600 | 0.50% |
| Earlier seven-bit-plane packer | 727,442,572 | 7.53% |
| NWC 0, prefix codes in row order | 695,419,048 | 11.60% |
| **NWC 1, prefix codes in tensor-core fragment order** | **685,738,864** | **12.83%** |
| NWC 2, fixed-width ranks with exceptions | 742,919,120 | 5.56% |

All rows include the 23,838,720 original scale bytes. NWC sizes count the allocated encoded planes, tables, headers, offsets and decoder read-ahead padding. They exclude matmul workspace, allocator rounding and the placeholder row scales used only to call upstream’s unscaled byte decoder. The logical layouts omit 64 unused code rows per matrix. Against raw codes with the same padding removed, layout 1 still saves **12.39%**. Its footprint is **41.70 MB below the earlier bit-plane packer**. These are decimal MB of weight data. [NWC receipts](../../research/qwen4_tensorfold/results/nwc-storage.json) · [Bit-plane receipts](../../research/qwen4_tensorfold/results/mxfp8-plane.json)

The empirical zero-order entropy of the logical FP8 bytes ranged from 6.627 to 6.764 bits per weight across layers and averaged 6.677. An ideal independent-symbol coder with a distinct distribution per layer would use about 657.28 MB including unchanged scales, before indexes, tables or alignment. That leaves about 28.46 MB between NWC layout 1 and that ideal. A method exploiting correlations or compressing scales could do better. Reducing the **cost of decoding** has more scope to change the kernel result than approaching that particular byte limit. [Per-layer histogram entropies](../../research/qwen4_tensorfold/results/nwc-storage.json)

## Fused reader on the N1X

On December 6, 2026, I compared three fused NWC readers with TensorFold’s compiled stock qmmf kernel on the same checkpoint projections. Each coded kernel reads upstream layout 1 prefix streams and the original packed group-of-32 scales. It reconstructs the unscaled BF16 operand pairs inside the projection, runs TensorFold’s two MMA instructions for each group, applies the scale with an ordered FP32 fused multiply-add, and rounds the final output to BF16. The harness passes a null raw-weight pointer to every coded kernel. [Fused kernels](../../research/qwen4_tensorfold/nwc_projection.cu) · [Changes to the stock qmmf body](../../research/qwen4_tensorfold/qmmf_nwc_body.patch)

| Verification rows | Stock fatbin | Raw FP8 control | Upstream layout 1 | Layout 1 in stock operand order | Stock pipeline with NWC reader |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.160 | 3.498 | 5.435 | 5.198 | 6.424 |
| 4 | 3.167 | 3.663 | 5.455 | 5.216 | 6.444 |
| 8 | 3.183 | 3.858 | 5.521 | 5.254 | 6.450 |
| 16 | 3.223 | 4.002 | 5.807 | 5.370 | 6.497 |

Times are median milliseconds per pass over all 30 distinct projections. At eight rows the stock range was 3.171–3.203 ms and the fastest coded range was 5.240–5.686 ms. Across two seeded BF16 inputs per row count, each of the three fused NWC readers matched stock on **21,492,480 output elements**, as did the raw control. Upstream decoding also recovered all code bytes before timing. Inputs were synthetic. The benchmark measured projection latency on a shared desktop. [CUDA events, selected configurations and correctness counts](../../research/qwen4_tensorfold/results/nwc-fused.json)

The canonical reader rearranges decoded operands in warp-local shared memory. An offline permutation within each 32-weight group lets the second reader decode straight to TensorFold’s operand registers. That variant took 685,739,448 bytes, just 584 bytes more across the model than canonical NWC. The third reader uses the same permuted weights in the recipe’s 16-by-64 qmmf pipeline, retaining its activation staging, packed scale loads and output epilogue. A separate raw-E4M3 control runs the custom projection arithmetic with native weight bytes. It shows that the custom projection schedule itself accounts for some of the latency gap. The raw and coded arms were tuned independently, so subtracting their final timings would not isolate the prefix decoder alone. [Benchmark harness](../../research/qwen4_tensorfold/probe_nwc_fused.py)

I screened 4, 8 and 16 warps per block, and two split-K configurations that preserve the final groupwise accumulation order. The stock-pipeline variant screened two, three, four and six stages. Screening used six distinct layer weights and three observations per configuration and row count. The final comparison used the selected configuration per arm on all 30 weights, ten position-balanced blocks per row count and three CUDA graph replays per timed observation. Decoding a tile in register order helped, but every coded variant was slower than stock at every tested row count. I stopped before serving integration. The timing establishes a projection regression for these implementations. Draft acceptance, LM-head interactions and tokens/s remain unmeasured.

## Which published results apply?

I searched through December 6, 2026 for lossless E4M3/MXFP8 weight compression, fused GEMV and GEMM, entropy coding of already quantized weights, invariant bit planes, hardware memory compression, and speculative verification. I followed references and checked papers, author code and vendor documentation. The closest studies evaluate Llama or Qwen3. I found no published matched test of either Qwen4 Spark recipe with its grouped scales, speculative verifier and stock vocabulary head.

| Method | What the authors measured | Implication for Qwen4 |
| --- | --- | --- |
| **NWC**, September 2026 code | On Qwen3-4B, batch-one RTX 4070 decode went from 75.0 to 73.6 tokens/s against the authors’ raw weight-only FP8 implementation. Gate/up got faster (0.151 to 0.138 ms), QKV got slower (0.071 to 0.074 ms). The A16 fell from 25.8 to 20.1 tokens/s with the default coded layout. | Use the lane-local prefix decoder and literal nibble plane. Its matvec applies one scale per output row. TensorFold needs one scale per 32 weights. NWC’s scratch reduction and its prefill path, which materializes weights, change the execution path. [Pinned measurements, §§8–10](https://github.com/parda21/NWC/blob/648b35ff74f1456e9c7912aac4c044ce8cdc47d3/docs/results.md) · [CUDA source](https://github.com/parda21/NWC/blob/648b35ff74f1456e9c7912aac4c044ce8cdc47d3/csrc/nwc_ops.cu) |
| **MINE / dtANS-LLM**, November 2026 preprint | For ordinary per-channel E4M3 Llama 3.1 8B, Figure 3 reports 37.4 tokens/s on a 4060 Ti against a best comparator of 32.4, at 6.86 body bits/weight. On a 5090 the corresponding values are 169.5 vs 163.0 at **8.00** body bits/weight. The headline 2.52× and 1.48× use a different, entropy-regularized 2.1-bit checkpoint. | The tuner can choose native kernels per projection and compress the BF16 head. On many 5090 configurations it selected no coded body kernels. Fused decode serves one row, larger batches use materialization. Its sparse corrections and accumulation schedule also require a separate output check. [Figure 3 and §§4, 6](https://arxiv.org/pdf/2611.09424) |
| **ECF8**, October 2025 | Huffman coding of FP8 exponents reduced language-model memory by 9.8–14.8%. Under a 640 GB budget, the DeepSeek example raised batch capacity from 2 to 16. | A credible capacity option. The headline throughput includes that batch change. Its dynamic layer decompressor does not answer whether decoding inside an eight-row projection is profitable. [Tables 1–2](https://arxiv.org/html/2510.02676v1) |
| **Tile-addressable rANS**, ISCA 2026 | Tan et al. decode into shared memory while other warps consume tiles. They give bitrates for INT8, AWQ4, FP4 and E5M2 FP8. Their H200 kernel comparison includes large batches and 4,096 input tokens. | Provides a design for reusing one decoded tile across verification rows. A matched E4M3 group-32 result at 1–16 rows is still needed. [Sections V–VI](https://arxiv.org/html/2606.15789v1) |
| **ZipNN low-precision study**, August 2025 | E4M3 weight exponents compressed. On the authors’ FP4 examples the scale factors carried most of the usable redundancy. | Count code and scale streams separately. The 4-bit vocabulary screen and the FP8 body have different distributions. [Sections 3–4](https://arxiv.org/html/2508.19263v1) |
| **EntroLLM and LazyWeights**, 2025–26 | EntroLLM’s Jetson implementation Huffman-decodes quantized integers on CPU once per sequence. LazyWeights tunes the quantizer, interleaves Huffman lanes and prototypes a DRAM-to-L2 decode unit on FPGA. Its projected Orin results combine measured device data and decoder estimates. | Neither supplies a drop-in N1X GPU reader. Both explain why the source quantizer and the location of decompression matter. [EntroLLM, Table 3](https://arxiv.org/pdf/2505.02380v4) · [LazyWeights, §§V–VII](https://arxiv.org/html/2611.17108v1) |

### Other mechanisms checked

- **BF16 register decoding.** ZipServ’s bitmaps and NyoomFloat12’s eight-weight groups are candidates for a BF16 kernel. Binade also publishes a CUDA implementation and benchmark log, which flags a token mismatch across timed runs. For these particular DeltaNet layers, the existing local bf16x implementation already beat dense BF16 but took 5.65 ms against MXFP8’s 3.29 ms at eight rows. The BF16 literature is more relevant to a component that actually reads BF16. [ZipServ code](https://github.com/HPMLL/ZipServ_ASPLOS26) · [NF12 code](https://github.com/dphnAI/nf12) · [Binade log](https://github.com/GuyShafir/binade/blob/b8a0afa207627244997388a7012759f17469545b/results/cuda/Llama-3.1-8B-Instruct/decode_speed.md) · [Local comparison](qwen4-lossless-packing-literature.md)
- **Bit planes and grouped integers.** EuroSys 2026's Invariant Bit Packing removes bits constant within groups and overlaps reconstruction with PCIe transfers. ISCA 2016's BPC takes differences, forms bit planes and encodes common patterns in proposed memory hardware. NVIDIA’s Cascaded codec combines run-length, delta and bit packing. IBP is the closest named precedent for the earlier seven-plane experiment. Its reported LLM improvement is for transfer-bound offload. [IBP paper](https://arxiv.org/abs/2605.30728) · [BPC paper](https://www.mbsullivan.info/attachments/papers/kim2016bpc.pdf) · [nvCOMP Cascaded](https://docs.nvidia.com/cuda/nvcomp/cascaded.html)
- **Other hardware and standalone decoding.** ISCA 2026's ENEC uses block bit packing and vector operations on Huawei Ascend. DietGPU offers a callable GPU rANS byte decoder. NeuZip entropy-codes floating-point exponents and offers both lossless and reduced-mantissa modes. A decoder that writes the whole expanded matrix to device memory also leaves the matrix to be read by the consumer. The application here calls for measuring that traffic or fusing the reader. [ENEC](https://arxiv.org/abs/2604.03298) · [DietGPU](https://github.com/facebookresearch/dietgpu) · [NeuZip](https://arxiv.org/abs/2410.20650)
- **Checkpoint storage.** NSDI 2026's ZipLLM deduplicates related models and compresses weight differences. That can reduce the cost of keeping multiple recipe checkpoints. It has a different optimization target from reading the same resident weights for every token. [ZipLLM paper and artifact](https://www.usenix.org/conference/nsdi26/presentation/wang-zirui)

## Can hardware compression keep the stock kernel?

The N1X returned 1 for CUDA generic compute data compression support. The driver granted the requested compression attribute on a 788,529,152-byte VMM allocation. On the same device, the separate memory-decompression algorithm mask was zero. CUDA generic compression can reduce physical traffic for compressible patterns while preserving normal load instructions. nvCOMP's explicit Decompression Engine has a different API and its default backend can fall back to software. [CUDA VMM guide](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/04-special-topics/virtual-memory-management.html#compressible-memory) · [nvCOMP FAQ](https://docs.nvidia.com/cuda/archive/13.4.3/nvcomp/decompression_engine_faq.html)

I copied the same padded codes and scales into two identically sized VMM allocations through GPU store instructions. The only requested allocation difference was the compression flag. The stock qmmf fatbin ran all 30 projections per graph. CUDA events timed five replays per observation, with 12 paired blocks per row count and alternating order. All 10,746,240 output elements checked matched bit for bit on synthetic inputs. [Probe](../../research/qwen4_tensorfold/probe_vmm_compression.py) · [Raw CUDA events and granted flags](../../research/qwen4_tensorfold/results/vmm-compression.json)

| Input rows | Ordinary VMM, median ms (range) | Compressible VMM, median ms (range) |
| ---: | ---: | ---: |
| 1 | 3.029 (2.964–3.282) | 3.054 (3.031–3.570) |
| 4 | 3.027 (2.989–3.224) | 3.164 (3.065–3.360) |
| 8 | 3.137 (3.004–3.254) | 3.174 (3.111–3.421) |
| 16 | 3.094 (3.028–3.420) | 3.213 (3.149–3.365) |

The compressible allocation did not improve median latency at any tested row count. The observations overlap on this shared desktop. We did not collect physical DRAM byte counters, so the achieved hardware compression ratio remains unknown. This comparison uses ordinary VMM as its contemporaneous control.

## What to test in the two recipes

For **TensorFold MTP**, keep the stock DeltaNet projection for latency-sensitive serving. The earlier bandwidth-only estimate allowed about 0.4 ms to unpack at eight rows. The fastest fused NWC implementation finished 2.071 ms behind stock even after its storage saving. The existing seven-plane format remains a separate, untested fused-reader candidate. [Original projection observations](../../research/qwen4_tensorfold/results/bf16x-timing.json)

For **Mia DFlash2**, profile the actual grouped FP8G body and target head separately. The target head stores an FP32 scale for each 64 weights. TensorFold MTP already uses an affine4 screen and BF16 verification on eligible windows. MINE’s head was BF16, so its head result motivates this ablation without estimating either recipe’s gain. Compare stock, projection-only, head-only, and both together for each recipe on identical prompts and drafter settings. Record target output bits or winners, draft acceptance, verification row counts and end-to-end tokens/s. The previous combined treatment lost 24.2% on MTP and 30.5% on Mia. A new treatment earns adoption through a repeatable serving gain against its own recipe. [TensorFold ablation](../../research/qwen4_tensorfold/README.md) · [Mia ablation and target-head source](../../research/qwen4_tensorfold/mia.md)

### Reproduction

Use the prepared weights and TensorFold build described in the [original experiment](qwen4-lossless-packing-literature.md#reproduction). NWC needs its pinned source built for the local architecture. The second probe uses the CUDA Python driver bindings. Run the two probes sequentially when timing.

```sh
git clone https://github.com/parda21/NWC.git "$NWC_SRC"
git -C "$NWC_SRC" checkout 648b35ff74f1456e9c7912aac4c044ce8cdc47d3
nvcc -ccbin "$HOST_CXX" -arch=sm_121 -std=c++17 -O3 --shared -Xcompiler=-fPIC \
  "$NWC_SRC/csrc/nwc_ops.cu" -o "$NWC_SRC/nwc/lib/nwc_ops.so"
cd research/qwen4_tensorfold
PYTHONPATH="$NWC_SRC" python probe_nwc_storage.py "$RECIPE_BUILD/weights" nwc-storage.json
python probe_vmm_compression.py "$RECIPE_BUILD" vmm-compression.json
```

To reproduce the fused comparison, build against the same NWC checkout and the recipe’s patched TensorFold CUDA sources. The build script checks the source digests before applying the stock-body change in the build directory.

```sh
cd research/qwen4_tensorfold
python build_nwc_fused.py "$ENGINE/zig/kernels/cuda" "$NWC_SRC" "$PROBE_BUILD" --ccbin "$HOST_CXX"
PYTHONPATH="$NWC_SRC" python probe_nwc_fused.py "$RECIPE_BUILD" "$PROBE_BUILD/projection.so" nwc-fused.json
```
