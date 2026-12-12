# Qwen4 projection kernels on RTX Spark N1X

On the local N1X, lossless BF16 packing improved throughput of the 30 DeltaNet input projections by 22.08% over the same 256-thread kernel using dense weights. The packed version won all eight blocks. On the smaller shared-expert gate/up projection, the dense kernel won all eight blocks. These timings cover only the projection matrices. The N1X did not run a Qwen4 token-generation server in this experiment.

| Stage | PyTorch BF16 linear | Tuned dense BF16 | Packed BF16 | Packed vs tuned dense throughput, paired |
| --- | ---: | ---: | ---: | ---: |
| DeltaNet inputs, 30 layers | 8.502 ms | 6.240 ms | 5.135 ms | +22.08% (approx. 95% interval +19.42% to +24.79%) |
| Shared-expert gate/up, 40 layers | 1.063 ms | 0.732 ms | 0.792 ms | −9.86% (−14.23% to −5.26%) |

Times are median CUDA-event milliseconds per sweep of distinct checkpoint matrices. Each stage used eight counterbalanced blocks with two identical PyTorch controls, one dense run and one packed run. Each run had four windows of 128 consecutive CUDA graph replays. Percentages use the geometric mean of the eight within-block ratios of mean run latency, dense divided by packed. Intervals use a Student t interval on the log ratios with seven degrees of freedom. In the final 128 replays of each run, DeltaNet retained a 20.47% throughput gain over dense. The local GPU also served the desktop and had two resident compute processes.

We fetched the BF16 projections from RadixArk/Qwen4-35B-A3B-NVFP4 revision `7d83fac3c8f038eebf69d6373e332853fb5001a7`. For each layer, ten matched synthetic input vectors (one zero, nine random) produced identical BF16 output bits across PyTorch, dense and packed. This covered 3,705,600 DeltaNet and 409,600 shared-expert values. During timing each layer reuses its final input. The experiment includes no recurrent update, routed-expert work, sampling, KV-cache growth or speculative verification.

The local timing baseline is PyTorch linear. The earlier end-to-end Qwen4 measurements used SGLang. The published Qwen4 TensorFold recipe derived from Mia’s Flash Next recipe uses a different FP8 expert checkpoint and defaults to MXFP8 dense projections. Its authors report 33.4 to 43.2 tok/s with drafting off when they enable MXFP8. A direct TensorFold speedup remains unmeasured. [Published Qwen4 TensorFold recipe](https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold/blob/76bb567c8d7904be8ec5d5f2b7d0bad676ad0a9e/README.md)

To reproduce, run `fetch.py DIRECTORY` in an empty scratch directory, build the sibling projection codec's `native_order.cu` as `DIRECTORY/matched.so` with `nvcc -O3 -std=c++17 -arch=sm_121 --shared -Xcompiler=-fPIC`, then run `measure.py DIRECTORY results.json` with CUDA-enabled PyTorch and NumPy. The driver records the device, PyTorch/CUDA versions, matrix sizes, parity counts and every timed window. [Raw measurements](results.json) · [Clock, temperature and utilization samples](telemetry.csv)
