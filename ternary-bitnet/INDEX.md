# BitNet b1.58 on a laptop CPU: a ternary inference engine in C and AVX2

*Yuvraj Singh Bhadoria · December 2026 · [github.com/YuvrajSinghBhadoria2/ternary](https://github.com/YuvrajSinghBhadoria2/ternary)*

> I wrote a small inference engine for BitNet b1.58 that runs entirely on a laptop CPU: GGUF I2_S weights, an AVX2 ternary GEMV, and a plain C forward pass. It decodes at 13.8 tok/s on an i7-9750H, which works out to roughly 85% of the machine's measured DRAM bandwidth. What follows is the file format, the kernel, and the measurements, including the parts that are projections rather than results.

The model is `microsoft/bitnet-b1.58-2B-4T`, the 2B-parameter 1.58-bit release, in its I2_S GGUF form (1.18 GB on disk). There is no PyTorch and no ggml in the decode path. The engine is a GGUF parser in Python, two C kernels, and a forward pass in C. Greedy decode on a six-core i7-9750H lands at 13.79 ± 0.62 tok/s. Per token the decoder reads 1.178 GB, so the achieved bandwidth is 16.24 GB/s. Independent streaming reads on this laptop top out around 19 GB/s, which puts the engine at about 85% of the memory wall.

The rest of this note is how that number happens, and where it stops being true.

## 1. What 1.58 bits buys you

In BitNet b1.58 every linear weight is one of −1, 0, or +1.

$$
w \in \{-1,\;0,\;+1\}.
$$

Three values need $\log_2 3 \approx 1.585$ bits each, which is where the name comes from. The GGUF encoding spends two bits and leaves one code unused. The size is not the interesting part. It is that a ternary matvec never multiplies by a weight: each term is $+x$, $0$, or $-x$, so the inner loop becomes byte unpacking and integer addition. On AVX2 that is `vpmaddubsw` plus a running correction sum, with no float multiply anywhere in the weight path.

## 2. The file format

The published checkpoint stores each linear weight in I2_S, GGUF type 36. The layout is worth knowing because reading it wrong gives silently wrong logits rather than a crash.

![I2_S packing: a 32-byte block expands to 128 ternary weights](assets/02_i2s_format.png)

*Figure 1. I2_S packing. A 32-byte block expands to 128 weights across four 2-bit planes; a single f32 scale and a 32-byte tail follow the packed data.*

A 32-byte block holds 128 weights. Byte `gp` carries the weights at positions `gp`, `gp+32`, `gp+64`, and `gp+96`, two bits each, in the fields `[7:6]`, `[5:4]`, `[3:2]`, `[1:0]`. Codes 0, 1, and 2 mean −1, 0, and +1; code 3 is unused. One f32 scale sits at offset `n/4` for the whole tensor, followed by a 32-byte tail, so a tensor costs `rows·cols/4` bytes plus 36.

Take the byte `0b10010010`. The fields are `10`, `01`, `00`, `10`, which decode to +1, 0, −1, +1 for the four positions that byte owns. The kernel reads a weight as `(code−1)·scale`, but it does not apply the −1 per weight. It computes

$$
\sum_i (\text{code}_i - 1)\,x_i \;=\; \sum_i \text{code}_i\,x_i \;-\; \sum_i x_i,
$$

so the correction is one sum of the activation row, shared across every output row.

## 3. The engine

The code is four files. `gguf.py` parses the v3 header, metadata, and tensor table, and dequantizes I2_S, F16, and F32. `kernels/i2s_gemv.c` is the AVX2 ternary matvec plus an F16C matvec for the head. `kernels/forward.c` is the block itself: RMSNorm, RoPE, grouped-query attention, the gated FFN, residuals, and a greedy argmax. `model.py` memory-maps the weights and binds the structs.

![The decode path and the operations inside one transformer block](assets/01_architecture.png)

*Figure 2. The decode path, and what happens inside one transformer block. The sub-norms before the output and down projections are part of the checkpoint and are reproduced in `forward.c`.*

One detail is easy to get wrong. The checkpoint normalizes the concatenated attention output with `attn_sub_norm` before the output projection, and normalizes the FFN activation with `ffn_sub_norm` — over the 6,912-wide dimension — before `down`. Both are in `forward.c`. Skip either and the logits still look plausible; they are just wrong.

Everything here is batch size one and greedy. That is the scope of the measurements below.

## 4. Where the bytes go

I summed the real tensor table, per token.

![Bytes read per decoded token, by component](assets/03_budget.png)

*Figure 3. Bytes read per decoded token, from the real GGUF tensor table. The tied F16 LM head is the largest stream.*

| component | bytes | share |
|---|---:|---:|
| FFN I2_S (`gate`, `up`, `down`) | 398,134,080 | 33.8% |
| Attention I2_S (`q`, `k`, `v`, `o`) | 122,883,840 | 10.4% |
| LM head F16 (tied embedding) | 656,670,720 | 55.7% |
| F32 RMSNorm weights | 1,761,280 | 0.15% |
| total | 1,179,449,920 | 100% |

A 2-bit model sounds like it should be dominated by the 2-bit weights. It is not. The tied F16 embedding and LM head is 0.657 GB of the 1.179 GB read per token, 56%. The ternary FFN is 0.398 GB and attention 0.123 GB. The vocabulary projection is the biggest single stream, and it is not quantized at all.

That changes what is worth optimizing. The first target is the head, not the ternary kernels.

## 5. Decode is a bandwidth problem

With batch size one, each token streams the whole footprint once, so throughput is bandwidth divided by bytes.

$$
\text{tok/s} \;\approx\; \frac{\text{bandwidth}}{\text{bytes per token}}.
$$

Plug in 1.178 GB and 16.24 GB/s and you get 13.79, which is the measurement restated. The useful question is how close 16.24 is to what the laptop can do.

![Decode throughput against effective bandwidth, and the achieved fraction of the DRAM ceiling](assets/05_roofline.png)

*Figure 4. (a) Decode throughput against effective bandwidth, with the measured point and the laptop's 18–21 GB/s ceiling. (b) The engine reaches about 85% of that ceiling.*

On this machine a sustained stream is about 18–21 GB/s, so 16.24 is roughly 85% of it. There is not much left to win in the arithmetic. The remaining levers are reading fewer bytes — the head, then the KV cache — or streaming faster, and streaming is already close to the ceiling.

## 6. Threads

If the loop is limited by memory, more cores stop helping once the memory system saturates. That is what happens. One thread gives 6.21 tok/s, four give 13.25, and six give 13.79. The step from four to six adds about 4%. Parallel efficiency falls from 85% at two threads to 37% at six, which is what a bandwidth-bound kernel should do.

![Throughput and effective bandwidth versus OpenMP thread count](assets/06_threads.png)

*Figure 5. (a) Throughput versus OpenMP threads, mean ± s.d. over five 24-token windows. (b) Effective bandwidth for the full per-token footprint and for I2_S weights alone.*

| threads | tok/s | speed-up | efficiency | effective BW |
|---:|---:|---:|---:|---:|
| 1 | 6.21 | 1.00× | 100% | 7.3 GB/s |
| 2 | 10.52 | 1.69× | 85% | 12.4 GB/s |
| 3 | 12.53 | 2.02× | 67% | 14.8 GB/s |
| 4 | 13.25 | 2.13× | 53% | 15.6 GB/s |
| 5 | 13.24 | 2.13× | 43% | 15.6 GB/s |
| 6 | 13.79 | 2.22× | 37% | 16.2 GB/s |

![Speed-up versus ideal and parallel efficiency](assets/07_efficiency.png)

*Figure 6. (a) Measured speed-up against linear ideal. (b) Parallel efficiency.*

Figure 5(b) shows the reason. The full-footprint curve climbs toward the 18–21 GB/s wall and flattens, while the I2_S-only curve tops out near 7.2 GB/s because the ternary weights are only 44% of the traffic.

## 7. Context

So far the context is short. At longer context the decoder also reads the KV cache, and that grows with length. The cache is f32 here: 30 layers × 2 × 5 KV heads × 128 × 4 bytes.

$$
30 \times 2 \times 5 \times 128 \times 4 = 153{,}600 \text{ bytes per context token}.
$$

At 4,096 tokens that is 0.629 GB per token, for a total of 1.807 GB. At 16.24 GB/s that projects to 9.0 tok/s, about a third less than the short-context number.

![Per-token read and projected decode versus context length](assets/04_context.png)

*Figure 7. (a) Per-token read versus context length. (b) Projected decode at the measured 16.24 GB/s. The long-context points are projections, not measurements.*

Those long-context points are projections. I did not run a 4K benchmark. They assume the same bandwidth and a clean contiguous cache stream, and real decode will be a little worse. Keeping the cache in f16 would halve the slope, which is the obvious next change.

## 8. Latency

In a separate 64-token run at `OMP=6`, per-token latency was 63.5 ms mean, 62.1 ms median, 9.3 ms standard deviation, with one 134 ms outlier. The mean implies about 15.7 tok/s, which does not match the 13.79 headline. Both are real. This is a shared, thermally variable laptop, and fresh bench runs landed anywhere from 14.3 to 20.9 tok/s depending on what else was running. I report the conservative five-window figure as the headline and treat absolute throughput as ±20%. The scaling curves and the byte counts are the parts that hold still.

![Per-token decode latency over 64 tokens, and the distribution](assets/08_latency.png)

*Figure 8. (a) Per-token latency over 64 greedy tokens, with an 8-token moving mean. (b) The distribution.*

## 9. Does it compute the right thing?

A fast kernel that computes the wrong thing is not useful. I checked the AVX2 GEMV against a separate vectorized NumPy decoder, with no shared C or AVX2, on real tensors and real activations. Over 16,384 rows from `blk.0.attn_q`, `blk.5.ffn_gate`, and `blk.11.ffn_up`, the two agree to *r* = 1.000000000000, maximum absolute difference 4.77 × 10⁻⁷, RMS 6.61 × 10⁻⁸. That is float32 accumulation order, nothing more.

![AVX2 kernel against an independent NumPy decoder, and the residual distribution](assets/09_parity.png)

*Figure 9. (a) AVX2 kernel against an independent NumPy decoder on `blk.5.ffn_gate`. (b) Residuals over all three checked tensors.*

I have not completed a token-ID parity run against Microsoft's `bitnet.cpp`. The reference build gave me trouble and I did not want to claim a comparison I had not run. What is verified is parity against an independent decoder I wrote, plus correctness on real weights.

## 10. Scope

This is a small readable engine, not a serving system. Batch one, greedy, one sequence, no paged attention and no batching. It is characterized at short context and modeled beyond it, on one laptop. The structural results — the 44/56 split, the ~85% of bandwidth, the four-thread saturation, the linear KV slope, the 1e−7 parity — follow from the format and the data movement and should hold on other machines. The absolute throughput is specific to this one.

## 11. Reproducing it

```bash
# compile the engine (macOS / clang example)
clang -O3 -mavx2 -mfma -mf16c -fPIC -shared -Xpreprocessor -fopenmp -lomp \
  -o kernels/libi2s.so kernels/i2s_gemv.c kernels/forward.c

# put ggml-model-i2_s.gguf from microsoft/bitnet-b1.58-2B-4T-gguf into models/

# correctness
OMP_NUM_THREADS=6 python3 check_i2s.py
OMP_NUM_THREADS=6 python3 check_parity.py
OMP_NUM_THREADS=6 python3 check_ref_parity.py

# demo and benchmark
OMP_NUM_THREADS=6 python3 demo.py models/bitnet-b1.58-2B-4T-i2_s.gguf "The capital of France is" 32
OMP_NUM_THREADS=6 python3 bench.py --model models/bitnet-b1.58-2B-4T-i2_s.gguf --n 24
```

## References

- Ma et al., *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits* (2024). [arXiv:2402.17764](https://arxiv.org/abs/2402.17764)
- Wang et al., *BitNet: Scaling 1-bit Transformers for Large Language Models* (2023). [arXiv:2310.11453](https://arxiv.org/abs/2310.11453)
- Microsoft, *BitNet b1.58 2B-4T* and `bitnet.cpp`. [github.com/microsoft/BitNet](https://github.com/microsoft/BitNet)
- GGUF format specification. [github.com/ggerganov/ggml](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021). [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- Shazeer, *GLU Variants Improve Transformer* (2020). [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)

---

*Code and figures: [github.com/YuvrajSinghBhadoria2/ternary](https://github.com/YuvrajSinghBhadoria2/ternary). Measured on an i7-9750H (6C/12T, macOS, AVX2 + F16C) with `OMP_NUM_THREADS=6`. Greedy decoding only.*
