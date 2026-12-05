# Torchless: a Q8_0/Q4_0 CPU inference engine in C and AVX2

*Yuvraj Singh Bhadoria · December 2026 · [github.com/YuvrajSinghBhadoria2/torchless](https://github.com/YuvrajSinghBhadoria2/torchless)*

> I wrote a CPU inference engine that runs the entire single-token forward pass — embedding dequant, RMSNorm, QKV, RoPE, grouped-query attention, SwiGLU, residuals, and the LM head — against raw GGUF Q8_0 and Q4_0 blocks, in about 1,000 lines of C plus AVX2 intrinsics, with no torch, no ggml, and no BLAS. It is per-step greedy-identical to llama.cpp on 64/64 tokens for a 135M model and 62/64 for a 2B model, runs at 1.10–1.16× llama.cpp's CPU decode speed on the 135M model at four threads, and halves the bytes with Q4_0 for a measured 1.60×. This note is the format, the kernel, the measurements, and the places where the claim stops.

Torchless is not a serving system. It is a single-sequence, batch-one, greedy decoder built to answer a narrow question: how much of a mature CPU inference stack can be reproduced from first principles, and how close to the memory wall can it get? The code is small enough to read in one sitting. Every number below is measured on one laptop — an i7-9750H (6 physical / 12 logical cores, AVX2 + F16C + FMA, no AVX-512, macOS) — and the head-to-head ratios are interleaved against llama.cpp build `76f186d` on the same GGUF files.

| | |
|---|---|
| Greedy parity | **64/64** SmolLM2-135M, **62/64** MiniCPM5-2B |
| Decode speed | **1.16×** llama.cpp at 4 threads (135M); **1.05–1.10×** on 2B |
| Q4_0 | **1.60×** over Q8_0 on 1.7B; **32/32** parity vs llama.cpp |
| Speculative decode | **1.24×** at γ = 2; token-identical to greedy |
| Weight streaming | **18.8 GB/s** Q8 / **15.9 GB/s** Q4 vs llama.cpp's **15.2 GB/s** |
| Dependencies | C + AVX2 + pthreads |

## 1. The block formats

Q8_0 and Q4_0 are block formats, not per-tensor scales. Each block covers 32 consecutive weights and carries its own fp16 scale. That is the whole trick: quantization error is bounded per 32 values, and the decoder never needs a lookup table or a dequantized copy of the tensor.

![Q8_0 and Q4_0 block layouts](assets/02_block_formats.png)

*Figure 1. Q8_0 and Q4_0 block layouts. A 34-byte Q8_0 block holds 32 int8 weights; an 18-byte Q4_0 block holds the same 32 values as packed nibbles. Both carry one fp16 scale.*

| type | scale | payload | bytes / 32 weights | bytes / weight | bits / weight |
|---|---|---:|---:|---:|---:|
| Q8_0 | fp16 | 32 × int8 | 34 | 1.0625 | 8.5 |
| Q4_0 | fp16 | 16 × packed nibble | 18 | 0.5625 | 4.5 |

For Q8_0 the stored value is

$$
w_i = d \cdot q_i,
$$

where $d$ is the fp16 block scale and $q_i$ is a signed int8. The dot product with an activation row $x$ is $\sum_i d\,q_i x_i$, so the kernel can keep everything in integer arithmetic until one float multiply per block.

Q4_0 packs two values into each byte: the low nibble is weight $i$, the high nibble is weight $i+16$, and each nibble means $(\text{nibble} - 8)$. The dequantized value is therefore

$$
w_i = d \cdot (\text{nibble}_i - 8).
$$

The kernel expands each byte to two signed int8 values with a 128→256-bit shuffle and then runs the same signed int8 dot as the Q8 path. There is no correction sum on the Q4 path because the nibble is already signed after the −8 bias. The arithmetic is cheaper per byte than Q8_0; the unpacking is not.

## 2. One token, end to end

The decode path is four pieces. `gguf.py` parses the GGUF v2/v3 header, metadata, and tensor table, and memory-maps the weights. `kernels/q8_gemv.c` is the AVX2 kernel, the batched GEMM, the full C forward pass, and the thread pool. `engine.py` binds the kernel through `ctypes` and exposes GEMV/GEMM calls. `spec_decode.py` is the speculative decoder. There is no PyTorch in the decode path and no ggml.

![The decode path and the operations inside one transformer block](assets/01_architecture.png)

*Figure 2. The decode path, and what happens inside one transformer block. Schematic for SmolLM2-1.7B: 24 layers, dim 2,048, FFN 8,192, 32 query / 32 KV heads, head dimension 64, vocabulary 49,152. QKV and gate/up share a dispatch.*

The forward pass is ordinary transformer decode, written out:

1. **Embedding row dequant.** Only the row for the current token is touched. A 130k-vocabulary model never needs a multi-GB fp32 embedding copy.
2. **RMSNorm.** Norms stay F32. They are a rounding error in the byte budget and exactness is cheap here.
3. **Fused QKV.** Q, K, and V share the same input, so they are one batched kernel call. The activation is quantized to int8 once and reused across the three weight matrices.
4. **RoPE, then grouped-query attention.** The KV cache is contiguous and written in place, layer by layer; there is no `concatenate` per token.
5. **Output projection, residual, second RMSNorm.**
6. **Fused gate/up.** The two FFN input projections are another single dispatch, again sharing one quantized activation.
7. **SiLU(gate) · up, down projection, residual.**
8. **Final RMSNorm, LM head, argmax.** If `output.weight` exists the engine uses the untied head; otherwise it falls back to the tied embedding.

The kernel itself is where the time goes. The Q8_0 GEMV processes **eight output rows at a time**, so one load of the activation vector feeds eight weight rows. The inner loop uses the AVX2 sign trick:

```
ax = |x|
sy = w * sign(x)
vpmaddubsw(ax, sy)  ==  x · w   (pairwise)
vpmaddwd(...)       ->  int32
fmadd(d_w * scale_x) per block
```

That avoids widening int8→int16 twice per block. The activation is quantized to int8 with round-to-nearest-even into a reusable scratch buffer, so there is no per-call allocation.

Two systems details matter more than the arithmetic. First, decode issues roughly **120 dispatches per token**, so the barrier is on the critical path. Replacing the pthread condition-variable barrier with an atomic generation counter plus a short `pause` spin — then blocking if a worker is descheduled — took the engine from roughly 35 to 110 tok/s in development. Second, Q/K/V and gate/up are fused dispatches, which removes three kernel launches and three redundant activation quantizations per layer. The full-model 4-thread advantage comes from these, not from a faster single-core dot product.

## 3. Where the bytes go

I summed the real tensor table of SmolLM2-1.7B, per decoded token.

![Bytes read per decoded token, by component](assets/03_budget.png)

*Figure 3. Bytes read per decoded token for SmolLM2-1.7B, from the real GGUF tensor table. Q4_0 halves every component because the quantization is uniform; the FFN is 70.6% of the stream either way.*

| component | Q8_0 bytes | share | Q4_0 bytes | share |
|---|---:|---:|---:|---:|
| FFN (`gate`, `up`, `down`) | 1,283,457,024 | 70.6% | 679,477,248 | 70.6% |
| Attention (`q`, `k`, `v`, `o`) | 320,864,256 | 17.6% | 169,869,312 | 17.6% |
| Embedding / LM head | 213,909,504 | 11.8% | 113,246,208 | 11.8% |
| F32 RMSNorm weights | 401,408 | 0.02% | 401,408 | 0.04% |
| **total** | **1,818,632,192** | **100%** | **962,994,176** | **100%** |

The shape of this budget is different from a 1.58-bit model. There the tied F16 embedding and LM head was 56% of the per-token read. Here every linear weight is block-quantized, so the head is only 11.8%, and the FFN is 70.6%. The largest stream is the one that is easiest to shrink: halve the FFN bytes and the whole model gets cheaper.

That is why Q4_0 is the next experiment, not a smarter attention kernel.

## 4. The memory wall

With batch size one, every token streams the entire weight footprint exactly once. Throughput is not a FLOP problem; it is

$$
\text{tok/s} \approx \frac{\text{bandwidth}}{\text{bytes per token}}.
$$

For SmolLM2-1.7B at Q8_0, the decoder reads 1.819 GB per token and runs at 10.31 tok/s, which is **18.8 GB/s effective**. The Q4_0 file reads 0.963 GB per token and runs at 16.53 tok/s, or **15.9 GB/s effective**. Independent streaming reads on this laptop top out at **18–21 GB/s**.

![Effective streaming bandwidth and Q4_0 decode throughput](assets/04_roofline.png)

*Figure 4. (a) Effective streaming bandwidth for torchless Q8_0, torchless Q4_0, and llama.cpp CPU, against the machine's measured 18–21 GB/s read ceiling. (b) Decode throughput for the same 1.7B model at Q8_0 and Q4_0. Q4_0 halves the bytes and gains 1.60×, but its effective bandwidth is lower because the nibble unpack becomes compute-bound.*

Q8_0 is at the low end of the measured ceiling. Q4_0 is not: it reads half the bytes but reaches only 15.9 GB/s, because expanding the nibbles costs roughly three times the arithmetic per byte. That is the first sign that the two quantizations do not scale the same way.

The roofline also sets the honest headline. A from-scratch engine can be at the memory wall and still be only ~10–15% ahead of a mature, heavily optimized project, because both are waiting on DRAM. The win is a tighter stream and less per-token overhead, not an algorithmic shortcut.

![Decode throughput against bytes read per token, with iso-bandwidth lines](assets/05_roofline_scatter.png)

*Figure 5. Decode throughput against bytes read per decoded token. Dashed lines are constant effective bandwidth. The 2B model and the speculative-decode point land on the same family of lines, which is the argument of the whole post in one view: every engine here is trading bytes for time along the same wall.*

## 5. Threads, and where the 1.16× comes from

If decode is bandwidth-bound, extra cores stop helping once the memory system saturates. On SmolLM2-135M, that happens early.

| threads | torchless | llama.cpp | ratio |
|---:|---:|---:|---:|
| 1 | 57.6 tok/s | 57.1 tok/s | 1.01× |
| 4 | **120.9 tok/s** | **104.5 tok/s** | **1.16×** |
| 6 | 106.2 tok/s | 103.6 tok/s | 1.03× |

Four threads is the reproducible win: 1.10–1.16× across sessions. Single-thread and six-thread runs are parity (1.01–1.03×). On the 6-core/12-thread part, six workers add hyperthread contention and both engines regress. Earlier 1.06× and 1.22× figures were background-load artifacts; they are not claimed.

On MiniCPM5-2B (≈2.4 GB working set per token), the same comparison is 6.7–7.2 tok/s for torchless and 6.3–6.5 tok/s for llama.cpp at four threads, or about 1.05–1.10×.

![Thread scaling and isolated kernel microbenchmark](assets/06_threads.png)

*Figure 6. (a) SmolLM2-135M Q8_0 decode against llama.cpp at 1, 4, and 6 threads, same file and prompt. (b) Isolated single-thread Q8_0 GEMV against ggml's `vec_dot`. The 4-thread win is a systems win; single-core bandwidth is at parity on the largest streams.*

The microbenchmark separates the two stories. Isolated, one thread, no thread pool:

| shape | size | torchless | ggml | ratio |
|---|---:|---:|---:|---:|
| cache-resident | 1.1 MB | 15.5 GB/s | 12.3 GB/s | **1.25×** |
| 2B attention | 4.5 MB (L3) | 11.6 GB/s | 10.1 GB/s | **1.15×** |
| 135M LM head | 30 MB | 6.4 GB/s | 6.7 GB/s | ~0.95× |
| DRAM stream | 71 MB | 6.3 GB/s | 6.9 GB/s | ~0.91× |

When the matrix fits in cache, the 8-row block wins 1.15–1.25× by sharing the activation load and quantization across eight rows and giving the core more independent work. When the matrix is a DRAM stream, both engines saturate the bus and are at parity; the 5–9% deficit on the largest streams is real and not worth hiding. No kernel beats DRAM bandwidth. The full-model 4-thread win is therefore a systems result: persistent thread pool, spin-then-block barrier, fused QKV/gate-up dispatches, and no per-token graph build or sampler. That is also why it appears at four threads rather than one.

## 6. Halving the bytes with Q4_0

The roofline says the only way to go materially faster is to read fewer bytes per weight. Q4_0 stores the same 32 values in 18 bytes instead of 34.

| weights | file | decode | effective | vs Q8_0 |
|---|---:|---:|---:|---:|
| Q8_0 | 1.82 GB | 10.31 tok/s | 18.8 GB/s | 1.00× |
| Q4_0 | 0.96 GB | **16.53 tok/s** | 15.9 GB/s | **1.60×** |

This is the format, not a kernel trick. The 1.60× is close to the 1.89× byte reduction, with the gap explained by Q4's lower effective bandwidth. At one thread the Q4 GEMV streams ~6.2 GB/s against Q8's ~10 GB/s: unpacking nibbles costs about three times the arithmetic per byte, so Q4 becomes compute-bound before it becomes bandwidth-bound and does not scale to six threads as cleanly (15.9 vs 18.8 GB/s). llama.cpp closes part of this gap with four-row-repacked kernels. That is the remaining headroom, and it is a kernel change, not a different conclusion.

The correctness checks are clean. `gguf.py` dequantizes Q4_0 exactly, the batched forward is bit-exact against B single-token forwards (`0.00000` logit difference), and per-step greedy output matches llama.cpp on the same Q4_0 file **32/32**, with no near-ties.

One negative result is worth stating. **Q4_0 and speculative decoding do not compose well here.** With a Q4 target the batched verifier becomes compute-bound sooner, so speculation adds only ~1.05× on top of Q4, versus ~1.25× on Q8. The best single-stream number on this machine is plain Q4_0 at ~1.6× over Q8_0. Speculation is the better lever only while the verifier is still bandwidth-bound.

## 7. Speculative decoding: read the weights once, verify many tokens

Single-stream decode re-reads every weight for every token. Speculative decoding is the one way past that wall: a small draft model proposes several tokens, and the target model verifies all of them in one batched weight pass. With greedy acceptance, the output is token-identical to the target's own greedy decode. It is an exact acceleration, not an approximation.

The setup is a SmolLM2-135M Q8_0 draft and a SmolLM2-1.7B Q8_0 target. They must share a tokenizer and vocabulary, and they do. The verifier is `q8_forward_batch()`: a batched Q8_0 GEMM that loads each weight block once and dots it against all `B` input rows.

![Speculative decode throughput, acceptance, and tokens per round](assets/07_spec_decode.png)

*Figure 7. (a) Speculative decode throughput for a 1.7B Q8_0 target with a 135M Q8_0 draft, against plain greedy decode. (b) Draft acceptance and tokens accepted per round. Acceptance decays with γ; past γ ≈ 4 the batched verifier is compute-bound and the round costs more than it saves.*

| γ | tok/s | acceptance | tokens / round | parity |
|---:|---:|---:|---:|---:|
| 2 | **10.98** | 70.3% | 1.73 | 64/64 |
| 3 | 10.87 | 60.3% | 2.21 | 64/64 |
| 4 | 9.24 | 46.9% | 2.37 | 64/64 |
| 6 | 7.98 | 38.5% | 2.46 | 64/64 |

Plain greedy target on the same run: **8.83 tok/s**. So γ = 2 is 1.24× and γ = 3 is 1.23×. Past that, the round gains are not enough to pay for the extra draft work: γ = 4 is roughly break-even with plain decode, and γ = 6 is slower. Run-to-run range on this shared host is ~1.2–1.4×; acceptance and parity are exact, timing drifts with background load.

Why only ~1.25× and not 3×? Two measured facts cap it.

1. **Acceptance decays.** The 135M draft agrees with the 1.7B target only 60–70% of the time at short γ, and acceptance falls to 38.5% by γ = 6. Tokens per round is therefore ~2, not ~6.
2. **The verifier goes compute-bound.** A single token is bandwidth-bound: 92 ms at ≈20 GB/s, the roofline. Batching helps per token (B = 4 is 0.41× the per-token cost of B = 1), but the round still grows (B = 4 is 1.64× one token, B = 6 is 2.19×). Past B ≈ 4 the CPU is doing arithmetic, not waiting on memory.

The honest ceiling on this hardware is ~1.4–1.6×, not the 2–3× seen on GPUs, where the batch stays bandwidth-bound to much larger B and a same-family draft accepts far more often. llama.cpp's own speculative decoder is slower than its own plain decode on these exact models (9.0 / 7.4 / 8.6 tok/s at γ = 3 / 5 / 8, versus 9.5 tok/s plain). The regime caps everyone; torchless still gets a real ~1.25× because the batched verifier is a single fused pass with no graph rebuild.

## 8. Does it compute the right thing?

A fast kernel that computes the wrong thing is not useful. The check is per-step greedy parity against libllama: feed each llama.cpp token back into the engine and compare the next-token argmax. That isolates per-step correctness from error accumulation.

| check | result |
|---|---|
| SmolLM2-135M, per-step greedy | **64/64**; one near-tie with top-2 margin < 0.01 |
| MiniCPM5-2B, per-step greedy | **62/64**; divergences at steps 17 and 19 |
| Batched forward vs B single forwards | bit-exact, max logit difference `0.00000`, 0 argmax mismatches |
| Speculative decode | **64/64** at γ = 2, 3, 4, 6 |
| Q4_0, same file vs llama.cpp | **32/32**, no near-ties |
| Kernel vs exact fp32 dequant | ~0.02 max per tensor; the two integer kernels agree to ~1e−6 |

On the 135M model the single near-tie is a top-2 margin below 0.01. The pure-NumPy oracle hits the same one. Free-running, without feeding the reference token back, gives 56/64 for both engines, diverging at step 55 on that near-tie.

On the 2B model the two divergences are steps 17 and 19, where the reference top-2 margins are 0.123 and 0.081. The per-logit error is ~0.1 (first-step logits have identical top-5, maximum absolute difference 0.237 over 130,560 logits), so this is precision drift across 42 layers at genuinely close calls, not a logic error. Kernel-level error is much smaller: per-tensor GEMV against an exact fp32 dequant matmul is ~0.02 max.

The claim is **per-step greedy parity**, not bit-exact logits. The batched verifier is stronger: it is bit-exact against B separate single-token forwards, which is why speculative decoding reproduces the target's greedy stream exactly.

![Per-step greedy parity scorecard against libllama](assets/08_parity.png)

*Figure 8. Per-step greedy parity against libllama. Each reference token is fed back into the engine and the next-token argmax is compared. The two 2B divergences are genuine low-margin near-ties, not a logic error; the batched verifier is bit-exact against B single-token forwards.*

## 9. Scope

This is a decoder, not a serving system. The measurements are decode-only, batch one, greedy, one sequence, no paged attention, and no batching. The prompt prefill path exists in the C engine (`q8_forward_batch`), but it is not benchmarked here.

- **Uniform quantization is required.** Every weight matrix in the native C path must be Q8_0 or Q4_0; mixed-type GGUFs are rejected. The NumPy oracle path handles the supported types more generally.
- **Activations are int8-quantized**, so logits differ from the fp32 oracle by roughly 0.2–0.9 max depending on model depth. Greedy argmax is unchanged over 64 tokens on 135M and 62/64 on 2B.
- **One laptop, shared host.** Absolute throughput moves with background load and thermals; the interleaved ratios and the byte counts are the parts that hold still. Treat absolute tok/s as ±20%.
- **Free-running 64/64 is not claimed** for either model. The remaining divergences are genuine low-margin near-ties in the model, and both this engine and the NumPy oracle flip some of them.
- **Speculative decoding is exact for greedy only** and is not wired into an interactive sampler. Q4_0 + spec is not a win on this hardware (~1.05× on top of Q4).
- **No CUDA, no server hardware.** The kernel requires AVX2 + F16C + FMA; the numbers are for this one x86 laptop.

## 10. Reproducing it

The models are SmolLM2-135M-Instruct Q8_0, SmolLM2-1.7B-Instruct Q8_0 and Q4_0, and MiniCPM5-2B Q8_0. Put them under `torchless/models/`; the repository README has the exact URLs and SHA-256 hashes.

```bash
cd torchless

# build the native kernel (macOS; Linux: -shared -fPIC -o kernels/libq8.so)
clang -O3 -mavx2 -mf16c -mfma -dynamiclib -o kernels/libq8.dylib \
      kernels/q8_gemv.c -lm -lpthread

# correctness
python3 check_greedy.py --n 64 --c native --threads 6
python3 check_greedy.py --model models/minicpm5-2b-q8_0.gguf \
        --n 64 --c native --threads 4
python3 check_batch.py --model models/smollm2-1.7b-q8_0.gguf

# decode vs llama.cpp, roofline, and the Q4_0 comparison
python3 bench_vs_llamacpp.py --threads 4 --rounds 5
python3 bench_roofline.py --threads 4
python3 bench_quant.py --threads 6 --n 64 --rounds 3

# speculative decoding
python3 spec_decode.py --target models/smollm2-1.7b-q8_0.gguf \
    --draft models/smollm2-135m-q8_0.gguf --n 64 --gammas 2,3,4 --threads 6
```

There is also a one-shot `./reproduce.sh` that builds, runs the available correctness checks, and then runs the benchmarks. It skips whatever is missing rather than failing the whole run.

## References

- GGUF format specification. [github.com/ggerganov/ggml/blob/master/docs/gguf.md](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)
- llama.cpp, including the Q8_0/Q4_0 block definitions and AVX2 `vec_dot` implementations. [github.com/ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp)
- Leviathan, Kalman, and Matias, *Fast Inference from Transformers via Speculative Decoding* (2023). [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
- Chen et al., *Accelerating Large Language Models with Speculative Sampling* (2023). [arXiv:2302.01318](https://arxiv.org/abs/2302.01318)
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* (2023). [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021). [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- Shazeer, *GLU Variants Improve Transformer* (2020). [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)
- Zhang and Sennrich, *Root Mean Square Layer Normalization* (2019). [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)
- Allal et al., *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model* (2025). [arXiv:2502.02737](https://arxiv.org/abs/2502.02737)

---

*Code and figures: [github.com/YuvrajSinghBhadoria2/torchless](https://github.com/YuvrajSinghBhadoria2/torchless). Measured on an i7-9750H (6C/12T, macOS, AVX2 + F16C + FMA) against llama.cpp build `76f186d`, CPU only, `-ngl 0`. Greedy decoding only.*
