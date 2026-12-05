# LLM Inference Blog

Research-style notes on LLM inference systems: CPU kernels, quantization, GPU attention kernels, speculative decoding, and serving profiling.

**Live site:** https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/

## Posts

- [Torchless: Q8_0/Q4_0 CPU inference in C + AVX2](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/torchless/)
- [BitNet b1.58 on a laptop CPU](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/ternary-bitnet/)
- [Triton attention kernels (prefill, decode, paged KV)](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/triton-attention-kernels/)
- [KV-cache quantization experiments](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/kv-cache-quant/)
- [Grammar-aware speculative decoding](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/grammar-spec-decode/)
- [vLLM inference profiling: roofline to SLO](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/vllm-inference-profiling/)
- [Why LLM inference is expensive](https://yuvrajsinghbhadoria2.github.io/llm-inference-blog/inference-basics/)

## Repositories

- [torchless](https://github.com/YuvrajSinghBhadoria2/torchless)
- [ternary](https://github.com/YuvrajSinghBhadoria2/ternary)
- [triton-attention-kernels](https://github.com/YuvrajSinghBhadoria2/triton-attention-kernels)
- [grammar-spec-decode](https://github.com/YuvrajSinghBhadoria2/grammar-spec-decode)
- [vllm-inference-profiling](https://github.com/YuvrajSinghBhadoria2/vllm-inference-profiling)

## Notes

Posts focus on measured results, reproducible commands/artifacts where available, and explicit limits.
