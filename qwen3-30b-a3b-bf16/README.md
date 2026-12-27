# Qwen3-30B-A3B (bf16) on one MI300X

`qwen3-30b-a3b-vllm.yaml` starts vLLM with `Qwen/Qwen3-30B-A3B` on first boot, on port 8000, with [AITER](https://github.com/ROCm/aiter) turned on. AITER is AMD's kernel library. The image contains it, and vLLM leaves it off unless `VLLM_ROCM_USE_AITER=1` is set.

## Usage

Use the API call in the [top-level README](../README.md) with this `user_data_url`:

```
https://raw.githubusercontent.com/hotaisle/cloud-init-templates/master/qwen3-30b-a3b-bf16/qwen3-30b-a3b-vllm.yaml
```

The first boot downloads about 61 GB of [pinned BF16 weights](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39). Follow startup with `sudo docker logs -f vllm` over SSH. Docker publishes port 8000 only on loopback. Run this on the VM:

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-30B-A3B", "prompt": "Write a haiku about artificial intelligence", "max_tokens": 128}'
```

To disable AITER, change `OPT=1` to `OPT=0` in `runcmd` before provisioning.

## Full checkpoint on Hot Aisle

We ran the pinned vLLM image with AITER on one MI300X (GPU 0 of an eight-GPU bare-metal server). This tested inference with a downloaded snapshot, not VM first boot. vLLM reported 62.13 GiB of model memory, 22.17 seconds to load and 128.02 GiB available for the KV cache. The logs confirmed AITER fused MoE execution. The model answered `42` for `19 + 23` and explained why ice floats.

| Concurrent requests | Aggregate output tokens/s |
|---:|---:|
| 1 | 225.42 |
| 16 | 1,563.96 |
| 64 | 3,310.30 |

At each concurrency we sent one warm-up burst and three measured bursts to the local completions API. Each request used a new 512-token random prompt and generated exactly 128 tokens (temperature 0, EOS ignored). We report the median of total output tokens divided by elapsed wall time per burst, including prefill. We did not measure a speedup on this server.

## Earlier comparison on an external MI300X VF

| Measurement | `OPT=0`, two rounds | `OPT=1` (AITER), two rounds | Speedup per round |
|---|---|---|---|
| Output tokens/s, concurrency 1 | 188.3 / 187.9 | 203.5 / 202.6 | 1.08 / 1.08x |
| Output tokens/s, concurrency 16 | 1,352.8 / 1,353.5 | 1,511.0 / 1,518.6 | 1.12 / 1.12x |
| Output tokens/s, concurrency 64 | 2,661.5 / 2,657.5 | 3,547.2 / 3,497.3 | 1.33 / 1.32x |
| Time per output token, concurrency 1, ms | 5.12 / 5.13 | 4.75 / 4.77 | 1.08 / 1.08x |
| Time per output token, concurrency 16, ms | 10.25 / 10.22 | 9.06 / 9.36 | 1.13 / 1.09x |
| Time per output token, concurrency 64, ms | 20.71 / 20.28 | 14.94 / 15.42 | 1.39 / 1.31x |
| Time to first token, concurrency 1, ms | 29.5 / 30.4 | 26.2 / 26.1 | 1.12 / 1.16x |
| Time to first token, concurrency 16, ms | 190.4 / 198.6 | 163.2 / 161.5 | 1.17 / 1.23x |
| Time to first token, concurrency 64, ms | 399.3 / 483.1 | 392.7 / 346.4 | 1.02 / 1.39x |
| 8,000-token prompt, 1 output token, ms | 281.4 / 282.8 | 247.8 / 249.4 | 1.14 / 1.13x |

- Two rounds on the same GPU, server restarted for each arm. Concurrency rows: 512 random input tokens and 128 output tokens per request, 4, 48 and 192 requests at concurrency 1, 16 and 64. Times are medians over requests; the last row is the median of 7 requests sent one at a time.
- 200 GSM8K questions, greedy, one request at a time: 186 correct with `OPT=0`, 187 with `OPT=1`. 3 are right only with `OPT=0` and 4 only with `OPT=1`, so this test does not separate the two. The answer text differs on 91 of the 200.
- The speedup comes from AITER. This template only turns it on; it adds no other change to the image.
- Environment: one MI300X VF with host ROCm 10.2.0. Image `vllm/vllm-openai-rocm@sha256:fa6a0f2be0cde031fd4969c6df9538cc35804bcb0de27a9e4c4587aff61a566d`, which has vLLM 0.36.0rc1.dev217+g124544149, torch 2.14.0+rocm10.1.0 and amd-aiter 0.1.31.post1.
