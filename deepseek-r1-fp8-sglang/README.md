# DeepSeek-R1 (FP8) on 8 MI300X GPUs, SGLang

[deepseek-r1-sglang.yaml](deepseek-r1-sglang.yaml) installs a manual launcher for the full FP8 checkpoint on a single eight-GPU machine. It does not start the server on first boot. The command uses `--trust-remote-code`: review the [pinned publisher code](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528/tree/4236a6af538feda4548eca9ab308586007567f52) and the patches below before starting it.

## Usage

Hot Aisle's eight-GPU rental is bare metal, not an eight-GPU VM. Over SSH check `df -h` and `docker info --format '{{.DockerRootDir}}'`. Allow room for the ROCm image and about 689 GB of weights. The default cache is a Docker volume named `hotaisle-models`. If Docker storage is too small, set `HF_CACHE` to an absolute directory on a large mounted disk. Use a dedicated cache without credentials.

- **Bare metal:** use the [SGLang AITER command in Will It Fit](https://hotaisle.xyz/will-it-fit?model=sglang-deepseek-r1-0528-aiter) over SSH. To override the cache, first run `export HF_CACHE=/path/on/large-volume/deepseek`. Leave the server running and check it from a second SSH session.
- **Machines provisioned with this YAML:** run `sudo env HF_CACHE=/path/on/large-volume/deepseek hotaisle-deepseek` with your chosen directory, or `sudo hotaisle-deepseek` to use the default volume. Check `sudo docker logs -f sglang`. The launcher verifies all six installer files and requires a completed patch install before serving. If installation fails, inspect the logs and remove the failed container before retrying.

Docker publishes the API only on loopback. Once the server is ready, run this on the machine:

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "deepseek-ai/DeepSeek-R1-0528", "prompt": "Write a haiku about artificial intelligence", "max_tokens": 128}'
```

To serve without applying the patches, pass `OPT=0` to the launcher via `sudo env`. This still enables AITER and uses the pinned model revision.
With both `OPT` values the server command is that of [SGLang's MI300X recipe for DeepSeek-R1](https://github.com/sgl-project/sglang/blob/17c0bb6bf/docs/src/snippets/configs/deepseek-ai/deepseek-r1-advanced.jsx#L291-L309). It sets an 8-bit KV cache (`--kv-cache-dtype fp8_e4m3`); without that flag this image uses 16 bits, so these comparisons are not against the image's default.

The kernels of sgl-project/sglang#59368 treat NaN and Inf differently from the original. For a row of the input that contains a NaN but no Inf, the original returns finite values; for a row that contains an Inf it returns ±Inf and a few NaNs. These kernels return NaN for the whole row. Finite inputs are not affected. This non-finite input behavior is based on code inspection, not a GPU test.

The version of sgl-project/sglang#59368 pinned here is for DeepSeek-R1 only. With GLM-5.3-Flash in place of DeepSeek-R1, some calls can return wrong values at some batch sizes.

## Full checkpoint on Hot Aisle

We served all 163 shards on eight MI300X GPUs in SPX mode using the pinned image, verified SGLang and AITER patches, tensor parallelism 8 and an FP8 KV cache. The optional fast MLA and MoE kernels were off. We ran the Will It Fit command against a downloaded snapshot on bare metal, not a VM boot. All eight ranks loaded the weights in 88.61–92.66 seconds and reported 79.75 GB model memory each. The model answered `42` for `19 + 23` and explained why ice floats.

| Concurrent requests | Aggregate output tokens/s |
|---:|---:|
| 1 | 112.31 |
| 16 | 875.48 |
| 64 | 1,701.99 |

At each concurrency we sent one warm-up burst and three measured bursts to the local completions API. Each request used a new 512-token random prompt and generated exactly 128 tokens (temperature 0, EOS ignored). We report the median of total output tokens divided by elapsed wall time per burst, including prefill. This measures warm throughput with `OPT=1`, not a speedup or time to first token.

## Compare with and without the pull requests

This separate comparison requires the launcher installed by the YAML. Review [opt/compare.sh](opt/compare.sh) in your checkout and run it from this directory on the machine. Use the same `HF_CACHE` as the launcher, or omit the override if using the default Docker volume.

```bash
sudo env HF_CACHE=/path/on/large-volume/deepseek bash opt/compare.sh
```

It stops the running server and uses all 8 GPUs. It serves the model with `OPT=0`, sends the load, stops that server, does the same with `OPT=1` and the template's other settings as shipped, prints output throughput and time to first token for both, and starts the original server again. The load comes from the benchmark client in the SGLang image: 64 requests at a time, 128 requests in total, 8,192 random input tokens and 2,048 output tokens each, the same seed both times, after 64 warm-up requests that are not counted. No dataset is downloaded.

To also print the cost per million output tokens, give the price of the whole 8-GPU machine per hour:

```bash
sudo env PRICE_PER_HOUR=27.12 HF_CACHE=/path/on/large-volume/deepseek bash opt/compare.sh
```

Cost = price per hour / (output tokens per second * 3600) * 1,000,000. It counts output tokens only and assumes that the machine runs this load all the time. Without `PRICE_PER_HOUR` no cost is printed.

The time it takes is two model loads plus 256 requests; it has not been measured on 8 GPUs. If either server does not start, the pull requests could not be installed, or a request fails, the command stops with an error and prints no comparison.

## Included pull requests

- [sgl-project/sglang#59368](https://github.com/sgl-project/sglang/pull/59368) (open): `q_a`/`kv_a` and `o_proj`, batch 1-256; `q_b_proj`, batch 1-224
- [sgl-project/sglang#59969](https://github.com/sgl-project/sglang/pull/59969) (open): MoE routing and sorting, batch 1-16
- [sgl-project/sglang#59597](https://github.com/sgl-project/sglang/pull/59597) (open): `lm_head`, batch 1-16

All of them are open. Batch is the number of requests in one decode step. The speedups of single PRs cannot be multiplied.

Already merged into the main branch, newer than this image, installed because the PRs above build on it. Not counted above and not part of these PRs:

- [sgl-project/sglang#59786](https://github.com/sgl-project/sglang/pull/59786). By amd-Wang-TianLe. It loads the FP8 weights in the layout that these kernels read

Also installed, not counted above:

- [ROCm/aiter#10118](https://github.com/ROCm/aiter/pull/10118) (open). A fix, not a speedup. Only the `FAST_MLA=1` kernels use it.

Installed but off (3 PRs), with how to turn them on:

- [ROCm/aiter#10230](https://github.com/ROCm/aiter/pull/10230) (open). MLA decode attention, batch 24-128
- [sgl-project/sglang#61388](https://github.com/sgl-project/sglang/pull/61388) (open). MoE layer, batch 1-16 and 28-63
- [sgl-project/sglang#59660](https://github.com/sgl-project/sglang/pull/59660) (open). MoE layer, batch 64

`FAST_MLA=1` in the template turns on ROCm/aiter#10230. Its kernels only run when the KV cache pool is smaller than 4 GiB per layer. On one GPU it ran after the pool was limited to that size. With this command on 8 GPUs the pool is at most 2.2 GiB per layer by SGLang's memory formula, but that has not been run. The output is then not bit-identical to the original at batch 24 to 128. In that PR's FP64 tests the mean error was never larger than the original's; the largest error was larger only with very short requests (1 to 96 tokens), in 26 of 192 batches, by up to 10%.

The output of the other two is not bit-identical either; their error against FP64 is lower than the original's. To turn both on, add `EXTRA+=(-e SGLANG_FMOE_DSR1_L64=1)` inside the launcher's `OPT=1` block.

## Earlier synthetic test on one GPU

Time of one decode step at 8K input, on one MI300X, with the model cut to 8 layers (1 dense, 7 MoE) at the per-GPU shape of an 8-GPU run, random weights and no communication between GPUs:

| Batch | `OPT=0` / `OPT=1` (ms) | Speedup | #59786 only / `OPT=1` (ms) | Of that, from the PRs listed below |
|---|---|---|---|---|
| 1 | 3.42 / 2.60 | 1.31x | 3.21 / 2.60 | 1.24x |
| 8 | 3.92 / 3.23 | 1.21x | 3.71 / 3.22 | 1.15x |
| 16 | 4.37 / 3.71 | 1.18x | 4.14 / 3.70 | 1.12x |
| 32 | 5.41 / 4.87 | 1.11x | 5.21 / 4.93 | 1.06x |
| 64 | 6.89 / 6.49 | 1.06x | 6.79 / 6.48 | a few percent |
| 80 | 7.66 / 7.25 | 1.06x | 7.53 / 7.25 | a few percent |
| 112 | 8.51 / 8.14 | 1.04x | 8.41 / 8.13 | a few percent |

Each ratio is the lowest of three rounds. sgl-project/sglang#59786 is by amd-Wang-TianLe and already merged: the last column leaves out what it brings.

These timings exclude inter-GPU communication and cannot predict the speedup for the full checkpoint.

The logits with `OPT=1` were bit-identical to `OPT=0` in 18 prefill-and-decode cases (batch 1 to 256 with prompts of up to 2000 tokens, and one prompt of 8192 tokens). The MoE outputs were replayed from the `OPT=0` run for this, because the original's MoE sum differs from run to run; they differed from that run about as much as those of a second `OPT=0` run did (median per row at most 1.05 times). With `FAST_MLA=1` the logits differ at batch 24 to 128.

## Open pull requests for this model that are not in this template

- [ROCm/aiter#10268](https://github.com/ROCm/aiter/pull/10268) (open, in aiter)
- [ROCm/aiter#10223](https://github.com/ROCm/aiter/pull/10223) (open, in aiter)
- [ROCm/aiter#10120](https://github.com/ROCm/aiter/pull/10120) (open, in aiter)
- [ROCm/aiter#10117](https://github.com/ROCm/aiter/pull/10117) (open, in aiter)
- [ROCm/aiter#10103](https://github.com/ROCm/aiter/pull/10103) (open, in aiter)
- [ROCm/aiter#10006](https://github.com/ROCm/aiter/pull/10006) (open, in aiter)
- [ROCm/aiter#9999](https://github.com/ROCm/aiter/pull/9999) (open, in aiter)
- [ROCm/aiter#9982](https://github.com/ROCm/aiter/pull/9982) (open, in aiter)
- [ROCm/aiter#9958](https://github.com/ROCm/aiter/pull/9958) (open, in aiter)
- [ROCm/aiter#9932](https://github.com/ROCm/aiter/pull/9932) (open, in aiter)
- [ROCm/aiter#9889](https://github.com/ROCm/aiter/pull/9889) (open, in aiter)
- [ROCm/aiter#9878](https://github.com/ROCm/aiter/pull/9878) (open, in aiter)
- [ROCm/aiter#9873](https://github.com/ROCm/aiter/pull/9873) (open, in aiter)
- [sgl-project/sglang#59687](https://github.com/sgl-project/sglang/pull/59687) (open, for SGLang)
- [vllm-project/vllm#77581](https://github.com/vllm-project/vllm/pull/77581) (open draft, for vLLM)
- [vllm-project/vllm#77072](https://github.com/vllm-project/vllm/pull/77072) (open draft, for vLLM)
- [vllm-project/vllm#75891](https://github.com/vllm-project/vllm/pull/75891) (open, for vLLM)
