# DeepSeek-R1 (FP8) on 8 MI300X GPUs, SGLang

`deepseek-r1-sglang.yaml` starts SGLang with `deepseek-ai/DeepSeek-R1-0528` on first boot, on port 8000. It first installs the files of the pull requests listed below into the image. `docker logs sglang 2>&1 | grep hotaisle-opt` says `installed`, or names the pull request that could not be installed; the server then runs without them.

## Usage

Use the API call in the [top-level README](../README.md) with this `user_data_url` and `"count": 8`:

```
https://raw.githubusercontent.com/hotaisle/cloud-init-templates/master/deepseek-r1-fp8-sglang/deepseek-r1-sglang.yaml
```

The first boot downloads about 689 GB of weights. When it is up, run this on the VM:

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "deepseek-ai/DeepSeek-R1-0528", "prompt": "Write a haiku about artificial intelligence", "max_tokens": 128}'
```

To serve the image unchanged, set `OPT=0` in the first line of `runcmd`.
With both `OPT` values the server command is that of [SGLang's MI300X recipe for DeepSeek-R1](https://github.com/sgl-project/sglang/blob/17c0bb6bf/docs/src/snippets/configs/deepseek-ai/deepseek-r1-advanced.jsx#L291-L309). It sets an 8-bit KV cache (`--kv-cache-dtype fp8_e4m3`); without that flag this image uses 16 bits, so these comparisons are not against the image's default.

The kernels of sgl-project/sglang#59368 treat NaN and Inf differently from the original. For a row of the input that contains a NaN but no Inf, the original returns finite values; for a row that contains an Inf it returns ±Inf and a few NaNs. These kernels return NaN for the whole row. Finite inputs are not affected. This is from reading the code; it was not run on a GPU.


## Compare with and without the pull requests

Run this on the VM, on a machine started with `OPT=1`:

```bash
sudo bash /opt/hotaisle-opt/compare.sh
```

It stops the running server and uses all 8 GPUs. It serves the model with `OPT=0`, sends the load, stops that server, does the same with `OPT=1` and the template's other settings as shipped, prints output throughput and time to first token for both, and starts the original server again. The load comes from the benchmark client in the SGLang image: 64 requests at a time, 128 requests in total, 8,192 random input tokens and 2,048 output tokens each, the same seed both times, after 64 warm-up requests that are not counted. No dataset is downloaded.

To also print the cost per million output tokens, give the price of the whole 8-GPU machine per hour:

```bash
sudo env PRICE_PER_HOUR=<price> bash /opt/hotaisle-opt/compare.sh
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

The output of the other two is not bit-identical either; their error against FP64 is lower than the original's. To turn both on, add `-e SGLANG_FMOE_DSR1_L64=1` to `EXTRA=` in the template.

## Results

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

This template has not been started on 8 GPUs, on a Hot Aisle machine or anywhere else. The checks and times here are from one MI300X, with the model cut to 8 layers at the per-GPU shape and random weights; the whole-model speed has not been measured. On a machine started from it, `sudo bash /opt/hotaisle-opt/compare.sh` measures output throughput and time to first token with `OPT=0` and with `OPT=1`.

The logits with `OPT=1` were bit-identical to `OPT=0` in 18 prefill-and-decode cases (batch 1 to 256 with prompts of up to 2000 tokens, and one prompt of 8192 tokens). The MoE outputs were replayed from the `OPT=0` run for this, because the original's MoE sum differs from run to run; they differed from that run about as much as those of a second `OPT=0` run did (median per row at most 1.05 times). With `FAST_MLA=1` the logits differ at batch 24 to 128.

Whether the model fits in GPU memory is estimated from the size of its weights.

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
