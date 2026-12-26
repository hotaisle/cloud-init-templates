# HY4 Flash (bf16) on 8 MI300X GPUs, vLLM

HY4 Flash does not start on MI300X in this image. This template installs the pull request that adds the missing support:

- [vllm-project/vllm#73233](https://github.com/vllm-project/vllm/pull/73233) (open)

`hy4-flash-vllm.yaml` starts vLLM with `tencent/Hy4-flash` on first boot, on port 8000. It first installs the files of the pull requests listed below into the image. `docker logs vllm 2>&1 | grep hotaisle-opt` says `installed`, or names the pull request that could not be installed; without the speedups the server still runs, without vllm-project/vllm#73233 it does not start.

## Usage

Use the API call in the [top-level README](../README.md) with this `user_data_url` and `"count": 8`:

```
https://raw.githubusercontent.com/hotaisle/cloud-init-templates/master/hy4-flash-bf16/hy4-flash-vllm.yaml
```

The first boot downloads about 441 GB of weights. When it is up, run this on the VM:

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "tencent/Hy4-flash", "prompt": "Write a haiku about artificial intelligence", "max_tokens": 128}'
```

To serve without the speedups, set `OPT=0` in the first line of `runcmd`. vllm-project/vllm#73233 is installed either way, because the model does not start on MI300X in this image without it.
vLLM logs a warning about ROCm/aiter#6277 at startup. The aiter in this image (0.1.31.post1) already includes that fix.


## Included pull requests

- [vllm-project/vllm#74407](https://github.com/vllm-project/vllm/pull/74407) (open draft)
- [vllm-project/vllm#74408](https://github.com/vllm-project/vllm/pull/74408) (open draft)

## Results

This template has not been started on 8 GPUs, on a Hot Aisle machine or anywhere else. The checks here are from one MI300X, with the model cut to 6 layers at the per-GPU shape and random weights; the whole-model speed has not been measured. To compare, start the template with `OPT=1` and with `OPT=0`.

Without vllm-project/vllm#73233, the same cut model on one MI300X stops with `Flash sparse MLA on ROCm requires gfx950`. With `OPT=0` and with `OPT=1` the server started from the template's own commands, with the cut model on one GPU, and answered every request. When the files of a speedup PR could not be downloaded it started with vllm-project/vllm#73233 only, and the log said so.

The output tokens, their log-probabilities and those of the prompt were identical with `OPT=1` and `OPT=0` for 12 prompts of 1 to 8000 tokens, sent one at a time (48 output tokens each). With both new kernels broken on purpose, all 12 outputs changed. Random weights say nothing about answer quality.

The server arguments follow the vLLM recipe for this model: context length 8192 and 4 requests at a time. DFly speculative decoding is off, because it is not available on MI300X.

Whether the model fits in GPU memory is estimated from the size of its weights.
