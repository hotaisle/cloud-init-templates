# Hy4.1-flash BF16 on two MI300X GPUs with vLLM

[hy4-flash-vllm.yaml](hy4-flash-vllm.yaml) serves the [full Tencent checkpoint](https://huggingface.co/tencent/Hy4.1-flash/tree/e08355106a4203e212bc512c809912a28d2509ff) on one VM. It uses two-way tensor parallelism, an 8,192-token context per request and up to four active sequences. The four Engram tables stay in host RAM. Each prompt can include one image and no video. DFly speculative decoding is off.

## Usage

Use the [API example](../README.md) with `"count": 2` and this `user_data_url`:

```
https://raw.githubusercontent.com/hotaisle/cloud-init-templates/master/hy4-flash-bf16/hy4-flash-vllm.yaml
```

The VM needs Docker, AMD GPU drivers, and space for the ROCm image and 440.5 GB of weights. First boot downloads the pinned model into a persistent Hugging Face cache. Allow time for the download and startup. Follow progress over SSH with `sudo docker logs -f vllm`.

The API listens only on `127.0.0.1:8000`. Run these checks on the VM:

```bash
curl -f http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "tencent/Hy4.1-flash",
    "messages": [{"role": "user", "content": "What is 19 plus 23? Reply with just the number."}],
    "chat_template_kwargs": {"reasoning_effort": "no_think"},
    "temperature": 0,
    "max_tokens": 32
  }'
```

## What we tested

We loaded all 132 shards of the pinned checkpoint on a Hot Aisle VM with two MI300X GPUs and 436 GiB of host RAM. We mounted a downloaded snapshot for the test rather than running cloud-init from a fresh boot. The server answered `42`, identified shapes in an image and retrieved a phrase from a 7,964-token prompt. We did not test longer contexts.

vLLM reported 163.4 GiB of model memory per GPU. With the runtime and cache, each GPU used about 186.7 GiB and the VM used about 151 GiB of host RAM after startup. Loading the weights took 161 seconds.

| Concurrent requests | Median aggregate output tokens/s |
| ---: | ---: |
| 1 | 41.13 |
| 4 | 130.40 |

Each result is the median of three warm runs with 128 output tokens per request, including prompt processing time. The four-request rate is for all requests combined.

## Image and patches

The template pins the ROCm image by digest (vLLM `0.36.0rc1.dev217+g124544149`). The [installer](opt/install.sh) verifies upstream files and the assembled patches by SHA-256 before copying them into the container. The original image alone cannot serve this checkpoint on MI300X.

- [vLLM #73233](https://github.com/vllm-project/vllm/pull/73233) adds MI300X support for sparse attention and MoE.
- [vLLM #77374](https://github.com/vllm-project/vllm/pull/77374) supplies two loader entries for `logit_correction.` and `lm_head.` in the auxiliary DFly weights. Other weight validation stays intact.
- `OPT=1` also installs the kernels from [vLLM #74407](https://github.com/vllm-project/vllm/pull/74407) and [#74408](https://github.com/vllm-project/vllm/pull/74408). We measured only this configuration. Set `OPT=0` in `runcmd` to omit those kernels.

Startup stops if any requested patch fails to install. Check `sudo docker logs vllm` for `hotaisle-opt` messages. The image may warn about [AITER #6277](https://github.com/ROCm/aiter/pull/6277); we have not confirmed which fixes the bundled kernels include.
