# WorldFlow BF16 on one MI300X

[WorldFlow](https://github.com/KlingAIResearch/WorldFlow) turns a detailed English caption into a five-second, 768 × 448 video at 24 fps. [worldflow.yaml](worldflow.yaml) installs it on a Hot Aisle VM, downloads the text-to-video checkpoints and renders a sample. It doesn't start an API or open a port.

Before provisioning, review the [WorldFlow / LTX-2 Community License](https://huggingface.co/TianxingWu/WorldFlow/blob/main/LICENSE) and [Gemma terms](https://ai.google.dev/gemma/terms). LTX-2 requires a paid license for entities with at least $10 million in annual revenue, including affiliates. Allow at least 160 GB of free disk space for the Docker image, about 103 GB of weights and working space.

The container uses AMD's ROCm 10.2.0 image with PyTorch 2.15.0, matching the ROCm version on our MI300X test server. WorldFlow normally requires PyTorch 2.9. The build changes its package requirements to keep AMD's matching Torch, TorchAudio and TorchVision wheels, without changing the model code or installing host drivers.

## First boot

Use the [VM API example](../README.md#example-api-call) with one MI300X and this `user_data_url`:

```text
https://raw.githubusercontent.com/hotaisle/cloud-init-templates/master/worldflow-bf16/worldflow.yaml
```

Setup runs in the background. SSH into the VM and follow the log until `worldflow-setup` finishes:

```bash
sudo journalctl -fu worldflow-setup
```

`sudo systemctl status worldflow-setup` shows `active (exited)` on success. After an interrupted download, run `sudo systemctl restart --no-block worldflow-setup` to reuse completed files and regenerate the demo.

On your own machine, set `VM_IP` to the VM's IP address and copy the sample before deleting the VM:

```bash
scp "hotaisle@${VM_IP}:/opt/worldflow/outputs/demo/rgb.mp4" ./worldflow-demo.mp4
```

## Generate another video

On the VM, use a new relative output directory for each clip:

```bash
sudo /opt/worldflow/worldflow --output coast --seed 42 \
  --prompt 'Waves roll onto a black sand beach at sunset. The camera tracks along the shoreline as white foam retreats over smooth pebbles. In the distance, sea stacks cast long shadows across the wet sand.'
```

The video and intermediate state are `/opt/worldflow/outputs/coast/rgb.mp4` and `/opt/worldflow/outputs/coast/state.safetensors`. For a batch, put one prompt per line in `/opt/worldflow/outputs/prompts.txt` and use `--batch prompts.txt` instead of `--prompt`. No download is needed between runs.

## Full checkpoint on Hot Aisle

We ran the setup script on one MI300X (GPU 7 of an eight-GPU bare-metal server), not a fresh VM. [WorldFlow](https://github.com/KlingAIResearch/WorldFlow/tree/fd9d8abfc014771ce07a239b8179a206096d86b0) on ROCm 10.2.0 and PyTorch 2.15.0 rendered the seed-42 kayak sample in 3 minutes 23 seconds. That includes loading the models but excludes building the image and downloading weights. GPU memory sampled every 250 ms reached 50.6 GiB. The H.264 video decoded to 120 distinct frames.

Setup fetches the state generator and RGB renderer from [WorldFlow](https://huggingface.co/TianxingWu/WorldFlow), the dev checkpoint from [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3), and [Lightricks' public distribution of Gemma 3 12B](https://huggingface.co/Lightricks/gemma-3-12b-it-qat-q4_0-unquantized). No Hugging Face token is needed. Inference runs without network access and mounts the checkpoints read-only.
