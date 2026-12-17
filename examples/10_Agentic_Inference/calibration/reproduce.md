# Reproducing `nvidia/DeepSeek-V4.1-Flash-NVFP4` (rev `3431dde`) on GB300

## 1. Prerequisites

- 2 GB300x4 nodes on a slurm cluster
- Source checkpoint: deepseek-ai/DeepSeek-V4.1-Flash at dba1be0 (476 GB).

```bash
export W=<your work directory>                   # work dir
export DS_V4=/<your model path>/DeepSeek-V4.1-Flash   # original checkpoint
export MODELOPT=$W/work/Model-Optimizer                                               # ModelOpt checkout (section 2.3)
export MP_CKPT=$W/mp8_mxfp4 AMAX=$W/amax HF_NVFP4_PATH=$W/checkpoint                  # step 1 / 2 / 3 outputs
export REL=$W/release                                                                 # holds rank_wrapper.sh
```

## 2. Install ModelOpt in a venv

Run on an aarch64 GB300 compute node (login nodes are often x86_64, so build the
venv on the GPU node), with the variables from section 1 set.

### 2.1 Create the venv

```bash
mkdir -p $W/work && python3 -m venv $W/venv && source $W/venv/bin/activate
pip install -U pip wheel setuptools
pip install "torch>=2.10" --index-url https://download.pytorch.org/whl/cu130      # torch 2.14.1+cu130 (sm_103 / GB300)
```

### 2.2 Install the original DeepSeek model's requirements

DeepSeek's kernels (`act_quant`, `fp8_gemm`, `sparse_attn`, ...) are written in
tilelang, which JIT-compiles them with nvcc at runtime.

```bash
pip install -r $DS_V4/inference/requirements.txt                                   # tilelang==0.1.8, transformers, safetensors, ...
pip install "tilelang[nvcc]==0.1.8"                                                # nvcc from pip: GB300 nodes have no CUDA toolkit
pip install "apache-tvm-ffi==0.1.9"                                                # (a)
pip install --no-deps "nvidia-cuda-nvcc==13.0.*" "nvidia-cuda-crt==13.0.*" "nvidia-nvvm==13.0.*" "nvidia-cuda-cccl==13.0.*"   # (b)
```

The last three lines are **not** in any upstream instruction and are required on
this node type:

- (a) tilelang 0.1.8 fails to import with the newest `apache-tvm-ffi` (0.1.16):
  `AttributeError: attribute '__dict__' of 'type' objects is not writable`.
  0.1.9 works.
- (b) the `[nvcc]` extra pulls CUDA 13.5 compiler pieces, but torch's runtime
  headers are 13.0 and CCCL rejects the mismatch
  (`CUDA compiler and CUDA toolkit headers are incompatible`). Pin the compiler
  packages to 13.0.x.

### 2.3 Install ModelOpt

The DeepSeek scripts (`ptq.py`, `quantize_to_nvfp4.py`) live in the repo under
`examples/deepseek/`, not in the pip wheel, so install from a checkout of the
tag.

```bash
git clone --branch 0.49.0rc1 --depth 1 https://github.com/NVIDIA/Model-Optimizer.git $W/work/Model-Optimizer   # commit 4d65664
pip install "$W/work/Model-Optimizer[hf]"                                          # nvidia-modelopt 0.49.0rc1 (+ datasets, accelerate)
pip freeze > $W/venv_pip_freeze.txt
```

Resulting versions are in `$W/venv_pip_freeze.txt` (key ones: torch
2.14.1+cu130, tilelang 0.1.8, transformers 5.23.0, nvidia-modelopt 0.49.0rc1,
safetensors 0.8.0, datasets 5.2.0, nvcc 13.0.88).

> Note: the earlier verified build installed ModelOpt (2.3) _before_ the
> tilelang pins in 2.2. The grouped order above has not been re-run end to end.

## 3. REQUIRED GB300 workaround: patch `kernel.py`

**Not part of ModelOpt's instructions.** On GB300 (`sm_103a`), tilelang 0.1.8
compiles DeepSeek's `act_quant_kernel` with a missing barrier and ~0.4% of its
FP8 output is wrong on every call. Occasionally that decodes as NaN and
calibration dies with `AssertionError: detected nan values in amax` (the
`cudaErrorContained` errors on other ranks are fallout, not hardware).

**File to patch:** `inference/kernel.py` of the DeepSeek model dir
(`$DS_V4/inference/kernel.py`). **What to patch:** give only `act_quant_kernel`
empty `pass_configs` (the shared `pass_configs` disable warp specialization /
TMA lowering, which triggers the bug; `fp8_gemm` still needs them, so do not
change them globally):

```diff
@@ -37,7 +37,8 @@
-@tilelang.jit(pass_configs=pass_configs)
+act_quant_pass_configs = {}
+@tilelang.jit(pass_configs=act_quant_pass_configs)
 def act_quant_kernel(N, block_size=128, in_dtype=BF16, out_dtype=FP8, scale_dtype=FP32, round_scale=False, inplace=False):
```

Apply the change in place to `$DS_V4/inference/kernel.py`; step 4 loads it
through `--dsv4_inference_dir $DS_V4/inference`.

With the patch, calibration runs without the NaN assertion. Not tested: other
tilelang versions, other GPUs (`sm_100a`), `fp4_gemm`.

## 4. Run the pipeline

Runtime environment (set on every node that runs a step):

```bash
source $W/venv/bin/activate
export CUDA_HOME=$W/venv/lib/python3.12/site-packages/nvidia/cu13 && export PATH=$CUDA_HOME/bin:$PATH   # pip-provided nvcc for tilelang
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
export HF_TOKEN_PATH=<file containing your HF token>          # gated Nemotron dataset (section 1)
```

```bash
# 1. reshard (CPU only, ~537 GB RAM, ~6 min)
mkdir -p $MP_CKPT
python $DS_V4/inference/convert.py --hf-ckpt-path $DS_V4 --save-path $MP_CKPT --model-parallel 8 --expert-dtype fp4

# 2. calibrate: 8 GPUs = 2 nodes x 4, ~30 min. Run the same command on both nodes at the same time:
#    NODE_RANK=0 on the first node, NODE_RANK=1 on the second; MASTER_ADDR = hostname of the first node.
mkdir -p $AMAX
torchrun --nnodes=2 --node_rank=$NODE_RANK --master_addr=$MASTER_ADDR --master_port=12346 --nproc-per-node 4 \
  --no-python bash $REL/rank_wrapper.sh $MODELOPT/examples/deepseek/deepseek_v4/ptq.py \
  --model_path $MP_CKPT --config $DS_V4/inference/config.json --dsv4_inference_dir $DS_V4/inference \
  --output_path $AMAX --calib_size 512 --calib_seq 512 --batch_size 4 \
  --calib_dataset cnn_dailymail nemotron-post-training-dataset-v2
#    (one 8-GPU node instead: --nnodes=1 --node_rank=0 --nproc-per-node 8, no MASTER_ADDR needed)

# 3. export (1 GPU node, ~6 min)
python $MODELOPT/examples/deepseek/deepseek_v4/quantize_to_nvfp4.py \
  --amax_path $AMAX --source_ckpt $DS_V4 --output_ckpt $HF_NVFP4_PATH --device cuda --cast_mxfp4_to_nvfp4
```

Notes:

- `rank_wrapper.sh` (in `$REL`) is the only helper script: it gives each rank
  its own `TILELANG_CACHE_DIR`. Without it ranks race on
  `~/.tilelang/cache/<hash>` (`FileExistsError`).
- The first calibration batch takes ~75 s (kernel compilation); later batches
  ~6.5 s each; 256 batches total.
- The output dir must be empty (or pass `--overwrite`).

### Expected log lines

Calibration: `[rank N] calibrate_loop: batch 255 ...`, then
`amax_dict_rank{0..7}-mp8.pt` + `quantized_layers_manifest.json` in `$AMAX`.
Export:

```
cast_blocks_lossless  16986931200 / 16986931200   ([cast] lossless MXFP4->NVFP4 blocks: ... (100.0000%))
experts_total 46080   input_fallback_score 18   (matches the model card: "18 of 46,080 projection entries used fallback scales")
[done] .../checkpoint  (40 quantized routed-expert modules)       # 492G
```

## 5. Accuracy check against the reference

The NVFP4 checkpoint built above was run through the MLPerf agentic inference
benchmark 12 times.

| Metric             | Acceptance band  | Reference mean | This checkpoint (12 runs)          |
| ------------------ | ---------------- | -------------- | ---------------------------------- |
| Inline accuracy    | >= 52.36%        | 53.16%         | 53.11% - 53.43% (mean 53.28%)      |
| OSL per-turn mean  | 793 - 970 tokens | 882            | 901 - 941 (mean 924)               |
| SWE-bench accuracy | >= 96.4%         | 97.5%          | 97.5% - 98.5% (4 runs, mean 98.0%) |

![Inline accuracy, OSL and SWE-bench of the NVFP4 checkpoint vs the reference](accuracy_vs_reference.png)
