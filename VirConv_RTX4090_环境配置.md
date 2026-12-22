# VirConv 在 RTX 4090 上的环境配置复现手册

> 根据 2026-10-23 在 dls-rtx4090 上的真实排错记录整理。**已确认**：PyTorch GPU 运算、spconv 2.2.6 前向与反向、六个自定义 CUDA 扩展导入通过。**未确认**：完整 KITTI/VirConv 一次训练迭代与旧 checkpoint 兼容性。针对这次 VirConv 代码版本，不保证所有新拉取的仓库版本无需调整。

## 环境版本

- Python 3.9；CUDA Toolkit 11.8.89（NVCC 11.8）；GCC/G++ 11.4
- torch 2.0.1+cu118；torchvision 0.15.2+cu118；torchaudio 2.0.2+cu118
- spconv-cu118 2.2.6；cumm-cu118 0.4.11；nvidia-cuda-runtime-cu11 11.8.89
- numpy 1.23.5；numba 0.59.1；protobuf 3.20.3；scipy 1.10.1；scikit-image 0.19.2
- pip 23.3.2；setuptools 59.5.0

## 0. 前提检查与环境准备

确认 Nvidia 驱动支持 4090，确保 `~/VirConv` 是你要安装的**代码目录**，切勿删除数据/权重。若只是新建环境，不用删旧环境。**以下删除命令仅限你明确要覆盖原 `spconv2` 环境时执行**：

```bash
# 警告：会永久删除名为 spconv2 的 Conda 环境，不删除 VirConv 代码
conda deactivate
conda env remove -n spconv2 -y
```

新建环境：

```bash
conda create -n spconv2 python=3.9 -y
conda activate spconv2
```

## 1. CUDA Toolkit 11.8（必须锁定历史版本频道）

```bash
conda install -y --override-channels \
  -c nvidia/label/cuda-11.8.0 \
  -c defaults \
  --strict-channel-priority \
  cuda-toolkit=11.8.0

hash -r
which nvcc
nvcc --version
conda list --show-channel-urls | grep -E '^cuda-|^cuda '
```

**验证重点**：`nvcc` 显示 `release 11.8, V11.8.89`；不可出现 `cuda-nvcc 13.x` 和 `cuda-cudart 13.x`。单独指定 `cuda-toolkit=11.8.0` 同时使用普通滚动的 `-c nvidia` 频道，曾经导致 CUDA 11.8/13.0 混装。

## 2. GCC 11 和安装工具

```bash
conda install -y --freeze-installed \
  -c conda-forge \
  gcc_linux-64=11 gxx_linux-64=11

x86_64-conda-linux-gnu-gcc --version
x86_64-conda-linux-gnu-c++ --version

python -m pip install pip==23.3.2 setuptools==59.5.0 wheel
```

**验证重点**：显示 GCC/G++ 11.4.x，而不是 GCC 15。

## 3. PyTorch/cu118、NumPy 和 spconv/cumm

```bash
python -m pip install \
  torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
  --index-url https://download.pytorch.org/whl/cu118

# 防止 PyTorch 2.0.1 遇到 numpy 2.x _ARRAY_API 报错
python -m pip install numpy==1.23.5

# 必须同时固定 cumm 版本，避免自动装到 0.8.2
python -m pip install --no-cache-dir \
  cumm-cu118==0.4.11 spconv-cu118==2.2.6

# spconv 的 NVRTC 路径探测在当前环境中需要该 CUDA 11 Runtime 头文件包
python -m pip install nvidia-cuda-runtime-cu11==11.8.89

python -m pip list | grep -E 'torch|torchvision|spconv|cumm|numpy'
```

**不要**在该环境里再安装 `torch==1.8.1+cu111`、`spconv-cu111` 或 `cumm-cu118==0.8.2`。

## 4. 必要的 NVRTC 路径修复（本次真实遇到过）

本次 `cumm 0.4.11` 在 Conda 内安装 CUDA 11.8 时找不到 `cuda/std/cassert`，虽然 `$CONDA_PREFIX/include/cuda/std/cassert` 存在。修复它默认从 `/usr/local/cuda` 找头文件的问题：

```bash
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"

python - <<'PY'
import os
from pathlib import Path
import cumm.common

p = Path(cumm.common.__file__)
s = p.read_text()
old = 'linux_cuda_root = Path("/usr/local/cuda")'
new = 'linux_cuda_root = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))'

if new in s:
    print('cumm CUDA_HOME 路径已修复，无需重复修改')
elif s.count(old) == 1:
    backup = p.with_name(p.name + '.bak_cuda_home')
    if not backup.exists():
        backup.write_text(s)
    p.write_text(s.replace(old, new, 1))
    print('已修复:', p)
else:
    raise SystemExit('cumm 代码版本不同，未修改；请人工查看路径搜索代码')
PY

# 在目标路径确认头文件存在
ls "$CONDA_PREFIX/include/cuda/std/cassert"
```

这属于对 `site-packages/cumm/common.py` 的**本地补丁**。若以后重新安装 cumm，补丁会被覆盖，需要重新检查。先备份再改，不要改 PyTorch 的头文件。

## 5. 安装 VirConv 所需的 Python 依赖

安装本次实际用到、解决过缺失模块的依赖：

```bash
python -m pip install \
  numba==0.59.1 \
  protobuf==3.20.3 \
  scipy==1.10.1 \
  scikit-image==0.19.2 \
  tqdm \
  tensorboardX==2.6.5 \
  pyyaml easydict fire prefetch-generator \
  opencv-python-headless==4.8.1.78 \
  ninja
```

其他模块依照 KITTI/VirConv 所用代码按需补充，例如：

```bash
python -m pip install \
  'shapely==1.8.5.post1' 'matplotlib==3.5.3' \
  addict pyquaternion pandas future pybind11 \
  tensorboard Cython
```

Waymo、NuScenes、Open3D、PENet 的额外依赖是否需要安装，取决于你实际要运行的流程；它们**没有在此次对话中逐一验证**，不要为了 KITTI 最小测试把所有额外依赖一次性装入。

**建议检查版本是否在安装额外包时被改动**：

```bash
python -m pip check
python -m pip list | grep -E 'torch|numpy|numba|spconv|cumm|protobuf|scipy'
```

## 6. 为 VirConv/PyTorch 2.x 修改旧 THC 引用

此次项目原本多个 `.cpp` 文件包含 `#include <THC/THC.h>` 和 `extern THCState *state;`，这两个引用在对应文件中没有实际被使用。先在**同一版本的 VirConv 项目**中运行下面脚本：只修改能够安全移除的 `.cpp` 文件，保留备份。

```bash
cd ~/VirConv
python - <<'PY'
from pathlib import Path
import re, shutil

for p in sorted(Path('pcdet/ops').rglob('*.cpp')):
    s = p.read_text()
    inc = '#include <THC/THC.h>'
    if inc not in s:
        continue
    candidate = re.sub(r'^[ \t]*#include\s*[<"]THC/THC\.h[>"][ \t]*\n', '', s, flags=re.M)
    candidate = re.sub(r'^[ \t]*extern\s+THCState\s*\*\s*state\s*;[ \t]*\n', '', candidate, flags=re.M)
    if re.search(r'\bTHCState\b|\bTHCuda\w*|\bTHCCeilDiv\b|\bstate\b', candidate):
        print('人工检查，未改:', p)
        continue
    bak = p.with_name(p.name + '.bak_torch2')
    if not bak.exists():
        shutil.copy2(p, bak)
    p.write_text(candidate)
    print('已清理:', p)
PY
```

本次实际清理了 13 个 `.cpp` 文件，另外单独提前修改过 `build_attention_indices.cpp`。以上脚本会检查此文件，若仍存在旧引用也会处理。**新版本/修改过的代码请务必检查生成的 diff**。

在本次仓库，两个 DCN 文件还引用 `THC/THCAtomics.cuh`。曾以 `ATen/cuda/Atomic.cuh` 替换头文件（这两个 DCN 算子不在成功导入的六个扩展列表里，所以仍需按实际用途验证）：

```bash
python - <<'PY'
from pathlib import Path
import shutil
for name in ['deform_pool_cuda_kernel.cu', 'deform_conv_cuda_kernel.cu']:
    p = Path('pcdet/ops/dcn/src') / name
    s = p.read_text()
    old, new = '#include <THC/THCAtomics.cuh>', '#include <ATen/cuda/Atomic.cuh>'
    if old not in s:
        print('跳过：旧头文件不存在:', p)
        continue
    bak = p.with_name(p.name + '.bak_torch2')
    if not bak.exists():
        shutil.copy2(p, bak)
    p.write_text(s.replace(old, new, 1))
    print('已替换:', p)
PY
```

## 7. 正确设置编译环境（关键坑：NVCC_PREPEND_FLAGS=UNSET）

**这次真正造成 `nvcc fatal: A single input file is required ...` 的可疑变量是 `NVCC_PREPEND_FLAGS=UNSET`。** 从环境中去掉后，独立 NVCC 程序编译通过，VirConv 编译不再报这个错误。

```bash
conda activate spconv2
cd ~/VirConv

unset NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++"
export CUDAHOSTCXX="$CXX"
export TORCH_CUDA_ARCH_LIST="8.9"
export MAX_JOBS=2

nvcc --version
"$CXX" --version
```

如果新终端再次出现 `NVCC_PREPEND_FLAGS=UNSET`，执行 `unset NVCC_PREPEND_FLAGS`。可用 `conda env config vars list -n spconv2` 检查其是否被持久化在 Conda 环境变量中。

## 8. 编译/安装 VirConv

不要让旧 `setup.py` 自动选择最新版 Numba 或 CPU 版 spconv：

```bash
cd ~/VirConv
rm -rf build/

python setup.py develop --no-deps > "$HOME/virconv_build.log" 2>&1
status=$?
echo "BUILD_EXIT_CODE=$status"

tail -40 "$HOME/virconv_build.log"
```

如遇 `ModuleNotFoundError: torch` 的构建隔离问题，替代命令：

```bash
python -m pip install -e . --no-deps --no-build-isolation -v
```

**注意**：此前项目执行 `python setup.py develop` 时，六个 `.so` 已编译好，却在 `easy_install` 阶段自动选择 Python 3.9 不支持的预发行版 `numba 0.68.1rc2` 而失败。因此应先装 `numba==0.59.1`，然后用 `--no-deps`。不会因为最终 exit code 非 0 就推断之前 CUDA 编译没成功，务必看日志。

## 9. 环境和扩展验证

```bash
python - <<'PY'
import torch, numpy, numba, spconv, importlib
print('torch', torch.__version__, 'torch CUDA', torch.version.cuda)
print('numpy', numpy.__version__, 'numba', numba.__version__, 'spconv', spconv.__version__)
print('GPU', torch.cuda.get_device_name(0), 'capability', torch.cuda.get_device_capability(0))
x = torch.randn(256, 256, device='cuda')
print('Torch GPU compute:', (x @ x).shape)
modules = [
  'pcdet.ops.votr_ops.votr_ops_cuda',
  'pcdet.ops.iou3d_nms.iou3d_nms_cuda',
  'pcdet.ops.roiaware_pool3d.roiaware_pool3d_cuda',
  'pcdet.ops.roipoint_pool3d.roipoint_pool3d_cuda',
  'pcdet.ops.pointnet2.pointnet2_stack.pointnet2_stack_cuda',
  'pcdet.ops.pointnet2.pointnet2_batch.pointnet2_batch_cuda',
]
for name in modules:
    importlib.import_module(name)
    print('IMPORT OK:', name)
print('Extension imports PASSED')
PY

python -m tools.train --help
```

切记：对于本次使用的项目代码，`tools/train.py` 中有 `from .test import ...`，必须从项目根目录执行 `python -m tools.train`，而不能直接 `python tools/train.py`。

## 10. 正式实验前的最后验证

- KITTI 数据目录、虚拟点/深度补全数据、配置文件都存在；
- 使用 batch_size=1、workers=0 做至少一次真实训练前向 + loss + backward + optimizer step；
- 再测试验证集推理和旧 checkpoint 加载；
- spconv 2.2 权重布局可能与旧 checkpoint 不兼容，不能以“导入扩展成功”推断历史权重一定兼容；
- 完成后保存快照，未来可按该快照精确复现：

```bash
conda env export -n spconv2 > "$HOME/virconv_4090_conda_env.yml"
python -m pip freeze > "$HOME/virconv_4090_pip_freeze.txt"
cd ~/VirConv
git diff > "$HOME/virconv_4090_local_patches.diff"
git rev-parse HEAD > "$HOME/virconv_4090_commit.txt"
```

还要单独保存这份手册以及 `cumm/common.py` 的路径补丁说明——它属于环境内手动修改，`pip freeze` 不会记录代码差异。

## 总结最容易踩的 5 个坑

1. 只写 `cuda-toolkit=11.8` + 普通 NVIDIA 频道，可能混入 CUDA 13.x；用 `nvidia/label/cuda-11.8.0`。
2. GCC 15 过新，固定 GCC 11，编译前设置 CC/CXX/CUDAHOSTCXX。
3. spconv 2.2.6 要锁定 cumm 0.4.11，并给 NVRTC 正确的 Conda CUDA include 路径。
4. `NVCC_PREPEND_FLAGS=UNSET` 不是“取消设置”，是一个会被 NVCC 解析的字符串；须执行 `unset NVCC_PREPEND_FLAGS`。
5. 旧 VirConv 用 THC 头文件，而且旧 `setup.py develop` 会自动装不兼容依赖。清理**未使用的** THC 引用，先安装兼容依赖，再用 `--no-deps` 构建。

参考：VirConv 官方仓库 https://github.com/hailanyi/VirConv ，spconv 2.2.6 https://pypi.org/project/spconv-cu118/2.2.6/ 。



## 安装tensorboard

python -m pip install tensorboard==2.14.1 --no-deps

python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  absl-py==2.3.1 grpcio==1.80.0 markdown==3.9 \
  protobuf==3.20.3 six==1.17.0 Werkzeug==3.1.9 \
  tensorboard-data-server==0.7.2

python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  "google-auth<3,>=1.6.3" "google-auth-oauthlib<1.1,>=0.5"

## 修复验证报错

环境设置
```
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
echo 'export CUDA_HOME=$CONDA_PREFIX' > $CONDA_PREFIX/etc/conda/activate.d/cuda_home.sh
chmod +x $CONDA_PREFIX/etc/conda/activate.d/cuda_home.sh
```

```
python -m patch_numba_cuda_driver
```

看到 `PATCHED` 或 `ALREADY_FIXED` 后，用 GPU 1 验证普通进程是否正常：

```
CUDA_VISIBLE_DEVICES=1 python -X faulthandler -c \
'import numpy as np; from pcdet.datasets.kitti.kitti_object_eval_python.rotate_iou import rotate_iou_gpu_eval; b=np.array([[0,0,2,2,0]],dtype=np.float32); a=rotate_iou_gpu_eval(b,b); assert np.allclose(a,1); print("CUDA IoU PASS",a)'
```

出现 `CUDA IoU PASS` 后，以后直接用：

```
CUDA_VISIBLE_DEVICES=0 python -m tools.train_kitti_mini \
  原来的全部参数
```

脚本会自动备份原文件，备份/重复执行/恢复等6项本地测试已通过。需要撤销时执行：

```
python -m tools.experiments.v10.patch_numba_cuda_driver --restore
```

**修复对新启动的进程生效。** 当前环境中持续有效；以后重装或升级 Numba，安装文件可能被覆盖，需要重新检查。
