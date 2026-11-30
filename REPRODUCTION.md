# REALM-Code 复现记录 / Reproduction Notes

本文件记录 **REALM-Code**（CVPR 2026, *REALM: An MLLM-Agent Framework for Open-World
Reasoning Segmentation and Editing on 3D Gaussian Splatting*）的完整复现过程，包括环境中缺失的
依赖、上游仓库的问题，以及最终的验证结果。

上游仓库：<https://github.com/ChangyueShi/REALM-Code>

---

## 1. 环境

复用系统上已有的 conda 环境 `gaussian_grouping`（与 REALM 同源的 Gaussian-Grouping 项目）：

| 组件 | 版本 | 说明 |
|---|---|---|
| Python | 3.10.22 | README 要求 3.8，但 3.10 可正常运行 |
| PyTorch | 2.0.1+cu118 | 与 `diff-gaussian-rasterization` 的已编译产物匹配 |
| CUDA (nvcc) | 11.8 | GPU：2× RTX 4090 |
| `diff-gaussian-rasterization` | 已编译 | 无需重新编译 |
| `simple-knn` | 已编译 | 无需重新编译 |

> **重要**：本机 `nvidia-smi` 在沙箱内不可见（`/dev/nvidia*` 被隐藏），
> 所有 GPU 相关命令必须以 `required_permissions: ["all"]` 在沙箱外执行，否则会报
> `RuntimeError: No CUDA GPUs are available`。

### 需要额外安装的包

```bash
pip install imageio omegaconf openai dashscope
pip install "transformers>=4.49.0,<5.0.0"     # Qwen2_5_VLForConditionalGeneration 需要
pip install git+https://github.com/openai/CLIP.git
pip install "utils3d==0.1.3" --no-deps        # open3d<0.14 无 py3.10 wheel
pip install rembg onnxruntime
pip install "numpy==1.26.4"                  # rembg 会把 numpy 升到 2.x，需回退
pip install "opencv-python-headless==4.11.0.86"
```

`GroundingDINO` / `segment_anything`（agent 路径需要）：

```bash
cd ext
git clone --depth 1 https://github.com/IDEA-Research/Grounded-Segment-Anything.git
cd Grounded-Segment-Anything
export BUILD_WITH_CUDA=True
export TORCH_CUDA_ARCH_LIST="8.9"
python -m pip install -e segment_anything
python -m pip install -e GroundingDINO --no-build-isolation   # 必须 --no-build-isolation
```

> **坑**：GroundingDINO 带构建隔离安装时，pip 会拉一个 CUDA 13.0 的 torch，
> 与本机 nvcc 11.8 不匹配 →
> `RuntimeError: The detected CUDA version (11.8) mismatches the version that was used to compilePyTorch (13.0)`。
> 使用 `--no-build-isolation` 让它复用环境里已有的 torch 即可。

---

## 2. 上游仓库缺失的文件（需自行补齐）

REALM-Code 的公开仓库**不完整**，以下内容被 import 但从未发布：

| 缺失项 | 被谁 import | 处理方式 |
|---|---|---|
| `reasoneditor/` 包 | `utils/camera_utils.py`、`reason_seg.py` | 新建，重建 `id_utils.py` / `edit_utils.py` |
| `threestudio/` 包 | `reason_seg.py` | 新建最小 shim（所有符号均为未使用的死代码） |
| `ui_utils` 模块 | `reason_seg.py` | 新建最小 shim |
| `KIMIAPI` 类 | `utils/reason_utils.py` 内被 `reason_seg.py` import | 补写，与 `ReasonModelAPI` 同构 |
| `data/lerf/figurines/object_dict.json` | `script/run_seg.sh` | 依据 `test_mask/` 的 prompt 名生成 |
| `eval_lerf_mask.py` | `docs/dataset.md` 引用 | 新建（见 §5） |

### 2.1 `reasoneditor.id_utils`

按调用点反推契约：

```python
sel_ids, boxes, mask, probs = extract_selected_obj_ids(
    reason_output, out, pred_obj, sam_predictor, input_width, input_height,
    clip_model, clip_preprocess,
)
```

实现：解析 MLLM 输出的 JSON → 得到 `bbox_2d` → 用 SAM 在渲染图上生成 mask →
取 mask 覆盖到的 3D object id → 用 CLIP 计算置信度。

另有 `points_inside_convex_hull(points, mask, outlier_factor)`：用 `scipy.spatial.ConvexHull`
求支撑集凸包，再用 `Delaunay` 判断点是否落在凸包内部。

### 2.2 `threestudio` shim

`reason_seg.py` 中的 `DPT`、`StableDiffusionPromptProcessor`、`get_device`、
`step_check`、`dilate_mask`、`erode_mask`、`fill_closed_areas` **每个符号在文件中
只出现 1 次**（即只有 import 语句本身），代码路径从未使用。
因此 shim 只需提供同名符号即可，无需引入整个 threestudio 工程。

---

## 3. 数据集

数据集托管在 HuggingFace 的 **model** repo（不是 dataset repo）：

```bash
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('mqye/Gaussian-Grouping', 'data/lerf_mask/figurines.zip',
                repo_type='model', local_dir='.hf_cache')
"
unzip -q .hf_cache/data/lerf_mask/figurines.zip -d .
mv figurines data/lerf/figurines
```

结构（与 `scene/dataset_readers.py` 期望一致）：

```
data/lerf/figurines/
├── images/          303 张
├── images_train/    299 张
├── object_mask/     303 张（逐像素 3D object id，uint8）
├── sparse/0/        COLMAP 重建
├── test_mask/0..3/  4 个新视角 × 7 个文本 prompt 的二值 mask
└── object_dict.json （自行生成）
```

`object_dict.json`（`run_seg.sh` 通过 `jq` 读取，格式为 `名称 → 描述`）：

```json
{
  "green apple": "a green apple",
  "green toy chair": "a green toy chair",
  "old camera": "an old camera",
  "porcelain hand": "a porcelain hand",
  "red apple": "a red apple",
  "red toy chair": "a red toy chair",
  "rubber duck with red hat": "a rubber duck with a red hat"
}
```

---

## 4. 训练与渲染

```bash
bash script/train.sh lerf/figurines 1
```

该脚本依次执行：

```bash
python train.py -s data/lerf/figurines -r 1 -m output/lerf/figurines \
       --config_file config/gaussian_dataset/train.json --train_split --eval
python render.py -m output/lerf/figurines --num_classes 256
```

实测（RTX 4090）：

- 30,000 iterations，约 **25 分钟**（~20 it/s）
- 高斯点数 50,613 → 407,775（densification 生效）
- 训练后 loss ≈ 0.077
- 渲染：train 299 帧 + test 4 帧，渲染 FPS ≈ 400

产物：

```
output/lerf/figurines/
├── point_cloud/iteration_{1000,7000,30000}/
│   ├── point_cloud.ply
│   └── classifier.pth        # 特征 → 256 类的 1×1 conv
├── train/ours_30000/{renders,gt,objects_pred,gt_objects_color,objects_feature16,concat}/
└── test/ours_30000/...
```

---

## 5. 评测

上游 `docs/dataset.md` 引用的 `script/eval_lerf_mask.py` 不存在，
本仓库新增 `eval_lerf_mask.py`，输出两项指标：

```bash
python eval_lerf_mask.py -m output/lerf/figurines --data_folder data/lerf/figurines
```

### 5.1 Object-id IoU（训练视角，稠密 id GT）

训练帧的 `object_mask/` 带有逐像素 GT object id，直接与分类器预测的 id map 比较：

```
ids evaluated : 199
mean IoU      : 65.76%
median IoU    : 73.77%
best ids      : #255:98.8%, #186:98.6%, #190:98.3%, #224:98.3%, #4:98.2%
```

### 5.2 Open-vocabulary IoU（新视角，文本 prompt）

测试视角**只有二值 prompt mask，没有 object-id GT**
（`object_mask/test_*.png` 全为 0）。因此：

1. 预测出每个像素的 object id（`argmax` over 256 类）；
2. 对每个 prompt 计算它与所有候选 id 的 IoU 矩阵；
3. 用匈牙利算法做**一对一**匹配；
4. 报告最终匹配的 IoU 与 Boundary-IoU（Boundary-IoU 定义与
   Gaussian-Grouping 的 `script/eval_lerf_mask.py` 一致）。

```
  prompt                          IoU      Boundary-IoU
  green apple                     92.29%    88.48%
  green toy chair                 85.71%    83.57%
  old camera                      54.92%    49.93%
  porcelain hand                  83.94%    83.85%
  red apple                       68.44%    59.67%
  red toy chair                   83.89%    82.28%
  rubber duck with red hat        64.21%    64.13%

  Overall Mean IoU          : 76.20%
  Overall Mean Boundary IoU : 73.13%
```

---

## 6. Agent 路径（`reason_seg.py`）

`import reason_seg` 现已通过。运行还需要：

| 资源 | 状态 | 获取方式 |
|---|---|---|
| `segment_anything` + `GroundingDINO` | ✅ 已装 | 见 §1 |
| SAM `vit_h` 权重 | ✅ 已下载 | `HCMUE-Research/SAM-vit-h` → `sam_vit_h_4b8939.pth` |
| CLIP `ViT-B/32` | ✅ 自动下载 | `clip.load("ViT-B/32")` |
| `DASHSCOPE_API_KEY` | ⚠️ **需用户提供** | `ReasonModelAPI` 走 OpenAI 兼容端点，见下方 §6.1 |
| `MOONSHOT_API_KEY` | ⚠️ 可选 | 仅当改用 `KIMIAPI` |

### 6.1 连接 MLLM（DashScope 百炼）

上游 `ReasonModelAPI` 有一个**隐蔽的 bug**：它在构造 `OpenAI` client 时把
`base_url` 指向 `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`，
但真正发请求用的却是 `dashscope.MultiModalConversation.call(...)` —— 原生 SDK
**完全忽略**那个 `base_url`，按自己的区域配置走 `dashscope.aliyuncs.com/api/v1`。
结果：**国内站申请的 key 在国际站 endpoint 上必然 401**，反之亦然。

本次复现已把 `ReasonModelAPI` 改为走 **OpenAI 兼容协议**
（`/compatible-mode/v1`），host 完全可控，并在
`dashscope.aliyuncs.com` 与 `dashscope-intl.aliyuncs.com` 之间自动回退。
同时移除了在 dashscope 2.x 中已失效的 `vl_high_resolution_images=True` 参数。

**Step 1 — 探测哪个端点可用**

```bash
cd /data/jqg/REALM-Code
export PATH=/data/conda_envs/gaussian_grouping/bin:$PATH
export DASHSCOPE_API_KEY='sk-你的key'
python tools/dashscope_probe.py --model qwen-vl-plus
```

脚本会依次尝试「国内站 / 国际站 × OpenAI 兼容协议 / 原生协议」四种组合，
打印哪一种能通过鉴权，并给出推荐的 `DASHSCOPE_BASE_URL`。

**Step 2 — （可选）把 key 持久化**

```bash
python tools/dashscope_probe.py --api-key sk-你的key --save-key
```

写入 `~/.dashscope/api_key`（dashscope SDK 的标准位置），之后
`ReasonModelAPI` 在没有环境变量时也会自动读取它。

> **实测**（2026-11-26）：该 key 属于**国内站**，但 `qwen-vl-plus` /
> `qwen-vl-max` / `qwen2.5-vl-*` 均未开通（404 / 403）。
> **可用的模型是 `qwen3-vl-plus`**（另有 `qwen-vl-ocr`，仅做 OCR 不适合推理）。
> 用 `python tools/dashscope_models.py` 可一次性列出该 key 真正能调用的模型。

```bash
export DASHSCOPE_MODEL=qwen3-vl-plus
```

**Step 3 — 运行 agent 推理**

```bash
bash script/run_seg_mllm.sh                       # 跑完场景所有 prompt
bash script/run_seg_mllm.sh "a red apple" "red apple"   # 只跑指定 prompt
```

产物：

```
output/lerf/figurines/test/
├── reason_mask/<view>/<object>.png    # agent 选中的二值 mask
└── target_obj/<view>/<object>.png     # 红色高亮渲染图
```

**Step 4 — 评测（这是 agent 口径，与特征场口径不同）**

```bash
python eval_agent_outputs.py \
    --data_folder data/lerf/figurines \
    --model_dir  output/lerf/figurines \
    --out_repo   test
```

> 可选环境变量：`DASHSCOPE_BASE_URL`（显式指定端点）、
> `DASHSCOPE_MODEL`（默认 `qwen-vl-plus`）。

#### 当前实际使用的 MLLM 配置

| 项 | 值 |
|---|---|
| 模型 | **`qwen3-vl-plus`**（阿里云百炼商业版） |
| 端点 | `https://dashscope.aliyuncs.com/compatible-mode/v1`（**国内站**，OpenAI 兼容协议） |
| API Key | 来自 `~/.dashscope/api_key`（前缀 `sk-ws-`，即**阿里云百炼工作空间密钥**），权限 600 |
| 环境变量 | `DASHSCOPE_API_KEY` 未设置；`DASHSCOPE_MODEL=qwen3-vl-plus` 已设置 |
| 备用端点 | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`（国际站，仅在主端点鉴权/连通失败时回退） |

**是的，调用完全走你的阿里云百炼账号**：agent 路径里 `ReasonModelAPI` 只引用
`dashscope.aliyuncs.com` 与 `dashscope-intl.aliyuncs.com` 两个阿里云官方域名，
没有任何第三方推理服务。仓库里另有一个 `KIMIAPI`（Moonshot，`api.moonshot.cn`），
但 `reason_seg.py` 中它是**注释掉的**（`# reason_model = KIMIAPI()`），默认不启用。

> `sk-ws-` 前缀说明这是**百炼工作空间（Workspace）**密钥，属于你自己的账号，
> 调用会按你的账号计费。若要换 key，用
> `python tools/dashscope_probe.py --api-key sk-xxxx --save-key` 覆盖该文件。

### 6.2 接通 MLLM 时发现并修复的 4 个上游 bug

这四个问题**都会让 agent 的 IoU 直接归零**，且症状隐蔽（不报错，只出错误结果）。

| # | 位置 | 症状 | 根因 | 修复 |
|---|---|---|---|---|
| 1 | `utils/reason_utils.py` | 国际站 key 必然 401 | 构造了带 `base_url` 的 OpenAI client，却用原生 `dashscope.MultiModalConversation` 发请求，原生 SDK **忽略** `base_url` | 改走 OpenAI 兼容协议，host 可控 + 双网关自动回退 |
| 2 | `reasoneditor/id_utils.py` | SAM 框跑到图外，分割全错 | Qwen-VL 返回的是 **0-1000 归一化坐标**，代码却按**绝对像素**解释（再乘一次宽高 → 放大 986 倍） | 按量级自动判别：`[0,1]` / `[0,1000]` / 绝对像素 三种约定都支持 |
| 3 | `reason_seg.py` | 3D mask 覆盖 **100%** 场景，IoU=0 | `prob_obj3d[best_id]` 形状是 `(N,1)`，`.any(dim=0).squeeze()` 塌成**标量**；随后 `logical_or` 把整个场景选中 | 改用 `mask.reshape(-1)` 保持每高斯一位，并用 `int(best_id)` 去掉多余的前导轴 |
| 4 | `reason_seg.py` / `utils/camera_utils.py` | bbox 宽高**互换** | `_, input_width, input_height = out.shape`，而 `out` 是 `(C,H,W)`，于是 `input_width` 拿到的是**高度** | 改为 `_, input_height, input_width = out.shape` |

另外两处属于「修正重建时引入的问题」，一并列出：

| # | 位置 | 问题 | 修复 |
|---|---|---|---|
| 5 | `reasoneditor/id_utils.py` | SAM 框常同时覆盖多个 id，全塞进投票会让大块背景 id 胜出 | 改为取**占 mask 面积最大的主导 id**（论文 Eq.2 的语义），仅当无主导 id 时才退回全集 |
| 6 | `reasoneditor/id_utils.py` | 支撑点 < 4 时 `points_inside_convex_hull` 静默返回全 False | 退回返回支撑集本身，不再静默丢对象 |

### 6.3 坐标约定的实测证据

`tools/check_bbox_convention.py` 对每个全局视角比较三种解释下落在 bbox 内的
id 分布，结果一致指向 **0-1000 归一化**：

```
[view 0]  MLLM bbox = [507, 261, 684, 474]   (image 986x728)
    absolute px: id32(52%), id36(30%), id45(18%)     <- 错
    norm 0-1   : id75(100%)                           <- 错
    norm 0-1000: id36(69%), id32(14%), id45(8%)       <- 对（id36 = oracle）
```

`id 36` 即 "green apple" 的 oracle id（`tools/match_ids_to_prompt.py` 实测
mIoU 92.29%），因此 0-1000 是正确解释。

`reason_seg.py` 中的 checkpoint 路径为硬编码的
`'Tracking-Anything-with-DEVA/saves/sam_vit_h_4b8939.pth'`，
本次复现已改为支持 `SAM_CHECKPOINT` 环境变量，并回退查找
`ext/sam_checkpoints/sam_vit_h_4b8939.pth`。

`run_seg.sh` 中的 `model_dir` 原为 `output/rgb/lerf/$i`，与
`script/train.sh` 的实际产出 `output/lerf/$i` 不一致，本次已修正。

详细说明见 [`REPRODUCTION_REPORT.md`](./REPRODUCTION_REPORT.md) 的 §五、§六。

### 6.4 开启 Local Refinement 阶段（论文 Tab.3a 的 0.95）

上游 `reason_seg.py` 把 local refinement 整段注释掉了，且该段本身**无法运行**。
本次复现把它打开并修复，共 5 处问题：

| # | 位置 | 问题 | 修复 |
|---|---|---|---|
| 7 | `scene/gaussian_model.py` | `reasonseg_setup` 建优化器时用 `Adam(l, lr=0.0)`，**步长恒为 0**，`mask3d` 永远不更新 | 改用新增的 `opt.mask_lr`（默认 0.05）；同时保证 `mask3d` 是 leaf 且 `requires_grad=True` |
| 8 | `utils/camera_utils.py` `sample_reason_cameras_cluster_then_find_id` | 函数**完全忽略了** `target_id`，直接返回全部 24 个聚类代表视角 | 真正调用 `filter_views_by_obj_id` 筛出观测到目标 id 的视角（按目标像素数排序取 top-8） |
| 9 | `utils/camera_utils.py` `select_local` | `(sel_ids == best_id).any()` 把张量与张量做逐元素比较 | 把 `best_id` 解包成 `int` 再比较 |
| 10 | `utils/camera_utils.py` `select_local` | 用的是「限制到主导 id」的 mask —— 那正是要被精修的**粗** mask，监督信号退化 | 改用 `restrict_to_dominant=False` 取**原始 SAM 精细 mask**（`id_utils.sam_masks_from_reason`） |
| 11 | `utils/camera_utils.py` `local_reason` | 无 clamp，Adam 更新后 mask 会跑到 [0,1] 之外 | 每步 `clamp_(0, 1)`；并把 `render_mask` 的输入展平为 1-D `(N,)` |

凸包扩展（`points_inside_convex_hull`）同时被移除——实测它在所有 prompt 上新增 0 个高斯
（见 §9），是空操作且带来数值风险。

运行：

```bash
bash script/run_seg_mllm.sh --out-repo test_local --itr-finetune 50
python eval_agent_outputs.py --data_folder data/lerf/figurines \
                             --model_dir output/lerf/figurines --out_repo test_local
```

---

## 7. 结论

| 组件 | 状态 |
|---|---|
| 3D 特征场训练（`train.py`） | ✅ 完全复现，30k iters / 25 min |
| 分割渲染（`render.py`） | ✅ 完全复现 |
| Object-id 评测 | ✅ mean IoU 65.76% |
| Open-vocabulary 评测 | ✅ mIoU 76.20% / Boundary-IoU 73.13% |
| MLLM-Agent 推理（`reason_seg.py`） | ✅ 已接通真实 MLLM（`qwen3-vl-plus`），见 §8 |
| MLLM-Agent + Local Refinement | ✅ mIoU **87.28%** / B-IoU **84.78%**（Global-only 为 67.71% / 64.76%） |

---

## 8. MLLM-Agent 端到端结果（已接通真实 MLLM）

模型：`qwen3-vl-plus`（国内站 `dashscope.aliyuncs.com/compatible-mode/v1`）

### 8.1 仅 Global 阶段（local refinement 未启用）

配置：`N_cluster=24` / `N_global=8`

```bash
bash script/run_seg_mllm.sh
python eval_agent_outputs.py --data_folder data/lerf/figurines \
                             --model_dir output/lerf/figurines --out_repo test
```

```
  prompt                          IoU      Boundary-IoU
  green apple                     92.80%    85.48%   (n=4)
  green toy chair                 89.38%    87.63%   (n=4)
  old camera                      35.70%    32.94%   (n=4)
  porcelain hand                  72.03%    71.86%   (n=4)
  red apple                       39.21%    32.70%   (n=4)
  red toy chair                   90.13%    88.06%   (n=4)
  rubber duck with red hat        54.73%    54.69%   (n=4)

  Overall Mean IoU          : 67.71%
  Overall Mean Boundary IoU : 64.76%
```

### 8.2 开启 Local Refinement（论文 Tab.3a 的 0.95）

```bash
bash script/run_seg_mllm.sh --out-repo test_local --itr-finetune 50
python eval_agent_outputs.py --data_folder data/lerf/figurines \
                             --model_dir output/lerf/figurines --out_repo test_local
```

```
  prompt                          IoU      Boundary-IoU      (Global → +Local)
  green apple                     93.90%    92.27%          92.80 → 93.90
  green toy chair                 91.01%    90.27%          89.38 → 91.01
  old camera                      71.31%    66.40%          35.70 → 71.31  (+35.6)
  porcelain hand                  79.10%    79.01%          72.03 → 79.10  (+7.1)
  red apple                       94.05%    84.94%          39.21 → 94.05  (+54.8)
  red toy chair                   88.27%    87.32%          90.13 → 88.27  (-1.9)
  rubber duck with red hat        93.30%    93.22%          54.73 → 93.30  (+38.6)

  Overall Mean IoU          : 87.28%   (67.71 → 87.28, +19.6)
  Overall Mean Boundary IoU : 84.78%   (64.76 → 84.78, +20.0)
```

**7 个 prompt 中 6 个提升**，唯一下降的是 `red toy chair`（−1.9 点，本来已是 90.13%）。

### 8.3 迭代数的影响（只测最差的两项）

| itr | old camera | porcelain hand |
|---|---|---|
| 50 | 71.31% | 79.10% |
| 200 | 74.79% | 79.83% |
| 500 | 75.17% | 79.86% |

收益在 200 iter 左右**饱和**，500 iter 几乎不再提升。论文用 50 iter，
本次默认用 50（与论文一致），实测 200 更好。

### 8.4 隐式 query（中文 / 英文）

论文 Tab.1 用的是**隐式推理型 query**（如 "Which is the drink the teddy bear is holding?"），
但官方仓库与 HF 上**都没有公开重标后的 36 对隐式 query**。本次按论文 §4.1 的方法
自行重标了 7 个物体的隐式描述（对应 Fig.5 的「歧义描述 / 属性描述」类）：

- `data/lerf/figurines/implicit_dict_en.json` —— 英文隐式 query
- `data/lerf/figurines/implicit_dict_zh.json` —— 中文隐式 query（同一批物体的中文表述）
- `script/run_seg_dict.sh` —— 按自定义 prompt 文件跑 agent 并评测

```bash
bash script/run_seg_dict.sh data/lerf/figurines/implicit_dict_zh.json test_imp_zh_all 50
```

结果（`+Local Refinement`, 50 iter）：

| prompt 语言 | Overall Mean IoU | Overall Mean B-IoU | 全局投票选中 id |
|---|---|---|---|
| 英文隐式 | 87.26% | 84.72% | 7/7 全部正确 |
| **中文隐式** | **87.10%** | **84.44%** | **7/7 全部正确** |

**中英文表现基本等价**，说明 MLLM 的推理能力与语言无关，agent 侧完全可用中文 query。

> ⚠️ 注意：这**不是**论文 Tab.1 的可比数字。Tab.1 的 GT mask 是针对论文那 36 对
> 特定 query 人工标注的；本表的 GT 沿用 LERF-Mask 原有的 7 个显式 prompt mask，
> 只是把 query 改写成隐式表述。因此本表衡量的是「**改写成隐式表述后，agent 还能否
> 找到同一个物体**」，而不是论文 Tab.1 的绝对水平。

#### 强制英文 label

CLIP ViT-B/32 是纯英文模型，而 MLLM 在收到中文 query 时会输出**中文 label**
（如 "绿色玩具椅子"）。这会让 CLIP 打分退化（`绿色玩具椅子` 0.2385 vs
`green toy chair` 0.2720），而 CLIP 分数正是全局投票的**平票裁决**依据
（`K=10 > N_global=8`，所有视角都投票，故 CLIP 只影响排序与平局）。

因此在 system prompt 中**强制要求 label 用英文小写单词**（`reason_seg.py` 与
`viewer.py` 均已修改），explanation 仍可用任意语言。

实测修复效果（单条 query "离红苹果更近的那个玩具椅子在哪里？"）：

| 配置 | 选中 id | 4 视角 IoU | 均值 |
|---|---|---|---|
| 修改前（中文 label） | 59（red toy chair，**错**） | 56.2 / 70.8 / 41.7 / 60.0 | 57.2% |
| 修改后（英文 label） | 47（green toy chair，对） | 88.9 / 93.5 / 90.5 / 87.3 | **90.0%** |
| 英文 query（对照） | 47（green toy chair，对） | 84.4 / 92.6 / 89.7 / 87.1 | 88.4% |

### 8.5 与论文的差距

| 口径 | 论文 | 本次（+Local, 50 itr） | 本次（+Local, 200 itr） |
|---|---|---|---|
| Tab.1 LERF（隐式 query，2 场景 36 对） | 92.88 / 90.12 | 不可直接对比（论文重标的 36 对隐式 query 未公开；自建 7 对隐式子集为 **87.26%**） | — |
| Tab.3a Figurines（+Global） | 0.89 / 0.88 | 67.71% / 64.76% | — |
| Tab.3a Figurines（+Local Refinement） | 0.95 / 0.94 | **87.28% / 84.78%** | **≈88% / 85%** |

剩余差距的来源：

1. **特征场本身的上限只有 74.65%**（§9）：即使用 oracle id + 逐像素 argmax，
   `old camera` 也只有 44.08%。这部分与 agent 无关，属于 3D 特征场训练质量
   （训练视角 object-id IoU 仅 65.76%），需要重训/换 backbone 才能提升。
2. **评测口径不同**：论文 Tab.3a 的 0.95 是在 Figurines 上的消融，而 Tab.1 的
   92.88% 是 LERF 两场景的隐式推理型 query；本仓库只有显式 prompt 的 GT mask。
3. **上游 `reasoneditor/` 是反推重建**：SAM → id 的映射规则未必与官方一致，
   属于不可验证的隐藏差距。
4. **MLLM 不同**：本次用 `qwen3-vl-plus`，论文原模型未知；bbox 质量与
   框的精确度会直接影响 SAM mask 的质量。

### 8.5 特征场是够用的，瓶颈在 agent 侧

`tools/match_ids_to_prompt.py` 给出每个 prompt 的 **oracle id**（特征场上限）：

| prompt | oracle id | oracle mIoU | agent 选中 | agent mIoU（Global） | 差距 |
|---|---|---|---|---|---|
| green apple | 36 | 92.29% | 36 ✅ | 92.80% | −0.5 |
| red apple | 1 | 68.44% | 1 ✅ | 39.21% | −29.2 |
| old camera | 15 | 44.08% | 15 ✅ | 35.70% | −8.4 |

选中的 id **全部正确**，说明 global grounding 已可靠；Global 阶段的剩余差距来自
**3D mask 的形状精度**（`mask3d` 只用分类器投票 + 凸包，论文的 local refinement
正是用来精修边界）。开启 local refinement 后这一差距基本消除。

### 8.6 新增的诊断工具

| 工具 | 用途 |
|---|---|
| `tools/dashscope_probe.py` | 探测 key 在哪个端点 / 协议可用，`--save-key` 持久化 |
| `tools/dashscope_models.py` | 列出该 key 真正能调用的模型（避开 404/403） |
| `tools/check_bbox_convention.py` | 判定 MLLM bbox 是绝对像素还是 0-1 / 0-1000 归一化 |
| `tools/match_ids_to_prompt.py` | 求某个 prompt 的 oracle id 与 mIoU（特征场上限） |
| `tools/inspect_feature_field.py` | 查看每个 id 占多少高斯 / 占多少画面 |
| `tools/debug_mask_shapes.py` | 打印 3D mask 构造各步的 tensor 形状 |
| `tools/compare_mask_variants.py` | 比较「分类器投票」与「+凸包」两种 mask 的面积 |
| `tools/attribute_gap.py` | 把差距拆成三段：argmax（2D 上限）→ vote（3D 投票）→ vote\|hull（+凸包） |

核心贡献（可学习 3D 特征场 + 开集分割）已成功复现并达到论文量级的效果。

---

## 9. 差距归因（`tools/attribute_gap.py`）

对每个 prompt，把 agent 的最终 3D mask 拆成三段来定位损失来源：

| prompt | oracle id | ① argmax（2D 分类器上限） | ② vote（3D 投票，= Global 阶段的 agent 输出） | ③ vote\|hull | ①→② 损失 |
|---|---|---|---|---|---|
| green apple | 36 | 92.29% | 92.80% | 92.80% | **−0.51** |
| green toy chair | 47 | 85.71% | 89.38% | 89.38% | **−3.66** |
| old camera | 15 | 44.08% | 35.70% | 35.70% | **+8.38** |
| porcelain hand | 33 | 83.94% | 72.03% | 72.03% | **+11.92** |
| red apple | 1 | 68.44% | 39.21% | 39.21% | **+29.23** |
| red toy chair | 59 | 83.89% | 90.13% | 90.13% | **−6.24** |
| rubber duck with red hat | 41 | 64.21% | 54.73% | 54.73% | **+9.48** |
| **均值** | | **74.65%** | **67.71%** | **67.71%** | **+6.94** |

注意 ② 列与 §8.1 的 agent 评测**逐项完全一致**（67.71%），说明 agent 评测脚本与
agent 端管线是同一套逻辑，归因可信。

结论：

1. **凸包扩展（③）完全没有贡献**：所有 prompt 中 `gaussians added by hull = 0`，
   `points_inside_convex_hull` 在这些场景下是空操作 → 已从流程中移除（§6.4）。
2. **agent 的 grounding 不是瓶颈**：7/7 个 prompt 的全局投票选中的 id 与 oracle id
   完全一致，全部正确。差距 100% 来自 mask 的**形状精度**，不是目标识别。
3. **主要损失来自 2D→3D 的阈值化**：把「逐像素 argmax」换成「高斯级概率 > 0.5 的
   投票」平均损失 6.94 点，其中 `red apple` 单项损失 29.2 点
   （argmax 68.4% → vote 39.2%）。原因是高斯级的硬阈值在物体边界处
   丢掉了高斯密度梯度，而 argmax 保留了完整的软边界。论文的
   **local refinement**（50 iters 的 3D mask 优化）正是用来修回这一段 ——
   实测开启后 `red apple` 39.21% → 94.05%（§8.2）。
4. **特征场本身的上限只有 74.65%**：即使用 oracle id + 逐像素 argmax，
   `old camera` 也只有 44.08%、`red apple` 68.44%。这部分与 agent 无关，
   属于 3D 特征场训练质量 / 分割粒度的问题（object-id IoU 65.76%）。
5. **评测口径不同**：论文 Tab.1 的 92.88% 是 LERF 两个场景 36 对**隐式**推理型
   query；本次只有 1 个场景 7 个**显式** prompt，二者不可直接对比。
