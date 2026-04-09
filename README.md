# HCPV-CLIP 基线工程说明

## 1. 项目定位

本仓库正在从原始的“单脚本式 CLIP 打分 baseline”迁移到一个模块化的 **HCPV-CLIP** 实现。

这套方法不再把 AIGC 图像质量评估简单看成“整句 prompt 和整张图像的整体相似度回归”，而是将任务拆成三部分：

- **局部语义验证支路**：验证 prompt 中的关键元素是否被正确生成。
- **全局语义对齐支路**：补充整句 prompt 与整图之间的整体语义一致性。
- **感知质量支路**：评估图像本身的清晰度、结构自然性、伪影和整体观感。

当前第一阶段目标是：

- 先在 `AGIQA-3K` 上打通最小可跑闭环。
- 对应双头监督：
  `q_sem -> mos_align`，
  `q_per -> mos_quality`，
  `q_final` 作为融合总分。

## 2. 当前代码状态

仓库目前包含两条并行代码路径：

- **Legacy baseline**
  顶层老脚本，例如 `train_aigc_agiqa3k.py`、`train_aigc_aigciqa2023.py`。
  这些脚本保留为对照参考，不再作为新框架的主入口。
- **新 HCPV-CLIP 框架**
  基于 `hcpv/`、`configs/`、`scripts/` 组织，采用配置驱动的训练与评估流程。

已经完成的内容：

- `hcpv/` 模块化代码骨架
- `AGIQA-3K` 数据适配器
- prompt 元素缓存读取与反事实缓存读取
- 规则版元素提取脚本
- 规则版反事实构造脚本
- HCPV-CLIP 主模型骨架
- stage-aware trainer / evaluator
- 主要损失函数与基础诊断指标
- `README`、计划文档、配置文件

尚未完成或尚未充分验证的部分：

- 尚未在当前环境中完成真实训练，因为当前环境未确认已安装 `torch / torchvision / open_clip / clip`
- `AIGCIQA2023` 仅提供了配置模板，未接入完整 dataset adapter
- 当前 parser 仍是规则版占位实现，不是最终的 LLM 离线解析器
- 当前只做了语法级检查和缓存构建检查，没有做完整的收敛实验

## 3. 目录结构

```text
baseline/
├── README.md
├── docs/
│   └── hcpv_clip_implementation_plan.md
├── configs/
│   ├── agiqa3k_hcpv_clip_vitb16.yaml
│   └── aigciqa2023_hcpv_clip_vitb16.yaml
├── scripts/
│   ├── build_prompt_elements.py
│   ├── build_counterfactuals.py
│   ├── validate_caches.py
│   ├── train.py
│   └── eval.py
├── hcpv/
│   ├── constants.py
│   ├── data/
│   ├── models/
│   ├── losses/
│   ├── engine/
│   └── utils/
├── tests/
│   ├── test_loss.py
│   └── test_metrics.py
├── Database/
│   ├── AGIQA-1K/
│   ├── AGIQA-3K/
│   ├── AIGC/
│   └── AIGCIQA2023/
└── train_aigc_*.py   # legacy baseline
```

## 4. 新框架的核心设计

### 4.1 数据协议

新框架中的单样本输出字典统一为：

```python
{
    "image": Tensor[3, H, W],
    "prompt": str,
    "prompt_tokens": LongTensor[T],
    "elem_pos_tokens": LongTensor[M, T],
    "elem_neg_tokens": LongTensor[M, K, T],
    "elem_mask": FloatTensor[M],
    "elem_conf": FloatTensor[M],
    "type_ids": LongTensor[M],
    "mos_quality": FloatTensor[],
    "mos_align": FloatTensor[],
    "mos_auth": FloatTensor[],   # 当前可能为 NaN
    "mos_all": FloatTensor[],    # 当前可能为 NaN
    "image_name": str
}
```

其中：

- `M` 是最大元素数，当前默认 `8`
- `K` 是每个元素的负样本数，当前默认 `4`

### 4.2 模型输出协议

`HCPVCLIP.forward(batch)` 返回：

```python
{
    "q_sem": Tensor[B, 1],
    "q_align": Tensor[B, 1],
    "q_per": Tensor[B, 1],
    "q_final": Tensor[B, 1],
    "elem_scores": Tensor[B, M],
    "elem_gates": Tensor[B, M],
    "layer_margins": Tensor[B, M, L],
    "layer_weights": Tensor[B, M, L],
}
```

### 4.3 三阶段训练

- **Stage 1**
  先训练 `global_align_head`、`perceptual_head` 和 `fusion_head`，骨干冻结。
  当前实现里，`q_sem` 在 stage 1 中用 `q_align` 作为语义支路占位输出。
- **Stage 2**
  打开元素级验证，包括：
  `ElementAwarePooling`、
  `CounterfactualVerifier`、
  `LayerRouter`、
  `ReliabilityGate`、
  `SemanticHead`。
- **Stage 3**
  只解冻视觉骨干最后若干个 block，低学习率微调。

## 5. 主要代码文件说明

### 5.1 数据层

- [agiqa3k.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/data/agiqa3k.py)
  `AGIQA-3K` 数据集适配器
- [cache.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/data/cache.py)
  parser cache / negative cache 读取与归一化
- [transforms.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/data/transforms.py)
  图像预处理
- [collate.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/data/collate.py)
  batch 拼接

### 5.2 模型层

- [backbone.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/models/backbone.py)
  CLIP / OpenCLIP 骨干封装，默认优先 `OpenCLIP ViT-B/16`
- [layer_adapter.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/models/layer_adapter.py)
  多层视觉特征适配器
- [element_pooling.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/models/element_pooling.py)
  元素条件局部证据池化
- [counterfactual_verifier.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/models/counterfactual_verifier.py)
  正负元素对比与逐层 margin
- [routing.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/models/routing.py)
  动态层路由
- [reliability_gate.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/models/reliability_gate.py)
  元素可靠性门控
- [shared_heads.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/models/shared_heads.py)
  `SemanticHead / GlobalAlignHead / PerceptualHead / FusionHead`
- [hcpv_clip.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/models/hcpv_clip.py)
  总模型拼装

### 5.3 训练与评估

- [trainer.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/engine/trainer.py)
  分阶段训练循环
- [evaluator.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/engine/evaluator.py)
  评估与诊断统计
- [metrics.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/hcpv/engine/metrics.py)
  `SRCC / PLCC / KRCC / RMSE`

## 6. 配置文件说明

主配置文件：

- [agiqa3k_hcpv_clip_vitb16.yaml](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/configs/agiqa3k_hcpv_clip_vitb16.yaml)

当前关键字段：

- `dataset.csv_root`
  数据集 split CSV 根目录
- `dataset.image_root`
  图像根目录
- `dataset.parser_cache_path`
  prompt 元素缓存 JSONL
- `dataset.negative_cache_path`
  反事实缓存 JSONL
- `dataset.output_root`
  训练输出目录
- `training.stage`
  当前训练阶段
- `model.provider`
  默认 `open_clip`
- `model.fallback_provider`
  默认 `clip`
- `ablation.*`
  用于控制 patch pooling、hard negative、routing、gate、soft-min、perceptual branch 等开关

## 7. 数据准备

### 7.1 CSV 文件

当前 `AGIQA-3K` 使用 [Database/AGIQA-3K](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/Database/AGIQA-3K) 下的 split CSV。

CSV 表头应至少包含：

- `name`
- `prompt`
- `mos_quality`
- `mos_align`

当前仓库内的 `AGIQA-3K` CSV 已满足这一点。

### 7.2 图像目录

图像目录默认不在仓库中。你必须把配置里的：

```yaml
dataset:
  image_root: ./data/AGIQA-3K
```

改成你本机真实图像目录。

如果路径不对，训练时会在读取图片阶段直接报错。

## 8. 缓存构建流程

训练前必须先构建两类缓存：

- prompt 元素缓存
- 反事实负样本缓存

### 8.1 构建 prompt 元素缓存

命令：

```bash
python scripts/build_prompt_elements.py \
  --csv-root ./Database/AGIQA-3K \
  --split-id 1 \
  --output ./artifacts/cache/agiqa3k/prompt_elements.jsonl
```

说明：

- 默认会合并当前 split 下的 `train.csv` 和 `val.csv`
- 生成的 JSONL 以 `image_name` 作为 key
- 当前是规则版 parser，只是占位实现

### 8.2 构建反事实缓存

命令：

```bash
python scripts/build_counterfactuals.py \
  --parser-cache ./artifacts/cache/agiqa3k/prompt_elements.jsonl \
  --output ./artifacts/cache/agiqa3k/counterfactuals.jsonl \
  --num-negatives 4
```

### 8.3 校验缓存

命令：

```bash
python scripts/validate_caches.py \
  --parser-cache ./artifacts/cache/agiqa3k/prompt_elements.jsonl \
  --negative-cache ./artifacts/cache/agiqa3k/counterfactuals.jsonl
```

正常情况下会输出类似：

```python
{'missing_negative_keys': [], 'missing_count': 0, 'length_mismatch_count': 0}
```

## 9. 训练方法

### 9.1 Stage 1

```bash
python scripts/train.py \
  --config configs/agiqa3k_hcpv_clip_vitb16.yaml \
  --stage 1 \
  --split 1
```

### 9.2 Stage 2

```bash
python scripts/train.py \
  --config configs/agiqa3k_hcpv_clip_vitb16.yaml \
  --stage 2 \
  --split 1
```

### 9.3 Stage 3

```bash
python scripts/train.py \
  --config configs/agiqa3k_hcpv_clip_vitb16.yaml \
  --stage 3 \
  --split 1
```

可选参数：

- `--output-dir`
  指定输出目录
- `--resume`
  从已有 checkpoint 恢复

训练输出通常写到：

- `config_snapshot.yaml`
- `train.log`
- `metrics.jsonl`
- `best.pt`

## 10. 评估方法

```bash
python scripts/eval.py \
  --config configs/agiqa3k_hcpv_clip_vitb16.yaml \
  --checkpoint ./artifacts/outputs/agiqa3k_hcpv_clip_vitb16/best.pt \
  --split 1
```

当前 evaluator 输出：

- `quality_srcc / quality_plcc / quality_krcc / quality_rmse`
- `align_srcc / align_plcc / align_krcc / align_rmse`
- `counterfactual_accuracy`
- `routing_entropy`
- `routing_centroid`
- `type_margin_object / count / color / material / relation / scene / style`
- `score`

## 11. 依赖建议

当前代码至少依赖：

- Python 3.10 或 3.11 更稳
- `torch`
- `torchvision`
- `pyyaml`
- `numpy`
- `pillow`

可选依赖：

- `open_clip_torch`
  作为默认骨干加载路径
- `clip`
  作为 fallback 路径

如果 `open_clip` 不可用，代码会尝试退回到 `clip`。

## 12. 与旧 baseline 的关系

顶层旧脚本仍然保留，例如：

- [train_aigc_agiqa3k.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/train_aigc_agiqa3k.py)
- [train_aigc_aigciqa2023.py](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/train_aigc_aigciqa2023.py)

这些脚本的作用是：

- 作为原始 baseline 对照
- 帮助回看旧实验流程
- 不参与新框架的主训练入口

如果你在做 HCPV-CLIP 的新实验，不要再从这些旧脚本启动。

## 13. 当前实现的限制

### 13.1 parser 仍是规则版

当前 `build_prompt_elements.py` 只是规则版占位实现，主要为了先把工程链路打通。它的局限是：

- 元素提取质量有限
- 关系/锚定对象处理较粗
- 对复杂 prompt 的解析能力弱

后续建议替换为 LLM 离线解析，并保持相同 JSONL schema。

### 13.2 AIGCIQA2023 尚未打通

虽然已经预留了 [aigciqa2023_hcpv_clip_vitb16.yaml](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/configs/aigciqa2023_hcpv_clip_vitb16.yaml)，但目前还没有完整的：

- dataset adapter
- 三维标签对接
- authenticity head

### 13.3 未做完整训练验证

目前已验证：

- 新代码语法编译通过
- 缓存构建脚本可运行
- 缓存校验脚本可运行

目前未验证：

- 真正的 GPU 训练是否收敛
- `open_clip` / `clip` 在当前环境中的兼容性
- 图像根目录接入后的完整 DataLoader 流程

## 14. 推荐的实际执行顺序

建议按下面顺序运行：

1. 安装依赖
2. 修改 `configs/agiqa3k_hcpv_clip_vitb16.yaml` 中的 `image_root`
3. 构建 `prompt_elements.jsonl`
4. 构建 `counterfactuals.jsonl`
5. 运行 `validate_caches.py`
6. 先跑 `stage 1`
7. 再跑 `stage 2`
8. 最后跑 `stage 3`
9. 用 `eval.py` 做验证集评估

## 15. 后续建议

如果继续推进，优先级建议是：

1. 真正接入并跑通 `torch + open_clip`
2. 在真实图像路径上跑通 `AGIQA-3K stage 1`
3. 验证 `stage 2` 的元素级支路是否稳定
4. 将规则 parser 替换为 LLM 离线解析
5. 扩展到 `AIGCIQA2023`
6. 增加 routing 可视化和案例诊断导出

## 16. 相关文档

- 实施计划文档：
  [hcpv_clip_implementation_plan.md](D:/Desktop/论文/图像生成-质量评估/代码/思路验证/baseline/docs/hcpv_clip_implementation_plan.md)

如果你接下来要继续推进，最直接的入口是：

- 修改配置文件中的图像路径
- 运行缓存构建脚本
- 运行 `scripts/train.py`
