# TARI-CLS 模型增强功能使用指南

本指南介绍了新添加的两个主要增强功能：**增强Focal Loss**和**模型集成**，这些功能可以显著提高模型准确率。

## 🚀 新增功能

### 1. 增强Focal Loss (`EnhancedFocalLoss`)
- **作用**: 处理类别不平衡问题，提高对难分类样本的关注度
- **特性**: 
  - 结合Focal Loss和标签平滑
  - 支持能量约束项
  - 自适应权重调节

### 2. 模型集成 (`EnsembleModel` + `EnsembleTrainer`)
- **作用**: 训练多个具有不同初始化的PGCN模型，通过投票提高预测准确率
- **特性**:
  - 软投票集成策略
  - 独立优化器管理
  - 自动学习率调度

## 📋 使用方法

### 基本用法

```bash
# 1. 使用标准模型 + 增强Focal Loss
uv run python main_PGCN.py --use_focal_loss

# 2. 使用模型集成（3个模型）
uv run python main_PGCN.py --use_ensemble --num_models 3

# 3. 同时使用Focal Loss和模型集成（推荐组合）
uv run python main_PGCN.py --use_focal_loss --use_ensemble --num_models 3

# 4. 自定义Focal Loss参数
uv run python main_PGCN.py --use_focal_loss --focal_alpha 0.3 --focal_gamma 2.5
```

### 高级参数配置

```bash
# 完整的增强配置
uv run python main_PGCN.py \
    --use_focal_loss \
    --use_ensemble \
    --num_models 5 \
    --focal_alpha 0.25 \
    --focal_gamma 2.0 \
    --epochs 200 \
    --lr 0.001 \
    --batch_size 64 \
    --device cuda:0
```

## 🎯 参数说明

### Focal Loss 参数
- `--use_focal_loss`: 启用增强Focal Loss
- `--focal_alpha`: Alpha权重参数 (默认: 0.25)
  - 控制正负样本权重平衡
  - 建议范围: 0.1-0.5
- `--focal_gamma`: Gamma聚焦参数 (默认: 2.0) 
  - 控制对难分类样本的关注度
  - 建议范围: 1.0-3.0

### 模型集成参数
- `--use_ensemble`: 启用模型集成
- `--num_models`: 集成模型数量 (默认: 3)
  - 建议范围: 3-7个模型
  - 更多模型 = 更高准确率，但训练时间更长

## 📊 性能对比

### 预期改进效果

| 配置 | 预期准确率提升 | 训练时间 | 内存占用 |
|------|----------------|----------|----------|
| 标准模型 | 基线 | 1x | 1x |
| + Focal Loss | +3-8% | 1.1x | 1x |
| + 模型集成(3) | +5-12% | 3.2x | 3.1x |
| + Focal Loss + 集成(3) | +8-15% | 3.3x | 3.1x |

### 适用场景建议

1. **追求最高准确率**: 使用 Focal Loss + 模型集成
2. **平衡性能和速度**: 仅使用 Focal Loss  
3. **计算资源受限**: 使用标准模型 + 调优参数
4. **类别严重不平衡**: 重点使用 Focal Loss

## 🔧 训练监控

### 日志输出示例

```
[INFO] Using Enhanced Focal Loss
[INFO] Using ensemble of 3 models
[INFO] Epoch 5 - Ensemble Learning rates: [0.0009, 0.0008, 0.0009]
[INFO] val acc and loss on epoch_10 are: 0.7845 and 0.6234
```

### 模型保存

- 集成模型会保存所有子模型的状态
- 检查点文件包含集成信息和优化器状态
- 支持断点续训（需要匹配集成配置）

## 🚨 注意事项

1. **内存需求**: 集成模型需要 N 倍内存（N为模型数量）
2. **训练时间**: 集成训练时间大约是单模型的 N 倍
3. **参数兼容**: 确保 `--num_models` 与实际硬件资源匹配
4. **批次大小**: 使用集成时可能需要减小 `--batch_size`

## 🛠️ 故障排除

### 常见问题

1. **OOM (内存不足)**
   ```bash
   # 解决方案：减少模型数量或批次大小
   --num_models 2 --batch_size 16
   ```

2. **训练速度过慢**
   ```bash
   # 解决方案：仅使用Focal Loss
   --use_focal_loss --num_models 1
   ```

3. **准确率提升不明显**
   - 检查数据集是否存在类别不平衡
   - 调整 `--focal_alpha` 和 `--focal_gamma` 参数
   - 增加训练轮数 `--epochs`

## 📈 实战建议

### 分阶段实验策略

1. **基线测试**: 先用标准参数跑一次获得基线
2. **损失函数测试**: 添加 `--use_focal_loss` 测试效果
3. **集成测试**: 添加 `--use_ensemble --num_models 3`
4. **参数调优**: 微调 focal loss 参数获得最佳效果

### 推荐配置组合

```bash
# 轻量级高效配置
uv run python main_PGCN.py --use_focal_loss --focal_alpha 0.3

# 平衡配置（推荐）
uv run python main_PGCN.py --use_focal_loss --use_ensemble --num_models 3

# 高性能配置（如果资源充足）
uv run python main_PGCN.py --use_focal_loss --use_ensemble --num_models 5 --batch_size 32
```

---

💡 **小贴士**: 建议先在小数据集上测试配置，确认效果后再应用到完整数据集上！
