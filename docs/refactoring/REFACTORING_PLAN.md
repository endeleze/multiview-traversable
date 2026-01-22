# 项目清理重构方案

## 🔍 当前问题分析

### 1. **重复的文件和功能**
```
baselines/segmentation_based/
├── walkable_floor.py (213行) - GroundingDINO + SAM2 (旧方法)
├── walkable_floor_api.py (900行) - Florence-2 + SAM2 (主要API)  ⭐
├── florence2_sam2.py (341行) - Florence-2 + SAM2 (重复实现)
├── florence2_sam2_wrapper.py (172行) - Wrapper (实际使用的)  ⭐
└── test_florence2_sam2.py (223行) - 测试脚本
```

**问题**：
- `walkable_floor.py` 使用GroundingDINO（旧技术），已被Florence-2替代
- `florence2_sam2.py` 和 `walkable_floor_api.py` 功能重复
- `florence2_sam2_wrapper.py` 作为中间层，实际调用的是 `walkable_floor_api.py`

### 2. **参数定义混乱**

**同一个参数在多处定义**：

#### A. `box_threshold` 定义了3次：
- `config.yaml` (L101): `box_threshold: 0.95`
- `walkable_floor_api.py` (L102): `box_threshold: float = 0.35`
- `florence2_sam2_wrapper.py`: 通过参数传递

#### B. `prompt` 定义了3次：
- `config.yaml` (L93): `prompt: "walkable floor area"`
- 调用 `detect()` 时传入
- 默认值在多个地方

#### C. 配置类重复：
- `WalkableFloorConfig` (walkable_floor_api.py)
- `GroundedSam2Config` (walkable_floor.py)
- Config字典 (florence2_sam2.py)

### 3. **utils/ 目录混乱**
```
utils/
├── gsam2_utils.py (791行) - 批处理工具，部分功能重复
├── utils.py (1189行) - 通用工具，功能不明确
└── vggt_utils.py (1252行) - VGGT相关，未使用
```

### 4. **依赖混乱**
- 有些文件导入不存在的模块
- 硬编码的路径 (`sys.path.insert`)
- 循环依赖风险

---

## ✅ 清理方案

### 阶段1：简化文件结构

#### 保留的核心文件：
```
baselines/segmentation_based/
├── detector.py              [NEW] - 统一的检测器接口
├── config.py                [NEW] - 统一的配置管理
└── wrapper.py               [RENAMED] - 用于evaluation调用
```

#### 删除的文件：
```
✗ walkable_floor.py          - 旧的GroundingDINO方法
✗ florence2_sam2.py          - 重复实现
✗ test_florence2_sam2.py     - 迁移到evaluation/
✗ utils/gsam2_utils.py       - 批处理功能迁移到detector.py
✗ utils/utils.py             - 未使用的通用工具
✗ utils/vggt_utils.py        - 未使用的VGGT工具
```

### 阶段2：统一配置管理

#### 单一配置源：`config.yaml`
```yaml
baselines:
  florence2_sam2:
    # 模型配置
    florence_model: "microsoft/Florence-2-large"
    sam2_checkpoint: "checkpoints/sam2.1_hiera_large.pt"
    sam2_config: "configs/sam2.1/sam2.1_hiera_l.yaml"
    
    # 检测参数
    prompt: "walkable floor area"
    box_threshold: 0.35
    min_box_area: 2000
    
    # 负向关键词
    negative_keywords:
      - "wall"
      - "ceiling"
      - "light"
      - "furniture"
      # ... 更多
    
    # 几何过滤
    enable_position_filter: true
    min_vertical_position: 0.40
    max_vertical_position: 0.95
    min_aspect_ratio: 1.2
    min_width_ratio: 0.30
    
    # 严格模式
    enable_strict_mode: true
    max_coverage_ratio: 0.85
    min_bottom_coverage: 0.15
    
    # 设备
    device: "cuda"
    verbose: false
```

#### 配置类：只在一个地方定义
```python
# baselines/segmentation_based/config.py

from dataclasses import dataclass, field
from typing import List

@dataclass
class DetectorConfig:
    """统一的配置类，从config.yaml加载"""
    
    # 从yaml加载，不硬编码默认值
    @classmethod
    def from_yaml(cls, yaml_dict):
        return cls(**yaml_dict)
```

### 阶段3：简化调用链

#### 当前调用链（混乱）：
```
test_on_mp3d.py 
  → Florence2SAM2Existing (wrapper)
    → WalkableFloorDetector (api)
      → Florence-2 + SAM2
```

#### 简化后（清晰）：
```
test_on_mp3d.py
  → FloorDetector (detector.py)
    → Florence-2 + SAM2
```

---

## 📁 重构后的文件结构

```
baselines/
├── base.py                         # 保持不变
├── segmentation_based/
│   ├── __init__.py
│   ├── config.py                   # [NEW] 配置类
│   ├── detector.py                 # [NEW] 主检测器
│   └── wrapper.py                  # [RENAMED] Baseline接口适配
└── [其他baseline方法...]

config.yaml                         # 唯一的配置源

evaluation/
└── test_on_mp3d.py                # 更新导入
```

---

## 🔧 实施步骤

### Step 1: 创建新的核心文件

**1.1 `config.py`** - 统一配置
**1.2 `detector.py`** - 整合 walkable_floor_api.py 的核心功能
**1.3 `wrapper.py`** - 简化的baseline接口

### Step 2: 更新配置文件

**2.1 `config.yaml`** - 添加完整的参数
**2.2 `config_manager.py`** - 添加配置加载方法

### Step 3: 更新调用代码

**3.1 `evaluation/test_on_mp3d.py`** - 更新导入

### Step 4: 删除冗余文件

**4.1** 删除旧文件
**4.2** 清理utils/目录

### Step 5: 测试验证

**5.1** 运行quick test
**5.2** 确保结果一致

---

## 📊 重构前后对比

| 项目 | 重构前 | 重构后 | 改进 |
|------|--------|--------|------|
| 文件数量 | 10个py文件 | 3个核心py文件 | -70% |
| 总代码行数 | ~5000行 | ~1200行 | -76% |
| 配置定义 | 4个地方 | 1个地方 (config.yaml) | 统一 |
| 调用层级 | 3层 | 2层 | 简化 |
| 重复代码 | 多处重复 | 无重复 | 清晰 |

---

## ⚠️ 风险和注意事项

1. **向后兼容性**
   - 保留 `wrapper.py` 确保现有evaluation代码不受影响
   - 提供迁移指南

2. **参数默认值**
   - 所有默认值移到 `config.yaml`
   - 代码中不硬编码

3. **测试覆盖**
   - 重构前后运行相同的测试
   - 确保输出一致

4. **文档更新**
   - 更新README
   - 更新使用示例
