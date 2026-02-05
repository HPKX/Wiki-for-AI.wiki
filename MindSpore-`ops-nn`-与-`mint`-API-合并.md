

### 核心诉求
- **用户侧不变**：无论选择新旧 API，用户代码导入路径（顶层包 `mindspore` 及 `mindspore.ops/nn/mint.xxx`）尽量保持不变。
- **可按需选择**：迁移期内支持用户在新旧 API 间按需切换，降低一次性断代的风险与迁移成本。

### 方案一：双发行名 / 双 wheel（安装即切换）
**概述**：用两套发行名分别发布两份 wheel（`mindspore` / `mindspore-new-api`），两者均暴露同名顶层包 `mindspore`；用户通过安装包名完成新旧 API 的选择与切换。**用户调用ops,nn,mint，Tensor接口无需修改代码**。

#### 用户使用方式（对外口径）
- **旧 API（默认）**：`pip install mindspore`
- **新 API**：`pip install mindspore-new-api`
![计划](https://github.com/user-attachments/assets/5e089e65-3049-4b19-8749-ed3f0d9d703b)

- **切换方式**：两者 **互斥安装**（卸载一个再装另一个）

#### 源码目录布局（落地形态）
- **新 API 源码路径**：`mindspore/python/mindspore/`
  - 在此完成 `ops/nn/mint` 合并；`mindspore.mint` 仅保留 **对 `mindspore.ops` 的别名/引用层**。
  - 跟随旧分支代码演进
- **旧 API 源码路径**：`mindspore/python/deprecated/mindspore/`
  - **维护策略**：继续演进。
  - **日落策略**：待后续看新api能力决策？

### 方案二：分支承载合并 → 按版本一次性断代（不做双 wheel）
- **分支承载合并**：拉 `feature/api-merge` 专门做 `ops/nn/mint` 合并与大规模改动；主干正常演进，分支定期同步主干以降低偏离与冲突。
- **成熟准入**：接口清单闭环 + UT/关键模型冒烟通过 + 文档/样例同步完成；达标后进入断代窗口。
- **一次性断代**：在指定窗口将分支改动一次性合入主干，`main/master` 从此默认新 API。
- **用户选择方式**：通过 **安装不同版本号** 选择新旧 API（断代后版本=新 API；断代前版本=旧 API）。

### 方案对比
- **方案1优势**：用户可按包名快速切换；迁移期对外更平滑；可并行验证新 API 质量与生态适配。
- **方案1缺点**：发布/CI/运维复杂度上升。

- **方案2优势**：发布链路简单（单 wheel/单发行名）；仓库结构变化更少。
- **方案2缺点**：对外是“版本断代”，迁移窗口压力集中。
