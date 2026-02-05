

### 核心诉求
- **用户侧不变**：无论选择新旧 API，用户代码导入路径（顶层包 `mindspore` 及 `mindspore.ops/nn/mint.xxx`）尽量保持不变。
- **可按需选择**：迁移期内支持用户在新旧 API 间按需切换，降低一次性断代的风险与迁移成本。

### 主方案：双发行名 / 双 wheel（安装即切换）
**概述**：用两套发行名分别发布两份 wheel（`mindspore` / `mindspore-new-api`），两者均暴露同名顶层包 `mindspore`；用户通过安装包名完成新旧 API 的选择与切换。**用户调用ops,nn,mint，Tensor接口无需修改代码**。

#### 用户使用方式（对外口径）
- **旧 API（默认）**：`pip install mindspore`
- **新 API**：`pip install mindspore-new-api`
- **切换方式**：两者 **互斥安装**（卸载一个再装另一个）

#### 源码目录布局（落地形态）
- **新 API 源码路径**：`mindspore/python/mindspore/`
  - 在此完成 `ops/nn/mint` 合并；`mindspore.mint` 仅保留 **对 `mindspore.ops` 的别名/引用层**。
  - 跟随旧分支代码演进
- **旧 API 源码路径**：`mindspore/python/deprecated/mindspore/`
  - **维护策略**：继续演进。
  - **日落策略**：待后续看新api能力决策？

#### 构建 / 打包设计（How）
- **构建变体**：`MS_API_VARIANT=legacy|newapi`
  - `legacy`：打 `python/deprecated/mindspore` → 发行名 `mindspore`
  - `newapi`：打 `python/mindspore` → 发行名 `mindspore-new-api`
- **打包落点**：`cmake/package.cmake` / `cmake/package_script.cmake` 按 `MS_API_VARIANT` 选择 Python 源码树并产出对应 wheel。

#### 必须项：互斥保护（避免“同时安装导致覆盖”的不确定性）
- 两个 wheel 在 `mindspore` 初始化最早期检测互斥；若同时安装则 **直接报错并提示卸载指引**。

#### 风险与配套（提前讲清）
- **源码/UT 默认指向新 API**：从源码导入会默认看到新 API，UT/样例/文档需同步或提供短期过渡策略。
- **制品与生成文件**：legacy/newapi 两套 wheel 都要确保 `version.py`、`default_config.py`、`.commit_id` 等生成文件齐全；CI/发布链路需区分两个变体。

### 备选方案：分支承载合并 → 按版本一次性断代（不做双 wheel）
- **分支承载合并**：拉 `feature/api-merge` 专门做 `ops/nn/mint` 合并与大规模改动；主干正常演进，分支定期同步主干以降低偏离与冲突。
- **成熟准入**：接口清单闭环 + UT/关键模型冒烟通过 + 文档/样例同步完成；达标后进入断代窗口。
- **一次性断代**：在指定窗口将分支改动一次性合入主干，`main/master` 从此默认新 API。
- **用户选择方式**：通过 **安装不同版本号** 选择新旧 API（断代后版本=新 API；断代前版本=旧 API）。

### 主方案 vs 备选方案：适用性对比（简要）
- **主方案优势**：用户可按包名快速切换；迁移期对外更平滑；可并行验证新 API 质量与生态适配。
- **主方案代价**：发布/CI/运维复杂度上升；源码侧默认新 API 会影响从源码运行的 UT/样例，需要明确策略。
- **备选方案优势**：发布链路简单（单 wheel/单发行名）；仓库结构变化更少。
- **备选方案代价**：对外是“版本断代”，一旦切换回滚与用户分流成本更高；迁移窗口压力集中。
