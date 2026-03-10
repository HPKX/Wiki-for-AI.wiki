# mindspore api


## ops/nn接口 （751）
mint接口（380）


### 有torch接口对应


#### 同时存在mint及ops/nn接口（307） 41%


##### 无差异（163)


###### mint引用ops，已归一（81）


###### 未归一（82）


- 1 mint使用无CPU/GPU实现的大算子（aclnn），ops为了支持CPU/GPU保持小算子拼接的实现形式

  - 整改策略：硬件支持问题 -- 按mint处理，先支持Ascend，torch plugin支持CPU/GPU,GE功能会有一定程度的丢失（GE映射工作量大，优先级后延或不支持）

- 2 mint使用对齐aten接口的算子（aclnn），ops的算子功能与参数与mint有差异，出于版本兼容保留

  - 整改策略：硬件支持问题 -- 按mint处理，先支持Ascend，torch plugin支持CPU/GPU,GE功能会有一定程度的丢失（GE映射工作量大，优先级后延或不支持）

- 3.mint与ops拼接使用的算子不一致，mint使用的算子不支持CPU/GPU, 出于硬件支持度不回退考虑保留ops

  - 整改策略：硬件支持问题 -- 按mint处理，先支持Ascend，torch plugin支持CPU/GPU,GE功能会有一定程度的丢失（GE映射工作量大，优先级后延或不支持）

##### 存在差异（144）


###### 参数名不同(x和input，axis与dim，shape和size等）


- 整改策略：接口和参数对齐torch，统一断代

###### 随机种子管理差异


- 整改策略：接口和参数对齐torch，统一断代

###### 功能有差异，接口名不同等


- 整改策略：接口和参数对齐torch，统一断代

#### 仅存在ops/nn接口（230）30%


##### 1. 接口对齐
2. 逐接口aclnn切换


###### 若有aclnn接口，切换aclnn


- 整改策略：补齐aclnn算子，使用ai aclnn自动生成

###### 若无aclnn接口


- 海思能提供aclnn接口，切换aclnn

  - 整改策略：补齐aclnn算子，使用ai aclnn自动生成

- aclOp A5不支持问题，策略待讨论？

  - 整体策略：和产品线对齐策略

### 无torch接口对应


#### 需要保留的接口（20）3%


##### 静态图或框架需要的接口


###### 支持动态shape


- ops.shape, ops.rank

###### 微分


- ops.stop_gradient, ops.jet

###### 调试


- ops.tensordump

##### 对标torch npu


###### 通算融合接口


- ops.matmul_reduce_scatter

- ops.all_gather_matmul

###### attention接口


- ops.speed_fusion_attention

- ops.nsa_select_attention

###### 计算接口


- ops.moe_token_permute

- ops.nsa_compress

###### 遗留问题：高性能融合算子接口是否剥离到独立的高性能库


#### 需要删除的接口（194）26%


##### 整改策略：暂时先删除，若识别到有性能或易用性优势的接口，可补回


## Tensor接口


### tensor.py 接口


#### python侧 tensor.py 转发至合并后的新接口（aclnn）


#### 改为重载实现


### Tensor CPython绑定的重载接口


#### 新增算子后，增加重载


#### 废弃部分旧的兼容性重载


### 欠缺的Tensor接口


#### 以重载形式补充Tensor接口


# api重构


## ops与mint整改


### op-plugin 支持CPU（GPU优先级待定）


### 对应torch接口


#### mint及ops接口归一


##### 无差异但未归一（82个）


###### 接口归一


##### 存在差异（144）


###### 接口变更


###### 调用点适配


#### ops接口向torch接口演进，逐接口切换aclnn（230）


##### ops、torch接口实现差异分析


##### 接入aclnn


### 无torch接口对应


#### 接口删除（194个）


##### 接口实现及文档删除


##### 调用点适配


## Tensor 接口整改


### 存量Tensor接口整改


#### 跟随function接口整改进行


##### 欠缺的Tensor接口


###### 以重载形式补充Tensor接口


##### 已有接口


###### 非torch接口


- 随function接口一并删除

###### torch接口


- tensor.py 接口

  - python侧 tensor.py 转发至合并后的新接口（aclnn）

  - 改为重载实现

- Tensor CPython绑定的重载接口

  - 新增算子后，增加重载

  - 废弃部分旧的兼容性重载

### Tensor接口View动静态图归一


#### mindspore框架侧


##### 剩余View KBK host kernel补齐(13个）


###### 与torch aten对标（11个）


- ExpandAs, FlattenExt，ImagView，Meshgrid, RealView, Reshape,  Squeeze, TExt, View, ViewAs, ViewDtype

###### 与torch aten不对标（2个）--是否必要，待讨论


- Slice, Split

##### view接口动静统一，调用算子替换


###### 已有KBK View实现，算子特性分支已有PR


###### 11个算子对应的前端接口，待替换


##### 框架host kernel流程支持GPU View--优先级待定


##### 动态图非View算子回退--是否回退，待定


###### 算子回退走aclnn或拼接


###### 框架内反向算子替换


###### 框架内其余调用点算子替换


- python侧调用

- C++ pass

#### 切换算子后对周边影响验证及问题修复，需要由周边组件进行验证


##### mindformer


##### 推理


##### ...