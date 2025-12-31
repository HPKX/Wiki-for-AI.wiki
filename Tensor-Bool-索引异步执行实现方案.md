# Tensor Bool 索引异步执行实现方案

## 概述

将 `TensorIndex::TensorGetItem` 的第一个分支（bool 索引场景）改造为异步执行，遵循 `pyboost_core.cc` 中展示的 pyboost 异步模式。

## 核心设计原则

**线程职责分离：**

- **主线程**：处理所有 Python 对象，将 PyObject* 转换为 ValuePtr (StubNode)
- **异步任务**：将 StubNode 转换为实际的 TensorPtr，执行算子操作

```mermaid
flowchart TB
    subgraph MainThread [主线程]
        A[PyObject* self] -->|"tensor::ConvertPyObjectToValue"| B[ValuePtr/StubNode]
        C[PyBool py_index] -->|"PyObject_IsTrue"| D[bool index_value]
        E[创建 TensorWrapper] --> F[获取 Promise]
    end
    
    subgraph AsyncTask [异步任务]
        G[StubNode] -->|"StubNodeToTensor (无连续化)"| H[TensorPtr]
        H --> I[DoExpandDims]
        I --> J[DoIndex]
        J --> K[SetPromise]
    end
    
    F -->|"DispatchOp"| G
    K --> L[返回 TensorWrapper 输出]
```

## 实现计划

### 1. 在 tensor_index_py.cc 中添加异步函数

在 [`tensor_index_py.cc`](mindspore/ccsrc/pybind_api/pynative/tensor/tensor_index_py.cc) 中添加 `TensorGetItemBoolAsync`：

```cpp
PyObject *TensorGetItemBoolAsync(const ValuePtr &self_value, bool index_value) {
  // 1. 创建输出包装器 (主线程)
  auto py_output = tensor::MakeTuple<tensor::TensorWrapper, 1, true>();
  auto promises = tensor::TransformPromise(py_output);
  
  // 2. 获取异步上下文 (主线程)
  bool requires_grad = pynative::GradState::Get().RequiresGrad();
  const auto &device_target = pynative::PyNativeExecutor::GetInstance()->forward_executor()->device_target();
  
  // 3. 派发异步任务
  pynative::DispatchOp(
    std::make_shared<pynative::ViewPyboostPromiseTask>(
      [self_value, index_value, promises, requires_grad, device_target]() {
        // 将 StubNode 转换为 TensorPtr (索引场景不做连续化转换)
        // 使用 StubNodeToTensor，而非 ConvertStubNodeToTensor
        auto self_tensor = pynative::PyNativeAlgo::Common::StubNodeToTensor(self_value);
        
        // 设置算子状态
        kernel::pyboost::OpRunStatus::Get().set_run_info(
          kernel::pyboost::OpStatus(true, device_target));
        kernel::pyboost::RequireGradGuard require_grad_guard(requires_grad);
        
        // 执行算子操作
        TensorPtr self_viewed = DoExpandDims(self_tensor, 0);
        TensorPtr index_for_bool = index_value ? tensor_1d : empty_tensor_1d;
        TensorPtrList indices = {index_for_bool};
        auto output = DoIndex(self_viewed, indices);
        
        tensor::SetPromise(promises, output);
      },
      [promises]() { tensor::SetException(promises); }));
  
  return tensor::TransformOutput(py_output);
}
```

**重要说明**：使用 `StubNodeToTensor` 而非 `ConvertStubNodeToTensor`，原因如下：

- `StubNodeToTensor`：仅等待值返回，**不做连续化转换**
- `ConvertStubNodeToTensor`：包含连续化逻辑，**不应用于索引场景的 self**

### 2. 在 tensor_index_py.cc 中添加必要的头文件

```cpp
#include "include/utils/tensor_utils.h"          // TensorWrapper, MakeTuple, TransformPromise, SetPromise
#include "include/pynative/utils/pynative_utils.h"  // DispatchOp, PyNativeAlgo::Common::StubNodeToTensor
#include "include/pynative/forward/pyboost/forward_task.h"  // ViewPyboostPromiseTask
```

### 3. 修改 tensor_py_reg.cc 中的入口点

更新 [`TensorPython_GetItem`](mindspore/ccsrc/pybind_api/pynative/tensor/tensor_py_reg.cc) (第 1403-1413 行)：

```cpp
if (MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kAscendDevice && !trace::IsTracing() &&
    !Tensor::CheckStub()) {
  PyType<TensorPy> *py_tensor = (PyType<TensorPy> *)self;
  
  // 优先检查 bool 索引场景 (主线程处理 Python 对象)
  if (PyBool_Check(py_index)) {
    // 转换为 ValuePtr/StubNode (主线程)
    const ValuePtr self_value = tensor::ConvertPyObjectToValue(self);
    bool index_value = PyObject_IsTrue(py_index);
    return TensorIndex::TensorGetItemBoolAsync(self_value, index_value);
  }
  
  // 其他场景走原有同步路径
  TensorPtr tensor = py_tensor->value.GetTensor();
  PyObject *py_result_obj;
  TensorPtr result = TensorIndex::TensorGetItem(tensor, py::reinterpret_borrow<py::object>(py_index), &py_result_obj);
  // ...
}
```

## 参考代码

pyboost_api.cc 中的 Converter 模式：

```cpp
// 文件: mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_api.cc (672-686行)
auto input = converter.ToTensor(args, kIndex0);  // 返回 ValuePtr (StubNode)
// ...
return Pyboost_Reshape_OP(prim, converter.source_type(), input, shape);
```

StubNode 到 Tensor 的转换 (索引场景使用 `StubNodeToTensor`，不做连续化)：

```cpp
// 文件: mindspore/ccsrc/pynative/utils/pynative_utils.cc (384-394行)
tensor::TensorPtr Common::StubNodeToTensor(const ValuePtr &v) {
  MS_EXCEPTION_IF_NULL(v);
  if (utils::isa<stub::StubNode>(v)) {
    auto stub = utils::cast<stub::StubNodePtr>(v);
    return stub->WaitValue()->cast<tensor::TensorPtr>();  // 仅等待，不做连续化
  }
  // ...
}
```

**注意**：索引场景的 `self` **不要使用** `ConvertStubNodeToTensor`，因为它包含连续化转换逻辑。

---

## 待办事项

| 任务 | 状态 | 说明 |
|------|------|------|
| 添加异步函数 | 待处理 | 在 tensor_index_py.cc 中添加 TensorGetItemBoolAsync |
| 添加头文件 | 待处理 | 添加 tensor_utils.h, pynative_utils.h, forward_task.h |
| 修改入口点 | 待处理 | 更新 tensor_py_reg.cc 中的 TensorPython_GetItem |

