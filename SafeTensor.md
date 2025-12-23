### 核心抽象：SafeTensorSource（能力协议）
```python
class SafeTensorSource(ABC):
    """
    safetensors 数据源能力协议
    """

    @abstractmethod
    def read(self, n: int) -> bytes:
        pass

    @abstractmethod
    def seek(self, offset: int, whence: int = 0) -> int:
        pass

    @abstractmethod
    def close(self):
        pass

    # ---- 可选能力（默认用 read + seek 退化实现）----

    def read_range(self, offset: int, size: int) -> bytes:
        """
        读取 [offset, offset + size)
        """
        self.seek(offset)
        return self.read(size)

    def mmap_slice(self, offset: int, size: int):
        """
        zero-copy 能力（仅文件支持）
        """
        raise NotImplementedError
```

```python
class FileSourceAdapter(SafeTensorSource):
    """
    文件路径适配器（支持 mmap）
    """

    def __init__(self, path: str):
        self.file = open(path, "rb")
        self._mmap = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_COPY)

    def read(self, n: int) -> bytes:
        return self.file.read(n)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self.file.seek(offset, whence)

    def mmap_slice(self, offset: int, size: int):
        return memoryview(self._mmap)[offset:offset + size]

    def close(self):
        self._mmap.close()
        self.file.close()
```

```python
class IOSourceAdapter(SafeTensorSource):
    """
    seekable IO 流适配器
    """

    def __init__(self, fileobj):
        if not fileobj.seekable():
            raise ValueError("safetensors requires a seekable IO stream")
        self.file = fileobj

    def read(self, n: int) -> bytes:
        return self.file.read(n)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self.file.seek(offset, whence)

    def close(self):
        # IO 生命周期通常由外部管理
        pass
```

### Source Factory
```python
def create_source(obj) -> SafeTensorSource:
    if isinstance(obj, (str, os.PathLike)):
        return FileSourceAdapter(obj)
    if isinstance(obj, io.IOBase):
        return IOSourceAdapter(obj)
    raise TypeError(f"Unsupported safetensors source: {type(obj)}")

```

### Header 解析
```python
def read_metadata(source: SafeTensorSource):
    """
    只读取 safetensors header
    不加载任何 tensor 数据
    """
    source.seek(0)
    header_len = struct.unpack("<Q", source.read(8))[0]
    header = source.read(header_len)

    info = json.loads(header)

    base = 8 + header_len
    tensors = info.get("tensors", info)
    metadata = info.get("__metadata__")

    return base, tensors, metadata
```

### 策略层：PySafeTensor（逐 tensor）
```python
def parse_tensor_layout(info: dict):
    """
    从 tensor info 中解析 (offset, size)
    兼容多种 safetensors header 形态
    """
    if "data_offsets" in info:
        start, end = info["data_offsets"]
        return start, end - start

    if "offset" in info and "nbytes" in info:
        return info["offset"], info["nbytes"]

    if "data_offset" in info and "data_length" in info:
        return info["data_offset"], info["data_length"]

    raise KeyError("Cannot determine tensor data layout")

class PySafeTensor:
    """
    表示 safetensors 文件中的一个完整 tensor
    （最小加载单位）
    """

    def __init__(self, info: dict, source: SafeTensorSource, base: int):
        self.source = source
        self.offset, self.size = parse_tensor_layout(info)

    def load(self):
        """
        加载整个 tensor
        """
        try:
            # 文件场景 zero-copy
            return self.source.mmap_slice(self.offset, self.size)
        except NotImplementedError:
            return self.source.read_range(self.offset, self.size)
```

### 对外统一入口：_fast_safe_open
```python
class _fast_safe_open:
    """
    safetensors 快速只读打开器
    支持 文件 / IO
    """

    def __init__(self, ckpt, framework=None, device="cpu"):
        self.source = create_source(ckpt)
        self.framework = framework
        self.device = device

        self.base, self.tensor_descs, self.__metadata__ = read_metadata(self.source)

        self.tensors = OrderedDict()
        for name, info in self.tensor_descs.items():
            tensor = PySafeTensor(info, self.source, self.base)
            tensor.key = name
            self.tensors[name] = tensor

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.source.close()

    def metadata(self):
        return self.__metadata__

    def keys(self):
        return list(self.tensors.keys())

    def get_tensor(self, name):
        return self.tensors[name]
````