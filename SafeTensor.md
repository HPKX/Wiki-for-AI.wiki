### SafeTensorSource UML 类图
+-------------------------------------+
|   <<Abstract>>                      |
|   SafeTensorSource                  |
+-------------------------------------+
| + read(n: int) -> bytes             |
| + seek(offset: int, whence: int) -> int |
| + close() -> None                   |
| # mmap_slice(offset: int, size: int) -> memoryview |
|     {abstract; raises NotImplementedError} |
+-------------------------------------+
                   ▲
                   |
         ┌─────────┴──────────┐
         |                    |
+---------------------+   +----------------------+
| FileSourceAdapter   |   | IOSourceAdapter      |
+---------------------+   +----------------------+
| - file: file        |   | - file: IOBase       |
| - _mmap: mmap.mmap  |   |                      |
+---------------------+   +----------------------+
| + __init__(path: str)|  | + __init__(fileobj)  |
| + read(n: int) -> bytes| | + read(n: int) -> bytes|
| + seek(...) -> int     | | + seek(...) -> int   |
| + mmap_slice(...) -> memoryview ★ | |                  |
| + close()              | | + close() [pass]     |
| + __enter__(), __exit__()       |
+---------------------+   +----------------------+
         ▲                          ▲
         │                          │
         └───────────┬──────────────┘
                     │
            +------------------+
            | create_source(obj) -> SafeTensorSource |
            +------------------+
                     │
                     ▼
        +---------------------------+
        | read_metadata(source: SafeTensorSource)  |
        | -> (base: int, tensors: dict, metadata: dict) |
        +---------------------------+
                     │
                     ▼
        +---------------------------------+
        | PySafeTensor                      |
        +---------------------------------+
        | - source: SafeTensorSource        |
        | - info: dict                      |
        | - offset: int, size: int          |
        +---------------------------------+
        | + __init__(info, source, base)    |
        | + load() -> memoryview or bytes ★ |
        |     {uses mmap_slice if available}|
        +---------------------------------+
                     ▲
                     │
        +---------------------------+
        | _fast_safe_open           |
        +---------------------------+
        | - source: SafeTensorSource|
        | - tensor_descs: dict      |
        | - tensors: OrderedDict[str, PySafeTensor] |
        +---------------------------+
        | + __init__(ckpt, ...)     |
        | + __enter__(), __exit__() |
        | + metadata() -> dict      |
        | + keys() -> List[str]     |
        | + get_tensor(name) -> PySafeTensor |
        +---------------------------+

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

    # 可选：仅文件实现
    def mmap_slice(self, offset: int, size: int):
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
        # 从当前 mmap 位置读取 n 字节
        current = self._mmap.tell()
        end = current + n
        # 防止越界（可选）
        if end > len(self._mmap):
            end = len(self._mmap)
        data = self._mmap[current:end]
        self._mmap.seek(end)  # 推进 mmap 的内部指针
        return data

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        return self._mmap.seek(offset, whence)

    def mmap_slice(self, offset: int, size: int):
        return memoryview(self._mmap)[offset:offset + size]

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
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
class PySafeTensor:
    """
    表示 safetensors 文件中的一个完整 tensor
    （最小加载单位）
    """

    def __init__(self, info: dict, source: SafeTensorSource, base: int):
        self.source = source
        self.info = info
        self.offset = base + info["data_offsets"][0]
        self.size = info["data_offsets"][1] - info["data_offsets"][0]

    def load(self):
        """
        加载整个 tensor
        """
        try:
            return self.source.mmap_slice(self.offset, self.size)
        except NotImplementedError:
            self.source.seek(self.offset)
            return self.source.read(self.size)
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