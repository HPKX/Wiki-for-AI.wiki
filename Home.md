from abc import ABC, abstractmethod

```python
class SafeTensorSource(ABC):
    @abstractmethod
    def read(self, n: int) -> bytes: ...

    @abstractmethod
    def seek(self, offset: int, whence=0) -> int: ...

    @abstractmethod
    def tell(self) -> int: ...

    @abstractmethod
    def close(self): ...

    def mmap_slice(self, offset: int, size: int):
        raise NotImplementedError

    def iter_chunks(self, offset: int, size: int, chunk_size: int):
        raise NotImplementedError
```

```python
class FileSourceAdapter(SafeTensorSource):
    def __init__(self, path):
        self.file = open(path, "rb")
        self._mmap = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_COPY)

    def read(self, n):
        return self.file.read(n)

    def seek(self, offset, whence=0):
        return self.file.seek(offset, whence)

    def tell(self):
        return self.file.tell()

    def mmap_slice(self, offset, size):
        return memoryview(self._mmap)[offset:offset + size]

    def iter_chunks(self, offset, size, chunk_size=8 << 20):
        view = self._mmap[offset:offset + size]
        for i in range(0, size, chunk_size):
            yield view[i:i + chunk_size]

    def close(self):
        self._mmap.close()
        self.file.close()
```

```python
class IOSourceAdapter(SafeTensorSource):
    def __init__(self, fileobj):
        if not fileobj.seekable():
            raise ValueError("safetensors requires seekable IO")
        self.file = fileobj

    def read(self, n):
        return self.file.read(n)

    def seek(self, offset, whence=0):
        return self.file.seek(offset, whence)

    def tell(self):
        return self.file.tell()

    def iter_chunks(self, offset, size, chunk_size=8 << 20):
        self.seek(offset)
        remaining = size
        while remaining > 0:
            n = min(chunk_size, remaining)
            data = self.read(n)
            if not data:
                break
            yield data
            remaining -= len(data)

    def close(self):
        pass
```

```python
class PySafeSlice:
    def __init__(self, info, source, base):
        self.offset = base + info["data_offsets"][0]
        self.size = info["data_offsets"][1] - info["data_offsets"][0]
        self.source = source

    def get(self):
        if hasattr(self.source, "mmap_slice"):
            return self.source.mmap_slice(self.offset, self.size)
        # fallback
        self.source.seek(self.offset)
        return self.source.read(self.size)

    def iter_chunks(self, chunk_size=8 << 20):
        return self.source.iter_chunks(self.offset, self.size, chunk_size)
```
