"""Validated x86 process reads; no observation or reward policy."""
import ctypes
from ctypes import wintypes


class MemoryRegion(ctypes.Structure):
    _fields_ = [("base", ctypes.c_void_p), ("allocation_base", ctypes.c_void_p),
               ("allocation_protect", wintypes.DWORD), ("size", ctypes.c_size_t),
               ("state", wintypes.DWORD), ("protect", wintypes.DWORD),
               ("kind", wintypes.DWORD)]


class ProcessMemory:
    def __init__(self, pid):
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel.OpenProcess.restype = wintypes.HANDLE
        self.kernel.ReadProcessMemory.argtypes = [wintypes.HANDLE, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        self.kernel.ReadProcessMemory.restype = wintypes.BOOL
        self.kernel.VirtualQueryEx.argtypes = [wintypes.HANDLE, ctypes.c_void_p,
            ctypes.POINTER(MemoryRegion), ctypes.c_size_t]
        self.kernel.VirtualQueryEx.restype = ctypes.c_size_t
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.handle = self.kernel.OpenProcess(0x0410, False, pid)
        if not self.handle:
            raise OSError(ctypes.get_last_error(), "cannot open owned game for observation")
        self.pages = {}

    def begin_frame(self):
        self.pages.clear()

    def read(self, address, size):
        if (type(address) is not int or type(size) is not int or
                not 0 < address < 2**32 or not 0 < size <= 65536 or address + size > 2**32):
            raise ValueError(f"invalid 32-bit game memory read: address={address!r}, size={size}")
        result = bytearray()
        while size:
            page = address & ~4095
            offset = address - page
            count = min(size, 4096 - offset)
            spans = self.pages.setdefault(page, [])
            cached = next((data[offset - start:offset - start + count]
                           for start, data in spans
                           if start <= offset and offset + count <= start + len(data)), None)
            if cached is None:
                cached = self._read_exact(address, count)
                spans.append((offset, cached))
            result.extend(cached)
            address += count
            size -= count
        return bytes(result)

    def read_page(self, address):
        return self.read(address, 4096)

    def _region(self, address):
        region = MemoryRegion()
        if not self.kernel.VirtualQueryEx(self.handle, address, ctypes.byref(region), ctypes.sizeof(region)):
            return {"query_error": ctypes.get_last_error()}
        return {"base": region.base, "size": region.size, "state": region.state,
                "protect": region.protect, "kind": region.kind}

    def _read_exact(self, address, size):
        buffer = ctypes.create_string_buffer(size)
        count = ctypes.c_size_t()
        success = self.kernel.ReadProcessMemory(self.handle, address, buffer, size, ctypes.byref(count))
        error = ctypes.get_last_error()
        if not success or count.value != size:
            raise OSError(error if not success else 299,
                f"game memory read failed at {address:#x}: requested={size:#x}, "
                f"transferred={count.value:#x}, success={bool(success)}, "
                f"first_region={self._region(address)}, last_region={self._region(address + size - 1)}")
        return buffer.raw

    def close(self):
        self.kernel.CloseHandle(self.handle)

