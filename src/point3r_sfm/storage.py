"""Lossless content-addressed full Float32 global point maps."""
from pathlib import Path
import hashlib
import numpy as np
import zstandard as zstd

def save_map(directory,points):
 a=np.ascontiguousarray(points,dtype=np.float32);h=hashlib.sha256(a.tobytes()).hexdigest();p=directory/(h+'.zst')
 if not p.exists():
  # Byte-plane shuffle before lossless Zstd; no quantization.
  raw=a.view(np.uint8).reshape(-1,4).T.copy().tobytes();p.write_bytes(zstd.ZstdCompressor(level=3).compress(raw))
 return h

def load_map(directory,h,shape=(384,512,3)):
 b=zstd.ZstdDecompressor().decompress((directory/(h+'.zst')).read_bytes());a=np.frombuffer(b,np.uint8).reshape(4,-1).T.copy().reshape(-1).view(np.float32).reshape(shape);assert hashlib.sha256(a.tobytes()).hexdigest()==h;return a
