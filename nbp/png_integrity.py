"""Lossless PNG verification and byte-preserving parameters edits."""
from __future__ import annotations

import io
import struct
import zlib
from itertools import groupby, zip_longest
from typing import BinaryIO, Iterator

import numpy as np
from PIL import Image

from .png_marker import is_marker, marker

_SIGNATURE = b'\x89PNG\r\n\x1a\n'
_CHUNK = struct.Struct('>I4s')
_UINT = struct.Struct('>I')
_IHDR = struct.Struct('>IIBBBBB')
_BLOCK = 64 * 1024
_DEPTHS = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
          (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))


def _read(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError('Truncated PNG')
    return data


def _chunks(stream: BinaryIO) -> Iterator[tuple[bytes, int, bool, bytes]]:
    """Yield bounded fragments, identifying the first fragment of each chunk."""
    if _read(stream, 8) != _SIGNATURE:
        raise ValueError('Invalid PNG signature')
    header = palette = image = after_image = False
    while True:
        length, kind = _CHUNK.unpack(_read(stream, 8))
        if length > 0x7fffffff or not kind.isalpha() or kind[2] & 32:
            raise ValueError('Invalid PNG chunk header')
        if kind in (b'acTL', b'fcTL', b'fdAT'):
            raise ValueError('APNG is not supported')
        if not header and kind != b'IHDR':
            raise ValueError('Expected PNG IHDR first')
        if kind == b'IHDR':
            if header or length != 13:
                raise ValueError('Invalid PNG IHDR')
            header = True
        elif kind == b'PLTE':
            if palette or image or color in (0, 4) or not 0 < length <= 768 or length % 3:
                raise ValueError('Invalid PNG PLTE')
            if color == 3 and length // 3 > 1 << depth:
                raise ValueError('PNG palette exceeds bit depth')
            palette = True
        elif kind == b'IDAT':
            if after_image or (color == 3 and not palette):
                raise ValueError('Invalid PNG IDAT order or missing PLTE')
            image = True
        elif kind == b'IEND':
            if not image or length:
                raise ValueError('Invalid PNG IEND')
        elif not kind[0] & 32:
            raise ValueError('Unknown critical PNG chunk')
        if image and kind != b'IDAT':
            after_image = True

        crc = zlib.crc32(kind)
        remaining = length
        while True:
            block = _read(stream, min(remaining, _BLOCK))
            crc = zlib.crc32(block, crc)
            if kind == b'IHDR':
                width, height, depth, color, compression, filtering, interlace = _IHDR.unpack(block)
                if (not 0 < width <= 0x7fffffff or not 0 < height <= 0x7fffffff
                        or depth not in _DEPTHS.get(color, ()) or compression or filtering or interlace > 1):
                    raise ValueError('Invalid PNG IHDR fields')
            yield kind, length, remaining == length, block
            remaining -= len(block)
            if not remaining:
                break
        if _UINT.unpack(_read(stream, 4))[0] != crc:
            raise ValueError(f'Invalid PNG CRC for {kind.decode("ascii")}')
        if kind == b'IEND':
            if stream.read(1):
                raise ValueError('Trailing data after PNG IEND')
            return


def _inflate(blocks: Iterator[bytes]) -> Iterator[bytes]:
    decoder = zlib.decompressobj()
    try:
        for block in blocks:
            while block:
                data = decoder.decompress(block, _BLOCK)
                if decoder.unused_data:
                    raise ValueError('Trailing compressed PNG data')
                if data:
                    yield data
                block = decoder.unconsumed_tail
    except zlib.error as exc:
        raise ValueError('Invalid PNG zlib stream') from exc
    if not decoder.eof:
        raise ValueError('Truncated PNG zlib stream')


def _unfilter(rows: bytes, size: int, stride: int) -> bytes:
    """Use Pillow's native ZIP decoder as a byte filter, never as a color converter."""
    count = len(rows) // (size + 1)
    if max(rows[::size + 1]) > 4:
        raise ValueError('Invalid PNG filter type')
    if stride > 4:
        # Split 16-bit RGB(A) into high and low lanes. PNG predictors operate
        # independently on each byte at the same offset within each pixel.
        src = np.frombuffer(rows, dtype=np.uint8).reshape(count, size + 1)
        lane = np.empty((count, 1 + size // 2), dtype=np.uint8)
        lane[:, 0] = src[:, 0]
        output = np.empty(count * size, dtype=np.uint8)
        for offset in (0, 1):
            lane[:, 1:] = src[:, 1 + offset::2]
            raw = _unfilter(lane.tobytes(), size // 2, stride // 2)
            output[offset::2] = np.frombuffer(raw, dtype=np.uint8)
        return output.tobytes()
    mode = {1: 'L', 2: 'LA', 3: 'RGB', 4: 'RGBA'}[stride]
    with Image.frombytes(mode, (size // stride, count), zlib.compress(rows, 0), 'zip', mode) as decoded:
        return decoded.tobytes()


def _rows(header: bytes, blocks: Iterator[bytes]) -> Iterator[bytes]:
    width, height, depth, color, _, _, interlaced = _IHDR.unpack(header)
    bits = depth * _CHANNELS[color]
    stride = (bits + 7) // 8
    decoded = _inflate(blocks)
    buf = bytearray()
    offset = 0
    for x, y, dx, dy in (_ADAM7 if interlaced else ((0, 0, 1, 1),)):
        if x >= width or y >= height:
            continue
        row_bits = len(range(x, width, dx)) * bits
        size = (row_bits + 7) // 8
        padding = -row_bits % 8
        previous = b''
        remaining = len(range(y, height, dy))
        while remaining:
            count = min(remaining, max(1, (4 * _BLOCK) // (size + 1)))
            needed = count * (size + 1)
            del buf[:offset]
            while len(buf) < needed:
                block = next(decoded, None)
                if block is None:
                    raise ValueError('Missing PNG scanline data')
                buf.extend(block)
            # Seed each bounded batch with the preceding raw scanline, using
            # filter 0. Reset this predictor at the start of every Adam7 pass.
            prefix = b'\0' + previous if previous else b''
            raw = _unfilter(prefix + bytes(memoryview(buf)[:needed]), size, stride)
            offset = needed
            remaining -= count
            previous = raw[-size:]
            for start in range(len(raw) - count * size, len(raw), size):
                row = raw[start:start + size]
                # Keep padding in the predictor, compare only actual samples.
                if padding:
                    row = row[:-1] + bytes([row[-1] & (255 << padding)])
                yield row
    if offset != len(buf) or next(decoded, None) is not None:
        raise ValueError('Excess PNG scanline data')


def _records(stream: BinaryIO, *, ignore_marker=False) -> Iterator[tuple[bytes, bytes]]:
    for is_image, fragments in groupby(_chunks(stream), key=lambda item: item[0] == b'IDAT'):
        if is_image:
            for row in _rows(header, (fragment[3] for fragment in fragments)):
                yield b'IDAT', row
        else:
            for kind, length, first, block in fragments:
                if kind == b'IHDR':
                    header = block
                if first:
                    skip = ignore_marker and is_marker(kind, block)
                if skip:
                    continue
                if first:
                    yield kind, _UINT.pack(length)
                yield kind, block


def validate_png_bytes(data: bytes) -> None:
    """Check that recovery bytes decode fully before reporting a successful save."""
    for _ in _records(io.BytesIO(data)):
        pass


def validate_png_file(path) -> None:
    with open(path, 'rb') as stream:
        for _ in _records(stream):
            pass


def verify_png(original_path, candidate_path, *, ignore_marker=False) -> None:
    """Require identical non-IDAT chunks and exact samples in PNG pass order."""
    with open(original_path, 'rb') as original, open(candidate_path, 'rb') as candidate:
        for left, right in zip_longest(_records(original, ignore_marker=ignore_marker),
                                       _records(candidate, ignore_marker=ignore_marker)):
            if left != right:
                if left and right and left[0] == right[0] == b'IDAT':
                    raise ValueError('PNG samples differ')
                raise ValueError('PNG chunk contents or order differ')


def with_parameters(data: bytes, text: str | None, *, pending=False) -> bytes:
    """Replace every parameters text chunk with one Unicode iTXt, or remove it."""
    if text is not None and '\0' in text:
        raise ValueError('PNG text cannot contain NUL')
    result = bytearray(_SIGNATURE)
    offset = len(_SIGNATURE)
    for kind, length, first, block in _chunks(io.BytesIO(data)):
        if not first:
            continue
        # Pillow exposes pre-IDAT text in image.info immediately on open.
        if kind == b'IDAT' and text is not None:
            payload = b'parameters\0\0\0\0\0' + text.encode('utf-8')
            text = None
            result.extend(_CHUNK.pack(len(payload), b'iTXt'))
            result.extend(payload)
            result.extend(_UINT.pack(zlib.crc32(payload, zlib.crc32(b'iTXt'))))
        parameter = kind in (b'tEXt', b'zTXt', b'iTXt') and block.startswith(b'parameters\0')
        if not parameter and not (pending and is_marker(kind, block)):
            result.extend(memoryview(data)[offset:offset + length + 12])
        if pending and kind == b'IHDR':
            result.extend(marker())
        offset += length + 12
    return bytes(result)
