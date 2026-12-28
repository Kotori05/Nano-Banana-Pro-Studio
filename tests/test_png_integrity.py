from __future__ import annotations

import io
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from PIL import Image

from nbp.png_integrity import verify_png, with_parameters


SIGNATURE = b'\x89PNG\r\n\x1a\n'


def chunk(kind, body=b''):
    return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body))


def png(width, height, depth, color, scanlines, *, adam7=0, before=b'', after=b'', split=False,
        compressed=None):
    header = struct.pack('>IIBBBBB', width, height, depth, color, 0, 0, adam7)
    data = compressed if compressed is not None else zlib.compress(scanlines)
    if split:
        image = chunk(b'IDAT') + b''.join(chunk(b'IDAT', data[i:i + 3]) for i in range(0, len(data), 3))
    else:
        image = chunk(b'IDAT', data)
    return SIGNATURE + chunk(b'IHDR', header) + before + image + after + chunk(b'IEND')


def filtered(rows, stride):
    """Independent, small-fixture reference encoder for all five PNG filters."""
    result = bytearray()
    previous = bytes(len(rows[0]))
    for index, row in enumerate(rows):
        tag = (index + 4) % 5
        result.append(tag)
        for i, sample in enumerate(row):
            a = row[i - stride] if i >= stride else 0
            b = previous[i]
            c = previous[i - stride] if i >= stride else 0
            prediction = a + b - c
            paeth = min((a, b, c), key=lambda x: abs(prediction - x))
            result.append((sample - (0, a, b, (a + b) // 2, paeth)[tag]) % 256)
        previous = row
    return bytes(result)


class PngIntegrityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.original = Path(temp.name) / 'original.png'
        self.candidate = Path(temp.name) / 'candidate.png'

    def compare(self, original, candidate):
        self.original.write_bytes(original)
        self.candidate.write_bytes(candidate)
        return verify_png(self.original, self.candidate)

    def test_all_filter_strides_and_depths(self):
        for depth, color, stride in ((8, 0, 1), (16, 0, 2), (8, 2, 3), (8, 6, 4),
                                     (16, 4, 4), (16, 2, 6), (16, 6, 8)):
            with self.subTest(depth=depth, color=color):
                rows = [bytes((17 * i + y * 39) % 256 for i in range(11 * stride)) for y in range(12)]
                plain = b''.join(b'\0' + row for row in rows)
                source = png(11, 12, depth, color, plain)
                self.assertIsNone(self.compare(source, png(11, 12, depth, color, filtered(rows, stride), split=True)))
                # A low-byte change must not disappear through an 8-bit conversion.
                rows[-1] = rows[-1][:-1] + bytes([rows[-1][-1] ^ 1])
                with self.assertRaises(ValueError):
                    self.compare(source, png(11, 12, depth, color, filtered(rows, stride)))

    def test_transparent_rgb_and_palette_indices(self):
        with self.assertRaises(ValueError):
            self.compare(png(1, 1, 8, 6, b'\0\x11\x22\x33\0'), png(1, 1, 8, 6, b'\0\x12\x22\x33\0'))
        palette = chunk(b'PLTE', b'\x01\x02\x03' * 2) + chunk(b'tRNS', b'\0\0')
        for depth in (1, 2, 4, 8):
            with self.subTest(depth=depth):
                source = png(1, 1, depth, 3, b'\0\0', before=palette)
                changed = png(1, 1, depth, 3, bytes([0, 1 << (8 - depth)]), before=palette)
                with self.assertRaises(ValueError):
                    self.compare(source, changed)

    def test_packed_padding_only_ignored_after_prediction(self):
        source = png(3, 2, 2, 0, b'\0\x94\0\x74')
        self.compare(source, png(3, 2, 2, 0, b'\0\x97\2\xdd'))
        with self.assertRaises(ValueError):
            self.compare(source, png(3, 2, 2, 0, b'\0\x97\2\xe1'))

    def test_adam7_refilter_and_reset_at_pass_boundaries(self):
        # Independent pass dimensions for a 17 x 17 image.
        passes = ((3, 3), (2, 3), (5, 2), (4, 5), (9, 4), (8, 9), (17, 8))
        plain = bytearray()
        encoded = bytearray()
        for w, h in passes:
            rows = [bytes((x * 13 + y * 29) % 256 for x in range(w * 8)) for y in range(h)]
            plain.extend(b''.join(b'\0' + row for row in rows))
            encoded.extend(filtered(rows, 8))
        original = png(17, 17, 16, 6, plain, adam7=1)
        self.compare(original, png(17, 17, 16, 6, encoded, adam7=1, split=True))
        encoded[-1] ^= 1
        with self.assertRaises(ValueError):
            self.compare(original, png(17, 17, 16, 6, encoded, adam7=1))
        tiny = png(1, 1, 1, 0, b'\0\x80', adam7=1)
        self.compare(tiny, png(1, 1, 1, 0, b'\4\x80', adam7=1))
        with self.assertRaises(ValueError):
            self.compare(tiny, png(1, 1, 1, 0, b'\0\x80'))

    def test_many_batches_keep_predecessor(self):
        source = png(8192, 80, 8, 6, (b'\0' + b'\xff' * 32768) * 80)
        encoded = b'\0' + b'\xff' * 32768 + (b'\4' + bytes(32768)) * 79
        self.compare(source, png(8192, 80, 8, 6, encoded))

    def test_metadata_unchanged_including_chunk_boundaries_and_position(self):
        a = chunk(b'aaAa', b'abc')
        b = chunk(b'aaAa', b'def')
        source = png(1, 1, 8, 0, b'\0\x88', before=a + b)
        for prefix, suffix in ((a, b), (b + a, b''), (chunk(b'aaAa', b'abcdef'), b''), (b'', b'')):
            with self.assertRaises(ValueError):
                self.compare(source, png(1, 1, 8, 0, b'\0\x88', before=prefix, after=suffix))

    def test_invalid_structure_crc_and_animation_rejected(self):
        valid = png(1, 1, 8, 0, b'\0\x87')
        damaged = [valid[:-1], valid + b'x', b'bad', valid[:-1] + bytes([valid[-1] ^ 1])]
        for name in (b'acTL', b'fcTL', b'fdAT'):
            damaged.append(png(1, 1, 8, 0, b'\0\x87', before=chunk(name, bytes(8))))
        for pos in (32, valid.index(b'IDAT') + 4):
            damaged.append(valid[:pos] + bytes([valid[pos] ^ 1]) + valid[pos + 1:])
        for item in damaged:
            with self.assertRaises(ValueError):
                self.compare(item, item)
            with self.assertRaises(ValueError):
                with_parameters(item, None)

    def test_invalid_zlib_stream_or_scanline_rejected_even_in_both_images(self):
        compressed = zlib.compress(b'\0\x87')
        for data in (b'', b'invalid', compressed[:-1], compressed + b'junk', compressed * 2,
                     zlib.compress(b'\0'), zlib.compress(b'\0\x87\0'), zlib.compress(b'\5\x87')):
            bad = png(1, 1, 8, 0, b'', compressed=data)
            with self.assertRaises(ValueError):
                self.compare(bad, bad)

    def test_replace_and_remove_text_without_reencoding(self):
        metadata = chunk(b'tEXt', b'parameters2\0keep') + chunk(b'aaAa', b'z' * 71000)
        old = chunk(b'tEXt', b'parameters\0old') + chunk(b'zTXt', b'parameters\0\0' + zlib.compress(b'old'))
        other = chunk(b'iTXt', b'other\0\0\0\0\0keep')
        source = png(1, 1, 16, 0, b'\0\xab\xcd', before=old + metadata,
                     after=other + chunk(b'iTXt', b'parameters\0\0\0\0\0old'), split=True)
        clean = png(1, 1, 16, 0, b'\0\xab\xcd', before=metadata, after=other, split=True)
        self.assertEqual(with_parameters(source, None), clean)
        text = '参数 🌿\nΔ'
        modified = with_parameters(source, text)
        index = clean.index(b'IDAT') - 4
        self.assertEqual(modified, clean[:index] + chunk(b'iTXt', b'parameters\0\0\0\0\0' + text.encode()) + clean[index:])
        self.assertEqual(with_parameters(modified, None), clean)
        self.assertEqual(with_parameters(modified, text), modified)
        with Image.open(io.BytesIO(modified)) as image:
            self.assertEqual(image.info.get('parameters'), text)
            self.assertEqual(image.text['parameters'], text)
            self.assertEqual(image.getpixel((0, 0)), 0xabcd)
        with self.assertRaises(ValueError):
            with_parameters(source, 'bad\0text')
