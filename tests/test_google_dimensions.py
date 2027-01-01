import unittest

from nbp.google_dimensions import google_pixels


class GoogleDimensionsTests(unittest.TestCase):
    def test_banana_three_nonstandard_sizes(self):
        model = 'gemini-nano-banana-3'
        for size, pixels in [('1K', '1493x640'), ('2K', '3061x1312'),
                             ('4K', '6122x2624'), ('8K', '12244x5248')]:
            self.assertEqual(google_pixels(model, size, '21:9'), pixels)
        self.assertEqual(google_pixels(model, '8K', '16:9'), '10880x6120')
        self.assertEqual(google_pixels(model, '1K', '4:5'), '895x1120')
        self.assertIsNone(google_pixels(model, '512', '1:1'))

    def test_flash_and_pro(self):
        for suffix in ('', '-preview'):
            flash = 'gemini-3.1-flash-image' + suffix
            pro = 'gemini-3-pro-image' + suffix
            self.assertEqual(google_pixels(flash, '512', '21:9'), '792x168')
            self.assertEqual(google_pixels(flash, '2K', '1:8'), '768x6144')
            self.assertEqual(google_pixels(pro, '4K', '21:9'), '6336x2688')
            self.assertIsNone(google_pixels(pro, '2K', '1:8'))
            self.assertIsNone(google_pixels(pro, '512', '1:1'))

    def test_other_models(self):
        self.assertEqual(google_pixels('gemini-nano-banana-2.1', '1K', '16:9'), '1376x768')
        self.assertIsNone(google_pixels('gemini-nano-banana-2.1', '512', '1:1'))
        self.assertEqual(google_pixels('gemini-2.5-flash-image', '1K', '21:9'), '1536x672')
        self.assertIsNone(google_pixels('gemini-2.5-flash-image', '2K', '1:1'))
        self.assertEqual(google_pixels('gemini-3.1-flash-lite-image', '1K', '1:1'), '1024x1024')
        self.assertIsNone(google_pixels('gemini-3.1-flash-lite-image', '1K', '21:9'))

    def test_unknown_and_auto(self):
        for ratio in ('auto', '', '7:3', None):
            self.assertIsNone(google_pixels('gemini-nano-banana-3', '1K', ratio))
        self.assertIsNone(google_pixels('unknown', '1K', '1:1'))
