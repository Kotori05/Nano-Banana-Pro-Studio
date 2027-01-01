import unittest

from nbp.config import GEMINI_IMAGE_MODELS, OPENAI_IMAGE_MODELS, NANO_BANANA_3_MODEL
from nbp.params import GenerationParams, parse_explicit_aspect_ratio, params_to_webui_text, parse_webui_text
from nbp.openai_images import openai_image_size
from nbp.custom_images import _request
from nbp.task_runtime import google_batch_request, openai_background_request
from nbp.generation import build_generate_config
from nbp.web_app import _public_params


class ResolutionTests(unittest.TestCase):
    def test_openai_auto_and_wide(self):
        for model in OPENAI_IMAGE_MODELS:
            for tier, expected in [('1K', '1344x576'), ('2K', '2688x1152'), ('4K', '3808x1632')]:
                for ar, size in [('auto', 'auto'), ('21:9', expected)]:
                    params = _public_params(dict(model_name=model, image_size=tier, aspect_ratio=ar), 'a boat')
                    restored = parse_webui_text(params_to_webui_text(params))
                    self.assertEqual(openai_image_size(restored.aspect_ratio, tier), size)
                    self.assertEqual(openai_background_request(restored, [], 'test')['tools'][0]['size'], size)
                    profile = dict(model=model, provider='OpenAI', protocol='compatible', api_key='offline')
                    self.assertEqual(_request(profile, restored, [], [])[2]['json']['size'], size)
                    w,h = map(int, expected.split('x'))
                    self.assertEqual(w*9, h*21)
                    self.assertTrue(w%16 == h%16 == 0 and 655360 <= w*h <= 8294400 and max(w,h)<=3840)

    def test_google_omits_auto(self):
        for model in GEMINI_IMAGE_MODELS:
            p = _public_params(dict(model_name=model, image_size='1K', aspect_ratio='auto'), 'a boat')
            self.assertNotIn('aspectRatio', google_batch_request(p, [])['generationConfig']['imageConfig'])
            profile = dict(model=model, provider='Google', protocol='compatible', api_key='offline')
            cfg = _request(profile, p, [], [])[2]['json']['generationConfig']['imageConfig']
            self.assertNotIn('aspectRatio', cfg)
            if model != NANO_BANANA_3_MODEL:
                self.assertIsNone(build_generate_config(p, want_image=True, want_thinking=False).image_config.aspect_ratio)
            self.assertIn('Aspect ratio: auto', params_to_webui_text(p))

    def test_old_labels_normalize_without_old_pixels(self):
        for model in ('gpt-image-2', NANO_BANANA_3_MODEL):
            legacy = '21:9 超宽银幕 6336x2688'
            self.assertEqual(parse_explicit_aspect_ratio(legacy, model), '21:9 超宽银幕')
            self.assertEqual(GenerationParams.from_dict(dict(model_name=model, aspect_ratio=legacy)).aspect_ratio,
                             '21:9 超宽银幕')
