from __future__ import annotations

import io
import json
import os
import ssl
import tempfile
import unittest
from base64 import b64encode, urlsafe_b64decode
from pathlib import Path
from unittest.mock import patch

import httpx
from google import genai
from google.genai import errors, types
from PIL import Image, ImageCms

from nbp.config import DEFAULT_MODEL_OPTIONS, GEMINI_IMAGE_MODELS, MODEL_CHOICES
from nbp.generation import IMAGE_MODELS, GenerationService
from nbp.params import GenerationParams
from nbp.png_metadata import read_png_parameters


MODEL = "gemini-nano-banana-3"
FAKE_API_KEY = "gemini-test-key"


def png_bytes(image, **save_options):
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG", **save_options)
        return buffer.getvalue()


def inline_part(data, mime_type="image/png"):
    return {"inlineData": {"mimeType": mime_type, "data": b64encode(data).decode("ascii")}}


def candidate_response(*parts):
    return {"candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": list(parts)}}]}


def params(**overrides):
    return GenerationParams(**{"model_name": MODEL, "aspect_ratio": "auto", **overrides})


class NanoBanana3Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)

        self.requests = []
        self.transport_failures = []
        self.png_data = png_bytes(Image.new("RGBA", (32, 24), (17, 83, 201, 129)))
        self.response_body = candidate_response(inline_part(self.png_data))
        self.status_code = 200
        self.service = GenerationService()

        transport = httpx.MockTransport(self.handle_request)
        http_client = httpx.Client(transport=transport, trust_env=False)
        self.addCleanup(http_client.close)
        client = genai.Client(
            vertexai=False,
            api_key=FAKE_API_KEY,
            # Verify the backend overrides the client's default API version.
            http_options=types.HttpOptions(api_version="v1alpha", httpx_client=http_client),
        )
        self.addCleanup(client.close)
        client_patch = patch("nbp.generation.create_client", return_value=client)
        client_patch.start()
        self.addCleanup(client_patch.stop)

    def handle_request(self, request):
        self.requests.append(request)
        config = json.loads(request.content)["generationConfig"]
        if request.url.host == "generativelanguage.googleapis.com":
            self.assertEqual(config["responseFormat"], {"image": {"mimeType": "IMAGE_PNG"}})
            self.assertNotIn("imageOutputOptions", config["imageConfig"])
        else:
            self.assertEqual(request.url.host, "aiplatform.googleapis.com")
            self.assertNotIn("responseFormat", config)
            self.assertEqual(config["imageConfig"]["imageOutputOptions"], {"mimeType": "image/png"})
        self.assertEqual(config["responseModalities"], ["TEXT", "IMAGE"])
        self.assertNotIn("responseMimeType", config)
        self.assertNotIn("outputMimeType", config["imageConfig"])
        if self.transport_failures:
            failure, cause = self.transport_failures.pop(0)
            raise failure from cause
        return httpx.Response(self.status_code, json=self.response_body)

    def request_body(self, index=-1):
        return json.loads(self.requests[index].content)

    def assert_inline_image(self, part, data):
        self.assertEqual(part["inlineData"]["mimeType"], "image/png")
        self.assertEqual(urlsafe_b64decode(part["inlineData"]["data"]), data)

    def test_new_model_is_in_the_selectable_image_catalogue(self):
        self.assertIn(MODEL, GEMINI_IMAGE_MODELS)
        self.assertIn(MODEL, IMAGE_MODELS)
        self.assertIn(MODEL, DEFAULT_MODEL_OPTIONS)
        labels = [label for label, model in MODEL_CHOICES if model == MODEL]
        self.assertEqual(len(labels), 1)
        self.assertIn(MODEL, labels[0])

    def test_gemini_v1beta_serializes_8k_transparent_grounded_request(self):
        options = params(
            prompt=" Paint a translucent jellyfish. ",
            system_instruction=" Use a restrained palette. ",
            aspect_ratio="21:9",
            image_size="8K",
            nano_banana_background="TRANSPARENT",
            nano_banana_thinking="HIGH",
            enable_search=True,
            nano_banana_search_images=True,
        )
        self.service.generate(FAKE_API_KEY, options)

        request, = self.requests
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.url.host, "generativelanguage.googleapis.com")
        self.assertEqual(request.url.path, f"/v1beta/models/{MODEL}:generateContent")
        self.assertEqual(request.headers["x-goog-api-key"], FAKE_API_KEY)
        body = self.request_body()
        self.assertEqual(body["contents"], [{"role": "user", "parts": [
            {"text": "Use a restrained palette."},
            {"text": "Paint a translucent jellyfish."},
        ]}])
        self.assertNotIn("systemInstruction", body)
        config = body["generationConfig"]
        self.assertEqual(config["responseModalities"], ["TEXT", "IMAGE"])
        self.assertEqual(config["imageConfig"], {
            "imageSize": "8K", "aspectRatio": "21:9", "background": "TRANSPARENT",
        })
        self.assertEqual(config["thinkingConfig"], {"thinkingLevel": "HIGH"})
        self.assertEqual(body["tools"], [{"googleSearch": {"searchTypes": {"webSearch": {}, "imageSearch": {}}}}])

    def test_multi_turn_resends_signed_image_and_preserves_png_color_and_parameters(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        image = Image.new("RGBA", (2, 1))
        pixels = [(17, 83, 201, 129), (231, 72, 19, 0)]
        image.putdata(pixels)
        source_png = png_bytes(image, icc_profile=profile)
        signature = b"opaque image signature"
        self.response_body = candidate_response(
            {"text": "Internal draft", "thought": True},
            {"text": "First draft"},
            {**inline_part(source_png), "thoughtSignature": b64encode(signature).decode("ascii")},
        )
        options = params(prompt="青い花を描いて", image_size="8K", nano_banana_background="TRANSPARENT")
        response_content = {}
        text, paths = self.service.generate(FAKE_API_KEY, options, response_content=response_content)

        self.assertEqual(text, "First draft")
        first_path, = paths
        with Image.open(first_path) as saved:
            self.assertEqual((saved.format, saved.mode, saved.size), ("PNG", "RGBA", (2, 1)))
            self.assertEqual(list(saved.getdata()), pixels)
            self.assertEqual(saved.info["icc_profile"], profile)
        saved_params, _ = read_png_parameters(first_path)
        self.assertEqual(saved_params, GenerationParams.from_dict(options.public_dict()))

        history = [
            {"role": "user", "text": options.prompt},
            {"role": "model", "text": text, "images": paths, "gemini_content": response_content},
        ]
        self.response_body = candidate_response({"text": "Revised draft"}, inline_part(self.png_data))
        text, _ = self.service.generate(FAKE_API_KEY, params(prompt="Make the leaves smaller."), history_messages=history)
        self.assertEqual(text, "Revised draft")

        self.assertEqual(len(self.requests), 2)
        first, previous, current = self.request_body()["contents"]
        self.assertEqual(first, {"role": "user", "parts": [{"text": options.prompt}]})
        self.assertEqual(current, {"role": "user", "parts": [{"text": "Make the leaves smaller."}]})
        self.assertEqual(previous["role"], "model")
        caption, signed_image = previous["parts"]
        self.assertEqual(caption, {"text": "First draft"})
        self.assert_inline_image(signed_image, source_png)
        self.assertEqual(urlsafe_b64decode(signed_image["thoughtSignature"]), signature)

    def test_mask_edit_places_base_and_mask_on_first_two_image_parts(self):
        mask = Image.new("L", (32, 24))
        mask.putpixel((17, 5), 255)
        mask_data = png_bytes(mask)
        reference_data = png_bytes(Image.new("RGB", (20, 22), "green"))
        for name, data in (("base.png", self.png_data), ("mask.png", mask_data), ("reference.png", reference_data)):
            Path(name).write_bytes(data)
        options = params(prompt="Replace the selected area.", aspect_ratio="1:1", nano_banana_task="MASK_EDIT")
        self.service.generate(
            FAKE_API_KEY, options,
            history_messages=[{"role": "user", "text": "Earlier unrelated prompt"}],
            user_images=["base.png", "mask.png", "reference.png"],
        )

        body = self.request_body()
        content, = body["contents"]
        self.assertEqual(content["role"], "user")
        instruction, base_part, mask_part, reference = content["parts"]
        self.assertEqual(instruction, {"text": options.prompt})
        self.assertEqual(base_part["imageMetadata"], {"referenceType": "BASE_IMAGE"})
        self.assertEqual(mask_part["imageMetadata"], {"referenceType": "MASK"})
        self.assertNotIn("imageMetadata", reference)
        self.assert_inline_image(base_part, self.png_data)
        self.assert_inline_image(mask_part, mask_data)
        self.assert_inline_image(reference, reference_data)
        self.assertEqual(body["generationConfig"]["imageConfig"], {"background": "AUTO"})

    def test_upscale_serializes_only_source_images_and_task_options(self):
        Path("first.png").write_bytes(self.png_data)
        second_data = png_bytes(Image.new("RGB", (24, 32), "red"))
        Path("second.png").write_bytes(second_data)
        options = params(
            prompt="Ignored for upscale", system_instruction="Also ignored", aspect_ratio="21:9",
            image_size="4K", nano_banana_task="UPSCALE", nano_banana_background="TRANSPARENT",
            nano_banana_thinking="HIGH", enable_search=True, nano_banana_search_images=True,
        )
        self.service.generate(FAKE_API_KEY, options, user_images=["first.png", "second.png"])

        body = self.request_body()
        content, = body["contents"]
        self.assertEqual(content["role"], "user")
        first, second = content["parts"]
        self.assert_inline_image(first, self.png_data)
        self.assert_inline_image(second, second_data)
        config = body["generationConfig"]
        self.assertEqual(config["imageConfig"], {"imageSize": "4K", "task": "UPSCALE"})
        self.assertNotIn("thinkingConfig", config)
        self.assertNotIn("tools", body)

    def test_upscale_uses_latest_model_raster_when_no_source_is_uploaded(self):
        Path("latest.png").write_bytes(self.png_data)
        history = [
            {"role": "model", "images": ["earlier.png"]},
            {"role": "model", "images": ["latest.svg", "latest.png"]},
            {"role": "user", "images": ["user.png"]},
        ]
        self.service.generate(
            FAKE_API_KEY, params(image_size="2K", nano_banana_task="UPSCALE"), history_messages=history,
        )
        content, = self.request_body()["contents"]
        source, = content["parts"]
        self.assert_inline_image(source, self.png_data)

    def test_invalid_upscale_inputs_fail_before_sending(self):
        Path("small.png").write_bytes(self.png_data)
        Path("narrow.png").write_bytes(png_bytes(Image.new("RGB", (15, 32))))
        cases = (
            ("4K", [], "需要上传图片"),
            ("1K", ["small.png"], "2K、4K 或 8K"),
            ("4K", ["narrow.png"], "超出允许尺寸"),
            ("8K", ["small.png"], "8K 超分辨率需要至少 2K"),
        )
        for size, sources, message in cases:
            with self.subTest(size=size, sources=sources), self.assertRaisesRegex(ValueError, message):
                self.service.generate(
                    FAKE_API_KEY, params(image_size=size, nano_banana_task="UPSCALE"), user_images=sources,
                )
        self.assertEqual(self.requests, [])

    def test_large_reference_is_uploaded_then_removed(self):
        from unittest.mock import Mock
        from nbp.nano_banana_3 import developer_files

        original = [types.Content(role="user", parts=[types.Part.from_bytes(
            data=b"0" * 15_000_000, mime_type="video/mp4",
        )])]
        client = Mock()
        client.files.upload.return_value = types.File(
            name="files/smoke", uri="https://generativelanguage.googleapis.com/v1beta/files/smoke", state="ACTIVE",
        )
        with developer_files(client, original) as prepared:
            self.assertIsNone(prepared[0].parts[0].inline_data)
            self.assertEqual(prepared[0].parts[0].file_data.mime_type, "video/mp4")
            client.files.delete.assert_not_called()
        self.assertTrue(original[0].parts[0].inline_data.data)
        client.files.delete.assert_called_once_with(name="files/smoke")

    def test_vertex_custom_dimensions_use_global_v1_and_native_png(self):
        from google.oauth2.credentials import Credentials

        http_client = httpx.Client(transport=httpx.MockTransport(self.handle_request), trust_env=False)
        self.addCleanup(http_client.close)
        client = genai.Client(
            vertexai=True, project="studio-test", location="global", credentials=Credentials(token="vertex-test-token"),
            http_options=types.HttpOptions(httpx_client=http_client),
        )
        self.addCleanup(client.close)
        with patch("nbp.generation.create_client", return_value=client):
            self.service.generate(FAKE_API_KEY, params(prompt="Landscape", image_size="1920×1080", aspect_ratio="16:9"))

        request, = self.requests
        self.assertEqual(request.url.host, "aiplatform.googleapis.com")
        self.assertEqual(request.url.path, f"/v1/projects/studio-test/locations/global/publishers/google/models/{MODEL}:generateContent")
        self.assertEqual(self.request_body()["generationConfig"]["imageConfig"], {
            "imageSize": "1920x1080", "background": "AUTO", "imageOutputOptions": {"mimeType": "image/png"},
        })

    def test_vertex_svg_requests_png_preview_and_keeps_vector(self):
        from google.oauth2.credentials import Credentials

        svg = b'<svg xmlns="http://www.w3.org/2000/svg"/>'
        self.response_body = candidate_response(inline_part(svg, "image/svg+xml"), inline_part(self.png_data))
        http_client = httpx.Client(transport=httpx.MockTransport(self.handle_request), trust_env=False)
        self.addCleanup(http_client.close)
        client = genai.Client(
            vertexai=True, project="studio-test", location="global", credentials=Credentials(token=FAKE_API_KEY),
            http_options=types.HttpOptions(httpx_client=http_client),
        )
        self.addCleanup(client.close)
        with patch("nbp.generation.create_client", return_value=client):
            _, paths = self.service.generate(FAKE_API_KEY, params(prompt="Poster", nano_banana_task="SVG_LAYERING"))
        image_config = self.request_body()["generationConfig"]["imageConfig"]
        self.assertEqual(image_config["task"], "SVG_LAYERING")
        self.assertEqual(image_config["imageOutputOptions"], {"mimeType": "image/png"})
        self.assertEqual(Path(paths[0]).read_bytes(), svg)
        with Image.open(paths[1]) as preview:
            self.assertEqual(preview.format, "PNG")

    def test_interactions_preserves_missing_and_non_png_response_mime(self):
        from nbp.nano_banana_3 import generate_lossless_interaction

        source = types.Content(role="user", parts=[types.Part.from_bytes(data=self.png_data, mime_type="image/png")])
        jpeg = io.BytesIO()
        Image.new("RGB", (16, 16)).save(jpeg, format="JPEG")
        blocks = [
            {"type": "image", "data": b64encode(self.png_data).decode("ascii")},
            {"type": "image", "data": b64encode(jpeg.getvalue()).decode("ascii"), "mime_type": "image/jpeg"},
        ]
        with patch("nbp.nano_banana_3.requests.post") as post, patch("nbp.nano_banana_3.event") as log:
            response = post.return_value.__enter__.return_value
            response.ok = True
            response.json.return_value = {"steps": [{"type": "model_output", "content": blocks}]}
            result = generate_lossless_interaction(FAKE_API_KEY, params(nano_banana_task="LAYERS").normalize(), source)
        self.assertEqual(post.call_args.kwargs["json"]["response_format"]["mime_type"], "image/png")
        self.assertEqual(log.call_args.kwargs["reported_mime_types"], [None, "image/jpeg"])
        first, second = result.candidates[0].content.parts
        self.assertIsNone(first.inline_data.mime_type)
        self.assertEqual(first.inline_data.data, self.png_data)
        self.assertEqual(second.inline_data.mime_type, "image/jpeg")
        self.assertEqual(second.inline_data.data, jpeg.getvalue())

    def test_developer_dense_map_requests_native_png_through_interactions(self):
        Path("source.png").write_bytes(self.png_data)
        with patch("nbp.nano_banana_3.requests.post") as post:
            response = post.return_value.__enter__.return_value
            response.ok = True
            response.json.return_value = {"steps": [{"type": "model_output", "content": [{
                "type": "image", "mime_type": "image/png", "data": b64encode(self.png_data).decode("ascii"),
            }]}]}
            _, paths = self.service.generate(
                FAKE_API_KEY, params(nano_banana_task="DENSE_SEGMENT", image_size="2K"), user_images=["source.png"],
            )
        (url,), request = post.call_args
        self.assertTrue(url.endswith("/v1beta/interactions"))
        self.assertEqual(request["headers"]["Api-Revision"], "2026-05-20")
        self.assertEqual(request["json"]["response_format"], {
            "type": "image", "mime_type": "image/png", "image_size": "2K", "background": "opaque",
        })
        self.assertFalse(request["json"]["store"])
        self.assertEqual(read_png_parameters(paths[0])[0].nano_banana_task, "DENSE_SEGMENT")
        self.assertEqual(self.requests, [])

    def test_svg_layering_saves_svg_and_png_in_response_order(self):
        svg = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2 2"><path d="M0 0h2v2z"/></svg>'
        self.response_body = candidate_response(inline_part(svg, "image/svg+xml"), inline_part(self.png_data))
        response_content = {}
        options = params(prompt="Return layered artwork", nano_banana_task="SVG_LAYERING")
        text, paths = self.service.generate(FAKE_API_KEY, options, response_content=response_content)

        config = self.request_body()["generationConfig"]["imageConfig"]
        self.assertEqual(config["task"], "SVG_LAYERING")
        self.assertNotIn("aspectRatio", config)
        self.assertNotIn("imageOutputOptions", config)
        self.assertEqual(text, "Image generated.")
        svg_path, png_path = map(Path, paths)
        self.assertEqual((svg_path.suffix, png_path.suffix), (".svg", ".png"))
        self.assertEqual(svg_path.read_bytes(), svg)
        with Image.open(png_path) as image:
            self.assertEqual((image.format, image.getpixel((0, 0))), ("PNG", (17, 83, 201, 129)))
        saved_params, _ = read_png_parameters(png_path)
        self.assertEqual(saved_params.nano_banana_task, "SVG_LAYERING")
        raster, = response_content["parts"]
        self.assertEqual(raster["inline_data"]["data"], self.png_data)

    def test_console_reports_request_and_response_without_media_or_secrets(self):
        from contextlib import redirect_stdout

        self.response_body['usageMetadata'] = {'totalTokenCount': 2345}
        self.response_body['candidates'][0]['content']['parts'][0]['thoughtSignature'] = b64encode(b'sensitive signature').decode()
        with redirect_stdout(io.StringIO()) as output:
            self.service.generate(FAKE_API_KEY, params(prompt='test ' + FAKE_API_KEY, image_size='8K'))
        text = output.getvalue()
        for expected in ('[SEND]', '[RECV]', '[SAVED]', '8K', '2345', 'elapsed_s', 'STOP'):
            self.assertIn(expected, text)
        for secret in (FAKE_API_KEY, 'sensitive signature', b64encode(self.png_data).decode()):
            self.assertNotIn(secret, text)

    def test_tls_handshake_eof_retries_once(self):
        self.transport_failures.append((
            httpx.ConnectError("EOF occurred in violation of protocol (_ssl.c:997)"), ssl.SSLEOFError(),
        ))
        with patch("nbp.generation.time.sleep") as backoff:
            _, paths = self.service.generate(FAKE_API_KEY, params(prompt="A yellow leaf"))
        backoff.assert_called_once_with(0.5)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.request_body(0), self.request_body(1))
        self.assertTrue(Path(paths[0]).is_file())

    def test_tls_read_eof_preserves_chat_inputs_and_server_history(self):
        from nbp.ui import gr_chat_send

        Path("reference.png").write_bytes(self.png_data)
        previous = [{"role": "user", "text": "Previous successful turn", "images": []}]
        self.transport_failures.append((
            httpx.ReadError("EOF occurred in violation of protocol (_ssl.c:997)"), ssl.SSLEOFError(),
        ))
        with patch("nbp.ui.log_turn_to_md", return_value="test-export"):
            history, raw, prompt, _, files, _, _ = gr_chat_send(
                "A new prompt", ["reference.png"], [], previous.copy(), FAKE_API_KEY, MODEL,
                "auto", "1K", 0.9, 0.95, 40, 8192, "", False, True, "", self.service,
            )
        self.assertIn("手动重试", history[-1]["content"])
        self.assertEqual(prompt, "A new prompt")
        self.assertEqual(files, ["reference.png"])
        self.assertEqual(raw, previous)
        self.assertEqual(len(self.requests), 1)

    def test_tls_certificate_error_is_not_retried(self):
        self.transport_failures.append((
            httpx.ConnectError("certificate verify failed"), ssl.SSLCertVerificationError(),
        ))
        with self.assertRaisesRegex(RuntimeError, "证书验证失败"):
            self.service.generate(FAKE_API_KEY, params(prompt="A yellow leaf"))
        self.assertEqual(len(self.requests), 1)

    def test_sdk_api_error_is_reported_without_creating_output(self):
        self.status_code = 400
        self.response_body = {"error": {
            "code": 400, "status": "INVALID_ARGUMENT", "message": "Invalid image configuration",
        }}
        with self.assertRaisesRegex(RuntimeError, "Invalid image configuration") as raised:
            self.service.generate(FAKE_API_KEY, params(prompt="Paint a flower."))
        self.assertIsInstance(raised.exception.__cause__, errors.ClientError)
        self.assertEqual(len(self.requests), 1)
        self.assertFalse(Path("outputs").exists())


if __name__ == "__main__":
    unittest.main()
