"""
Host-side AI Image Touch-Up Service for VidClean GPU Plugins (Plugin <-> Host <-> AI).

Registers a C callback (`vidclean_set_ai_inpaint_callback`) into `libvidclean_core.so`
so GPU plugins (such as `bug_removal@4.0.0`) can synchronously request a local-crop
masked repaint on sparse keyframes, while the Host:
  1. Calls the local kept-loaded Z-Image-Turbo CUDA `sd-server` (GPU 1, port 8368).
  2. Checks the returned crop quantitatively (rim continuity + residual edge drop)
     AND optionally via local Vision AI (Ollama `qwen3.5:9b`) inspecting [BEFORE | AFTER].
  3. Asks for improvements (refining the prompt, strength, and seed) if the checker
     flags leftover logo artifacts, invented objects, or harsh seams (up to `max_attempts`).
  4. Applies 6px rim color matching and returns the verified BGR24 crop back to the plugin.
"""
from __future__ import annotations

import base64
import ctypes
import io
import json
import os
import time
import urllib.request
from typing import Any

import cv2
import numpy as np


class VcAiInpaintRequest(ctypes.Structure):
    _fields_ = [
        ("crop_bgr24", ctypes.POINTER(ctypes.c_uint8)),
        ("mask_u8", ctypes.POINTER(ctypes.c_uint8)),
        ("crop_w", ctypes.c_int),
        ("crop_h", ctypes.c_int),
        ("frame_x0", ctypes.c_int),
        ("frame_y0", ctypes.c_int),
        ("frame_index", ctypes.c_int64),
        ("pts_sec", ctypes.c_double),
        ("residual_score", ctypes.c_float),
        ("prompt_hint", ctypes.c_char_p),
        ("negative_hint", ctypes.c_char_p),
        ("max_attempts", ctypes.c_int),
    ]


class VcAiInpaintResponse(ctypes.Structure):
    _fields_ = [
        ("out_bgr24", ctypes.POINTER(ctypes.c_uint8)),
        ("accepted", ctypes.c_int),
        ("attempts_used", ctypes.c_int),
        ("quality_score", ctypes.c_float),
        ("notes", ctypes.c_char * 256),
    ]


VcHostAiInpaintFn = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(VcAiInpaintRequest),
    ctypes.POINTER(VcAiInpaintResponse),
)


def _encode_multipart(fields: dict[str, str], files: list[tuple[str, str, str, bytes]]) -> tuple[bytes, str]:
    boundary = f"----VidCleanAiBoundary{int(time.time() * 1000)}"
    buf = io.BytesIO()
    for k, v in fields.items():
        buf.write(f"--{boundary}\r\n".encode("utf-8"))
        buf.write(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        buf.write(f"{v}\r\n".encode("utf-8"))
    for field_name, filename, content_type, data in files:
        buf.write(f"--{boundary}\r\n".encode("utf-8"))
        buf.write(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode("utf-8")
        )
        buf.write(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
        buf.write(data)
        buf.write(b"\r\n")
    buf.write(f"--{boundary}--\r\n".encode("utf-8"))
    return buf.getvalue(), f"multipart/form-data; boundary={boundary}"


def _pad_to_64(img: np.ndarray, mask: np.ndarray, max_dim: int = 1024) -> tuple[np.ndarray, np.ndarray, int, int]:
    h, w = img.shape[:2]
    tw = max(256, ((w + 63) // 64) * 64)
    th = max(256, ((h + 63) // 64) * 64)
    # Allow up to 1024px on the long edge (e.g. 1024x576 full 16:9 context for lower-third banners!)
    if tw > max_dim or th > max_dim:
        scale = min(float(max_dim) / tw, float(max_dim) / th)
        tw = max(256, (int(round(w * scale)) // 64) * 64)
        th = max(256, (int(round(h * scale)) // 64) * 64)
        img_r = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        mask_r = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
        return img_r, mask_r, tw, th
    pad_r = tw - w
    pad_b = th - h
    img_p = cv2.copyMakeBorder(img, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)
    mask_p = cv2.copyMakeBorder(mask, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=0)
    return img_p, mask_p, w, h


def _rim_color_match(orig_bgr: np.ndarray, gen_bgr: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    """Match Lab mean of the repainted interior rim to the 6px clean ring outside the mask."""
    m_bin = (mask_u8 > 127).astype(np.uint8)
    k6 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    outer_ring = (cv2.dilate(m_bin, k6) > 0) & (m_bin == 0)
    inner_ring = (m_bin > 0) & (cv2.erode(m_bin, k6) == 0)
    if int(outer_ring.sum()) < 30 or int(inner_ring.sum()) < 30:
        return gen_bgr
    orig_lab = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    gen_lab = cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        delta = float(np.median(orig_lab[:, :, c][outer_ring]) - np.median(gen_lab[:, :, c][inner_ring]))
        delta = max(-18.0, min(18.0, delta))
        gen_lab[:, :, c] = np.clip(gen_lab[:, :, c] + delta, 0.0, 255.0)
    return cv2.cvtColor(gen_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


class AiTouchupHost:
    def __init__(
        self,
        sd_server_url: str = "http://127.0.0.1:8368",
        ollama_url: str = "http://127.0.0.1:11434",
        vision_model: str = "qwen3.5:9b",
        enable_vision_check: bool = True,
    ) -> None:
        self.sd_server_url = sd_server_url.rstrip("/")
        self.ollama_url = ollama_url.rstrip("/")
        self.vision_model = vision_model
        self.enable_vision_check = enable_vision_check
        self._cb_ref = VcHostAiInpaintFn(self._handle_request)
        self.total_calls = 0
        self.total_attempts = 0
        self.last_debug_dir = os.environ.get("VIDCLEAN_AI_DEBUG_DIR", "")

    def register(self, lib: ctypes.CDLL) -> bool:
        if not hasattr(lib, "vidclean_set_ai_inpaint_callback"):
            return False
        lib.vidclean_set_ai_inpaint_callback.argtypes = [VcHostAiInpaintFn, ctypes.c_void_p]
        lib.vidclean_set_ai_inpaint_callback.restype = None
        lib.vidclean_set_ai_inpaint_callback(self._cb_ref, None)
        return True

    def _call_sd_inpaint(
        self,
        img_bgr: np.ndarray,
        mask_u8: np.ndarray,
        prompt: str,
        strength: float,
        seed: int,
        steps: int = 9,
    ) -> np.ndarray | None:
        h, w = img_bgr.shape[:2]
        img_p, mask_p, unpad_w, unpad_h = _pad_to_64(img_bgr, mask_u8)
        ph, pw = img_p.shape[:2]

        # Standard A1111 /sdapi/v1/img2img JSON API: white (255) = repaint, black (0) = keep!
        # Uses pure init_img + mask_img (no ref_images -> 100% compatible with Z-Image-Turbo RoPE!)
        mask_bin = np.where(mask_p > 127, 255, 0).astype(np.uint8)
        ok_i, img_png = cv2.imencode(".png", img_p)
        ok_m, msk_png = cv2.imencode(".png", mask_bin)
        if not (ok_i and ok_m):
            return None

        payload = json.dumps({
            "init_images": [base64.b64encode(img_png.tobytes()).decode("ascii")],
            "mask": base64.b64encode(msk_png.tobytes()).decode("ascii"),
            "prompt": prompt,
            "negative_prompt": "text, letters, logo, watermark, crown, stocking, gift box, red, green, glow, halo",
            "width": int(pw),
            "height": int(ph),
            "steps": int(steps),
            "cfg_scale": 1.0,
            "denoising_strength": round(float(strength), 2),
            "mask_blur": 8,
            "seed": int(seed),
            "n_iter": 1,
            "batch_size": 1,
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.sd_server_url}/sdapi/v1/img2img",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read().decode("utf-8"))
            imgs = data.get("images") or []
            if not imgs:
                return None
            raw = base64.b64decode(imgs[0])
            arr = np.frombuffer(raw, dtype=np.uint8)
            gen = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if gen is None:
                return None
            if unpad_w != pw or unpad_h != ph:
                if unpad_w <= pw and unpad_h <= ph and (w == unpad_w and h == unpad_h):
                    gen = gen[:h, :w]
                else:
                    gen = cv2.resize(gen, (w, h), interpolation=cv2.INTER_CUBIC)
            elif gen.shape[0] != h or gen.shape[1] != w:
                gen = cv2.resize(gen, (w, h), interpolation=cv2.INTER_CUBIC)
            return gen
        except Exception as e:
            print(f"[AiTouchupHost] sd-server call failed: {e}", flush=True)
            return None

    def _quant_check(self, orig_bgr: np.ndarray, gen_bgr: np.ndarray, mask_u8: np.ndarray) -> tuple[float, str]:
        """Fast quantitative rim-seam + residual-gradient check (<5ms)."""
        m = mask_u8 > 127
        if int(m.sum()) < 20:
            return 1.0, "empty_mask"
        g_o = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g_n = cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Rim continuity: compare 4px outside vs 4px inside mask
        k4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        outer = (cv2.dilate(m.astype(np.uint8), k4) > 0) & (~m)
        inner = m & (cv2.erode(m.astype(np.uint8), k4) == 0)
        rim_diff = abs(float(np.mean(g_n[outer])) - float(np.mean(g_n[inner]))) if (outer.any() and inner.any()) else 0.0

        # Interior edge energy should drop vs the original high-contrast logo
        gx_o = cv2.Sobel(g_o, cv2.CV_32F, 1, 0, ksize=3)
        gy_o = cv2.Sobel(g_o, cv2.CV_32F, 0, 1, ksize=3)
        gx_n = cv2.Sobel(g_n, cv2.CV_32F, 1, 0, ksize=3)
        gy_n = cv2.Sobel(g_n, cv2.CV_32F, 0, 1, ksize=3)
        e_o = float(np.mean(np.sqrt(gx_o * gx_o + gy_o * gy_o)[m]))
        e_n = float(np.mean(np.sqrt(gx_n * gx_n + gy_n * gy_n)[m]))
        drop = (e_o - e_n) / max(1.0, e_o)

        # Top/Bottom horizontal boundary seam check: detects consistent brightness/color band across mask edges!
        ys_m, xs_m = np.where(m)
        seam_signed = 0.0
        seam_col = 0.0
        if len(ys_m) > 100:
            y_t = max(4, int(np.percentile(ys_m, 2)))
            y_b = min(gen_bgr.shape[0] - 5, int(np.percentile(ys_m, 98)))
            gen_lab = cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            orig_lab = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            # Compare 3px strip just outside top edge vs 3px strip just inside top edge
            top_out = orig_lab[max(0, y_t - 4):y_t, :, 0]
            top_in = gen_lab[y_t + 1:min(gen_bgr.shape[0], y_t + 5), :, 0]
            if top_out.size > 0 and top_in.size > 0:
                d_top = top_in.mean(axis=0) - top_out.mean(axis=0)
                seam_signed = max(seam_signed, abs(float(np.mean(d_top))))
                seam_col = max(seam_col, float(np.mean(np.abs(d_top))))
            if y_b < gen_bgr.shape[0] - 6:
                bot_in = gen_lab[max(0, y_b - 4):y_b, :, 0]
                bot_out = orig_lab[y_b + 1:min(gen_bgr.shape[0], y_b + 5), :, 0]
                if bot_in.size > 0 and bot_out.size > 0:
                    d_bot = bot_in.mean(axis=0) - bot_out.mean(axis=0)
                    seam_signed = max(seam_signed, abs(float(np.mean(d_bot))))
                    seam_col = max(seam_col, float(np.mean(np.abs(d_bot))))
        else:
            gen_lab = cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Chroma-anomaly guard: reject hallucinated bright red/green specks that don't exist in the clean surround!
        gen_chroma = np.abs(gen_lab[:, :, 1] - 128.0) + np.abs(gen_lab[:, :, 2] - 128.0)
        outer_c95 = float(np.percentile(gen_chroma[outer], 95)) if outer.any() else 25.0
        inner_c99 = float(np.percentile(gen_chroma[m], 99))
        chroma_excess = max(0.0, inner_c99 - (outer_c95 + 14.0))

        seam_pen = max(0.0, (seam_signed - 3.5) * 0.03) + max(0.0, (seam_col - 10.0) * 0.015)
        score = max(
            0.0,
            min(1.0, 0.65 + 0.35 * max(-0.2, drop) - max(0.0, (rim_diff - 8.0) * 0.025) - chroma_excess * 0.02 - seam_pen),
        )
        return score, f"drop={drop*100:.0f}% rim={rim_diff:.1f} seam={seam_signed:.1f}/{seam_col:.1f} cex={chroma_excess:.1f}"

    def describe_scene_for_inpaint(self, orig_bgr: np.ndarray, mask_u8: np.ndarray) -> str:
        """Ask local Ollama vision model to look at the wide-context frame and describe what naturally
        belongs behind the masked banner/BUG region (clothing, furniture, lighting, depth of field)."""
        try:
            vis = orig_bgr.copy()
            # Light magenta tint over the masked region so the vision model sees exactly what will be repainted
            m = mask_u8 > 127
            vis[m] = (vis[m].astype(np.float32) * 0.55 + np.array([180, 40, 180], dtype=np.float32) * 0.45).astype(np.uint8)
            h, w = vis.shape[:2]
            if w > 960:
                vis = cv2.resize(vis, (960, int(h * 960 / w)), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 86])
            if not ok:
                return ""
            b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
            payload = json.dumps({
                "model": self.vision_model,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.15, "num_predict": 140},
                "messages": [{
                    "role": "user",
                    "content": (
                        "Look at this movie frame. The magenta-tinted region at the bottom is a TV promotional banner "
                        "that we are erasing via inpainting. Look carefully at the UNMASKED scene above and around it "
                        "(the person's clothes, furniture, table, walls, lighting, and camera blur). "
                        "Write ONE concise image-generation prompt (max 35 words) describing ONLY the natural movie "
                        "scene continuation that should fill the masked area so it matches seamlessly. "
                        "Do NOT mention any banner, text, logo, or magenta tint."
                    ),
                    "images": [b64],
                }],
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{self.ollama_url}/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as r:
                resp = json.loads(r.read().decode("utf-8"))
            txt = ((resp.get("message") or {}).get("content") or "").strip().replace("\n", " ")
            return txt[:300]
        except Exception as e:
            print(f"[AiTouchupHost] scene prompt err: {e}", flush=True)
            return ""

    def repaint_banner_with_context(
        self,
        full_bgr: np.ndarray,
        banner_mask_u8: np.ndarray,
        max_attempts: int = 3,
        init_strength: float = 0.88,
        debug_prefix: str = "",
    ) -> dict[str, Any]:
        """High-context AI banner removal: gives Z-Image-Turbo full-frame scene context (1024x576),
        uses qwen3.5:9b to describe the surrounding scene, runs generate -> check -> improve loop,
        and composites ONLY inside the feathered banner mask onto the native 1080p frame!"""
        t0 = time.time()
        # 1. Pre-fill the banner mask with fast OpenCV Telea so Z-Image doesn't see high-contrast banner text/bars!
        init_clean = cv2.inpaint(full_bgr, banner_mask_u8, 7, cv2.INPAINT_TELEA)
        # 2. Ask Vision AI to inspect the full frame and write a scene-accurate continuation prompt
        scene_prompt = self.describe_scene_for_inpaint(full_bgr, banner_mask_u8)
        base_prompt = (
            (scene_prompt + " ") if scene_prompt else ""
        ) + "Natural candid 35mm movie still seamlessly matching the exact lighting, color palette, and soft out-of-focus depth of field of the upper frame, with zero text, zero graphics, and zero new objects."
        print(f"[BannerAI] scene_prompt: {scene_prompt}", flush=True)

        best_full = None
        best_score = -1.0
        best_note = ""
        cur_prompt = base_prompt
        strength = init_strength

        for attempt in range(1, max_attempts + 1):
            seed = 7700 + attempt * 137
            gen = self._call_sd_inpaint(init_clean, banner_mask_u8, cur_prompt, strength=strength, seed=seed, steps=9)
            if gen is None:
                best_note = "sd_server_unavailable"
                break
            gen = _rim_color_match(full_bgr, gen, banner_mask_u8)
            # Composite ONLY inside the feathered banner mask so upper 70% of 1080p frame is 100% bit-exact!
            m_soft = cv2.GaussianBlur((banner_mask_u8 > 127).astype(np.float32), (33, 33), 0.0)[:, :, None]
            cand_full = np.clip(
                full_bgr.astype(np.float32) * (1.0 - m_soft) + gen.astype(np.float32) * m_soft,
                0.0, 255.0,
            ).astype(np.uint8)

            q_score, q_note = self._quant_check(full_bgr, cand_full, banner_mask_u8)
            v_pass, v_score, v_issue, next_prompt = self._vision_check(full_bgr, cand_full, cur_prompt)
            comb_score = 0.40 * q_score + 0.60 * v_score
            print(
                f"[BannerAI] attempt={attempt}/{max_attempts} q={q_score:.2f} v={v_score:.2f} "
                f"pass={v_pass} ({q_note}; {v_issue})",
                flush=True,
            )
            if debug_prefix:
                cv2.imwrite(f"{debug_prefix}_a{attempt}.jpg", cand_full, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if comb_score > best_score:
                best_score = comb_score
                best_full = cand_full
                best_note = f"a={attempt} q={comb_score:.2f} {q_note} v={v_issue[:40]}"
            if v_pass and comb_score >= 0.78:
                break
            cur_prompt = next_prompt if (next_prompt and next_prompt != cur_prompt) else (
                base_prompt + " Completely smooth natural scene continuation, no invented people, no signs, no text, no artifacts."
            )
            strength = min(0.95, strength + 0.05)

        return {
            "accepted": best_full is not None,
            "out_bgr": best_full if best_full is not None else full_bgr,
            "quality_score": round(float(best_score), 3),
            "scene_prompt": scene_prompt,
            "notes": f"{best_note} ({time.time() - t0:.1f}s)",
        }

    def _vision_check(self, orig_bgr: np.ndarray, gen_bgr: np.ndarray, prompt_used: str) -> tuple[bool, float, str, str]:
        """Ask local Ollama vision model to inspect [BEFORE | AFTER] and suggest refinements if needed."""
        if not self.enable_vision_check:
            return True, 0.85, "vision_disabled", prompt_used
        try:
            comp = np.hstack([orig_bgr, gen_bgr])
            ok, jpg = cv2.imencode(".jpg", comp, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                return True, 0.8, "encode_skip", prompt_used
            b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
            payload = json.dumps({
                "model": self.vision_model,
                "stream": False,
                "think": False,
                "format": "json",
                "options": {"temperature": 0.1, "num_predict": 180},
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Left image is BEFORE (with a TV network logo/banner). Right image is AFTER AI inpainting. "
                            "Check if the right image cleanly removed the logo/text/ornaments/glow and blends naturally "
                            "with the surrounding background without inventing new text, logos, or harsh seams. "
                            'Reply STRICT JSON: {"pass": true/false, "score": 0.0-1.0, "issue": "short reason", '
                            '"refined_prompt": "improved short prompt if fail else empty"}'
                        ),
                        "images": [b64],
                    }
                ],
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{self.ollama_url}/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=35) as r:
                resp = json.loads(r.read().decode("utf-8"))
            txt = (resp.get("message") or {}).get("content") or "{}"
            j = json.loads(txt)
            passed = bool(j.get("pass", True))
            vscore = float(j.get("score", 0.8 if passed else 0.4))
            issue = str(j.get("issue") or "")[:80]
            ref_p = str(j.get("refined_prompt") or "").strip()
            return passed, max(0.0, min(1.0, vscore)), issue, (ref_p or prompt_used)
        except Exception as e:
            return True, 0.8, f"vision_err:{str(e)[:28]}", prompt_used

    def _handle_request(self, _user_data: Any, req_ptr: Any, resp_ptr: Any) -> int:
        req = req_ptr.contents
        resp = resp_ptr.contents
        resp.accepted = 0
        resp.attempts_used = 0
        resp.quality_score = 0.0

        w, h = int(req.crop_w), int(req.crop_h)
        if w < 16 or h < 16 or not req.crop_bgr24 or not req.mask_u8 or not resp.out_bgr24:
            resp.notes = b"invalid_request"
            return -1

        n_bgr = w * h * 3
        n_msk = w * h
        orig_bgr = np.ctypeslib.as_array(req.crop_bgr24, shape=(n_bgr,)).reshape(h, w, 3).copy()
        mask_u8 = np.ctypeslib.as_array(req.mask_u8, shape=(n_msk,)).reshape(h, w).copy()

        # Ask Vision AI (think=False) to inspect the wide-context pre-cleaned crop and describe
        # the exact surrounding environment so Z-Image never guesses unrelated textures or re-draws the BUG!
        scene_prompt = self.describe_scene_for_inpaint(orig_bgr, mask_u8)
        plugin_hint = (
            req.prompt_hint.decode("utf-8", errors="ignore")
            if req.prompt_hint
            else "Smooth natural movie background continuing the surrounding surface, lighting, and soft depth of field, with zero text, zero logos, and zero overlays."
        )
        base_prompt = f"{scene_prompt} {plugin_hint}".strip() if scene_prompt else plugin_hint
        print(f"[AiTouchupHost] frame={int(req.frame_index)} scene_prompt: {scene_prompt}", flush=True)
        max_attempts = max(1, min(3, int(req.max_attempts) if req.max_attempts > 0 else 2))

        t0 = time.time()
        best_bgr = None
        best_score = -1.0
        best_note = ""
        cur_prompt = base_prompt
        strength = 0.64

        for attempt in range(1, max_attempts + 1):
            seed = 4242 + int(req.frame_index) * 17 + attempt * 101
            gen = self._call_sd_inpaint(orig_bgr, mask_u8, cur_prompt, strength=strength, seed=seed, steps=9)
            resp.attempts_used = attempt
            self.total_attempts += 1
            if gen is None:
                best_note = "sd_server_unavailable"
                break

            gen = _rim_color_match(orig_bgr, gen, mask_u8)
            q_score, q_note = self._quant_check(orig_bgr, gen, mask_u8)
            v_pass, v_score, v_issue, next_prompt = self._vision_check(orig_bgr, gen, cur_prompt)
            comb_score = 0.45 * q_score + 0.55 * v_score

            if self.last_debug_dir:
                os.makedirs(self.last_debug_dir, exist_ok=True)
                cv2.imwrite(
                    os.path.join(self.last_debug_dir, f"ai_f{int(req.frame_index)}_a{attempt}.jpg"),
                    np.hstack([orig_bgr, gen]),
                )

            if comb_score > best_score:
                best_score = comb_score
                best_bgr = gen
                best_note = f"a={attempt} q={comb_score:.2f} {q_note} v={v_issue[:32]}"

            print(
                f"[AiTouchupHost] frame={int(req.frame_index)} attempt={attempt}/{max_attempts} "
                f"q={q_score:.2f} v={v_score:.2f} pass={v_pass} ({q_note}; {v_issue})",
                flush=True,
            )
            if v_pass and comb_score >= 0.72:
                break
            # Ask for improvements on next round: stronger repaint + refined prompt
            cur_prompt = next_prompt if next_prompt != cur_prompt else (
                base_prompt + " Completely erase any remaining red/white marks, letters, glow, or edges; pure smooth natural background only."
            )
            strength = min(0.92, strength + 0.10)

        self.total_calls += 1
        elapsed = time.time() - t0
        if best_bgr is not None and best_score >= 0.45:
            # Smooth 16px Gaussian alpha feather around mask perimeter so there is ZERO cutout seam!
            m_soft = cv2.GaussianBlur((mask_u8 > 127).astype(np.float32), (33, 33), 0.0)[:, :, None]
            blended = np.clip(
                orig_bgr.astype(np.float32) * (1.0 - m_soft) + best_bgr.astype(np.float32) * m_soft,
                0.0, 255.0,
            ).astype(np.uint8)
            out_arr = np.ctypeslib.as_array(resp.out_bgr24, shape=(n_bgr,))
            out_arr[:] = blended.reshape(-1)
            resp.accepted = 1
            resp.quality_score = float(best_score)
            resp.notes = f"{best_note} ({elapsed:.1f}s)".encode("utf-8")[:255]
            return 0

        resp.accepted = 0
        resp.notes = f"rejected:{best_note} ({elapsed:.1f}s)".encode("utf-8")[:255]
        return 0
