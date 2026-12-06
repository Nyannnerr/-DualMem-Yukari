"""
mem0_memory.py — Long-Term Semantic Memory Layer cho Yukari Bot (Mem0ai OSS 2.2.1 + MongoDB Atlas)
Phiên bản 2.2:
- Mặc định sử dụng System Extractor Prompt của Mem0ai 2.2.1 (MEM0_USE_CUSTOM_PROMPT=false).
- Hỗ trợ bật/tắt Custom Prompt qua biến môi trường MEM0_USE_CUSTOM_PROMPT (và tùy biến qua MEM0_CUSTOM_EXTRACT_PROMPT).
- Tự động dùng đúng trường `custom_instructions` của Mem0ai 2.2.1 (có fallback về `custom_fact_extraction_prompt` nếu chạy bản cũ).
- Giữ nguyên kiến trúc ổn định cao: 1 AsyncMemory duy nhất, Proxy xoay Key & Model thread-safe, tách Read/Write Semaphore.

Lưu ý: KHÔNG đặt tên file này là `mem0.py` để tránh trùng tên package `mem0` của `mem0ai`.
"""

import os
import re
import time
import asyncio
import inspect
import logging
import threading
from pathlib import Path
from typing import Any, Optional

# Tắt telemetry mặc định trước khi import mem0 để nhẹ và nhanh hơn trên Replit
os.environ.setdefault("MEM0_TELEMETRY", "False")

try:
    from mem0 import AsyncMemory
    _MEM0_AVAILABLE = True
except Exception as _imp_err:
    AsyncMemory = None  # type: ignore
    _MEM0_AVAILABLE = False
    _MEM0_IMPORT_ERROR = _imp_err
else:
    _MEM0_IMPORT_ERROR = None

try:
    from mem0.configs.base import MemoryConfig
except Exception:
    MemoryConfig = None  # type: ignore

try:
    from mem0.utils.factory import LlmFactory, EmbedderFactory
    _FACTORIES_AVAILABLE = True
except Exception:
    LlmFactory = None  # type: ignore
    EmbedderFactory = None  # type: ignore
    _FACTORIES_AVAILABLE = False

try:
    from mem0.llms.base import LLMBase
except Exception:
    LLMBase = object  # type: ignore

try:
    from mem0.embeddings.base import EmbeddingBase
except Exception:
    EmbeddingBase = object  # type: ignore

log = logging.getLogger("yukari.mem0")


# ==============================================================================
# TIỆN ÍCH ĐỌC BIẾN MÔI TRƯỜNG
# ==============================================================================
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_str(name: str, default: str) -> str:
    val = os.getenv(name)
    return val.strip() if val else default


def _parse_str_list(*env_names: str, fallback: Optional[list[str]] = None) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()
    for name in env_names:
        raw = os.getenv(name)
        if not raw:
            continue
        for part in re.split(r"[,;\s]+", raw.strip()):
            val = part.strip()
            if val and val not in seen:
                seen.add(val)
                items.append(val)
    if not items and fallback:
        return list(fallback)
    return items


# ==============================================================================
# CẤU HÌNH MEM0 OSS (MONGODB ATLAS + KEY ROTATION + MODEL FALLBACK)
# ==============================================================================
MEM0_ENABLED = _env_bool("MEM0_ENABLED", True)
MEM0_DATA_DIR = _env_str("MEM0_DATA_DIR", "./mem0_data")
MEM0_COLLECTION_NAME = _env_str("MEM0_COLLECTION_NAME", "yukari_long_term")

# Bật/tắt Custom Extract Prompt (False = dùng System Extractor Prompt mặc định của Mem0ai 2.2.1)
MEM0_USE_CUSTOM_PROMPT = _env_bool("MEM0_USE_CUSTOM_PROMPT", False)
MEM0_CUSTOM_EXTRACT_PROMPT = (os.getenv("MEM0_CUSTOM_EXTRACT_PROMPT") or "").replace("\\n", "\n").strip()

# Danh sách API Key xoay vòng (ưu tiên MEM0_GEMINI_API_KEYS -> MEM0_GEMINI_API_KEY -> JUDGE -> MAIN)
MEM0_GEMINI_API_KEYS: list[str] = _parse_str_list(
    "MEM0_GEMINI_API_KEYS",
    "MEM0_GEMINI_API_KEY",
    "GEMINI_JUDGE_API_KEY",
    "GEMINI_API_KEY",
)

# Danh sách LLM Model dự phòng khi gặp 503 {high demand} / 404 / Timeout
_DEFAULT_MEM0_LLM_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
MEM0_LLM_MODELS: list[str] = _parse_str_list(
    "MEM0_LLM_MODELS",
    "MEM0_LLM_MODEL",
    fallback=_DEFAULT_MEM0_LLM_MODELS,
)
MEM0_LLM_TEMPERATURE = _env_float("MEM0_LLM_TEMPERATURE", 0.1)
MEM0_MAX_TOKENS = max(512, _env_int("MEM0_MAX_TOKENS", 4096))

# Embedding model PHẢI cố định để đồng bộ không gian vector trên MongoDB Atlas
MEM0_EMBEDDING_MODEL = _env_str("MEM0_EMBEDDING_MODEL", "gemini-embedding-001")
MEM0_EMBEDDING_DIMS = _env_int("MEM0_EMBEDDING_DIMS", 3072)

# Cấu hình MongoDB Atlas
MEM0_VECTOR_PROVIDER = _env_str("MEM0_VECTOR_PROVIDER", "mongodb").lower()
MEM0_MONGO_URI = _env_str("MONGO_URI", "")
MEM0_MONGO_DB = _env_str("MEM0_MONGO_DB", _env_str("MONGO_DB_NAME", "yukari_db"))

# Tham số vận hành, concurrency tách đọc/ghi & cooldown
MEM0_TOP_K = _env_int("MEM0_TOP_K", 5)
MEM0_MIN_SCORE = _env_float("MEM0_MIN_SCORE", 0.70)
MEM0_MIN_CHARS = _env_int("MEM0_MIN_CHARS", 8)
MEM0_SEARCH_TIMEOUT = _env_float("MEM0_SEARCH_TIMEOUT", 12.0)
MEM0_ADD_TIMEOUT = _env_float("MEM0_ADD_TIMEOUT", 25.0)

MEM0_MAX_CONCURRENT = max(1, _env_int("MEM0_MAX_CONCURRENT", 2))            # Ghi nền (add / delete_all)
MEM0_MAX_READ_CONCURRENT = max(1, _env_int("MEM0_MAX_READ_CONCURRENT", 4))  # Đọc (recall / get_all)
MEM0_MAX_PENDING_WRITES = max(MEM0_MAX_CONCURRENT, _env_int("MEM0_MAX_PENDING_WRITES", 8))

MEM0_KEY_QUOTA_COOLDOWN_SEC = _env_float("MEM0_KEY_QUOTA_COOLDOWN_SEC", 180.0)
MEM0_KEY_AUTH_COOLDOWN_SEC = _env_float("MEM0_KEY_AUTH_COOLDOWN_SEC", 3600.0)
MEM0_MODEL_BUSY_COOLDOWN_SEC = _env_float("MEM0_MODEL_BUSY_COOLDOWN_SEC", 90.0)
MEM0_INIT_FAIL_COOLDOWN_SEC = _env_float("MEM0_INIT_FAIL_COOLDOWN_SEC", 20.0)

# Cách ly ký ức dài hạn theo server
MEM0_ISOLATE_BY_GUILD = _env_bool("MEM0_ISOLATE_BY_GUILD", True)

# Chỉ được dùng khi MEM0_USE_CUSTOM_PROMPT=true.
# Lưu ý với Mem0ai 2.2.1: custom_instructions là khối quy tắc ưu tiên cao nhất nhúng trong prompt hệ thống,
# KHÔNG tự ghi đè định dạng JSON đầu ra (hệ thống tự xử lý schema JSON {"memory": [...]}).
YUKARI_CUSTOM_INSTRUCTIONS = """
Chỉ trích xuất các SỰ THẬT BỀN VỮNG về người dùng (user), bao gồm:
- Tên gọi, biệt danh, xưng hô, nghề nghiệp, nơi ở, múi giờ, ngôn ngữ.
- Sở thích, thói quen, món ăn/nhân vật/game yêu thích hoặc ghét.
- Mối quan hệ, sự kiện cá nhân quan trọng, dự án đang làm, lời hứa hoặc mục tiêu lâu dài.

Quy tắc nghiêm ngặt:
- BỎ QUA các đoạn mô tả hành động/biểu cảm nhập vai trong dấu sao (*...*), lời chào hỏi xã giao ("chào", "ngủ ngon") và câu hỏi nhất thời.
- KHÔNG trích xuất lời thoại nhập vai, lore hay tính cách của trợ lý Yukari Yakumo thành ký ức về người dùng.
- Viết ngắn gọn, súc tích bằng tiếng Việt (giữ nguyên tên riêng hoặc thuật ngữ chuyên môn nếu có).
"""


# ==============================================================================
# HELPER PHẠM VI, CẤU HÌNH PROMPT & PHÂN LOẠI LỖI
# ==============================================================================
_HTTP_CODE_RE = re.compile(r"\b(400|401|403|404|429|500|502|503|504)\b")


def get_mem0_scope(guild_id: Optional[Any], user_id: Any) -> str:
    """
    Tạo user_id chuẩn cho Mem0:
    - Nếu bật MEM0_ISOLATE_BY_GUILD: tách riêng DM (`dm_{uid}`) và từng Server (`guild_{gid}_user_{uid}`).
    - Nếu tắt: dùng chung theo người dùng (`user_{uid}`).
    """
    uid = str(user_id)
    if MEM0_ISOLATE_BY_GUILD:
        if guild_id is None:
            return f"dm_{uid}"
        return f"guild_{guild_id}_user_{uid}"
    return f"user_{uid}"


def _resolve_custom_prompt_config() -> tuple[Optional[str], Optional[str]]:
    """
    Trả về (config_key, prompt_text) khi MEM0_USE_CUSTOM_PROMPT=True.
    Khi False, trả về (None, None) để Mem0ai 2.2.1 sử dụng System Extractor Prompt mặc định.
    """
    if not MEM0_USE_CUSTOM_PROMPT:
        return None, None

    prompt_text = (MEM0_CUSTOM_EXTRACT_PROMPT or YUKARI_CUSTOM_INSTRUCTIONS).strip()
    if not prompt_text:
        return None, None

    fields = getattr(MemoryConfig, "model_fields", None) or getattr(MemoryConfig, "__fields__", None)
    if isinstance(fields, dict):
        if "custom_instructions" in fields:
            return "custom_instructions", prompt_text
        if "custom_fact_extraction_prompt" in fields:
            return "custom_fact_extraction_prompt", prompt_text
    return "custom_instructions", prompt_text


def _mask_key(idx: int, key: str) -> str:
    tail = key[-4:] if len(key) >= 4 else "****"
    return f"#{idx + 1}(...{tail})"


def _clean_roleplay_noise(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    return cleaned[:1200]


def _extract_results_list(raw: Any) -> list[dict[str, Any]]:
    if not raw:
        return []
    if isinstance(raw, dict):
        items = raw.get("results") or raw.get("memories") or []
    elif isinstance(raw, list):
        items = raw
    else:
        return []
    return [item for item in items if isinstance(item, dict)]


def _classify_mem0_error(e: Exception) -> str:
    """
    Phân loại lỗi khi chạy Mem0 để điều phối đúng:
    - 'mongo': lỗi DB/index MongoDB Atlas -> không phạt key/model Gemini.
    - 'auth': lỗi key sai/khóa/hết quyền -> xoay sang key khác & cooldown dài.
    - 'quota': lỗi 429 hết hạn mức -> xoay sang key khác & cooldown 180s.
    - 'missing': lỗi 404 model không tồn tại -> fallback model khác.
    - 'model_unsupported': model hiện tại không hỗ trợ tính năng (vd JSON mode / system instruction) -> fallback model khác.
    - 'busy': lỗi 503 {high demand} / 5xx / Timeout / lỗi mạng tạm thời -> fallback model khác / đổi key.
    - 'bad_request': lỗi 400 đầu vào không hợp lệ -> dừng ngay lượt này.
    """
    if isinstance(e, (asyncio.TimeoutError, TimeoutError)):
        return "busy"

    text = str(e).upper()
    code = getattr(e, "code", None)
    if code is None:
        code = getattr(e, "status_code", None)
    if code is None:
        m = _HTTP_CODE_RE.search(text)
        if m:
            code = int(m.group(1))

    # 1. Tách riêng lỗi MongoDB Atlas trước để không đổ oan cho Gemini API Key
    if any(
        k in text
        for k in (
            "PYMONGO",
            "SERVERSELECTIONTIMEOUT",
            "OPERATIONFAILURE",
            "INDEX NOT INITIALIZED",
            "VECTORSEARCH",
            "MONGOCLIENT",
            "AUTHENTICATIONFAILED",
            "MONGO",
        )
    ):
        return "mongo"

    # 2. Lỗi API Key / Xác thực / Phân quyền (xét trước bad_request để bắt HTTP 400 API_KEY_INVALID)
    if code in (401, 403) or any(
        k in text
        for k in (
            "UNAUTHENTICATED",
            "PERMISSION_DENIED",
            "API_KEY_INVALID",
            "API KEY NOT VALID",
            "CONSUMER_SUSPENDED",
            "API KEY EXPIRED",
        )
    ):
        return "auth"

    # 3. Hết hạn mức (429)
    if code == 429 or "RESOURCE_EXHAUSTED" in text:
        return "quota"

    # 4. Model không tồn tại (404)
    if code == 404 or "NOT_FOUND" in text:
        return "missing"

    # 5. Model cụ thể không hỗ trợ JSON mode / developer instruction (thường gặp ở vài model Gemma)
    if code == 400 and any(
        k in text
        for k in (
            "JSON MODE",
            "RESPONSE_MIME_TYPE",
            "DEVELOPER INSTRUCTION",
            "SYSTEM INSTRUCTION",
            "NOT ENABLED FOR THIS MODEL",
            "NOT SUPPORTED FOR THIS MODEL",
        )
    ):
        return "model_unsupported"

    # 6. Quá tải {high demand} / 5xx / Timeout / Lỗi kết nối mạng tạm thời
    if code in (500, 502, 503, 504) or any(
        k in text
        for k in (
            "UNAVAILABLE",
            "HIGH DEMAND",
            "OVERLOADED",
            "DEADLINE",
            "INTERNAL",
            "TEMPORARILY",
            "TIMED OUT",
            "TIMEOUT",
            "CONNECTION",
            "RESET BY PEER",
            "REMOTEPROTOCOLERROR",
        )
    ):
        return "busy"

    # 7. Lỗi dữ liệu đầu vào (400)
    if code == 400 or any(k in text for k in ("INVALID_ARGUMENT", "FAILED_PRECONDITION")):
        return "bad_request"

    return "other"


async def _close_mem_instance(instance: Any):
    if instance is None:
        return
    try:
        if hasattr(instance, "close") and callable(instance.close):
            res = instance.close()
            if inspect.isawaitable(res):
                await res
        elif hasattr(instance, "__aexit__"):
            await instance.__aexit__(None, None, None)
        else:
            vs = getattr(instance, "vector_store", None)
            client = getattr(vs, "client", None)
            if client is not None and hasattr(client, "close"):
                res = client.close()
                if inspect.isawaitable(res):
                    await res
    except Exception as e:
        log.debug("⚠️ [Mem0] Lỗi nhỏ khi đóng instance: %s", e)


# ==============================================================================
# REGISTRY SỨC KHỎE KEY/MODEL & PROXY XOAY VÒNG THREAD-SAFE
# ==============================================================================
class _HealthRegistry:
    """
    Quản lý cooldown của API Key và LLM Model dùng chung cho cả LLM & Embedder proxies.
    Dùng threading.RLock để an toàn tuyệt đối giữa asyncio event loop và worker threads (asyncio.to_thread).
    """

    def __init__(self, keys: list[str], models: list[str]):
        self._lock = threading.RLock()
        self.keys = list(keys)
        self.models = list(models)
        self._key_cooldown_until: dict[int, float] = {}
        self._model_cooldown_until: dict[str, float] = {}
        self._current_key_idx: int = 0
        self._current_model: str = models[0] if models else ""

    def pick_key(self, excluded_keys: Optional[set[int]] = None) -> int:
        with self._lock:
            n_keys = len(self.keys)
            if n_keys <= 1:
                return 0
            now = time.monotonic()
            excluded = excluded_keys or set()
            ordered = [(self._current_key_idx + i) % n_keys for i in range(n_keys)]

            ready = [idx for idx in ordered if idx not in excluded and self._key_cooldown_until.get(idx, 0.0) <= now]
            if ready:
                self._current_key_idx = ready[0]
                return ready[0]

            candidates = [idx for idx in ordered if idx not in excluded] or ordered
            best = min(candidates, key=lambda idx: self._key_cooldown_until.get(idx, 0.0))
            self._current_key_idx = best
            return best

    def pick_pair(self, excluded_pairs: Optional[set[tuple[int, str]]] = None) -> tuple[int, str]:
        with self._lock:
            now = time.monotonic()
            excluded = excluded_pairs or set()

            n_keys = len(self.keys)
            ordered_keys = [(self._current_key_idx + i) % n_keys for i in range(n_keys)]
            ready_keys = [idx for idx in ordered_keys if self._key_cooldown_until.get(idx, 0.0) <= now]
            if not ready_keys:
                ready_keys = sorted(ordered_keys, key=lambda idx: self._key_cooldown_until.get(idx, 0.0))

            ready_models = [m for m in self.models if self._model_cooldown_until.get(m, 0.0) <= now]
            if not ready_models:
                ready_models = sorted(self.models, key=lambda m: self._model_cooldown_until.get(m, 0.0))

            for k_idx in ready_keys:
                for m_name in ready_models:
                    if (k_idx, m_name) not in excluded:
                        self._current_key_idx = k_idx
                        self._current_model = m_name
                        return k_idx, m_name

            for k_idx in ordered_keys:
                for m_name in self.models:
                    if (k_idx, m_name) not in excluded:
                        return k_idx, m_name

            return ready_keys[0], ready_models[0]

    def mark_cooldown(self, key_idx: int, model_name: Optional[str], kind: str):
        with self._lock:
            now = time.monotonic()
            if kind == "auth":
                self._key_cooldown_until[key_idx] = now + MEM0_KEY_AUTH_COOLDOWN_SEC
            elif kind == "quota":
                self._key_cooldown_until[key_idx] = now + MEM0_KEY_QUOTA_COOLDOWN_SEC
            elif kind in ("missing", "model_unsupported") and model_name:
                self._model_cooldown_until[model_name] = now + 86400.0
            elif kind == "busy":
                if model_name:
                    self._model_cooldown_until[model_name] = now + MEM0_MODEL_BUSY_COOLDOWN_SEC
                if (model_name is None or len(self.models) <= 1) and len(self.keys) > 1:
                    self._key_cooldown_until[key_idx] = max(
                        self._key_cooldown_until.get(key_idx, 0.0),
                        now + 15.0,
                    )

    @property
    def current_key_idx(self) -> int:
        with self._lock:
            return self._current_key_idx

    @property
    def current_model(self) -> str:
        with self._lock:
            return self._current_model


class _RotatingLLMProxy(LLMBase):
    """
    Proxy thay thế mem.llm bên trong 1 AsyncMemory duy nhất.
    Tự động xoay vòng API Key và LLM Model ngay tại bước generate_response() mà không làm mất ngữ cảnh Phase 0-1.
    """

    def __init__(self, registry: _HealthRegistry, base_key_idx: int, base_model: str, base_llm: Any):
        self._registry = registry
        self._lock = threading.RLock()
        self._clients: dict[tuple[int, str], Any] = {(base_key_idx, base_model): base_llm}
        self._active_llm = base_llm
        self.config = getattr(base_llm, "config", None)

    def _get_or_create_llm(self, key_idx: int, model_name: str) -> Any:
        pair = (key_idx, model_name)
        with self._lock:
            impl = self._clients.get(pair)
            if impl is not None:
                self._active_llm = impl
                self.config = getattr(impl, "config", self.config)
                return impl

        if not _FACTORIES_AVAILABLE or LlmFactory is None:
            return self._active_llm

        cfg = {
            "model": model_name,
            "api_key": self._registry.keys[key_idx],
            "temperature": MEM0_LLM_TEMPERATURE,
            "max_tokens": MEM0_MAX_TOKENS,
        }
        new_impl = LlmFactory.create("gemini", cfg)
        with self._lock:
            existing = self._clients.get(pair)
            if existing is not None:
                self._active_llm = existing
                return existing
            self._clients[pair] = new_impl
            self._active_llm = new_impl
            self.config = getattr(new_impl, "config", self.config)
            return new_impl

    def generate_response(self, messages, *args, **kwargs):
        max_attempts = max(
            1,
            min(len(self._registry.keys) * len(self._registry.models), 6),
        )
        deadline = time.monotonic() + max(5.0, MEM0_ADD_TIMEOUT - 1.5)
        tried_pairs: set[tuple[int, str]] = set()
        last_err: Optional[Exception] = None
        last_empty_resp: Any = ""

        for attempt in range(max_attempts):
            if attempt > 0 and time.monotonic() >= deadline:
                break

            key_idx, model_name = self._registry.pick_pair(excluded_pairs=tried_pairs)
            pair = (key_idx, model_name)
            if pair in tried_pairs:
                break
            tried_pairs.add(pair)

            try:
                impl = self._get_or_create_llm(key_idx, model_name)
                resp = impl.generate_response(messages, *args, **kwargs)
            except Exception as e:
                last_err = e
                kind = _classify_mem0_error(e)
                log.warning(
                    "⚠️ [Mem0-LLM] Lỗi (%s) tại Key %s | Model=%s (lần %d/%d): %s",
                    kind,
                    _mask_key(key_idx, self._registry.keys[key_idx]),
                    model_name,
                    attempt + 1,
                    max_attempts,
                    str(e)[:150],
                )
                if kind in ("mongo", "bad_request"):
                    raise
                self._registry.mark_cooldown(key_idx, model_name, kind)
                if kind in ("auth", "quota", "missing", "model_unsupported", "busy"):
                    if kind == "busy" and time.monotonic() + 0.5 < deadline:
                        time.sleep(0.4)
                    continue
                raise

            if resp is None or (isinstance(resp, str) and not resp.strip()):
                last_empty_resp = resp
                log.warning(
                    "⚠️ [Mem0-LLM] Model=%s trả phản hồi rỗng (Key %s, lần %d/%d), thử fallback nếu còn.",
                    model_name,
                    _mask_key(key_idx, self._registry.keys[key_idx]),
                    attempt + 1,
                    max_attempts,
                )
                self._registry.mark_cooldown(key_idx, model_name, "busy")
                continue

            return resp

        if last_err is not None:
            raise last_err
        return last_empty_resp

    def clear(self):
        with self._lock:
            self._clients.clear()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._active_llm, name)


class _RotatingEmbedderProxy(EmbeddingBase):
    """
    Proxy thay thế mem.embedding_model bên trong 1 AsyncMemory duy nhất.
    Cố định model Embedding (MEM0_EMBEDDING_MODEL), chỉ xoay vòng MEM0_GEMINI_API_KEYS khi gặp 429/401/403/503.
    """

    def __init__(
        self,
        registry: _HealthRegistry,
        base_key_idx: int,
        base_embedder: Any,
        vector_store_config: Any = None,
    ):
        self._registry = registry
        self._lock = threading.RLock()
        self._clients: dict[int, Any] = {base_key_idx: base_embedder}
        self._active_embedder = base_embedder
        self._vector_store_config = vector_store_config
        self.config = getattr(base_embedder, "config", None)

    def _get_or_create_embedder(self, key_idx: int) -> Any:
        with self._lock:
            impl = self._clients.get(key_idx)
            if impl is not None:
                self._active_embedder = impl
                self.config = getattr(impl, "config", self.config)
                return impl

        if not _FACTORIES_AVAILABLE or EmbedderFactory is None:
            return self._active_embedder

        cfg = {
            "model": MEM0_EMBEDDING_MODEL,
            "api_key": self._registry.keys[key_idx],
            "embedding_dims": MEM0_EMBEDDING_DIMS,
        }
        sig = inspect.signature(EmbedderFactory.create)
        if len(sig.parameters) >= 3:
            new_impl = EmbedderFactory.create("gemini", cfg, self._vector_store_config)
        else:
            new_impl = EmbedderFactory.create("gemini", cfg)

        with self._lock:
            existing = self._clients.get(key_idx)
            if existing is not None:
                self._active_embedder = existing
                return existing
            self._clients[key_idx] = new_impl
            self._active_embedder = new_impl
            self.config = getattr(new_impl, "config", self.config)
            return new_impl

    def _call_with_rotation(self, op_name: str, fn_caller) -> Any:
        max_attempts = max(1, min(len(self._registry.keys), 4))
        deadline = time.monotonic() + max(4.0, MEM0_SEARCH_TIMEOUT - 1.0)
        tried_keys: set[int] = set()
        last_err: Optional[Exception] = None

        for attempt in range(max_attempts):
            if attempt > 0 and time.monotonic() >= deadline:
                break

            key_idx = self._registry.pick_key(excluded_keys=tried_keys)
            if key_idx in tried_keys:
                break
            tried_keys.add(key_idx)

            try:
                impl = self._get_or_create_embedder(key_idx)
                return fn_caller(impl)
            except Exception as e:
                last_err = e
                kind = _classify_mem0_error(e)
                log.warning(
                    "⚠️ [Mem0-Embed] %s lỗi (%s) tại Key %s (lần %d/%d): %s",
                    op_name,
                    kind,
                    _mask_key(key_idx, self._registry.keys[key_idx]),
                    attempt + 1,
                    max_attempts,
                    str(e)[:150],
                )
                if kind in ("mongo", "bad_request"):
                    raise
                self._registry.mark_cooldown(key_idx, None, kind)
                if kind in ("auth", "quota", "busy"):
                    if kind == "busy" and time.monotonic() + 0.5 < deadline:
                        time.sleep(0.35)
                    continue
                raise

        if last_err is not None:
            raise last_err
        raise RuntimeError(f"Embedder failed in {op_name} without specific exception")

    def embed(self, text, memory_action=None, *args, **kwargs):
        return self._call_with_rotation(
            "embed",
            lambda impl: impl.embed(text, memory_action, *args, **kwargs),
        )

    def embed_batch(self, texts, memory_action=None, *args, **kwargs):
        def _run_batch(impl):
            if hasattr(impl, "embed_batch") and callable(impl.embed_batch):
                return impl.embed_batch(texts, memory_action, *args, **kwargs)
            return [impl.embed(t, memory_action) for t in texts]

        return self._call_with_rotation("embed_batch", _run_batch)

    def clear(self):
        with self._lock:
            self._clients.clear()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._active_embedder, name)


# ==============================================================================
# QUẢN LÝ MEM0 OSS ASYNC MANAGER (1 ASYNCMEMORY + TÁCH READ/WRITE SEMAPHORE)
# ==============================================================================
class LongTermMem0Manager:
    """
    Wrapper bất đồng bộ ổn định cao cho Mem0ai OSS 2.2.1:
    - Khởi tạo đúng 1 AsyncMemory duy nhất (1 MongoDB Atlas pool + 1 SQLite history.db).
    - Hỗ trợ bật/tắt Custom Prompt qua MEM0_USE_CUSTOM_PROMPT (mặc định dùng prompt hệ thống).
    - Xoay vòng API Key & Fallback Model trong bộ nhớ thông qua Proxy, không tạo thêm DB connection.
    - Tách riêng Read Semaphore (recall/get_all) & Write Semaphore (remember/forget_user).
    """

    def __init__(self):
        self._mem: Optional[Any] = None
        self._llm_proxy: Optional[_RotatingLLMProxy] = None
        self._embedder_proxy: Optional[_RotatingEmbedderProxy] = None
        self._registry = _HealthRegistry(MEM0_GEMINI_API_KEYS, MEM0_LLM_MODELS)

        self._init_lock: Optional[asyncio.Lock] = None
        self._read_sem: Optional[asyncio.Semaphore] = None
        self._write_sem: Optional[asyncio.Semaphore] = None
        self._pending_writes: int = 0

        self._disabled_reason: Optional[str] = None
        self._last_init_fail_ts: float = 0.0

    def _get_lock(self) -> asyncio.Lock:
        if self._init_lock is None:
            self._init_lock = asyncio.Lock()
        return self._init_lock

    def _get_read_sem(self) -> asyncio.Semaphore:
        if self._read_sem is None:
            self._read_sem = asyncio.Semaphore(MEM0_MAX_READ_CONCURRENT)
        return self._read_sem

    def _get_write_sem(self) -> asyncio.Semaphore:
        if self._write_sem is None:
            self._write_sem = asyncio.Semaphore(MEM0_MAX_CONCURRENT)
        return self._write_sem

    def _can_run(self) -> bool:
        if not MEM0_ENABLED:
            self._disabled_reason = "MEM0_ENABLED=false"
            return False
        if not _MEM0_AVAILABLE:
            if not self._disabled_reason:
                self._disabled_reason = f"Thiếu thư viện mem0ai: {_MEM0_IMPORT_ERROR}"
                log.warning("⚠️ [Mem0] %s (Bot vẫn chạy bình thường với ZeroMem).", self._disabled_reason)
            return False
        if not MEM0_GEMINI_API_KEYS:
            if not self._disabled_reason:
                self._disabled_reason = "Thiếu GEMINI_API_KEY / MEM0_GEMINI_API_KEYS"
                log.warning("⚠️ [Mem0] %s.", self._disabled_reason)
            return False
        if not MEM0_MONGO_URI:
            if not self._disabled_reason:
                self._disabled_reason = "Thiếu MONGO_URI cho Mem0 MongoDB"
                log.warning("⚠️ [Mem0] %s (Bot vẫn chạy bình thường với ZeroMem).", self._disabled_reason)
            return False
        return True

    def _build_config(self, api_key: str, llm_model: str) -> tuple[dict[str, Any], str]:
        data_dir = Path(MEM0_DATA_DIR)
        data_dir.mkdir(parents=True, exist_ok=True)
        history_db = str(data_dir / "mem0_history.db")

        cfg: dict[str, Any] = {
            "llm": {
                "provider": "gemini",
                "config": {
                    "model": llm_model,
                    "api_key": api_key,
                    "temperature": MEM0_LLM_TEMPERATURE,
                    "max_tokens": MEM0_MAX_TOKENS,
                },
            },
            "embedder": {
                "provider": "gemini",
                "config": {
                    "model": MEM0_EMBEDDING_MODEL,
                    "api_key": api_key,
                    "embedding_dims": MEM0_EMBEDDING_DIMS,
                },
            },
            "vector_store": {
                "provider": "mongodb",
                "config": {
                    "mongo_uri": MEM0_MONGO_URI,
                    "db_name": MEM0_MONGO_DB,
                    "collection_name": MEM0_COLLECTION_NAME,
                    "embedding_model_dims": MEM0_EMBEDDING_DIMS,
                },
            },
            "history_db_path": history_db,
            "version": "v1.1",
        }

        prompt_key, prompt_val = _resolve_custom_prompt_config()
        if prompt_key and prompt_val:
            cfg[prompt_key] = prompt_val
            prompt_mode = f"Custom({prompt_key})"
        else:
            prompt_mode = "SystemDefault"

        return cfg, prompt_mode

    @property
    def is_ready(self) -> bool:
        return self._mem is not None

    async def initialize(self) -> bool:
        if self._mem is not None:
            return True
        if not self._can_run():
            return False
        if time.monotonic() - self._last_init_fail_ts < MEM0_INIT_FAIL_COOLDOWN_SEC:
            return False

        async with self._get_lock():
            if self._mem is not None:
                return True
            try:
                key_idx, model_name = self._registry.pick_pair()
                api_key = MEM0_GEMINI_API_KEYS[key_idx]
                cfg, prompt_mode = self._build_config(api_key=api_key, llm_model=model_name)

                # Chạy AsyncMemory.from_config ở worker thread để tránh block event loop khi warm_up()
                instance = await asyncio.to_thread(AsyncMemory.from_config, cfg)
                if inspect.isawaitable(instance):
                    instance = await instance

                base_llm = getattr(instance, "llm", None)
                if base_llm is not None:
                    self._llm_proxy = _RotatingLLMProxy(
                        registry=self._registry,
                        base_key_idx=key_idx,
                        base_model=model_name,
                        base_llm=base_llm,
                    )
                    instance.llm = self._llm_proxy

                base_embedder = getattr(instance, "embedding_model", None)
                if base_embedder is not None:
                    vs_cfg = getattr(getattr(instance, "config", None), "vector_store", None)
                    vs_inner_cfg = getattr(vs_cfg, "config", None)
                    self._embedder_proxy = _RotatingEmbedderProxy(
                        registry=self._registry,
                        base_key_idx=key_idx,
                        base_embedder=base_embedder,
                        vector_store_config=vs_inner_cfg,
                    )
                    instance.embedding_model = self._embedder_proxy

                self._mem = instance
                masked_keys = ", ".join(_mask_key(i, k) for i, k in enumerate(MEM0_GEMINI_API_KEYS))
                log.info(
                    "🧩 [Mem0] Sẵn sàng (Prompt=%s | Keys=[%s] | Models=%s | Embedder=%s | MongoDB=%s.%s).",
                    prompt_mode,
                    masked_keys,
                    MEM0_LLM_MODELS,
                    MEM0_EMBEDDING_MODEL,
                    MEM0_MONGO_DB,
                    MEM0_COLLECTION_NAME,
                )
                return True
            except Exception as e:
                self._last_init_fail_ts = time.monotonic()
                err_detail = f"{type(e).__name__}: {e}" if str(e) else repr(e)
                log.warning("⚠️ [Mem0] Không thể khởi tạo AsyncMemory (MongoDB): %s", err_detail)
                return False

    async def warm_up(self) -> bool:
        """Gọi trong on_ready() để kết nối sẵn MongoDB Atlas."""
        return await self.initialize()

    async def recall(
        self,
        query: str,
        user_scope: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> list[str]:
        """Truy xuất ký ức dài hạn (Read-path độc lập, giới hạn cứng theo MEM0_SEARCH_TIMEOUT)."""
        clean_query = (query or "").strip()
        if not clean_query or not await self.initialize():
            return []

        mem = self._mem
        if mem is None:
            return []

        eff_limit = max(1, limit if limit is not None else MEM0_TOP_K)
        eff_min_score = min_score if min_score is not None else MEM0_MIN_SCORE

        search_kwargs: dict[str, Any] = {"query": clean_query}
        sig = inspect.signature(mem.search)
        if "filters" in sig.parameters and "user_id" not in sig.parameters:
            search_kwargs["filters"] = {"user_id": user_scope}
            search_kwargs["top_k"] = eff_limit
        else:
            search_kwargs["user_id"] = user_scope
            search_kwargs["limit"] = eff_limit

        async def _do_search():
            async with self._get_read_sem():
                return await mem.search(**search_kwargs)

        try:
            raw = await asyncio.wait_for(_do_search(), timeout=MEM0_SEARCH_TIMEOUT)
        except asyncio.TimeoutError:
            log.warning("⏳ [Mem0] Recall timeout sau %.1fs (scope=%s).", MEM0_SEARCH_TIMEOUT, user_scope)
            return []
        except Exception as e:
            log.warning("⚠️ [Mem0] Recall thất bại (scope=%s): %s", user_scope, str(e)[:180])
            return []

        facts: list[str] = []
        seen: set[str] = set()
        for item in _extract_results_list(raw):
            score = item.get("score")
            if score is not None:
                try:
                    if float(score) < eff_min_score:
                        continue
                except (ValueError, TypeError):
                    pass

            fact = str(item.get("memory") or item.get("text") or "").strip()
            if fact and fact not in seen:
                seen.add(fact)
                facts.append(fact)

        return facts[:eff_limit]

    async def remember(
        self,
        user_text: str,
        reply_text: str,
        user_scope: str,
        speaker_name: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> bool:
        """
        Ghi nhận hội thoại chạy nền (Write-path độc lập, có backpressure):
        - Proxy tự xoay Key khi gặp 429/401/403 và fallback Model khi gặp 503 {high demand}/404/Timeout.
        """
        clean_user = (user_text or "").strip()
        if len(clean_user) < MEM0_MIN_CHARS or clean_user.startswith(("!", "/")):
            return False
        if not await self.initialize():
            return False

        mem = self._mem
        if mem is None:
            return False

        if self._pending_writes >= MEM0_MAX_PENDING_WRITES:
            log.warning(
                "⏳ [Mem0] Hàng đợi ghi nền đầy (%d/%d), bỏ qua lượt này (scope=%s).",
                self._pending_writes,
                MEM0_MAX_PENDING_WRITES,
                user_scope,
            )
            return False

        user_content = f"[{speaker_name}]: {clean_user}" if speaker_name else clean_user
        assistant_content = _clean_roleplay_noise(reply_text)
        messages = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
        meta = dict(metadata or {})
        if speaker_name:
            meta.setdefault("speaker", speaker_name)

        self._pending_writes += 1
        try:
            async def _do_add():
                async with self._get_write_sem():
                    return await mem.add(
                        messages=messages,
                        user_id=user_scope,
                        metadata=meta or None,
                    )

            res = await asyncio.wait_for(_do_add(), timeout=MEM0_ADD_TIMEOUT)
            added_count = len(_extract_results_list(res))
            if added_count > 0:
                k_idx = self._registry.current_key_idx
                log.info(
                    "💾 [Mem0] Đã lưu %d long-term fact (Key %s, Model %s, scope=%s).",
                    added_count,
                    _mask_key(k_idx, MEM0_GEMINI_API_KEYS[k_idx]),
                    self._registry.current_model,
                    user_scope,
                )
            return True
        except asyncio.TimeoutError:
            log.warning("⏳ [Mem0] Add timeout sau %.1fs (scope=%s).", MEM0_ADD_TIMEOUT, user_scope)
            return False
        except Exception as e:
            log.warning("⚠️ [Mem0] Add thất bại (scope=%s): %s", user_scope, str(e)[:180])
            return False
        finally:
            self._pending_writes = max(0, self._pending_writes - 1)

    async def get_all(self, user_scope: str, limit: int = 50) -> list[dict[str, Any]]:
        """Lấy toàn bộ ký ức dài hạn đã lưu của một scope trên MongoDB."""
        if not await self.initialize():
            return []

        mem = self._mem
        if mem is None:
            return []

        get_all_kwargs: dict[str, Any] = {}
        sig = inspect.signature(mem.get_all)
        if "filters" in sig.parameters and "user_id" not in sig.parameters:
            get_all_kwargs["filters"] = {"user_id": user_scope}
            get_all_kwargs["top_k"] = limit
        else:
            get_all_kwargs["user_id"] = user_scope
            get_all_kwargs["limit"] = limit

        async def _do_get_all():
            async with self._get_read_sem():
                return await mem.get_all(**get_all_kwargs)

        try:
            raw = await asyncio.wait_for(_do_get_all(), timeout=MEM0_SEARCH_TIMEOUT)
            return _extract_results_list(raw)
        except Exception as e:
            log.warning("⚠️ [Mem0] Lỗi get_all (scope=%s): %s", user_scope, e)
            return []

    async def count_memories(self, user_scope: str) -> int:
        items = await self.get_all(user_scope=user_scope, limit=500)
        return len(items)

    async def forget_user(self, user_scope: str) -> bool:
        """Xóa toàn bộ ký ức dài hạn của user trong scope trên MongoDB."""
        if not await self.initialize():
            return False

        mem = self._mem
        if mem is None:
            return False

        del_kwargs: dict[str, Any] = {}
        sig = inspect.signature(mem.delete_all)
        if "filters" in sig.parameters and "user_id" not in sig.parameters:
            del_kwargs["filters"] = {"user_id": user_scope}
        else:
            del_kwargs["user_id"] = user_scope

        async def _do_delete_all():
            async with self._get_write_sem():
                await mem.delete_all(**del_kwargs)

        try:
            await asyncio.wait_for(_do_delete_all(), timeout=MEM0_SEARCH_TIMEOUT)
            log.info("🧹 [Mem0] Đã xóa toàn bộ ký ức dài hạn trên MongoDB của scope=%s.", user_scope)
            return True
        except Exception as e:
            log.warning("⚠️ [Mem0] Lỗi delete_all (scope=%s): %s", user_scope, e)
            return False

    async def close(self):
        """Đóng an toàn kết nối AsyncMemory / MongoDB khi tắt bot trên Replit."""
        mem = self._mem
        self._mem = None
        if self._llm_proxy is not None:
            self._llm_proxy.clear()
            self._llm_proxy = None
        if self._embedder_proxy is not None:
            self._embedder_proxy.clear()
            self._embedder_proxy = None
        if mem is not None:
            await _close_mem_instance(mem)
            log.info("🔒 [Mem0] Đã đóng kết nối Mem0/MongoDB an toàn.")


# Singleton để bot.py import dùng trực tiếp
mem0_manager = LongTermMem0Manager()