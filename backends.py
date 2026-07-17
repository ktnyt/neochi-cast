#!/usr/bin/env python3
"""neochi-cast のバックエンド抽象化。

LLM(文章生成)と TTS(音声生成)をそれぞれ差し替え可能にするための薄い層。
config.json の "llm.backend" / "tts.backend" で実装を選ぶ。

新しいモデルを足すときは、対応するクラスを追加して LLM_BACKENDS / TTS_BACKENDS
に登録するだけでよい。neochi-cast 本体はこのインターフェースにしか依存しない。
"""

from __future__ import annotations

import json
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text: str) -> str:
    """Thinking 系モデルの <think>…</think> 推論ブロックを除去する。

    閉じタグが無い(思考の途中でトークンが尽きた)場合は、<think> 以降を丸ごと捨てる。
    通常モデルの出力には <think> が無いので、そのまま素通りする。
    """
    text = _THINK_RE.sub("", text)
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    return text.strip()


class TTSError(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


# ============================================================ LLM バックエンド

class LLMBackend:
    """文章生成バックエンドのインターフェース。"""

    def chat(self, messages, max_tokens=1024, temperature=0.9) -> str:
        raise NotImplementedError

    def health_url(self) -> str | None:
        """疎通確認用 URL(不要なら None)。"""
        return None


class OllamaLLM(LLMBackend):
    def __init__(self, cfg):
        self.model = cfg["model"]
        self.url = cfg.get("url", "http://127.0.0.1:11434").rstrip("/")
        self.num_ctx = cfg.get("num_ctx", 8192)

    def chat(self, messages, max_tokens=1024, temperature=0.9) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        req = urllib.request.Request(
            self.url + "/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as res:
                body = json.load(res)
        except (urllib.error.URLError, TimeoutError) as e:
            raise LLMError(f"ollama 呼び出しに失敗: {e}") from e
        return strip_think(body["message"]["content"])

    def health_url(self) -> str | None:
        return self.url + "/api/tags"


class OpenAICompatLLM(LLMBackend):
    """OpenAI 互換 /v1/chat/completions を話すバックエンド(llama.cpp, vLLM, LM Studio 等)。"""

    def __init__(self, cfg):
        self.model = cfg["model"]
        self.url = cfg.get("url", "http://127.0.0.1:8080").rstrip("/")
        self.api_key = cfg.get("api_key", "sk-no-key")

    def chat(self, messages, max_tokens=1024, temperature=0.9) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        req = urllib.request.Request(
            self.url + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as res:
                body = json.load(res)
        except (urllib.error.URLError, TimeoutError) as e:
            raise LLMError(f"OpenAI 互換 LLM 呼び出しに失敗: {e}") from e
        return body["choices"][0]["message"]["content"].strip()

    def health_url(self) -> str | None:
        return self.url + "/v1/models"


class ClaudeCLILLM(LLMBackend):
    """Claude Code CLI(`claude -p`)を非対話モードで叩く文章生成バックエンド。

    ローカルの ollama とは別に、haiku などのクラウドモデルを使いたいときに指定する。
    プロンプトは標準入力で渡し、応答テキストを標準出力から受け取る。
    max_tokens / temperature は CLI 側に該当オプションが無いため無視する
    (長さはプロンプト文で指示する運用)。
    """

    def __init__(self, cfg):
        self.model = cfg.get("model", "haiku")
        self.bin = cfg.get("bin", "claude")
        self.timeout = cfg.get("timeout", 180)
        # 既定でエージェント的な多段動作を抑止し、単発のテキスト生成に寄せる
        self.extra_args = cfg.get("extra_args", ["--max-turns", "1"])

    def chat(self, messages, max_tokens=1024, temperature=0.9) -> str:
        system = "\n".join(m["content"] for m in messages if m.get("role") == "system")
        prompt = "\n\n".join(m["content"] for m in messages if m.get("role") != "system")
        # --setting-sources "": settings.json を一切読まず、ユーザー定義の hooks
        # (呼び出しごとの macOS 通知など)を発火させない。--bare は OAuth 認証を
        # 読まないため使えない。
        cmd = [self.bin, "-p", "--setting-sources", "", "--model", self.model]
        if system:
            cmd += ["--system-prompt", system]
        cmd += list(self.extra_args)
        try:
            proc = subprocess.run(
                cmd, input=prompt, capture_output=True, text=True, timeout=self.timeout
            )
        except FileNotFoundError as e:
            raise LLMError(f"claude CLI が見つかりません: {self.bin}") from e
        except subprocess.TimeoutExpired as e:
            raise LLMError(f"claude CLI タイムアウト({self.timeout}s)") from e
        if proc.returncode != 0:
            raise LLMError(f"claude CLI 失敗 (code {proc.returncode}): {proc.stderr.strip()[:300]}")
        return strip_think(proc.stdout.strip())

    def health_url(self) -> str | None:
        return None  # HTTP ヘルスチェックは無し(初回 chat で疎通確認される)


# ============================================================ TTS バックエンド

class TTSBackend:
    """音声生成バックエンドのインターフェース。text を受けて wav バイト列を返す。"""

    #: 出力される音声のコンテナ形式(一時ファイルの拡張子に使う)
    audio_ext = "wav"

    def synthesize(self, text: str) -> bytes:
        raise NotImplementedError

    def health_url(self) -> str | None:
        return None

    def ready(self) -> bool:
        """モデルロード完了などの追加チェック(不要なら True)。"""
        return True


class GPTSoVITSTTS(TTSBackend):
    """GPT-SoVITS api_v2(GET /tts)バックエンド。"""

    audio_ext = "wav"

    def __init__(self, cfg):
        self.url = cfg.get("url", "http://127.0.0.1:9880").rstrip("/")
        self.ref_audio_path = cfg["ref_audio_path"]
        self.ref_text = cfg["ref_text"]
        self.speed_factor = cfg.get("speed_factor", 1.0)

    def synthesize(self, text: str) -> bytes:
        params = {
            "text": text,
            "text_lang": "ja",
            "ref_audio_path": self.ref_audio_path,
            "prompt_text": self.ref_text,
            "prompt_lang": "ja",
            "text_split_method": "cut0",
            "media_type": "wav",
            "streaming_mode": "false",
            "top_k": "5",
            "top_p": "1",
            "temperature": "1",
            "speed_factor": str(self.speed_factor),
        }
        url = self.url + "/tts?" + urllib.parse.urlencode(params)
        try:
            with urllib.request.urlopen(url, timeout=300) as res:
                return res.read()
        except urllib.error.HTTPError as e:
            raise TTSError(f"GPT-SoVITS エラー: {e.read().decode(errors='replace')}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise TTSError(f"GPT-SoVITS 接続失敗: {e}") from e

    def health_url(self) -> str | None:
        return self.url + "/tts?text=x"


class IrodoriTTS(TTSBackend):
    """Irodori-TTS-Server(OpenAI 互換 POST /v1/audio/speech)バックエンド。

    voices/ に置いた参照音声のファイル名(拡張子なし)を voice に指定するとクローンする。
    絵文字によるスタイル制御に対応しているため、感情タグをそのまま渡せる。
    """

    def __init__(self, cfg):
        self.url = cfg.get("url", "http://127.0.0.1:8088").rstrip("/")
        self.model = cfg.get("model", "irodori-tts")
        self.voice = cfg["voice"]
        self.response_format = cfg.get("response_format", "wav")
        self.api_key = cfg.get("api_key")
        self.extra = cfg.get("extra_body", {})  # num_steps, duration_scale 等の追加パラメータ
        self.audio_ext = self.response_format

    def synthesize(self, text: str) -> bytes:
        payload = {
            "model": self.model,
            "input": text,
            "voice": self.voice,
            "response_format": self.response_format,
        }
        payload.update(self.extra)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.url + "/v1/audio/speech",
            data=json.dumps(payload).encode(),
            headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as res:
                return res.read()
        except urllib.error.HTTPError as e:
            raise TTSError(f"Irodori-TTS エラー: {e.read().decode(errors='replace')}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise TTSError(f"Irodori-TTS 接続失敗: {e}") from e

    def health_url(self) -> str | None:
        return self.url + "/health"


class KokoroTTS(TTSBackend):
    """Kokoro-FastAPI(OpenAI 互換 POST /v1/audio/speech)バックエンド。

    Kokoro-82M は 82M パラメータの軽量 TTS で、GPU なし(CPU)でも実用速度で回る。
    Irodori と違ってボイスクローンはせず、あらかじめ用意された名前付きボイスを使う。
    日本語ボイスは jf_alpha / jf_gongitsune / jf_nezumi / jf_tebukuro(女性)、
    jm_kumo(男性)で、voice にそのファイル名を指定する。
    OpenAI 互換 API なので、話速は extra_body の {"speed": 1.1} で微調整できる。
    """

    def __init__(self, cfg):
        self.url = cfg.get("url", "http://127.0.0.1:8880").rstrip("/")
        self.model = cfg.get("model", "kokoro")
        self.voice = cfg.get("voice", "jf_alpha")
        self.response_format = cfg.get("response_format", "wav")
        self.api_key = cfg.get("api_key")
        self.extra = cfg.get("extra_body", {})  # speed, lang_code 等の追加パラメータ
        self.audio_ext = self.response_format

    def synthesize(self, text: str) -> bytes:
        payload = {
            "model": self.model,
            "input": text,
            "voice": self.voice,
            "response_format": self.response_format,
        }
        payload.update(self.extra)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.url + "/v1/audio/speech",
            data=json.dumps(payload).encode(),
            headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as res:
                return res.read()
        except urllib.error.HTTPError as e:
            raise TTSError(f"Kokoro エラー: {e.read().decode(errors='replace')}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise TTSError(f"Kokoro 接続失敗: {e}") from e

    def health_url(self) -> str | None:
        return self.url + "/health"


class StyleBertVITS2TTS(TTSBackend):
    """Style-Bert-VITS2 server_fastapi(GET /voice)バックエンド。

    囁き声は、囁きヌルモデルをマージして作った専用モデルを model_name に指定して出す。
    style / style_weight / noise / noisew / length で息っぽさや話速を微調整できる。
    """

    audio_ext = "wav"

    def __init__(self, cfg):
        self.url = cfg.get("url", "http://127.0.0.1:5000").rstrip("/")
        self.model_name = cfg["model_name"]
        self.style = cfg.get("style", "Neutral")
        self.style_weight = cfg.get("style_weight", 1.0)
        self.length = cfg.get("length", 1.0)
        self.noise = cfg.get("noise", 0.6)
        self.noisew = cfg.get("noisew", 0.8)
        self.sdp_ratio = cfg.get("sdp_ratio", 0.2)
        self.speaker_id = cfg.get("speaker_id", 0)

    def synthesize(self, text: str) -> bytes:
        params = {
            "text": text,
            "model_name": self.model_name,
            "speaker_id": self.speaker_id,
            "language": "JP",
            "style": self.style,
            "style_weight": self.style_weight,
            "length": self.length,
            "noise": self.noise,
            "noisew": self.noisew,
            "sdp_ratio": self.sdp_ratio,
            "auto_split": "false",
        }
        url = self.url + "/voice?" + urllib.parse.urlencode(params)
        try:
            with urllib.request.urlopen(url, timeout=300) as res:
                return res.read()
        except urllib.error.HTTPError as e:
            raise TTSError(f"Style-Bert-VITS2 エラー: {e.read().decode(errors='replace')}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise TTSError(f"Style-Bert-VITS2 接続失敗: {e}") from e

    def health_url(self) -> str | None:
        return self.url + "/status"


# ============================================================ ファクトリ

LLM_BACKENDS = {
    "ollama": OllamaLLM,
    "openai": OpenAICompatLLM,
    "claude-cli": ClaudeCLILLM,
}

TTS_BACKENDS = {
    "gpt-sovits": GPTSoVITSTTS,
    "irodori": IrodoriTTS,
    "kokoro": KokoroTTS,
    "style-bert-vits2": StyleBertVITS2TTS,
}


def make_llm(cfg) -> LLMBackend:
    name = cfg.get("backend", "ollama")
    if name not in LLM_BACKENDS:
        raise LLMError(f"未知の LLM バックエンド: {name}(利用可能: {list(LLM_BACKENDS)})")
    return LLM_BACKENDS[name](cfg)


def make_tts(cfg) -> TTSBackend:
    name = cfg.get("backend", "irodori")
    if name not in TTS_BACKENDS:
        raise TTSError(f"未知の TTS バックエンド: {name}(利用可能: {list(TTS_BACKENDS)})")
    return TTS_BACKENDS[name](cfg)
