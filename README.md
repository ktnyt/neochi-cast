# neochi-cast

ローカル LLM とボイスクローン TTS を組み合わせた、無限に流れ続ける AI ラジオ。

「ランダムな話題を選定」→「台本を順次生成」→「文ごとに音声合成」→「順次再生」を延々とループします。**LLM と TTS はどちらも差し替え可能**な設計です。

## 構成

| 役割 | 既定の実装 | 差し替え候補 |
|------|-----------|-------------|
| 文章生成 | LFM2.5-1.2B-JP (ollama) | OpenAI 互換サーバー(llama.cpp / vLLM / LM Studio)、Claude Code CLI |
| 音声合成 | [Irodori-TTS-500M-v3](https://huggingface.co/Aratako/Irodori-TTS-500M-v3)(ゼロショットボイスクローン、MPS) | GPT-SoVITS v2、Style-Bert-VITS2 |
| 再生 | afplay(macOS 標準) | 任意の `play_cmd` |

### プラガブル設計

`backends.py` に LLM / TTS の抽象インターフェースと実装があり、`config.json` の `backend` キーで選びます。新しいモデルを足すときは、対応するクラスを追加して `LLM_BACKENDS` / `TTS_BACKENDS` に登録するだけです。neochi-cast 本体はインターフェースにしか依存しません。

- LLM: `chat(messages) -> str` を実装
- TTS: `synthesize(text) -> bytes`(wav 等の音声バイト列)を実装

### パイプライン

プロデューサー / フィーダー / TTS ワーカー / プレイヤーの4スレッド構成です。

```
producer ──(ready_q, Semaphore=episodes_ahead)──> feeder ──(sentence_q)──> tts_worker ──(play_q)──> player
  エピソード単位で台本を先行生成                     文単位に分解            文ごとに音声合成          順次再生
```

- エピソードは `episodes_ahead` 本(既定2)まで先行生成し、1本読み終えるごとに次の生成を解禁します。
- 起動後の1本目だけは台本の完成を待たず、セクションが書き上がった端から文単位で流して再生を始めます。起動直後の無音時間が「台本1本分」から「最初のセクション1つ分」に縮みます。
- 合成済み音声は `play_q`(深さ `audio_buffer`)に貯め、`prebuffer` 文たまるまで再生を始めません。途中で尽きたら再バッファリングします。Irodori-TTS-v3 は M1 Pro の MPS で拡散ステップ数を既定40から **24 に減らして** RTF ≈ 0.67(6.76秒の音声を約4.5秒で生成)で回るため、声質を保ったまま途切れず流れ続けます。

> **軽量化メモ**: M1 Pro でリアルタイム・Irodori 級音質・より軽量、を満たす別モデルは実測では見つかりませんでした(Style-Bert-VITS2=軽いが声質で不採用、MLX Irodori/Qwen3-TTS=同品質だと RTF>1、Fish S1-mini=RTF≫1)。結局、Irodori のまま `num_steps` を 24 に落とすのが最良の軽量化でした。値は `tts.extra_body.num_steps` で調整できます(16 でさらに高速だが音質低下、40 で最高音質)。

## セットアップ

必要なもの: macOS(既定の再生コマンド `afplay` を使う場合)、Python 3.10 以上、[uv](https://docs.astral.sh/uv/)、[ollama](https://ollama.com/)。

```bash
git clone https://github.com/ktnyt/neochi-cast.git
cd neochi-cast

# TTS サーバー(Irodori-TTS-Server)をリポジトリ直下に用意する
git clone https://github.com/Aratako/Irodori-TTS-Server.git irodori-server
(cd irodori-server && uv sync)

# LLM モデルを取得する
ollama pull hf.co/LiquidAI/LFM2.5-1.2B-JP-GGUF:Q8_0

# クローンしたい声の 5〜10 秒のクリーンな wav を置く(後述の「声の差し替え」参照)
cp /path/to/myvoice.wav irodori-server/voices/myvoice.wav
```

初回の `./run.sh` で `config.example.json` が `config.json` にコピーされるので、`tts.voice` を置いた音声のファイル名(拡張子なし)に合わせてください。

## 起動

```bash
./run.sh                 # ollama / TTS サーバーを必要なら起動し、無限ループ開始
./run.sh --limit 3       # 3エピソード読み上げたら自動終了(0 = 無限)
```

停止は Ctrl-C(または `pkill -f neochi_cast.py`)。

> **Irodori-TTS サーバーは初回起動時にモデル(約 500M)を Hugging Face からダウンロードし、最初の1文だけロードのため数分かかります**。2文目以降は等倍速です。

## 設定 (config.json)

`config.example.json` をコピーして使います。

```json
{
  "llm":  { "backend": "ollama",  "model": "...", "url": "http://127.0.0.1:11434" },
  "tts":  { "backend": "irodori", "url": "http://127.0.0.1:8088", "voice": "myvoice", "extra_body": { "num_steps": 24 } },
  "script": { "target_chars": 3200, "sections": 5 },
  "play_cmd": ["afplay"]
}
```

主なつまみ:

- `limit`: 読み上げるエピソード本数。0 で無限(CLI の `--limit N` が優先)
- `tts.extra_body.num_steps`: 音質と速度のトレードオフ(16/24/40)
- `prebuffer`: 再生開始・再開時に貯める音声文数(大=淀みにくいが開始が遅い)
- `audio_buffer`: 合成済み音声の先行バッファ深さ
- `episodes_ahead`: エピソード先行生成本数
- `script.sections` / `target_chars`: 台本の長さ

### LLM バックエンド

- **`ollama`**: `model`, `url`, `num_ctx`
- **`openai`**(OpenAI 互換): `model`, `url`, `api_key`
- **`claude-cli`**: [Claude Code](https://claude.com/claude-code) の `claude -p` を非対話で呼ぶ。`model`(例 `haiku`), `timeout`

### TTS バックエンド

- **`irodori`**([Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server), OpenAI 互換):
  - `voice` — `irodori-server/voices/` に置いた参照音声のファイル名(拡張子なし)
  - `response_format` — `wav` / `mp3` / `flac` など(既定 `wav`)
  - `extra_body` — `{"num_steps": 32, "duration_scale": 1.0}` のような追加パラメータ(任意)
- **`gpt-sovits`**([GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) api_v2): `url`, `ref_audio_path`(相対可), `ref_text`, `speed_factor`。`gpt-sovits/` にセットアップして使う(`tts_infer.yaml` 参照)
- **`style-bert-vits2`**([Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) server_fastapi): `url`, `model_name`, `style`, `length` など。`sbv2/` にセットアップして使う

## 声の差し替え(ボイスクローン)

1. クローンしたい声の **5〜10 秒**のクリーンなサンプル(wav、BGM なし)を用意する
2. `irodori-server/voices/` に置く(例 `myvoice.wav`)
3. `config.json` の `tts.voice` を拡張子なしのファイル名(`myvoice`)にする
4. neochi_cast.py を再起動する(TTS サーバーの再起動は不要)

> **注意**: クローンする声は、自分の声か、利用許諾を得た声のみを使ってください。Irodori-TTS はライセンスに加えて「本人の同意なきなりすまし禁止」を倫理規約として明記しています。

## 出力先の変更

`afplay` はシステムのデフォルト出力に再生します。別デバイス(仮想オーディオデバイス等)へ流したい場合は、`sox` を使って `config.json` に例えば次のように書きます。

```json
"play_cmd": ["sh", "-c", "AUDIODEV='BlackHole 2ch' play -q \"$0\""]
```

macOS 以外では `play_cmd` を環境の再生コマンド(`aplay`, `paplay` 等)に差し替えれば動きます。

## ログ

- 生成された台本は `logs/epNNNN.txt` に保存されます(音声は保存しません)
- 各サーバーのログは `logs/irodori_server.log` / `logs/ollama.log` など

## ライセンス

MIT License。ただし各バックエンドのモデル・サーバー(Irodori-TTS, GPT-SoVITS, Style-Bert-VITS2, LFM2.5 等)にはそれぞれのライセンスと利用規約があります。特にボイスクローンの利用条件は各モデルの規約に従ってください。
