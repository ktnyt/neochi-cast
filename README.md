# neochi-cast

ローカル LLM とボイスクローン TTS を組み合わせた、無限に流れ続ける AI ラジオ。

「ランダムな話題を選定」→「台本を順次生成」→「文ごとに音声合成」→「順次再生」を延々とループします。**LLM と TTS はどちらも差し替え可能**な設計です。

## 構成

| 役割 | 既定の実装 | 差し替え候補 |
|------|-----------|-------------|
| 文章生成 | LFM2.5-1.2B-JP (ollama) | OpenAI 互換サーバー(llama.cpp / vLLM / LM Studio)、Claude Code CLI |
| 音声合成 | [Irodori-TTS-500M-v3](https://huggingface.co/Aratako/Irodori-TTS-500M-v3)(ゼロショットボイスクローン、MPS) | [Kokoro-82M](https://github.com/hexgrad/kokoro)(CPU で動く軽量構成)、任意(`backends.py` に実装を追加) |
| 再生 | afplay(macOS 標準) | 任意の `play_cmd` |

> **おすすめの構成**: 現状もっとも品質が高いのは、**文章生成に Claude(haiku)、音声合成に Irodori のボイスクローン**を使う組み合わせです。台本の自然さと声質のバランスが最良でした。設定は LLM を `claude-cli`(`model = "haiku"`)、TTS を `irodori`(クローン元の音声を指定)にします。ローカル完結にこだわらない場合はこの構成を推奨します。軽さを優先するなら Kokoro-82M(CPU)への差し替えも可能です。

### プラガブル設計

`backends.py` に LLM / TTS の抽象インターフェースと実装があり、`config.toml` の `backend` キーで選びます。新しいモデルを足すときは、対応するクラスを追加して `LLM_BACKENDS` / `TTS_BACKENDS` に登録するだけです。neochi-cast 本体はインターフェースにしか依存しません。

- LLM: `chat(messages) -> str` を実装
- TTS: `synthesize(text) -> bytes`(wav 等の音声バイト列)を実装

### パイプライン

プロデューサー / フィーダー / TTS ワーカー / プレイヤーの4スレッド構成です。

```
producer ──(ready_q, Semaphore=episodes_ahead)──> feeder ──(sentence_q)──> tts_worker ──(play_q)──> player
  セクションが書けた端から順次生成                   文単位に分解            文ごとに音声合成          順次再生
```

- エピソードは `episodes_ahead` 本(既定2)まで先行生成し、1本読み終えるごとに次の生成を解禁します。
- どのエピソードも台本の完成を待たず、セクションが書き上がった端から文単位で流して再生を始めます。無音になりうる時間が「台本1本分」から「最初のセクション1つ分」に縮みます。生成が途中で失敗した場合は、そこまでに書けた分で打ち切られたエピソードがそのまま流れます(渡す前の失敗はリトライ)。
- 合成済み音声は `play_q`(深さ `audio_buffer`)に貯め、`prebuffer` 文たまるまで再生を始めません。途中で尽きたら再バッファリングします。Irodori-TTS-v3 は M1 Pro の MPS で拡散ステップ数を既定40から **24 に減らして** RTF ≈ 0.67(6.76秒の音声を約4.5秒で生成)で回るため、声質を保ったまま途切れず流れ続けます。

> **軽量化メモ**: M1 Pro でリアルタイム・Irodori 級音質・より軽量、を満たす別モデルは実測では見つかりませんでした(Style-Bert-VITS2=軽いが声質で不採用、MLX Irodori/Qwen3-TTS=同品質だと RTF>1、Fish S1-mini=RTF≫1)。結局、Irodori のまま `num_steps` を 24 に落とすのが最良の軽量化でした。値は `tts.extra_body.num_steps` で調整できます(16 でさらに高速だが音質低下、40 で最高音質)。

### 軽量構成(Kokoro-82M)

音質より動作の軽さを優先したい場合は、TTS を [Kokoro-82M](https://github.com/hexgrad/kokoro) に差し替えられます。82M パラメータの小型モデルで、GPU なし(CPU)でも実用速度で回るのが利点です。トレードオフは、日本語の声質が Irodori より落ちること、ボイスクローンには対応せず、あらかじめ用意された名前付きボイスから選ぶことの2点です。

サーバーは OpenAI 互換 API を話す [Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) の CPU 版 Docker イメージを使います。`config.toml` の `[tts]` の `backend` を `kokoro` にすると、`run.sh` がイメージを起動します(Docker が必要)。`config.example.toml` に設定例をコメントで載せてあるので、該当ブロックのコメントを外すだけで切り替わります。

```toml
[tts]
backend         = "kokoro"
url             = "http://127.0.0.1:8880"
voice           = "jf_alpha"   # 下表のボイスから選ぶ
response_format = "wav"
[tts.extra_body]
speed = 1.0                     # 話速(任意)
```

日本語ボイスは次の5種類です。`voice` にファイル名を指定します。

| voice | 性別 | 品質 |
|-------|------|------|
| `jf_alpha` | 女性 | C+ |
| `jf_gongitsune` | 女性 | C |
| `jf_tebukuro` | 女性 | C |
| `jf_nezumi` | 女性 | C- |
| `jm_kumo` | 男性 | C- |

「品質」は Kokoro 公式モデルカード([VOICES.md](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md))が付けたグレードで、学習データの品質と量の見積もりです(合成音声の聴感を実測したものではありません)。作者自身が主観的と断っているので、あくまで相対的な目安です。

## セットアップ

必要なもの: macOS(既定の再生コマンド `afplay` を使う場合)、Python 3.11 以上(設定を TOML で読むため。3.10 以下は `pip install tomli` が必要)、[uv](https://docs.astral.sh/uv/)、[ollama](https://ollama.com/)。軽量構成(Kokoro)を使う場合は [Docker](https://www.docker.com/) も必要です(uv での TTS サーバーセットアップは不要になります)。

TTS サーバー([Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server))は submodule として同梱しています。`--recursive` で取得してください。

```bash
git clone --recursive https://github.com/ktnyt/neochi-cast.git
cd neochi-cast
# すでに clone 済みなら: git submodule update --init

# TTS サーバーの依存をセットアップする
(cd irodori-server && uv sync)

# LLM モデルを取得する
ollama pull hf.co/LiquidAI/LFM2.5-1.2B-JP-GGUF:Q8_0

# クローンしたい声の 5〜10 秒のクリーンな wav を置く(後述の「声の差し替え」参照)
cp /path/to/myvoice.wav irodori-server/voices/myvoice.wav
```

初回の `./run.sh` で `config.example.toml` が `config.toml` にコピーされるので、`[tts]` の `voice` を置いた音声のファイル名(拡張子なし)に合わせてください。

## 起動

```bash
./run.sh                 # ollama / TTS サーバーを必要なら起動し、無限ループ開始
./run.sh --limit 3       # 3エピソード読み上げたら自動終了(0 = 無限)
```

停止は Ctrl-C(または `pkill -f neochi_cast.py`)。

> **Irodori-TTS サーバーは初回起動時にモデル(約 500M)を Hugging Face からダウンロードし、最初の1文だけロードのため数分かかります**。2文目以降は等倍速です。

### 台本音読モード

`--read` を付けると、LLM で台本を生成する代わりに、**与えた台本を文ごとに区切って音読して終了**します。TTS の設定(声・バックエンド)はそのまま使うので、生成モードと同じ声で読み上げます。

```bash
./run.sh --read daihon.txt              # ファイルの台本を音読
cat daihon.txt | ./run.sh --read        # 標準入力から音読
echo "言葉の選び方には気をつけないとね。" | ./run.sh --read -
```

- 台本は生成モードと同じ前処理(記号・絵文字の除去、指示の復唱の除去、重複文の除去)をかけてから、句点で文に分割します。
- 音読モードでは LLM を使わないため、`run.sh` は ollama を起動しません(TTS サーバーは必要なら起動します)。

## 設定 (config.toml)

`config.example.toml` をコピーして使います(`run.sh` が無ければ自動でコピーします)。TOML なので `#` でコメントを書けます。`config.example.toml` には各バックエンドの設定例をコメントで載せてあるので、使いたいブロックのコメントを外して既定のブロックを消せば切り替わります。

```toml
limit          = 0            # 0 で無限(CLI の --limit N が優先)
prebuffer      = 6            # 再生開始・再開時に貯める音声文数
episodes_ahead = 2            # エピソード先行生成本数
audio_buffer   = 12           # 合成済み音声の先行バッファ深さ
play_cmd       = ["afplay"]

[llm]
backend = "ollama"
model   = "..."
url     = "http://127.0.0.1:11434"

[tts]
backend = "irodori"
url     = "http://127.0.0.1:8088"
voice   = "myvoice"
[tts.extra_body]
num_steps = 24                # 音質と速度のトレードオフ(16/24/40)

[script]
target_chars = 3200
sections     = 5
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
- **`claude-cli`**: [Claude Code](https://claude.com/claude-code) の `claude -p` を非対話で呼ぶ。ローカルの ollama とは別に haiku 等のクラウドモデルを使いたいときに指定します。
  - `model` — 例 `haiku` / `sonnet`
  - `timeout` — 秒(既定 180)
  - `bin` — `claude` 実行ファイル(PATH が通っていれば省略可)
  - `extra_args` — 既定 `["--max-turns", "1"]`(単発生成に寄せる)
  - 前提: `claude` が使えること。プロンプトは標準入力で渡し、`--setting-sources ""` で settings.json を読まずに呼びます。`max_tokens` / `temperature` は CLI 側に該当オプションが無いため無視され、長さはプロンプト文で指示します。

  ```toml
  [llm]
  backend = "claude-cli"
  model   = "haiku"
  timeout = 180
  ```

### TTS バックエンド

既定は **`irodori`**([Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server), OpenAI 互換)です。

- `voice` — `irodori-server/voices/` に置いた参照音声のファイル名(拡張子なし)
- `response_format` — `wav` / `mp3` / `flac` など(既定 `wav`。圧縮形式には FFmpeg が必要)
- `extra_body` — `{"num_steps": 32, "duration_scale": 1.0}` のような追加パラメータ(任意)

**`kokoro`**([Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI), OpenAI 互換)は CPU で動く軽量構成です(「[軽量構成(Kokoro-82M)](#軽量構成kokoro-82m)」参照)。

- `voice` — 名前付きボイス(日本語なら `jf_alpha` 等。ボイスクローンはしない)
- `url` — Kokoro-FastAPI のベース URL(既定 `http://127.0.0.1:8880`)
- `response_format` — `wav` / `mp3` など(既定 `wav`)
- `extra_body` — `{"speed": 1.1}` のような追加パラメータ(任意)

別の TTS を使いたい場合は、`TTSBackend` を実装したクラスを `backends.py` の `TTS_BACKENDS` に登録します(「プラガブル設計」参照)。

## 声の差し替え(ボイスクローン)

1. クローンしたい声の **5〜10 秒**のクリーンなサンプル(wav、BGM なし)を用意する
2. `irodori-server/voices/` に置く(例 `myvoice.wav`)
3. `config.toml` の `[tts]` の `voice` を拡張子なしのファイル名(`myvoice`)にする
4. neochi_cast.py を再起動する(TTS サーバーの再起動は不要)

> **注意**: クローンする声は、自分の声か、利用許諾を得た声のみを使ってください。Irodori-TTS はライセンスに加えて「本人の同意なきなりすまし禁止」を倫理規約として明記しています。

## 出力先の変更

`afplay` はシステムのデフォルト出力に再生します。別デバイス(仮想オーディオデバイス等)へ流したい場合は、`sox` を使って `config.toml` に例えば次のように書きます。

```toml
play_cmd = ["sh", "-c", "AUDIODEV='BlackHole 2ch' play -q \"$0\""]
```

macOS 以外では `play_cmd` を環境の再生コマンド(`aplay`, `paplay` 等)に差し替えれば動きます。

## ログ

- 生成された台本は `logs/epNNNN.txt` に保存されます(音声は保存しません)
- 各サーバーのログは `logs/irodori_server.log` / `logs/ollama.log` など

## ライセンス

MIT License。ただし利用する LLM / TTS のモデル・サーバー(既定では Irodori-TTS, LFM2.5 等)にはそれぞれのライセンスと利用規約があります。特にボイスクローンの利用条件は各モデルの規約に従ってください。
