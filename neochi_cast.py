#!/usr/bin/env python3
"""neochi-cast — ローカル LLM + ボイスクローン TTS による無限ラジオ生成ループ。

「ランダムな話題を選定」→「台本を順次生成」→「文ごとに音声生成」→「順次再生」
を延々と繰り返す。LLM と TTS は backends.py で差し替え可能(config.toml で選択)。

台本はエピソード単位で丸ごと先行生成する(episodes_ahead 本まで)。ただし初回の
一本だけは、セクションが書き上がった端から文単位で流して再生を始める「順次再生」で、
起動直後の無音時間を最初のセクション1つ分の生成時間に短縮している。
"""

import argparse
import os
import queue
import random
import re
import signal
import sys
import subprocess
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.request

try:
    import tomllib  # Python 3.11+ 標準
except ModuleNotFoundError:  # 3.10 以下は `pip install tomli` が必要
    import tomli as tomllib

import backends

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.toml")
LOG_DIR = os.path.join(BASE_DIR, "logs")

shutdown = threading.Event()


def load_config():
    if not os.path.exists(CONFIG_PATH):
        sys.exit("config.toml がありません。config.example.toml をコピーして編集してください。")
    with open(CONFIG_PATH, "rb") as f:
        cfg = tomllib.load(f)
    # GPT-SoVITS バックエンドは絶対パスの参照音声を要求するので解決しておく
    tts = cfg.get("tts", {})
    ref = tts.get("ref_audio_path")
    if ref and not os.path.isabs(ref):
        tts["ref_audio_path"] = os.path.join(BASE_DIR, ref)
    return cfg


def log(tag, msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [{tag}] {msg}", flush=True)


def put_interruptible(q, item):
    """キューが一杯でも shutdown を監視しながら投入する。

    満杯でブロックし続けると停止シグナルを受けても抜けられないため、
    タイムアウト付きで繰り返し、shutdown 時は False を返して中断させる。
    """
    while not shutdown.is_set():
        try:
            q.put(item, timeout=1)
            return True
        except queue.Full:
            continue
    return False


# --------------------------------------------------------------- 話題とプロンプト

SEED_WORDS = [
    "深海", "発酵", "路面電車", "香辛料", "睡眠", "火山", "古地図", "缶詰", "渡り鳥", "暗号",
    "喫茶店", "隕石", "醤油", "灯台", "忍者", "貨幣", "苔", "オーロラ", "活版印刷", "納豆",
    "砂漠", "時計", "折り紙", "地下鉄", "雷", "温泉", "海賊", "漬物", "望遠鏡", "祭り",
    "洞窟", "蜂蜜", "航海", "花火", "図書館", "氷河", "商店街", "宇宙食", "城", "麺",
    "電池", "化石", "橋", "茶道", "羅針盤", "銭湯", "竹", "鉱山", "人形劇", "方言",
    "パン", "登山", "無人島", "看板", "獅子舞", "運河", "気球", "囲碁", "漆器", "梅雨",
    "サーカス", "水族館", "路地裏", "風鈴", "製鉄", "遊牧民", "写本", "干潟", "屋台", "雪像",
    "自動販売機", "巨木", "港", "凧", "染物", "天文台", "牧場", "市場", "石畳", "疫病史",
    "回転寿司", "エレベーター", "地衣類", "編み物", "鉄道模型", "塩", "鏡", "遺跡", "口笛", "羊",
]

TOPIC_ANGLES = ["歴史", "科学", "文化", "意外な雑学", "未来予想", "旅", "暮らしとの関わり", "経済", "技術のしくみ", "人物伝"]


def pick_topic(llm, history, script_cfg, broadcast_no):
    seeds = random.sample(SEED_WORDS, 2)
    angle = random.choice(TOPIC_ANGLES)
    avoid = "、".join(history[-10:]) if history else "なし"
    prompt = (
        # 冒頭にランダムな配信番号を振ることで、毎回わずかに文脈を変え、
        # 似たテーマが連続して選ばれるのを防ぐ。番号自体は内部管理用で、
        # 話題・タイトルには絶対に含めないよう明示する。
        f"[配信番号: {broadcast_no}] ※この番号は内部管理用です。話題やタイトルには絶対に含めないでください。\n\n"
        f"あなたはラジオ番組の放送作家です。キーワード「{seeds[0]}」「{seeds[1]}」の少なくとも一方と、"
        f"切り口「{angle}」を組み合わせて、10分間の一人語りポッドキャストの話題を1つ考えてください。\n"
        f"最近扱った話題(重複禁止): {avoid}\n"
        "出力は話題のタイトルのみを1行、30字以内。数字の配信番号やキーワードのラベルは書かず、記号や絵文字も使わないこと。"
    )
    # Thinking 系モデルは回答前に思考トークンを消費するので上限を大きめに取る
    topic = llm.chat([{"role": "user", "content": prompt}], max_tokens=script_cfg.get("topic_tokens", 64))
    # 空行や余分な行を除き、最初の中身のある行をタイトルとして採用
    lines = [sanitize(l) for l in topic.splitlines()]
    lines = [l for l in lines if l]
    topic = (lines[0] if lines else "")[:40]
    # 保険: 配信番号がタイトルに漏れていたら取り除く
    topic = re.sub(rf"\b0*{broadcast_no}\b", "", topic)
    topic = re.sub(r"\s{2,}", " ", topic).strip("　 、-–—:：")
    return topic or f"{seeds[0]}の{angle}"


def iter_script(llm, topic, script_cfg):
    """台本をセクション単位で順次生成し、確定した文を一つずつ yield するジェネレータ。

    アウトラインを先に引いてから各セクションを書く。セクションが1つ書き上がるごとに
    文へ分割して即座に返すので、呼び出し側は続きの生成を待たずに音声化を始められる。
    """
    n_sections = script_cfg.get("sections", 5)
    target = script_cfg.get("target_chars", 3200)

    outline_prompt = (
        f"一人語りポッドキャスト「{topic}」の構成案を作ってください。"
        f"導入からまとめまで{n_sections}つのセクション見出しを、1行に1つずつ、番号付きで出力。"
        "見出しのみ、各20字以内。"
    )
    outline_raw = llm.chat([{"role": "user", "content": outline_prompt}], max_tokens=script_cfg.get("outline_tokens", 256), temperature=0.7)
    sections = [re.sub(r"^[\s\d\.\)．、:：#*-]+", "", l).strip() for l in outline_raw.splitlines()]
    sections = [s for s in sections if s][:n_sections]
    if len(sections) < 3:
        sections = ["導入", "本題その一", "本題その二", "意外な視点", "まとめ"][:n_sections]
    log("script", f"構成: {' / '.join(sections)}")

    written = []  # これまでに書いたセクション本文(末尾を次の入力に渡すため)
    total_chars = 0
    for i, sec in enumerate(sections):
        if shutdown.is_set():
            return
        pos = "冒頭の挨拶と導入" if i == 0 else ("締めくくりの挨拶" if i == len(sections) - 1 else "本編")
        prev_tail = written[-1][-200:] if written else "(まだ無し)"
        prompt = (
            f"あなたは一人語りラジオのパーソナリティです。番組の話題は「{topic}」。\n"
            f"いまから台本のセクション「{sec}」({pos})の語りを書いてください。\n"
            f"直前の語りの末尾: {prev_tail}\n"
            "条件:\n"
            "- 話し言葉の「です・ます」調で、リスナーに語りかける自然な独白にする\n"
            "- 前置き・見出し・メタ発言(「台本をお作りします」等)は書かず、いきなり本文の語りから始める\n"
            "- 600〜700字程度\n"
            "- 見出し・箇条書き・記号・絵文字・英単語の乱用は禁止。地の文のみ\n"
            "- 数字はなるべく漢数字か読み下しで書く\n"
            "- 前のセクションと自然につながるようにし、挨拶の繰り返しはしない"
        )
        part = sanitize(llm.chat([{"role": "user", "content": prompt}], max_tokens=script_cfg.get("section_tokens", 1400)))
        part = strip_meta_preamble(part)
        written.append(part)
        total_chars += len(part)
        log("script", f"セクション {i+1}/{len(sections)} 生成完了 (累計 {total_chars} 字)")
        for sent in split_sentences(part):
            yield sec, sent
        if total_chars >= target and i >= len(sections) - 1:
            break


# ------------------------------------------------------------------- text util

_KEEP = re.compile(
    r"[^぀-ヿ一-鿿々〆ー"  # かな・漢字・々〆ー
    r"0-9A-Za-z0-9Ａ-Ｚａ-ｚ"
    r"。、!?！？・\s]"
)


def sanitize(text):
    """TTS に流せない記号・絵文字・マークダウンを除去する。"""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[*#>`_~\[\]()（）「」『』【】\"'“”]", "", text)
    text = _KEEP.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


# メタ前置き(指示の復唱)と判定する表現。本文の語りには現れにくい語のみを列挙する。
# 例: 「冒頭の挨拶と導入セクションの台本をお作りします。」「承知しました。」
_META_PREAMBLE = re.compile(
    r"台本|セクション|スクリプト|原稿|パーソナリティとして"
    r"|承知(いた)?しました|かしこまりました|了解(いた)?しました"
    r"|お?(作り|書き)(いた)?します|(作成|執筆|生成)(いた)?します"
    r"|以下(が|に|の)"
)


def strip_meta_preamble(text):
    """LLM がセクション本文の冒頭に混ぜる指示の復唱を取り除く。

    先頭からメタ発言らしい文が続く限り落とし、最初の本文らしい文以降を返す。
    途中の文には触れない(本文中の偶然の一致で語りを削らないため)。
    """
    sentences = re.split(r"(?<=[。!?！？])\s*", text)
    dropped = 0
    while sentences:
        first = sentences[0].strip()
        if first and _META_PREAMBLE.search(first):
            log("filter", f"メタ前置きを除去: {first[:40]}")
            sentences.pop(0)
            dropped += 1
        else:
            break
    return "".join(sentences).strip() if dropped else text


def split_sentences(text):
    """句点・感嘆・疑問符で文に分割し、短すぎる断片は次の文と結合する。"""
    raw = re.split(r"(?<=[。!?！？])\s*", text.replace("\n", ""))
    sentences, buf = [], ""
    for s in raw:
        s = s.strip()
        if not s:
            continue
        buf += s
        if len(buf) >= 12:
            sentences.append(buf)
            buf = ""
    if buf:
        if sentences and len(buf) < 6:
            sentences[-1] += buf
        else:
            sentences.append(buf)
    return sentences


# ----------------------------------------------------------------- TTS / 再生

def tts_worker(tts, sentence_q, play_q):
    while not shutdown.is_set():
        try:
            item = sentence_q.get(timeout=1)
        except queue.Empty:
            continue
        if item is None:
            break
        idx, sent, on_played = item
        for attempt in range(3):
            if shutdown.is_set():
                break
            try:
                audio = tts.synthesize(sent)
                fd, path = tempfile.mkstemp(suffix="." + tts.audio_ext, prefix="neochi-cast_")
                with os.fdopen(fd, "wb") as f:
                    f.write(audio)
                if not put_interruptible(play_q, (idx, sent, path, on_played)):
                    break
                break
            except backends.TTSError as e:
                log("tts", f"失敗 (試行{attempt+1}/3): {e}")
                time.sleep(2)
        sentence_q.task_done()


def player_worker(play_cmd, play_q, prebuffer=2, input_done=None):
    """合成済み音声を順に再生する。ただし再生開始前、および途中でバッファが尽きた
    ときは、合成済み音声が prebuffer 文たまるまで待ってから再生を続ける。

    これにより生成が一時的に遅れても細切れ再生にならず、常に prebuffer 文分の
    先行生成(安全マージン)を保ったまま流し続けられる。

    各文には on_played コールバックが付いており、その文の再生が終わった時点で呼ぶ。
    エピソードの最終文に「次のエピソード生成を解禁する」コールバックを載せることで、
    「一本目を読み終えたら次を作り始める」というエピソード単位の制御を実現する。

    input_done は「もう新しい文は来ない」ことを示す Event(limit 到達時に立つ)。
    立った後は残りが prebuffer 未満でも永久に待たず、そのまま流し切る。
    """
    buffering = True
    while not shutdown.is_set():
        if buffering:
            # prebuffer 文ぶん合成済みになるまで待つ(再生はまだ始めない)
            while play_q.qsize() < prebuffer and not shutdown.is_set():
                if input_done is not None and input_done.is_set():
                    break
                time.sleep(0.2)
            if shutdown.is_set():
                break
            log("play", f"バッファ {play_q.qsize()} 文で再生開始")
            buffering = False

        try:
            item = play_q.get(timeout=1)
        except queue.Empty:
            continue
        if item is None:
            break
        idx, sent, path, on_played = item
        log("play", f"#{idx} {sent[:42]}{'…' if len(sent) > 42 else ''}")
        try:
            subprocess.run(play_cmd + [path], check=False)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        if on_played is not None:
            on_played()
        play_q.task_done()

        # バッファが尽きたら、先行生成が prebuffer 文たまるまで再バッファリング
        if play_q.qsize() == 0:
            buffering = True


# ----------------------------------------------------------------------- main

def wait_for(name, url, timeout=300):
    if not url:
        return True
    log("init", f"{name} の起動を待機中… ({url})")
    deadline = time.time() + timeout
    while time.time() < deadline and not shutdown.is_set():
        try:
            urllib.request.urlopen(url, timeout=5)
            log("init", f"{name} OK")
            return True
        except urllib.error.HTTPError:
            # 4xx/5xx でもサーバーが応答していれば接続としては OK
            log("init", f"{name} OK")
            return True
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"{name} に接続できません: {url}")


def dedup_sentences(script_iter):
    """エピソード内で同一の文(空白正規化後)が二度出たら捨てるジェネレータ。

    導入で似た挨拶を繰り返す LLM の癖への対策。
    """
    seen = set()
    for _sec, sent in script_iter:
        key = re.sub(r"\s+", "", sent)
        if key in seen:
            log("filter", f"重複文を除去: {sent[:40]}")
            continue
        seen.add(key)
        yield sent


def iter_read_script(text):
    """与えられた台本を、生成モードと同じ前処理で文に分割する。

    sanitize(記号・絵文字・マークダウン除去)→ strip_meta_preamble(指示の復唱除去)
    → split_sentences(句点で分割)の順にかけ、(sec, sent) 形で yield する。
    (sec は使わないが dedup_sentences のインターフェースに合わせて None を返す)
    """
    part = strip_meta_preamble(sanitize(text))
    for sent in split_sentences(part):
        yield None, sent


def read_mode(tts, play_cmd, text, prebuffer, audio_buffer):
    """与えられた台本を文ごとに区切って順に音読する(LLM を使わない)。

    生成モードの tts_worker / player_worker とバッファ再生をそのまま流用する。
    producer は無く、前処理済みの文を sentence_q へ流し込むだけ。最終文の再生完了、
    または停止まで待ってから返る。
    """
    sentences = list(dedup_sentences(iter_read_script(text)))
    if not sentences:
        log("read", "読み上げる文がありません")
        return
    log("read", f"{len(sentences)} 文を読み上げます")

    audio_buffer = max(audio_buffer, prebuffer + 2)
    sentence_q = queue.Queue(maxsize=max(30, audio_buffer * 2))
    play_q = queue.Queue(maxsize=audio_buffer)
    input_done = threading.Event()  # これ以上文が来ないことを player に伝える
    done = threading.Event()        # 最終文の再生完了で立てる

    threading.Thread(target=tts_worker, args=(tts, sentence_q, play_q), daemon=True).start()
    threading.Thread(
        target=player_worker, args=(play_cmd, play_q, prebuffer, input_done), daemon=True
    ).start()

    last = len(sentences) - 1
    for i, sent in enumerate(sentences):
        if shutdown.is_set():
            break
        on_played = done.set if i == last else None  # 最終文の再生完了で done を立てる
        if not put_interruptible(sentence_q, (i + 1, sent, on_played)):
            break

    # 初期バッファ(prebuffer 文、無ければ全文)が合成できたら「以降入力なし」を通知する。
    # これで末尾が prebuffer 未満でも player が待ち続けずに流し切れる。
    target = min(prebuffer, len(sentences))
    while play_q.qsize() < target and not shutdown.is_set() and not done.is_set():
        time.sleep(0.2)
    input_done.set()

    while not done.is_set() and not shutdown.is_set():
        time.sleep(0.2)
    log("read", "読み上げ完了")


def producer_worker(llm, script_cfg, ready_q, episode_slots, history, limit=0):
    """エピソードを先行生成し続けるプロデューサー。

    episode_slots(セマフォ)により「生成済みかつ再生完了前のエピソード数」を
    上限(既定2)に抑える。再生側がエピソードを1本読み終えるとパーミットが1つ戻り、
    その時点で次のエピソード生成が始まる = 「一本目を読み終えたら三本目を作り始める」。

    どのエピソードも、台本の完成を待たずにセクション(文)が出来た端から Queue 越しに
    feeder へ流す(順次再生)。起動直後だけでなく毎回、無音になりうる時間が「台本一本の
    生成時間」から「最初のセクション1つ分」に縮む。

    ただし ready_q へ渡した後に生成が失敗した場合(handed_off=True)は、そこまでに
    出来た文で打ち切られたエピソードがそのまま流れる(feeder は None 終端で読み終える)。
    渡す前の失敗(話題選定など)はパーミットを戻してリトライする。

    limit が正なら、その本数を feeder へ渡した時点で生成を打ち切る(それ以上は
    再生されないので LLM 呼び出しの無駄になる)。
    """
    produced = 0
    while not shutdown.is_set():
        if limit and produced >= limit:
            log("producer", f"limit({limit}本)まで生成したので打ち切り")
            return
        # パーミットが空くまで shutdown を監視しつつ待つ
        while not episode_slots.acquire(timeout=1):
            if shutdown.is_set():
                return
        if shutdown.is_set():
            break
        handed_off = False  # feeder に渡した後はパーミット返却を再生側に委ねる
        try:
            no = random.randint(1000, 9999)
            topic = pick_topic(llm, history, script_cfg, no)
            history.append(topic)
            sent_q = queue.Queue()  # 生成した文を端から流すチャネル(None が終端)
            ready_q.put((no, topic, sent_q))
            handed_off = True
            try:
                for sent in dedup_sentences(iter_script(llm, topic, script_cfg)):
                    sent_q.put(sent)
            finally:
                sent_q.put(None)
        except Exception as e:
            log("error", f"エピソード生成に失敗、30秒後に再試行: {e}")
            if not handed_off:
                episode_slots.release()  # feeder に渡す前の失敗はここでパーミットを戻す
            time.sleep(30)
        if handed_off:
            produced += 1


def main():
    parser = argparse.ArgumentParser(description="ローカル LLM + TTS の無限ラジオ生成ループ")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="読み上げるエピソード本数。0 で無限に続ける(既定は config.toml の limit、無ければ 0)",
    )
    parser.add_argument(
        "--read",
        nargs="?",
        const="-",
        metavar="FILE",
        help="台本音読モード。FILE の台本を文ごとに区切って音読する(LLM は使わない)。"
        "FILE 省略時や - のときは標準入力から読む(例: cat 台本.txt | ./run.sh --read)",
    )
    args = parser.parse_args()

    cfg = load_config()
    os.makedirs(LOG_DIR, exist_ok=True)

    tts = backends.make_tts(cfg["tts"])
    play_cmd = cfg.get("play_cmd", ["afplay"])

    signal.signal(signal.SIGINT, lambda *a: shutdown.set())
    signal.signal(signal.SIGTERM, lambda *a: shutdown.set())

    # 台本音読モード: 与えられたテキストを文ごとに読み上げて終了する(LLM 不使用)。
    if args.read is not None:
        try:
            if args.read == "-":
                text = sys.stdin.read()
            else:
                with open(args.read, encoding="utf-8") as f:
                    text = f.read()
        except OSError as e:
            sys.exit(f"台本の読み込みに失敗: {e}")
        wait_for(f"TTS({cfg['tts'].get('backend')})", tts.health_url())
        read_mode(
            tts, play_cmd, text,
            cfg.get("prebuffer", 2), cfg.get("audio_buffer", 12),
        )
        log("main", "終了処理中…")
        return

    limit = args.limit if args.limit is not None else cfg.get("limit", 0)
    limit = max(0, limit)
    if limit:
        log("main", f"limit: {limit} 本のエピソードを読み上げたら終了します")

    llm = backends.make_llm(cfg["llm"])
    script_cfg = cfg.get("script", {})

    wait_for(f"LLM({cfg['llm'].get('backend')})", llm.health_url())
    wait_for(f"TTS({cfg['tts'].get('backend')})", tts.health_url())

    prebuffer = cfg.get("prebuffer", 2)            # 再生開始/再バッファリングの最低文数(安全マージン)
    episodes_ahead = cfg.get("episodes_ahead", 2)  # 先行生成しておくエピソード本数
    audio_buffer = cfg.get("audio_buffer", 12)     # 先行合成しておく音声(文)のバッファ深さ
    audio_buffer = max(audio_buffer, prebuffer + 2)
    sentence_q = queue.Queue(maxsize=max(30, audio_buffer * 2))  # TTS 待ちの文バッファ
    play_q = queue.Queue(maxsize=audio_buffer)     # 合成済み音声のバッファ(ここに貯めて淀みを防ぐ)
    ready_q = queue.Queue()                        # 生成済みエピソードの受け渡し(本数はセマフォで制限)
    episode_slots = threading.Semaphore(episodes_ahead)
    input_done = threading.Event()                 # limit 到達 = もう新しい文は来ない(player の待ち解除用)

    threading.Thread(target=tts_worker, args=(tts, sentence_q, play_q), daemon=True).start()
    threading.Thread(target=player_worker, args=(play_cmd, play_q, prebuffer, input_done), daemon=True).start()
    threading.Thread(
        target=producer_worker,
        args=(llm, script_cfg, ready_q, episode_slots, [], limit),
        daemon=True,
    ).start()

    # フィーダー: 生成済みエピソードを取り出し、文単位で TTS キューへ流す。
    # 各エピソードの最終文には「そのエピソードのパーミットを返す」コールバックを載せ、
    # 再生完了(=読み終わり)を検知して次のエピソード生成を解禁する。
    #
    # エピソードの文は Queue(生成中に順次届く。None が終端)で受け取る。全エピソード
    # がこの順次ストリーミングで流れる(list は先行生成済みを渡す防御的フォールバック)。
    # どちらの場合も最終文が尽きるまで確定しないため、1文保持して遅らせて送り、尽きた
    # 時点で最後の文にコールバックを載せる。

    def iter_episode_sentences(source):
        if isinstance(source, list):
            yield from source
            return
        while not shutdown.is_set():
            try:
                sent = source.get(timeout=1)
            except queue.Empty:
                continue
            if sent is None:
                return
            yield sent

    episode = 0
    idx = 0
    while not shutdown.is_set():
        try:
            item = ready_q.get(timeout=1)
        except queue.Empty:
            continue
        if item is None:
            break
        no, topic, source = item
        episode += 1
        is_final = bool(limit) and episode >= limit
        log("topic", f"=== エピソード {episode}(配信番号 {no}): {topic} ===")

        released = {"done": False}

        def release_once(_slots=episode_slots, _flag=released, _final=is_final):
            # 最終文の再生完了時に一度だけパーミットを返す(次エピソードの生成を解禁)。
            # limit 本目なら、読み上げ完了 = 番組終了なのでここで shutdown する。
            if not _flag["done"]:
                _flag["done"] = True
                _slots.release()
                if _final:
                    log("main", f"limit({limit}本)の読み上げが完了しました")
                    shutdown.set()

        pending = None  # 1文遅らせて送るための保持バッファ
        with open(os.path.join(LOG_DIR, f"ep{episode:04d}.txt"), "w", encoding="utf-8") as f:
            f.write(f"# [{no}] {topic}\n\n")
            for sent in iter_episode_sentences(source):
                if shutdown.is_set():
                    break
                f.write(sent + "\n")
                if pending is not None:
                    idx += 1
                    if not put_interruptible(sentence_q, (idx, pending, None)):
                        break
                pending = sent
        if shutdown.is_set():
            break
        if pending is not None:
            idx += 1
            put_interruptible(sentence_q, (idx, pending, release_once))
        else:
            release_once()  # 1文も無いエピソード: 再生は起きないのでここで解禁
        if is_final:
            input_done.set()  # 以降は新しい文が来ないので、player は prebuffer を待たず流し切る

    log("main", "終了処理中…")


if __name__ == "__main__":
    main()
