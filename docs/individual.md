# 澪の個体 API

[共通端末版](portable.md)と[Mac の 3D 画面](amatsukaze.md)に加え、専用の個体をローカルの HTTP API として起動できます。Mac では `scripts/amatsukaze --resident-api` を使います。Linux の CUDA 構成は[専用サーバーの手順](../deploy/amatsukaze/README.md)を参照してください。

初めて試す場合は、モデルの準備後に一時個体で起動します。

```bash
scripts/amatsukaze --resident-api --temporary --no-writer --port 18763
```

## この Mac で起動

準備済みなら `scripts/amatsukaze --resident-api` で永続個体を起動できます。初回のモデル準備は[環境と再現](#環境と再現)を参照してください。

| 項目 | 動作 |
| --- | --- |
| 接続先 | `http://127.0.0.1:18763/v1`。変更するには `--port 19763` |
| モデル ID | `mio`。SDK の API キー欄にはダミー値 `local` を使う |
| 永続起動 | `--home` の下の `individual` に保存。既定は `.local/fusion/individual`。別個体を作る場合は `--state-dir` で新しいディレクトリ名を指定 |
| 一時起動 | `--temporary` で専用の一時個体を作り、起動時に接続先を表示。ポートは自動選択、または --port で指定。終了時に片付ける |
| 終了 | ターミナルで Ctrl+C。永続起動では同じ保存先から再開 |

一つの個体に対して同時に起動できるサーバーは一つです。未登録の既存ディレクトリ、旧 resident 用の個体、個体ファイルの欠落や設定不一致は起動時に拒否します。旧版の個体やログは自動で移行・上書きしません。モデル置き場は引き続き共用できます。

## Chat Completions

```bash
curl -sS http://127.0.0.1:18763/v1/models
curl -sS http://127.0.0.1:18763/v1/mio
curl -N http://127.0.0.1:18763/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mio","user":"desk","messages":[{"role":"user","content":"/mio"}],"stream":true,"stream_options":{"include_usage":true}}'
```

OpenAI 互換の範囲はモデル一覧とテキストの Chat Completions です。

- `user` は会話を区別するキーです。英数字と `.`、`_`、`-` の1〜80文字で指定し、省略時は `default` です。同じ個体で会話を分けられます。複数クライアントの要求は順番に処理します。
- `messages` は最大160件。本文は文字列か `type=text` の配列です。末尾の `user` 発言を1回だけ取り込みます。先行する会話、`system`、`developer` は受け取っても指示・証拠・過去の発言として使いません。新しい会話にクライアント側の履歴を移す機能はありません。
- `n=1` に対応します。`max_tokens` または `max_completion_tokens` は返答の上限です。`usage` は今回の入力と返答を JevLite の語彙で計数した値です。複数の器官が内部で処理したトークンや課金量を表しません。各モデルの生成上限は別にあります。`temperature` と `top_p` は範囲を検査し、各器官の推論設定は固定します。
- `stream=true` では応答検査と書き戻しの照合を終えてから、確定文を SSE に分けて `[DONE]` まで返します。生成途中のトークンは配信しません。`stream_options.include_usage=true` で最終使用量も返します。
- 未対応モデル、画像、ツール指定、構造化出力、曖昧な JSON は HTTP 400 です。推論や書き戻しに失敗すると HTTP 503 を返す場合があります。入力だけが記録されている可能性があるため、自動リトライを無効にします。接続が切れても処理が完了している場合があります。
- `GET /v1/mio` は会話を進めず、個体 ID、系譜の起点、世代、ゲノムのハッシュ、設定照合、未解決・中止件数を返します。会話本文や認証情報は返しません。
- ローカルのネイティブクライアント専用です。認証は不要で、SDK 用に `Authorization: Bearer local` も許可します。実際の鍵を設定しないでください。ブラウザやプロキシ由来のヘッダーは拒否します。同じ Mac の他のプロセスも接続できるため、会話名を認証には使えません。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18763/v1", api_key="local", max_retries=0)
for text in ["本棚のラベルは薄明色です。", "本棚のラベルは何色？"]:
    reply = client.chat.completions.create(
        model="mio", user="desk", messages=[{"role": "user", "content": text}]
    )
    print(reply.choices[0].message.content)
```

## 澪を構成するもの

Kamimusuhi の MIOA（Machine Information Organism Architecture）における一個体が MIO です。MIOBA は実験系の名称です。Amatsukaze はテキストを入出力とする個体に、MIOBA の M1 で使う仮想負荷と回復の考え方を適用しています。

1. [個体の保持](../crates/amatsukaze/src/individual/resident.rs) では Kamimusuhi Runtime の SQLite に個体 ID、系譜、発言の根拠を保存します。設定は `embedded`、人格シードは `none` です。モデル用の人格プロンプト、アバター名、別の HTTP モデルへのフォールバックはありません。起動時と各ターンで個体と設定を照合します。
2. [感覚と制御](../crates/amatsukaze/src/individual/mio.rs) では、直近の最大16往復の入出力バイト数を会話ごとに保持します。再開時には同じ会話の直近32発言から、入出力の ID と書き戻しの検証記録が揃った組だけを復元します。発言の意味や CPU 温度を測る機能ではありません。
3. 過去の負荷を毎回 0.9 倍にし、安全域を超えた入出力量を加えます。現在の入力サイズと蓄積した負荷を [ViabilityRegulator](../crates/kamimusuhi-core/src/interoception.rs) に渡し、作文上限を96〜480トークンに調整します。負荷が高いときは追加の意味検索による並べ替えを省き、雑談の過去文脈を減らします。平常時の参照幅には [Genome と Phenotype](../crates/kamimusuhi-core/src/genome.rs) も反映されます。
4. [言語器官](../crates/amatsukaze/src/individual/provider.rs) は Runtime の型付き入力を使います。内部の `PersonaTurnInput` と `PersonaTurnResult` は既存の受け渡し用の型です。器官には正本を書き換える権限を与えず、提案やツール呼び出しを返しません。返答は生成、出力受け入れ、記録の照合を区別し、照合に成功したターンを次の負荷に反映します。

この実装の制御則は固定です。FlyWire の神経回路シミュレーション、M1 の進化実験、ゲノムの自動変異は実行しません。外部の実験個体の評価や系譜を澪の自己記憶に取り込むこともありません。

## 試し方

| 入力 | 確かめること |
| --- | --- |
| `本棚のラベルは薄明色です。` と伝えてから `本棚のラベルは何色？` | 参照できる本人発言に基づいて回答する |
| `訂正です。本棚のラベルは紺色です。` | 訂正後に古い情報が優先されないことを確認する |
| `/notes` | 現在参照できる決定事項を最大6件、原文で表示する |
| `/data [2,4,9] の平均` | Rust で計算し、続きの計算につなげる |
| `/plan Rustで閏年を判定` | 手順と境界値を提案する |
| `/review` の次の行に Rust、C、C++ のコードを貼る | Rust は構文木を使い、C と C++ は限定した字句検査を行う。貼られたコードは実行しない |
| `/ci` | 対象の変更から関連する検査候補を表示する。実行結果は別途確認する |
| `/help` | 起動時に利用可能な機能を確認する |

入力は1回につき UTF-8 で8,192バイトまでです。コードを含めてこの枠を超える場合は関数ごとに分けます。対話での実行、外部への投稿、購入、ファイル変更は許可していません。計算など固定の処理以外は誤答することがあります。生成が長さの上限に達した場合は途中であることを表示します。

### 記憶と訂正の扱い

1. Kamimusuhi が同じ個体・会話に属する根拠付きの本人発言を抽出します。助手の返答や引用をそのまま本人の設定にはしません。訂正や撤回を反映してから候補を絞ります。
2. 対象の質問では、同じプロセス内で最大32件の候補を並べ替えます。返せる値は渡した候補の番号だけです。推論失敗や不正な結果は従来の文字列検索へ戻します。`--lexical-prefilter` はこの前処理だけを従来方式にします。
3. 検索器が根拠、質問との属性の一致、1位と2位の差を確認します。別の関連度モデルが上位候補を再確認します。不足時は手がかりを尋ねます。R0 のポインタ選択は制御した条件で検査しており、それだけで日本語の意味を保証できません。
4. 発言の撤回は以後の候補選択に反映されます。元の会話ログ、既存のバックアップ、他端末のコピーの物理削除は行いません。参照範囲は有限で、複雑な言い換えや同じ対象の別属性を取り違える余地があります。

### sakiyomi を併用する場合

既定は従来の検索です。Go 1.26 以上を用意し、初回だけ [固定したソース](../scripts/fusion/sources.lock.json) を取得してビルドします。通常起動に付けるオプションは `--sakiyomi` です。

```bash
scripts/amatsukaze --resident-api --prepare --sakiyomi
scripts/amatsukaze --resident-api --check --sakiyomi
scripts/amatsukaze --resident-api --temporary --sakiyomi --no-writer
```

[sakiyomi](https://github.com/eightman999/sakiyomi/tree/aee2018efbe4983597717ba772f35d824cc07729) は最終候補が2件以上の場合に、許可済みの本文だけを質問ごとの一時ディレクトリに索引化します。個体 ID や出典 ID は渡しません。通常終了時に索引を削除します。強制終了時は一時ファイルが残る可能性があります。初回準備後の検索はローカルで完結します。

既存検索の首位が属性と順位差の条件を満たし、BM25F でも単独首位なら、その候補のオッズに最大4倍の補正をかけます。倍率は 4 の「1 − 2位の語句スコア / 1位の語句スコア」乗です。首位の入れ替えはしません。同名の競合、R0 の照合、関連度モデルの再確認も有効です。通常の API では利用中の CLI 障害を標準エラーに記録し、その質問では既存検索に戻ります。評価中の障害は試験失敗とします。[比較手順と結果](../evaluation/fusion/sakiyomi/README.md)を参照してください。

### 推論を分担するモデル

| 役割 | 実装と扱う情報 |
| --- | --- |
| 個体と会話 | Rust の Kamimusuhi Runtime。設定、SQLite、履歴、出典はこの個体側で管理 |
| 検索と短い言い換え | Minidora の固定済み3系統と合意値、[Miidu](https://huggingface.co/natutubaki/Miidu-Embedding-v0.1) の複数表現、[Babelea](https://github.com/Babelea/Babelea) の一時検索、文字列と属性の特徴量。16入力の[学習済み係数](../scripts/fusion/head.json)を使用 |
| 根拠の確認 | [R0](https://huggingface.co/eightman999/kamimusuhi-r0-memory-gate) と [日本語再ランキングモデル](https://huggingface.co/hotchpotch/japanese-reranker-xsmall-v2)。後者は採用済みの候補を棄却する方向にだけ利用 |
| 会話の前後の診断 | [JevLite-SWEChat-ja](https://huggingface.co/eightman999/jevlite-swechat-ja) の Core ML 版。ツールの権限は付与しない |
| 挨拶と短い雑談 | [Akebono-27m-chat](https://huggingface.co/hisakata-ai/akebono-27m-chat) の Core ML 版。`--cpu-chat` で C++ 参照実装を選択可能 |
| 一般質問・長めの文案 | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) の指定 GGUF がある場合だけ、最初の対象質問で llama.cpp が読み込む。`--no-writer` で停止 |
| 難問を別マシンに送る | [AXIOM-0-27B](https://huggingface.co/Negix/AXIOM-0-27B) のテキスト用 C++ 実装。明示的に有効化したときの `/deep` のみ |
| テスト選択 | [adaptive-local-ci](https://github.com/RNA4219/adaptive-local-ci#日本語) に変更モジュールの印だけを渡す。空の一時リポジトリで `plan_only` を確認し、許可されたタスク名だけ返す |

モデルごとにトークナイザー、状態、語彙を分離しています。訓練したのは検索用の小さな判定器です。大規模モデルの知識が Minidora の重みに移植されたかどうかは評価していません。[実測値、研究資料、失敗例](../evaluation/fusion/README.md)も参照してください。

## 環境と再現

Apple Silicon の Mac、Rust 1.92、Xcode Command Line Tools、Bash を使用します。Rust が準備、評価、通信、個体管理を担当します。数値処理は C++20 と Accelerate、Apple の Core ML との接続は Objective-C++ です。この起動経路、評価とテストに Python 環境は不要です。

1. Minidora の重みは `../../minidora/2026-12-14/work/master/hf/model.safetensors` を既定にしています。[固定した SHA-256](../scripts/fusion/sources.lock.json) と合うローカルのファイルが必要です。別の場所なら各コマンドに `--checkpoint PATH` を加えます。
2. 新しい環境だけ `scripts/amatsukaze --resident-api --prepare` を実行します。ネットワークを使い、[固定版](../scripts/fusion/models.lock.json) の不足分と CLI のソースを取得します。Git、curl、tar、make、Cargo を使います。既存の R0 と JevLite のパッケージがあればリンクを再利用します。不一致は上書きせず停止します。Akebono は同梱の演算グラフと検証した重みから組み立てます。
3. 任意の追加モデルは既存の `../../data/models/gaze-lab/qwen35_4b/Qwen3.5-4B-Q4_K_M.gguf` を参照します。[対象ビルド](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/main/Qwen3.5-4B-Q4_K_M.gguf) を別の場所から使うときは `--writer FILE` を指定します。ビルド時に Homebrew の llama.cpp、ggml、json-c が必要です。自動取得はしません。
4. モデルと CLI は既定で `.local/fusion` にあります。`--home DIR` を使う場合、セットアップから起動まで同じディレクトリを指定します。モデルのハッシュ、CLI のバージョン、Core ML の再構成を次のコマンドで照合できます。

```bash
scripts/amatsukaze --resident-api --check
scripts/amatsukaze --resident-api --check-export
cargo test --locked -p amatsukaze --no-default-features --features resident-api --bin amatsukaze-api
scripts/amatsukaze --resident-api --smoke --no-writer
scripts/amatsukaze --resident-api --conversation-check
```

`--diagnostics` は経路、根拠の識別子や数値、仮想負荷や時間を標準エラーに出します。個体 ID と根拠 ID が含まれるため、共有前に確認してください。`scripts/check-docs` はリンクとコマンド例の文法、`scripts/ci-local.sh` はワークスペースのテストまで検査します。

## AXIOM を使う場合のみ

以下の `mio-axiom` は既定の SSH 別名です。手元で別名を登録している場合は、`--home` で指定した場所（既定は `.local/fusion`）の `axiom-host` に許可する別名を1行だけ保存し、コマンドにも同じ別名を指定します。SSH の設定や鍵はリポジトリには入れません。

`scripts/amatsukaze --resident-api --temporary --axiom-host mio-axiom` は起動時に SSH 接続を開始します。接続先がスリープ中なら起動する可能性があります。接続後に `/deep フランスの首都は？` と入力すると、接頭辞を除く本文を送ります。過去の会話や個体データは添付しません。機密情報は入力しないでください。接続しないモードでは自動エスカレーションはありません。

接続先の構成、使用量、再現の制限は [AXIOM の手順](../scripts/fusion/axiom/README.md) を参照してください。
