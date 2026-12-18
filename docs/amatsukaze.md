# Amatsukaze で澪と話す

Kamimusuhi が個体と履歴を保ち、Minidora Swarm が日本語の検索と候補文の順位付けを助けます。質問、訂正、文章の推敲、コードの確認を一つの画面で扱います。モデルの重みと語彙は分けて保持し、小さな学習済みの検索器で各モデルの判断を組み合わせます。

## この Mac で起動

準備済みの環境では [Amatsukaze.command](../scripts/Amatsukaze.command) を Finder で開きます。ターミナルならリポジトリ直下で以下を実行します。

```bash
scripts/amatsukaze --open
```

- 個体用の画面は [127.0.0.1 の 18763 番](http://127.0.0.1:18763/) です。18764 番は内部の文章モデル用です。どちらもループバックだけで待ち受けます。終了は起動したターミナルで Ctrl+C を押します。
- 初回は `.local/fusion/individual` に専用の個体を作ります。再開時には同じ設定と保存先を照合します。既存の常駐ノード、認証情報、ユーザー設定は引き継ぎません。通常の起動でモデルの取得や SSH は行いません。
- 保存を残さず試すときは `scripts/amatsukaze --temporary --open` です。空きポートと専用の一時領域を使い、通常終了時に個体を片付けます。モデル、コンパイルキャッシュ、ブラウザ設定は残ります。
- 登録前の個体でポートを変える場合は `--port 19763 --provider-port 19764` のように両方を指定します。既存の設定と違うポートやモデルのまま再開しようとした場合は停止します。個体を初期化し直す必要はありません。
- 共有マシンでは別プロセスもループバックへ接続できます。ポートを公開しないでください。画面の会話切替はアクセス制御には使えません。

実モデルを使わず、復元と画面だけを確認する場合は [一時デモ](../scripts/demo-local) を使えます。`scripts/demo-local --ui` はテスト専用の一時プロファイルで実行します。常用と検証を区別するため、デモの返答は固定しています。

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
2. 対象の質問では、同一マシンの一時 Unix ソケットで最大32件の候補を並べ替えます。返せる値は渡した候補の番号だけです。時間切れや不正な結果は従来の文字列検索へ戻します。`--lexical-prefilter` はこの前処理だけを従来方式にします。
3. 検索器が根拠、質問との属性の一致、1位と2位の差を確認します。別の関連度モデルが上位候補を再確認します。不足時は手がかりを尋ねます。R0 のポインタ選択は制御した条件で検査しており、それだけで日本語の意味を保証できません。
4. 発言の撤回は以後の候補選択に反映されます。元の会話ログ、既存のバックアップ、他端末のコピーの物理削除は行いません。参照範囲は有限で、複雑な言い換えや同じ対象の別属性を取り違える余地があります。

### 推論を分担するモデル

| 役割 | 実装と扱う情報 |
| --- | --- |
| 個体と会話 | Rust の Kamimusuhi resident / runtime。設定、SQLite、履歴、出典はこの個体側で管理 |
| 検索と短い言い換え | Minidora の固定済み3系統と合意値、[Miidu](https://huggingface.co/natutubaki/Miidu-Embedding-v0.1) の複数表現、[Babelea](https://github.com/Babelea/Babelea) の一時検索、文字列と属性の特徴量。16入力の[学習済み係数](../scripts/fusion/head.json)を使用 |
| 根拠の確認 | [R0](https://huggingface.co/eightman999/kamimusuhi-r0-memory-gate) と [日本語再ランキングモデル](https://huggingface.co/hotchpotch/japanese-reranker-xsmall-v2)。後者は採用済みの候補を棄却する方向にだけ利用 |
| 会話の前後の診断 | [JevLite-SWEChat-ja](https://huggingface.co/eightman999/jevlite-swechat-ja) の Core ML 版。ツールの権限は付与しない |
| 挨拶と短い雑談 | [Akebono-27m-chat](https://huggingface.co/hisakata-ai/akebono-27m-chat) の Core ML 版。`--cpu-chat` で C++ 参照実装を選択可能 |
| 一般質問・長めの文案 | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) の指定 GGUF がある場合だけ、最初の対象質問で llama.cpp が読み込む。`--no-writer` で停止 |
| 難問を別マシンに送る | [AXIOM-0-27B](https://huggingface.co/Negix/AXIOM-0-27B) のテキスト用 C++ 実装。明示的に有効化したときの `/deep` のみ |
| テスト選択 | [adaptive-local-ci](https://github.com/RNA4219/adaptive-local-ci#日本語) に変更モジュールの印だけを渡す。空の一時リポジトリで `plan_only` を確認し、許可されたタスク名だけ返す |

モデルごとにトークナイザー、状態、語彙を分離しています。訓練したのは検索用の小さな判定器です。大規模モデルの知識が Minidora の重みに移植されたかどうかは評価していません。[実測値、研究資料、失敗例](../evaluation/fusion/README.md)も参照してください。

## 澪の3D

提供された GLB をもとにした日本のアニメ調の澪を、会話画面とオフラインの `artifacts/mio-humanoit/Mio.html` で表示します。「手指の調整」で左右どちらかの手を拡大すると、親指から小指までを個別に曲げられます。本人から見た左右で、手首、手のひら、各指の7パーツずつです。旧衣装の保存値は残ります。以前の衣装が選択されている場合は「澪」を選びます。

- [操作とファイルの選び方](../scripts/mio_humanoit/VIEWER.md) ・ [制作データからの復元](../scripts/mio_humanoit/BUILD.md) ・ [出典](../scripts/mio_humanoit/LICENSES.md)
- [Humanoit](https://github.com/azakhary/humanoit) の動き、視線、虹彩、音声の処理を Three.js 表示に統合しています。音声の強さなどを口の動きに利用します。音素の認識や全身の筋肉・布の物理シミュレーションは含みません。
- 手元の `Mio-3D.zip` は閲覧・編集用です。`Mio-Masters.zip` は制作元の3ファイルの保管用です。原型、派生 GLB、配布用 ZIP と専用の `sculpt.gz` はローカルに保管します。クリーンなチェックアウトには専用原型を同梱しません。復元後は resident を再ビルドします。
- 原型がないときは従来の3Dの衣装表示が使えます。組み込み原型の HTTP 配信は [認証付き経路](../deepwiki/03-api-reference.md) です。バイナリに含めた場合はバイナリ自体も非公開で扱ってください。

## 環境と再現

Apple Silicon の Mac、Rust 1.92、Xcode Command Line Tools、Bash を使用します。Rust が準備、評価、通信、GLB 処理を担当します。数値処理は C++20 と Accelerate、Apple の Core ML との接続は Objective-C++ です。ブラウザは JavaScript と WebGL を使います。この起動経路、評価とテストに Python 環境は不要です。

1. Minidora の重みは `../../minidora/2026-12-14/work/master/hf/model.safetensors` を既定にしています。[固定した SHA-256](../scripts/fusion/sources.lock.json) と合うローカルのファイルが必要です。別の場所なら各コマンドに `--checkpoint PATH` を加えます。
2. 新しい環境だけ `scripts/amatsukaze --prepare` を実行します。ネットワークを使い、[固定版](../scripts/fusion/models.lock.json) の不足分と CLI のソースを取得します。Git、curl、tar、make、Cargo を使います。既存の R0 と JevLite のパッケージがあればリンクを再利用します。不一致は上書きせず停止します。Akebono は同梱の演算グラフと検証した重みから組み立てます。
3. 任意の追加モデルは既存の `../../data/models/gaze-lab/qwen35_4b/Qwen3.5-4B-Q4_K_M.gguf` を参照します。[対象ビルド](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/main/Qwen3.5-4B-Q4_K_M.gguf) を別の場所から使うときは `--writer FILE` を指定します。ビルド時に Homebrew の llama.cpp、ggml、json-c が必要です。自動取得はしません。
4. モデルと CLI は既定で `.local/fusion` にあります。`--home DIR` を使う場合、セットアップから起動まで同じディレクトリを指定します。モデルのハッシュ、CLI のバージョン、Core ML の再構成を次のコマンドで照合できます。

```bash
scripts/amatsukaze --check
scripts/amatsukaze --check-export
scripts/amatsukaze --test
scripts/amatsukaze --smoke --no-writer
scripts/amatsukaze --ui-check
```

`--diagnostics` は経路、根拠の識別子や数値、時間を標準エラーに出します。会話、識別子、保管先が含まれうるローカルのログは共有前に確認してください。`--ui-check` と `--viewer-check` はローカルの Chrome を一時プロファイルで起動します。`scripts/check-docs` はリンクとコマンド例の文法、`scripts/ci-local.sh` はワークスペースのテストまで検査します。

## 常駐ノードの調査機能

Fusion の標準設定では外部調査を有効にしていません。既存の常駐ノードで `tools.imozuru_dir` を設定した場合、ガイドと参考文書を読み、資料の保存、OpenAlex の文献検索、RSS・Atom の手動確認、引用付き HTML の作成を Rust で行います。スキル側のスクリプトは実行しません。

ローカル資料は対象テーマのフォルダ内（例 `inbox/paper.pdf`）に限ります。取得にはシステムの curl、PDF のテキスト抽出には pdftotext または Ghostscript を使います。公開 HTTP(S) のみを扱い、ログインや OCR は行いません。原文の照合は引用と保存内容の一致を調べるもので、主張の妥当性は別途確認が必要です。回帰試験では外部 API とフィードの応答をローカルで再現しています。

## AXIOM を使う場合のみ

以下の `mio-axiom` は既定の SSH 別名です。手元で別名を登録している場合は、`--home` で指定した場所（既定は `.local/fusion`）の `axiom-host` に許可する別名を1行だけ保存し、コマンドにも同じ別名を指定します。SSH の設定や鍵はリポジトリには入れません。

`scripts/amatsukaze --temporary --open --axiom-host mio-axiom` は起動時に SSH 接続を開始します。接続先がスリープ中なら起動する可能性があります。接続後に `/deep フランスの首都は？` と入力すると、接頭辞を除く本文を送ります。過去の会話、画面、アバター、個体データは添付しません。機密情報は入力しないでください。接続しないモードでは自動エスカレーションはありません。

接続先の構成、使用量、再現の制限は [AXIOM の手順](../scripts/fusion/axiom/README.md) を参照してください。
