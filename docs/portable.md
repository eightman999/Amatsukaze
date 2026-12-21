# Windows x64・Linux x64・Mac 共通の端末版

`amatsukaze` の標準動作は、3つの OS で共通です。端末だけなら Python や重みを用意する必要はありません。サーバーと端末を異なる OS に置けます。Web 画面や 3D 資材は使いません。

| 目的 | コマンド | モデルを置く場所 |
| --- | --- | --- |
| 1台で会話 | `amatsukaze` | 手元のPC |
| 会話サーバー | `amatsukaze --serve 18000 --token-file .local/mio.token` | サーバー |
| 端末から接続 | `amatsukaze --connect 18000 --token-file .local/mio.token --subject desk` | 接続先のみ |
| Kamimusuhi の既存個体に接続 | `amatsukaze --connect 17860 --subject desk` | 接続先の設定に従う |

以下は実行するときの手順です。アプリとモデルの起動、ネットワーク越しの会話、各 OS の数値一致は未検証です。

## 共通の準備

Rust 1.92 と OS 用のリンカーを用意し、リポジトリ直下で次を実行します。Mac の端末版は Apple 専用のモデル実行ファイルをビルドしません。

```bash
cargo build --release --locked -p amatsukaze --bin amatsukaze
```

生成物は Windows が `target\release\amatsukaze.exe`、Linux と Mac が `target/release/amatsukaze` です。表のコマンドは、その実行ファイルを PATH に置いた場合の例です。`--portable` を先頭に明示しても同じ動作になります。既存の Mac 版を使う場合は従来どおり [scripts/amatsukaze](../scripts/amatsukaze) を使います。

## モデルを使うPCだけで行う準備

専用の Python 3.10 以降の環境を有効化します。推論には PyTorch、NumPy、safetensors、変換には protobuf と NumPy、safetensors を使います。初回の取得と照合には Git と curl も必要です。CUDA を使用する場合は、その環境に合った PyTorch を用意してください。`--python FILE` で Python の実行ファイルを選べます。既定は Windows が `python`、Linux と Mac が `python3` です。

```bash
python -m pip install torch numpy safetensors protobuf
amatsukaze --prepare
amatsukaze --check
```

- `--prepare` は [Minidora GLA の固定版](weights.md#minidora-の準備) を含む不足資材を取得します。既存の Minidora を使う場合は `--checkpoint FILE` を準備・検査・推論の各コマンドに加えます。指定先を新規作成・上書きしません。
- [変換処理](../scripts/fusion/portable/convert.py) は R0・JevLite・Akebono のパッケージをデータとして読み取ります。Apple の推論環境や coremltools は不要です。変換結果は一時領域で照合し、成功時に `converted` に移します。既存の `converted` があれば照合だけを行います。
- `--check` は [14ファイルの固定ハッシュ](../scripts/fusion/portable/lock.json) を照合します。モデルや Python は起動しません。準備済みなら `models` の8ファイルと `converted` の6ファイルを相対パスどおりに配置できます。保存先の既定は `.local/fusion` で、`--home DIR` で変更できます。既存の `individual` や会話記録は移さずに使えます。
- `--device auto` は PyTorch が CUDA を利用可能と判定したとき CUDA を、それ以外では CPU を選びます。Mac の共通経路は CPU です。全機で揃えるなら `--device cpu` を指定します。`--device cuda` で利用できない場合や推論の初期化に失敗した場合は停止します。

## 1台で会話する

```bash
amatsukaze --device cpu
```

1行ごとに入力します。`/history` で履歴を表示し、`/clear` でその会話と検索ベクトルを消去します。`/quit` または EOF で終了します。端末版は安全と判定した直近最大64往復をメモリに置き、訂正・撤回・根拠の選別には既存の処理を使います。アシスタントの文は本人発言として採用しません。

## サーバーと端末を分ける

**サーバー側**　専用のランダムな Bearer トークンを両方のPCで同じ内容の非公開ファイルに用意します。空白を含まない32〜2048文字の ASCII で、末尾の改行は許容します。例では所有者だけが読める `.local/mio.token` を使います。値は引数に渡しません。

```bash
amatsukaze --serve 18000 --token-file .local/mio.token --device auto
```

**端末側**　同一PCならそのまま接続できます。別のPCなら端末側で SSH 転送を開きます。`my-server` は自分の SSH 接続名に置き換えてください。Host ヘッダーを照合するため、転送元・先のポート番号を揃えます。転送先の SSH ホストが会話の送信先になります。

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18000:127.0.0.1:18000 my-server
```

転送中にもう一つの端末で実行します。端末側は `--home`、`--device`、`--python`、`--checkpoint` を受け取りません。

```bash
amatsukaze --connect 18000 --token-file .local/mio.token --subject desk
```

サーバーは `127.0.0.1` のみで待ち受け、同時に1件ずつ処理します。履歴はサーバーが保持し、端末を切断しても同じ `--subject` で再接続できます。サーバー終了時に消えます。最大32会話までです。会話名は履歴を区分します。トークンを持つ人は会話名を指定できるため、信頼できる単一利用者向けです。通信失敗時の自動再送はありません。

### Kamimusuhi と API の互換範囲

既存の Kamimusuhi resident にも `--connect PORT` で接続できます。`--model` 省略時は `talk` を使うため、接続先の個体や履歴保存方針が適用されます。`--model kamimusuhi` などを付けると接続先の `chat/completions` にその回の入力だけを渡します。利用可能なモデル・外部推論・料金は接続先の設定に依存します。既存 resident に対して SSH 転送を使うとループバックからの接続として扱われます。専用サーバーのトークンと区別し、利用権限のある接続先を指定してください。

| 新しいサーバーの API | 内容 |
| --- | --- |
| `GET /v1/models` | ローカルの `mio` を返す |
| `POST /v1/chat/completions` | `model=mio`。最後の user 発言を受け取り、`user` で会話を選ぶ。既存の履歴や system 文はクライアントから取り込まない。テキストのみ。`stream=true` は回答確定後に SSE で返す |
| `POST /v1/kamimusuhi/talk` | `message` と任意の `subject`。`response` と `turn_id` を返す。ディスクに記録しないため `history_saved=false`、`history_scope=session` |
| `POST /v1/kamimusuhi/history` | `subject` ごとに古い順で取得。`limit` は既定40。`*` や `all` による横断取得は不可 |
| `POST /v1/amatsukaze/clear` | 端末版独自。指定した会話の一時履歴を消去する |

既定の会話名は `local-user` です。英数字で始め、半角英数字・ピリオド・ハイフン・アンダースコアで最大64文字を使用できます。API は全経路で Bearer 認証が必要です。管理、仕事の承認、外部プロバイダーの中継、個体の永続化はこのサーバーに含めていません。`/clear` は既存 resident には送らず、端末版サーバーでだけ使ってください。

## 検証の読み方

端末版は外部の検索コマンドを不要にするため、[学習済みの検索係数](../scripts/fusion/head.json) のうち `without_babelea` を選びます。Babelea の係数はゼロです。Miidu、Minidora Swarm、R0 と関連度の再判定は使います。`/ci` と `/deep` は利用できません。

[保存済みの検索評価](../evaluation/fusion/native-results.json) の4組を集計すると、再判定前の `without_babelea` は216件中正解183、誤答4、取りこぼし29、`fusion` は正解190、誤答7、取りこぼし19です。これは過去の検索単体の比較です。今回の端末版の会話成績や OS 間の一致はまだ測定していません。

- アプリを起動しない検査は [3 OS の CI](../.github/workflows/portable.yml) を参照してください。Rust のビルド、メモリ上での API・履歴検査とモデル不要の単体テストを行います。
- `--verify-models` は実際にモデルを起動して生成・読み出し・消去・判定・埋め込みを検査します。CPU では変換済みの半精度重みを単精度に展開するため、速度・使用メモリ・数値差は別に測定する必要があります。
- OS 間の比較には [reference.py](../scripts/fusion/portable/reference.py) で合成入力と Mac の応答を保存し、`python scripts/fusion/portable/compare.py HOME CHECKPOINT PAIRS.json cpu` または末尾を `cuda` にして照合します。正規化1件、生成2件、判定3件、埋め込み1件、関連度1件、読み出し・消去2件の計10件が必要です。これらは推論を実行します。
