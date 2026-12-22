# Linux で澪の個体 API を動かす

この構成は [Mac の個体 API](../../docs/individual.md) と同じ `amatsukaze-api` バイナリを使います。通常の端末版、[OpenCode の推論ゲートウェイ](../mio/README.md)、個体 API は別の起動経路です。個体を開くプロセスは一つだけにします。特に `amatsukaze.service` と `mio-memory.service` を同一個体や同一ポートで同時に起動しないでください。

```bash
cargo build --locked --release -p amatsukaze --no-default-features --features resident-api --bin amatsukaze-api
```

専用の環境に実行ファイルを `bin/amatsukaze-api` として配置します。既定ではループバック上の HTTP のみを使い、外部への転送は無効です。既存の認証付きプロキシを使用する場合だけ [edge.py](edge.py) を組み合わせます。以下はその場合の制限です。

- `GET /v1/models` と `POST /v1/chat/completions` を専用 Bearer キーで保護します。公開モデルは `mio` のみです。`GET /status`、`GET /v1/mio`、Social API 等は公開しません。
- `user` 省略時は個体の運用者の会話に入ります。別の会話には英数字と `._-` の1〜60文字で `user` を指定し、内部で `api-` を付けます。キーを持つ人は運用者の会話を利用できるので、共有しないでください。
- OpenCode は会話クライアントとして使えます。最終ユーザー発言だけを受け付け、履歴・システム指示・ツール定義を推論や記憶に入れません。ファイル編集やツール実行はできません。上限は発言ごとに UTF-8 で8192バイト、HTTP 本文は512 KiBです。`stream=true` は検証後の確定文を SSE で返します。タイムアウト時には書き込み済みの場合があるため一律に再送しないでください。
- `/router` は状態の照会だけを行い、会話を増やしません。通常の発言は個体の記録に残ります。設定した外部モデルへの自動転送は行いません。

## サービスの分担

専用サーバーの `~/.local/share/amatsukaze` を作業ディレクトリとし、systemd のユーザーサービスとして起動します。ループバックへのアクセスは同一ホストのプロセスに許されるため、信頼できる専用ホストで運用します。

| ユニット | 役割 |
| --- | --- |
| `amatsukaze` | `127.0.0.1:18763`。MIO、SQLite、検索・生成、出力検証、ルーターの選択。`individual/dialogue.sock` は権限700の個体ディレクトリ内に置く |
| `amatsukaze-resident` | `127.0.0.1:17860`。既存の Kamimusuhi のプロバイダー通信、料金と同時実行制御、Discord 配信管理。対話は `chat --quiet` から同じ個体へ渡す |
| `amatsukaze-discord` / `amatsukaze-slack` | 既存の Bot と Socket Mode。Discord の返信案と配送済み記録を分ける。移設時にスラッシュコマンドを再登録しない |
| `amatsukaze-edge` | `127.0.0.1:7860`。キーのハッシュを照合し、許可したパスと項目だけをローカル API に渡す |
| `amatsukaze-cloudflared` | 既存の Cloudflare Tunnel から edge へ接続する |

推論ルーターは `--gateway` で有効になります。`bin/amatsukaze-api --router-status` はモデルの一覧・宣言とダイジェストを照合し、実際の生成の成否と空き枠を分けて返します。再起動直後は使用量履歴の最新1000件から同じ経路・モデルの試行結果を復元します。枠が初回利用時に作られる経路は上限の宣言を確認し、送信時に resident が空き枠を確保します。

外部推論は **専用サーバー のループバックで明示した `model=kamimusuhi` の単発依頼** に限定します。入力は共有可能なユーザー発言一つです。過去の会話や個体の記憶は渡さず、結果も記憶に書き込みません。従量課金・宣言不一致・空き枠なし・生成失敗の経路を除外し、1経路に固定します。失敗時に別経路への再送はしません。署名や利用者識別に使う秘密は provider 用サービスだけに読み込ませます。

## モデルの変換と検証

1. Mac で [モデルの準備](../../docs/individual.md#環境と再現) を済ませ、`scripts/amatsukaze --resident-api --check-export` で照合します。`coremltools`、`numpy`、`safetensors` を利用できる環境で `python3 scripts/fusion/cuda/convert.py <新しい変換先>` を実行します。JevLite、R0、Akebono の ML Program の演算列と FP16 データを JSON と safetensors に出力します。
2. Linux 用 `amatsukaze-api`、`kamimusuhi-discord`、`kamimusuhi-slack` を Cargo のロックファイルに従ってビルドします。後二つは `bin/amatsukaze-discord`、`bin/amatsukaze-slack` として配置します。`bin/kamimusuhi` は移設元と同じ resident。Babelea と lci も Linux の実行ファイルを配置します。
3. [ロックファイル](../../scripts/fusion/cuda/lock.json) の相対パスどおりに `converted/`、`models/`、`gpu/` を配置します。`gpu/` には `scripts/fusion/cuda/` の `worker.py`、`plan.py`、`encoders.py` を置きます。`bin/python` は CUDA 対応の PyTorch、NumPy、safetensors を導入した仮想環境の Python に引数を渡すラッパーです。
4. ローカル作文には既存の `models/draft.gguf` と `bin/llama-server` を参照します。[Linux 用ワーカー](../../crates/amatsukaze/src/individual/linux_writer.py) が Qwen3-4B Q4_K_M と実行ファイルのハッシュを確認し、非公開 UNIX ソケットで CPU 推論します。省略する場合は `--no-writer` を指定します。Mac の追加モデルは Qwen3.5-4B です。
5. `bin/amatsukaze-api --home . --cuda --check` で照合し、`--verify-models` と `--smoke` は GPU の空き容量を確認して別々に実行します。`--smoke` は一時個体を使います。開発用チェックアウトがないサーバーでは `/ci` が候補を取得できず、テストが未実行であることを確認します。
6. Mac の合成入力の比較用データは `python3 scripts/fusion/cuda/reference.py <mio-models> <モデル格納先> <Minidora重み> <compiledディレクトリ> <出力JSON>` で作れます。専用サーバー では `compare.py` を `gpu/` に置き、`bin/python -B gpu/compare.py . <出力JSON>` で比較します。

## 移設と復旧

[units.py](units.py) は既存の専用サーバー向けの例です。生成だけでは起動や公開は行いません。ルーター、Bot、トンネルを使わない場合は該当するユニットを導入せず、起動引数から `--gateway` を外します。移設用のアーカイブは秘密や個人の履歴を含みます。リポジトリには保存しません。

- [snapshot.py](snapshot.py) は旧ホスト専用です。`config <移設先の絶対パス>` は Bot、Tunnel、推論用の設定だけ、`snapshot` は SQLite のバックアップ、系譜、自己記憶、配信状態、使用量等を tar.gz で標準出力に送ります。秘密を含むため SSH パイプから権限700の新規ディレクトリに直接展開し、端末やログには出しません。`config/api.sha256` は Mac の専用キーの SHA-256 を16進数で保持します。
- コピーでリハーサルし、旧 Bot・Tunnel と resident を停止後に最終コピーを取得します。`audit.json` のハッシュと件数を再照合し、配送待ちと未検証の返信を確認します。元の `individual`、`resident`、`discord`、`audit.json` は `rollback/` に保管してから移設先のコピーを開きます。
- `bin/amatsukaze-api --import-snapshot individual` で変更された動作宣言を確認し、審査した同じ版に対してのみ末尾にレビュー用トークンを指定して反映します。個体 ID、系譜の起点、継続ヘッドが一致することを確認します。中止・未解決のマーカーを成功扱いに変えません。
- [units.py](units.py) は新しいディレクトリにユニットを生成します。`edge.py` を作業ディレクトリに置き、`systemd-analyze --user verify` で検証後、ユニットを `~/.config/systemd/user/` に配置します。`loginctl show-user "$USER" -p Linger` でログアウト後の常駐設定を確認します。個体 → resident と edge → Bot と Tunnel の順に起動し、認証なし401、管理用パス404、認証付きモデル一覧200、Bot 接続を確認します。
- 復旧時は新ホストの Bot と Tunnel を先に止め、resident と個体を停止して最新の DB と配信記録を保全します。旧ホストの `kamimusuhi-{resident,discord,slack,cloudflared}.service` は停止・自動起動無効の状態で残します。旧側のデータは切替時点までです。以降の記録を突き合わせてから戻してください。旧 Tunnel は以前の公開範囲に戻るため、再開前に外部経路を確認します。両ホストの同時起動は避けます。
