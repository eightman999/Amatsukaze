# OpenCode から MiniDora Swarm と Muse を使う

Linux x64 の1台に [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) と MiniDora を置き、Mac の OpenCode から `amatsukaze/mio` で利用する。Web、3D、外部推論サービスは使用しない。標準の [共通端末版](../../docs/portable.md) と独立した追加構成。

| 場所 | 担当 |
| --- | --- |
| Mac | OpenCode の作業ディレクトリ、ツール権限、ファイル操作、SSH 転送、任意の MCP クライアント |
| Linux の mio-swarm | Bearer 認証。CPU に MiniDora GLA を常駐させ、同一リクエスト内の会話や明示した候補を順位付けする |
| Linux の mio-muse | GPU と CPU でテキスト・関数呼び出しを生成する。ツールの実行権限は与えない |
| 任意の mio-memory | 既存の個体を保持する専用 Linux バイナリ。`mio: ` から始まる明示的な入力だけを渡す |

## Linux 側の準備

ユーザーの `~/.local/share/amatsukaze` がルート。以下の資材は Git に含めない。

- `models/minidora.safetensors` は[固定版の MiniDora](../../docs/weights.md)を使用。起動時に [lock.json](../../scripts/fusion/portable/lock.json) のハッシュを検証する。
- `muse/muse.gguf` は [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf) で、15,686,273,120バイト。[起動スクリプト](muse.sh)で SHA-256 を照合する。
- `bin/python` は PyTorch と safetensors が使える Python 3.11 以降。`bin/llama-server` は Muse 対応の llama.cpp 実行ファイルへのリンク。検証環境は CUDA 12.8 用 b13171。起動時の応答確認には Unix ソケットと `--retry-all-errors` に対応する `/usr/bin/curl` を使用する。CUDA ライブラリの場所が異なる場合はユーザーユニットの環境変数 `MIO_CUDA_LIB` で指定する。
- `config/api.sha256` は Mac の `~/.config/amatsukaze/mio.key` の専用ランダムトークンに対する SHA-256 の16進表記。トークン自体は Mac の所有者だけが読めるファイルに置き、前後の空白と改行を除いた値を使う。ログ、設定本文、リポジトリに貼り付けない。
- 既存のユーザーユニットと同名の場合は事前に退避する。ユーザーがログインしていない間も動かす構成では systemd の linger が必要。

リポジトリ直下から次を実行する。インストーラーは所定のファイルを更新し、ユーザーの systemd 定義を再読込する。既存プロセスの更新には再起動が必要。

```bash
bash deploy/mio/install.sh
systemctl --user enable --now mio-muse.service mio-swarm.service
systemctl --user status mio-muse.service mio-swarm.service
```

**永続個体は任意。** 既存の `bin/amatsukaze --cuda --no-writer`、対応する変換済み資材、`individual`、`config/resident.json` がある専用ホストを対象とする。このリポジトリの標準CLIにはこの起動モードがない。個体を退避し、同一個体を開く旧プロセスの停止を確認する。追加で `mio-memory.service` を有効化し、`mio-swarm.service` のドロップインの `[Service]` に `Environment=MIO_MEMORY=1` を設定して gateway を再起動する。個体の API は Linux の `127.0.0.1:18763` に限定される。ローカルの別ユーザーからのアクセスを許容できない共有ホストでは有効にしない。

## Mac 側の接続

SSH の接続先、ホスト鍵、公開鍵ログインを確認し、接続先で `id -u` を調べる。SSH エイリアスが `my-server`、リモート UID が `1000` の場合は次のとおり。Mac の待ち受けは `127.0.0.1:18768`。初回の作成時、同名の LaunchAgent があると停止する。

```bash
python3 deploy/mio/tunnel.py my-server 1000
launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/local.amatsukaze.mio-tunnel.plist"
install -m 700 deploy/mio/minidora_mcp.py "$HOME/.config/amatsukaze/minidora_mcp.py"
```

[OpenCode のプロバイダー設定](https://opencode.ai/docs/providers/)で OpenAI 互換、API ベース URL `http://127.0.0.1:18768/v1`、プロバイダー名 `amatsukaze`、モデル名 `mio` を登録する。既存の設定があるときは該当部分だけを更新する。下記は OpenCode 2.6.4 の互換設定例。ツールを有効にし、キーはファイル参照を使う。

```json
{
  "provider": {
    "amatsukaze": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:18768/v1",
        "apiKey": "{file:~/.config/amatsukaze/mio.key}"
      },
      "models": {
        "mio": {
          "name": "澪",
          "tool_call": true,
          "reasoning": false,
          "limit": {"context": 65536, "output": 4096}
        }
      }
    }
  }
}
```

任意の [MCP](https://opencode.ai/docs/mcp-servers/) を登録する。グローバルに登録すると他のモデルからも呼べる。検索語と候補文字列は同じ SSH 経路で Linux に送り、照合する。既存の個体、ファイルや他のセッションを読み出す機能はない。

```bash
opencode mcp add mio-swarm --global -- /usr/bin/python3 -I -B "$HOME/.config/amatsukaze/minidora_mcp.py"
opencode reload
opencode mcp list
opencode run -m amatsukaze/mio --title "動作確認" "このディレクトリのREADME.mdをreadで開き、見出しを答えて。" </dev/null
```

OpenCode のタイトル生成等に別プロバイダーを指定している場合は、その設定が引き続き適用される。例ではタイトルを明示する。プロンプトを引数に渡すときは意図せず標準入力の内容を追加しないようにする。

## 会話とツールの扱い

- モデル一覧、Chat Completions、MiniDora の候補検索のみを認証付きで受け付ける。クライアントから任意のサーバーやファイルパスを指定する機能はない。
- 通常の会話はリクエストごとに送られたメッセージだけを使う。直近2ターンとシステム指示を維持し、それ以前の会話が16 KiBを超えたときは MiniDora の3視点と合意ベクトルによる類似度順にターンを選んで時系列に戻す。順位付けは各ユーザー発言の末尾最大144バイトを使うため、長い文章は検索したい箇所を短く抜き出す。ツールの呼び出しと結果を同じターンにまとめる。プログラム全体や大きなツール出力がコンテキストを超えた場合は入力を縮める。
- `mio: ` に続けた本文だけがオプションの永続個体に渡る。保存先は既存の運用者の会話になる。プロジェクトをまたいで保存したくない情報やソース、認証情報は指定しない。通常の会話履歴の保存先は OpenCode 側。
- モデルが返すツール名を依頼時の定義と照合し、引数が完全な JSON オブジェクトであることを確認する。実行許可は OpenCode の設定に従う。SSE は待機中にコメントを送り、生成完了後に回答または完全な関数呼び出しを返す。トークン単位の逐次表示は行わない。
- テキストと関数呼び出しに対応。マルチモーダル、別モデルへの自動転送、クラウドへのフォールバックは提供しない。

## 実機での確認

Mac の OpenCode 2.6.4 と Linux x64（RTX 3060 12 GB、メモリ32 GB）を SSH で接続。Muse は GPU に30層を載せ、残りを CPU で実行する。1スロットで複数の生成は順番待ちになる。実際の応答時間はモデルの読み込み、指示やツール定義の長さ、直前の入力との共通部分で変わる。

- 32,768 トークンの設定では、約19,000トークンの初期入力とツール結果の後に OpenCode が自動で要約し、MCP の定義検索を繰り返した。65,536 に変更した後は要約を挟まず、検索、呼び出し、回答が完了した。実測の各生成は約117秒、27秒、6秒。初回は数分かかる場合がある。
- `read` の試験は、プロンプトに含めていないランダムな識別子が、実際の読み取り結果と最終回答の両方に現れることを確認する。
- `minidora_rank` の試験は、検索語と一致する候補を2番目に置き、順位の配列と回答の先頭番号が一致することを確認する。これはツール連携の確認で、検索精度の評価ではない。

実機で再現するには、プロバイダーと MCP を設定した Mac で次を実行する。テスト用の一時フォルダを使う。権限の自動承認は行わない。OpenCode にアーカイブ済みのセッションが残る。

```bash
python3 -B deploy/mio/smoke_opencode.py
```

## 単体テストと停止

以下は重みや接続先を使わずに実行できる。

```bash
python3 -B -m unittest discover -s deploy/mio -v
```

Mac は `launchctl bootout "gui/$(id -u)/local.amatsukaze.mio-tunnel"` で転送を止める。次回ログイン時にも無効にするには plist を LaunchAgents の外へ退避する。Linux は `systemctl --user disable --now mio-swarm mio-muse` で常駐を解除し、個体サービスを有効にした場合は `mio-memory` も同様に停止する。モデルや個体データは保持される。

## Cloudflare を経由する場合

任意の構成。上記のインストールでは DNS、Cloudflare Access、Tunnel は変更しない。

1. [Cloudflare 公式の SSH 手順](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/use-cases/ssh/ssh-cloudflared-authentication/)を参照し、専用ホスト名を Access の対象にする。許可する利用者を限定して MFA を要求し、バイパスを設けない。Access の設定を先に済ませる。
2. Linux 側の Tunnel は SSH の `localhost:22` にだけ向ける。推論 API、個体のポート、Web UI は公開しない。SSH 鍵とサーバーのホスト鍵検証、API トークンはそのまま使う。
3. Mac で専用 SSH エイリアスに `ProxyCommand /absolute/path/to/cloudflared access ssh --hostname %h` を設定する。実際の実行パスとホスト名に置き換え、ホスト鍵を既知の値と照合する。ブラウザーで Access 認証を済ませ、接続を確認してから転送先のエイリアスを切り替える。OpenCode 側の URL は同じ。

モデル入力とツール結果は SSH の中を流れる。Access のセッションが切れた後は、再接続時にブラウザーでの再認証が必要になることがある。無人再接続が必要な場合はこの点に注意する。
