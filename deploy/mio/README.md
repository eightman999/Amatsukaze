# OpenCode から MiniDora Swarm と Muse を使う

Linux x64 の1台に [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) と MiniDora を置き、Mac の OpenCode から `amatsukaze/mio` で利用する。Web、3D、外部推論サービスは使用しない。標準の [共通端末版](../../docs/portable.md) と独立した追加構成。

| 場所 | 担当 |
| --- | --- |
| Mac | OpenCode の作業ディレクトリ、ツール権限、ファイル操作、SSH 転送、任意の MCP クライアント |
| Linux の mio-swarm | Bearer 認証。CPU に MiniDora GLA を常駐させ、会話・記憶・明示した検索候補を順位付けする |
| Linux の mio-muse | GPU と CPU でテキスト・関数呼び出しを生成する。ツールの実行権限は与えない |
| 任意の mio-memory | 既存の Kamimusuhi 個体の唯一の書き手。明示した会話、または自然な会話で採用した短い本人発言を受け取る |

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

## OpenCode の会話で自然に記憶を使う

既存個体のバックアップを取った単一運用者の環境でのみ有効にする。通常の `MIO_MEMORY=1` に加え、読み取り用の実行ファイルと `mio-swarm.service` の設定が必要。ビルドは Linux x64 の例。

```bash
cargo build --locked --release -p kamimusuhi-runtime --bin mio-recall
MIO_RECALL_BIN=target/release/mio-recall bash deploy/mio/install.sh
```

```ini
[Service]
Environment=MIO_MEMORY=1
Environment=MIO_DELIBERATION=1
Environment=MIO_ANSWER_REVIEW=1
```

後述の読み取り高速化を使う環境では、回答審査を止める前に高速化用のドロップインも外す。設定を反映するときは `systemctl --user daemon-reload` の後に `systemctl --user restart mio-swarm` を実行する。`MIO_ANSWER_REVIEW=0` で回答審査と短文の高速化を無効にできる。さらに `MIO_DELIBERATION=0` に戻すと明示的な `mio: ` だけに戻る。既存の記録は残る。

```mermaid
flowchart TD
    U["Mac の OpenCode から新しい本人発言"] --> G["mio-swarm"]
    G --> K["Kamimusuhi が本人の有効な発言を検索"]
    K -->|記憶候補も保存依頼もなし| A["Muse が回答案を生成"]
    K --> D["MiniDora が候補を順位付け"]
    D --> V["Muse が番号で採用・見送りを選択"]
    V --> J{"ゲートウェイで照合"}
    J -->|参照| R["最新の証拠を再確認"]
    J -->|保存・撤回| W["mio-memory で記録し、同じターンの完了を確認"]
    J -->|見送り| A
    W --> A
    R --> A
    A -->|検証済みのツール要求| O["OpenCode が権限確認・実行"]
    A -->|回答案| C["Kamimusuhi が根拠と矛盾を確認"]
    C --> S["MiniDora が回答案と別案を比較"]
    S --> M["Muse が回答本文と両者の評価を再確認"]
    M --> F{"最終判定"}
    F -->|1回まで再生成| A
    F -->|採用・検証済みの値・保留| U
    O -->|ツール結果は再保存しない| A
```

| 入力例 | 動作 |
| --- | --- |
| 私の好きな色は琥珀色です。 | 自動保存の候補。Muse が見送った場合は保存しない |
| 今後の開発言語はRustに決めた。 | 明確な決定を候補にする |
| 目標は十問。覚えておいて | 項目と内容を明示して登録を依頼する |
| 私の好きな色は何だっけ？ | 本人の以前の発言を検索する |
| 訂正、好きな色は若草色。 | 同じ項目の古い発言を参照対象から外す |
| 好きな色を忘れて | 撤回を追記し、以後の参照対象から外す。履歴の物理削除はしない |
| 今回だけ、私の好きな色は赤です。 | その発言での自動参照・保存を止める |

- **セッションやプロジェクトをまたいで同じ本人の記憶を使う。** 専用鍵と Bearer を共有しない。OpenCode ヘッダーは対話判別の手掛かりで、本人確認は担わない。新しい外部 API は設けない。
- OpenCode のセッションヘッダー、ツール定義、自動ツール選択、最後の単一テキストのユーザー発言が揃う対話を対象にする。ツール結果の続き、タイトル生成、強制ツール指定、素の API リクエストは対象外。検索には最大512文字を使う。機密らしい入力や記憶の利用を断った入力では処理を見送る。
- [読み取り専用処理](../../crates/kamimusuhi-runtime/src/bin/mio-recall.rs)が個体と起点の一致を確認し、本人のチャンネルの直近128件（本人と澪の発言を合算）から、訂正・撤回と書き込み完了の証拠を確認できる本人の発言だけを候補にする。項目が一致しない言い換えや古い発言は取りこぼす場合がある。
- [判断処理](deliberation.py)で MiniDora が並べた最大3件と見送り候補から Muse が1桁で選ぶ。本人が直接尋ねた項目に2者の首位が一致した場合は Muse が見送っても再照合する。参照する記憶は最大1件。記憶を渡した回答ではツールを外す。ファイルの読み書きなどの作業依頼と判別した場合は、個人の記憶を渡さず通常のツールを維持する。
- 自動保存の対象は短い日本語の好みと決定の一部。書き込みは最大112文字の単独の本人発言から取り出した内容と項目の撤回に限る。システム指示、会話履歴、ツール結果、モデルの提案文は書き込み本文に使わない。既存個体側にはその会話に対する個体自身の返答も残る。文字列フィルターでは全ての秘密や貼り付けた文を判別できない。機密は入力しない。
- 保存成功は完了イベント、ターン ID、入力本文、現在の採用状態を照合してから報告する。通信失敗時は自動再送しない。記憶処理に失敗しても通常の会話を継続する。保存が完了した後に回答生成や受信に失敗する場合もある。OpenCode 自身の履歴・既に送られた会話・キャッシュは別に管理される。

## 回答を返す前の審査

`MIO_ANSWER_REVIEW=1` には `MIO_MEMORY=1`、`MIO_DELIBERATION=1` と、この版の `mio-recall` が必要。通常の OpenCode セッションで新規発言への回答とツール結果を受けた後の回答を対象にする。タイトル生成と従来の `mio: ` は対象外。候補のない発言では記憶選択用の Muse 呼び出しを省く。

1. Muse が生成した回答案をゲートウェイ内で保持する。構造化されたツール要求は名前・引数・会話の順序を検証して OpenCode に渡す。ツール実行前の文章は表示しない。
2. [Kamimusuhi の審査](../../crates/kamimusuhi-runtime/src/bin/mio-recall/assessment.rs)が全文を読み、参照した値、未確認の保存や失敗した操作の成功報告、質問の繰り返しなどを確認する。審査コマンドは個体 DB を開かない。
3. [MiniDora と Muse](answer.py)が回答案を再評価する。MiniDora は質問と回答案、確認済みの値または保留文の類似度を比べる。長文は冒頭・中央・末尾付近を使う。Muse は回答全文、質問とツール出力の抜粋、両者の評価から採用か再検討かを選ぶ。
4. 記憶を引用した場合は、同じ証拠が現在も有効か再照合する。直接の質問なら確認済みの値で回答できる。根拠の矛盾を検出した場合、または Muse の異議を類似度や語句の重なりが支持した場合は、ツール実行も記憶の書き込みも行わずに一度だけ生成し直す。再審査にも通らない場合は保留する。審査プロセスや通信のエラーでは未審査の本文を返さない。

Kamimusuhi は規則と既存の証拠を使い、MiniDora は類似度で順位付けし、Muse は文章生成と再判定を担当する。3者とも見逃しや誤判定があり、一般知識の正しさを保証する機能ではない。

短い挨拶、短答を指定した質問、記憶への回答、一度の読み取り結果だけを返す依頼では、同じ Muse のテンプレートと入力を使い、最終回答の宛先を指定して生成を開始する。通常のツール選択が必要な場合は Chat Completions を使う。審査に要した生成分はクライアントの表示トークン数に含まれない。長文や再生成では所要時間が増えることがある。

## 読み取り、根拠の照合、公開パッケージの検証

回答審査を有効にした OpenCode で使う。以下はすべて任意で、初期状態は無効。Linux の `~/.config/systemd/user/mio-swarm.service.d/quick-tools.conf` の例を示す。実行ファイルは検証済みのローカル版の絶対パスを指定する。

```ini
[Service]
Environment=MIO_QUICK_TOOLS=1
Environment=MIO_EVIDENCE_ENGINE=/path/to/minidora-engine
Environment=MIO_MEKIKI=1
```

読み取り高速化だけなら先頭の環境変数だけを残す。Babelea には `verify_claims` を含む minidora-engine が必要。実行ファイルは同梱しない。シンボリックリンクやグループ・他ユーザーが書き込めるファイルは受け付けない。Mekiki には両設定と、OpenCode の Code Mode で使える既存の Mekiki MCP が必要。適用・解除はこのファイルを配置・退避し、`systemctl --user daemon-reload` と `systemctl --user restart mio-swarm` を実行する。

| 依頼例 | 処理 |
| --- | --- |
| `read で README.md を読んで中身だけ返して。` | 指定したパスを1回読む |
| `grepで src から「lookup」を検索して` | 指定ディレクトリで単純な文字列を検索する |
| `globで docs から「sample-*.txt」を検索して` | 指定ディレクトリでファイル名を検索する |
| `Mekikiで公開パッケージ crates:serde を検証してください。` | Mekiki の関数定義を確認し、指定した公開名を検証する |

1. 最新の単独の依頼が対応書式に一致し、ツール定義が引数に対応するときだけ候補を作る。Muse が元の指示とツール定義を含む入力を読み、1トークンで候補の採否を決める。ファイル操作を許可・実行するのは OpenCode。複数作業や曖昧な依頼、Muse が採用しない読み取りは通常の生成に戻る。高速化対象外の依頼にも従来の権限設定が適用される。
2. 呼び出しID、ツール名、引数、応答の対応を確認する。高速化した読み取りでは、Babelea が今回の出力と回答候補の識別子・数値・バージョンなどを照合する。Linux 上の一時ディレクトリで標準入出力を使い、個体の記憶には保存しない。不一致はツールなしで一度だけ修正し、再照合する。出力が256 KiB超、回答が64 KiB超、照合が3秒を超えた場合などは回答を保留する。意味全体の正しさは保証しない。
3. Mekiki の専用経路は、公開名を明記した上記形式の依頼に限る。`crates`、`npm`、`pypi`、`rubygems` の英小文字始まりの単純名に対応。公開済みと分かる名前だけを指定する。Mac の OpenCode に固定のカタログ検索と `oss_verify` を順に要求し、各回 Muse の判定とクライアントの権限確認を通す。検証引数はエコシステム、名前、`privacy="strict"` のみ。会話・ファイル本文・記憶は検証に渡さない。パッケージはインストールしない。
4. Mekiki の対象と各チェックの状態、総合判定、推奨アクションが対応することを確認する。元の構造化フィールドと警告を Babelea で照合し、警告は先頭4件まで表示する。カタログ検索の拒否、矛盾、検証できない出力は保留する。読み取りも Mekiki も Kamimusuhi・MiniDora・Muse の回答審査を通す。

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
- 自然な記憶を無効にした通常の会話は、リクエストごとに送られたメッセージだけを使う。直近2ターンとシステム指示を維持し、それ以前の会話が16 KiBを超えたときは MiniDora の3視点と合意ベクトルによる類似度順にターンを選んで時系列に戻す。順位付けは各ユーザー発言の末尾最大144バイトを使うため、長い文章は検索したい箇所を短く抜き出す。ツールの呼び出しと結果を同じターンにまとめる。プログラム全体や大きなツール出力がコンテキストを超えた場合は入力を縮める。
- 従来の `mio: ` は本文を永続個体に直接渡し、個体側の返答をそのまま返す。保存先は既存の運用者の会話になる。プロジェクトをまたいで保存したくない情報やソース、認証情報は指定しない。通常の会話履歴の保存先は OpenCode 側。
- モデルが返すツール名を依頼時の定義と照合し、引数が完全な JSON オブジェクトであることを確認する。実行許可は OpenCode の設定に従う。ストリームでは処理状況を先に送り、生成完了後に検証済みの回答または関数呼び出しを返す。回答のトークン単位の逐次表示は行わない。
- テキストと関数呼び出しに対応。マルチモーダル、別モデルへの自動転送、クラウドへのフォールバックは提供しない。

## 進捗表示と共通入力の再利用

Mac の OpenCode 2.6.4 では、対話画面の `~/.config/opencode/cli.json` の `session` に以下を加え、新しく起動する。表示設定は他のモデルにも適用される。CLI の `opencode run --thinking` はブロック完了まで表示をまとめることがある。

```json
{
  "session": {
    "thinking": "show",
    "verbosity": "high"
  }
}
```

- Muse に限り、ゲートウェイが SSE の `reasoning_content` に、送信、入力の処理数・再利用数、生成中、ツール要求の引き渡し、経過秒数を表示する。進捗は llama.cpp の `return_progress` とゲートウェイの時計に基づく。待ち行列にいる間は応答待ちと表示する。内部の思考文、生のログ、ツール引数や結果本文は進捗に流さない。ツールの実行結果は引き続き OpenCode 側で確認する。
- `mio-swarm.service` に `Environment=MIO_PROGRESS=0` を設定すると、従来の待機コメントだけのモードに戻る。ストリームなしの API と永続個体側の応答は従来どおり。
- Muse はプロンプトの共通部分を再利用するため、`--swa-full` と RAM キャッシュを有効にする。再起動、プロジェクトの切り替えや指示・ツール定義の変化で再計算が必要になる。過去の入力の計算結果をサーバーのメモリに保持するため、専用ホストを想定する。キャッシュの既定の上限は4096 MiB。`mio-muse.service` の `Environment=MIO_CACHE_MIB=0` で追加の RAM キャッシュを無効化できる。フルサイズの KV キャッシュには GPU メモリの余裕も必要。
- サービス設定を変更したら `systemctl --user daemon-reload` を実行し、変更したサービスを再起動する。

## 実機での確認

### 読み取り高速化と根拠照合の変更前後

Mac の OpenCode 2.6.4 から同じ Linux x64 に接続。回答審査を有効にした状態で、変更後は読み取り高速化と Babelea も有効にした。共通入力の再利用が効いた独立セッションで、固定タイトルの `opencode run --archived --thinking --format json` の起動から終了までを計測した。

| ツール | 変更前 | 変更後 | 回数 |
| --- | ---: | ---: | --- |
| read | 29.64秒 | 5.89秒 | 各3回の中央値 |
| grep | 37.33秒 | 6.68秒 | 各1回 |
| glob | 35.73秒 | 6.71秒 | 各1回 |

各回で変えた識別子が、ツール出力と最終回答の両方に含まれていた。read の要求を作るサーバー側の時間は中央値25.22秒から1.16秒になった。Mekiki は変更後に公開名1件を10.18秒で確認し、判定・推奨アクション・警告が元の出力と一致した。導入の推奨を意味しない。長文や複数ツール、初回の入力処理の速度はこの比較の対象外。

再確認には進捗表示、上記の各機能と接続済みの Mac が必要。後者は公開名で実際に検証を依頼する。オプションを付けない従来の試験では Mekiki を呼び出さない。

```bash
python3 -B deploy/mio/smoke_opencode.py --quick-tools
python3 -B deploy/mio/smoke_opencode.py --mekiki
```

### 回答審査と短文生成の変更前後

同じ Mac から OpenCode 2.6.4 の `amatsukaze/mio` を使い、常設の Linux x64 に接続した。変更前は自然な記憶のみ、変更後は回答審査と短文生成の高速化も有効にした。システム指示とツール定義は再利用できる状態。表の順にそれぞれ独立したセッションで1回ずつ実行した。計測は `opencode run --archived --thinking --format json` の起動から終了までで、タイトルは固定した。

| 依頼 | 変更前 | 変更後 |
| --- | ---: | ---: |
| こんにちは。一言だけ返して。 | 9.02秒 | 4.55秒 |
| 日本の首都を都市名だけで答えて。 | 7.70秒 | 2.69秒 |
| `read` で新しいランダム識別子を取得して回答 | 32.98秒 | 30.21秒 |
| 最初の挨拶をもう一度 | 8.95秒 | 4.42秒 |

`read` は変更前後ともツール結果と最終回答がその回の識別子と一致した。変更後もツール要求の生成にサーバー側で25.29秒かかった。短文と単発ツールの観測で、初回の入力処理や長いコード作成時の短縮率は未測定。

別の隔離試験では、モデルの回答候補を意図的に差し替えた。正答は採用し、誤答、質問と無関係な文、ツール失敗後の成功報告、確認できない記憶の断定は再生成に回った。古い証拠に基づく回答は保留した。`2+3` の誤答 `9` は Muse の再生成と再審査を経て `5` に修正された。これは判定経路の動作確認であり、全般的な正答率の評価には追加の比較が必要。

### 共通入力の再利用のみを有効にした初期検証

OpenCode のホームディレクトリから `opencode run --thinking` でタイトルを明示し、別セッションで短い挨拶を送った。以下は各1回、同じクライアントとサーバーでの観測値。再利用数は OpenCode の `step_finish` から取得した。入力にはシステム指示とツール定義も含まれる。

| 条件 | 再利用 / 入力トークン | 最終回答まで |
| --- | ---: | ---: |
| 最初の「こんにちは」 | 0 / 20,898 | 113.27秒 |
| 続いて「こんにちは！」 | 20,895 / 20,899 | 9.19秒 |
| 別の入力構成で対話・タイトル生成後、元の条件で「こんにちは」 | 20,895 / 20,898 | 11.11秒 |

別の設定ディレクトリを使う対話画面試験では、送信表示が1.78秒で現れ、入力処理の表示が106、2,154、4,202、6,250（合計6,669トークン）と進み、66.15秒で回答受信を表示した。タイトル生成との待ち合わせを含む。共通入力を再利用できたときに待ち時間が短くなる。初回は引き続き長い入力の処理に時間がかかる。

同じ Mac から、共有入力がメモリにある状態で非公開の乱数を使った `read` の往復は33.92秒、`minidora_rank` のツール検索・順位付けと最終回答は60.70秒だった。いずれも1回の観測値。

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
