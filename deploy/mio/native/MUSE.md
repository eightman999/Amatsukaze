# Muse の GPU KV 退避・再生成と Engramer の並行評価

Linux x64、単一の利用者、単一の推論スロットを想定する。Mac の OpenCode からは従来の `amatsukaze/mio` を使う。モデル、鍵、転送先、ツール実行権限を変更する必要はない。

| 機能 | 使われるタイミング | 制限 |
|---|---|---|
| Mugen による KV 退避 | 別の入力でスロットの状態が入れ替わるとき | 同一モデル・同一プロセス・同一位置の共通部分だけを再利用 |
| FLEx と WSS | 回答審査での再生成、または一問一答の後の「前の回答を見直して」 | 短いテキストが対象。再生成はツールを呼べず、通常と同じ回答審査を通る |
| Engramer | 記憶を参照できる会話で、既存の判定が終わった後 | 集計用。回答、記憶への書き込み、ツール実行を決める権限は持たない |

## 何を再利用するか

[Mugen の履歴選択](../README.md)は古いユーザー発言を選ぶ処理。ここで退避する **KV** は、入力を処理したときに各層で計算したキーと値。両者は独立して有効化できる。

1. [サーバー差分](muse-server.patch)は llama.cpp のプロンプトキャッシュが保存するシーケンスを受け取る。`llama_state_seq_get_data_ext` で GPU と CPU の Q8 KV、位置、レイヤー情報を含む状態を取得する。64トークン未満は元の RAM キャッシュを使う。
2. [Rust 側](mugen_pages.rs)が最大8 MiBずつ Mugen の `PageBlockFile` に書く。成功後は RAM 側のシリアライズ用バッファを解放し、元のスケジューラーの容量計算には退避サイズを残す。書き込み失敗時は RAM に残す。
3. 共通の先頭部分があるときは、チェックサムを全ブロックで検証してから `llama_state_seq_set_data_ext` で戻す。壊れたデータは破棄する。トークンの一致判定と再計算の範囲は llama.cpp が決める。最後のトークンを再計算して次の出力を得る場合がある。

同じ入力を別の絶対位置に移したり、プロセス再起動をまたいで再利用したりしない。GPU の KV 用メモリは初期化時に確保され、退避後も予約が残る。実行中のスロットを別の計算に使えることと、GPU の予約メモリが減ることは別の指標。

**データの扱い**　KV は会話由来の機微なデータ。所有者専用のローカルディレクトリで `O_TMPFILE` を使う。名前を持たず、追い出しや終了で最後のファイル記述子が閉じると消える。暗号化や物理消去を行う機能はない。ディスクへの書き出しを避けたい場合は容量を確保した専用 tmpfs を指定する。設定値 `MIO_CACHE_MIB` は退避を含むキャッシュの論理容量。ファイルのパディングや一時バッファ分は別途必要になる。

## 回答を見直すとき

[再生成の条件](../retry.py)に合う場合だけ、失敗した回答を別シーケンスに入力する。FLEx はその分布を使って次のトークンの候補を調整し、WSS は正規化層の重みを一時的に変える。

- 例として最初に「9と6を足した答えを半角数字だけで答えて。」と聞き、次に「前の回答を見直して。」と送る。手動の再検討は、システム指示を除いて1往復だけの会話が対象。ツール実行履歴がある場合や長文は通常の会話に戻す。
- 負例に使う質問と誤答は各768バイトまで。ツール定義、システム指示、他の会話は負例に含めない。出力は最大512トークン。OpenCode からの任意の `flex_*`、`wss_*` は転送しない。
- サーバーは `-np 1 --load-mode none` を必須とする。変更前の通常状態を保存し、再生成の間はプロンプトキャッシュの再利用を止める。スロット解放時に補助シーケンスと再生成中の状態を除去して重みを戻す。再生成中の KV を通常状態として保存しない。

## Engramer が比較するもの

[並行評価](../shadow.py)は [Engramer v0.03](https://github.com/Summer110622/Engramer/tree/d8abca278d4263a4613312208d8837a2a0e20b1f) の `SemanticIndex` を毎回作り直す。数字を含む識別子は保持する。埋め込みは既存の CPU MiniDora、トークナイザーはローカルの検証済み資材を使用する。公開ベンチマークの MiniLM や学習済みゲートを使った成績とは比較できない。

本人の検索結果にある短い属性文から最大8件を選び、今回の質問と共にバックグラウンドで評価する。非公開指定、危険と判定された検索結果、ファイル作業、保存提案は対象外。待ち行列は1件で、混雑時は評価をスキップする。比較ログには本文・識別子を残さず、候補なし、一致、不一致、片方または両方の保留、評価エラー等の分類と所要時間だけを記録する。既存の選択との一致率は正答率を意味しない。

## ビルドと反映

Ubuntu 24.04 x64、AVX2、FMA、F16C、GCC 13、CMake、Ninja、Rust、Cargo、Git、Python 3.11 以降、patchelf を使う。事前に [CPU 試験](README.md) と同じ3つの Git リポジトリと Engramer の Git リポジトリを用意する。各コミットは [ビルドスクリプト](build_muse.sh) に固定した。CUDA は既存の b13171 Ubuntu CUDA 12.8 x64 配布物の `libggml-cuda.so` を照合して同梱する。実行時の CUDA ライブラリの場所は従来の `muse.sh` と同じ。

```bash
bash deploy/mio/native/build_muse.sh /src/llama.cpp /src/Mugen /src/flex-wss-kit /src/Engramer \
    /path/to/llama-b13171/libggml-cuda.so /path/to/new-build
```

生成先の `release/` には実行ファイル、共有ライブラリ、Engramer のモジュール、ライセンスが入る。常設個体に接続する前に、専用ソケットと合成入力で次を試す。常設プロセスと同じ GPU を使う場合は同時起動できる容量があることを確認する。

```bash
set -euo pipefail
umask 077
root="$HOME/.local/share/amatsukaze"
bin=/path/to/new-build/release/bin
testdir=$(mktemp -d)
mkdir "$testdir/pages"
export MIO_MUGEN_DIR="$testdir/pages"
export LD_LIBRARY_PATH="$bin:/path/to/cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64"
"$bin/llama-server" -m "$root/muse/muse.gguf" --host "$testdir/muse.sock" -lv 5 \
    --load-mode none --offline --no-webui --no-slots --no-warmup --jinja \
    -c 65536 -np 1 -ngl 30 -t 5 -tb 6 -ub 256 -fa on -ctk q8_0 -ctv q8_0 \
    --swa-full --cache-ram 4096 --no-context-shift >"$testdir/test.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
curl --silent --fail --retry 90 --retry-all-errors --retry-delay 1 --max-time 3 \
    --unix-socket "$testdir/muse.sock" --noproxy '*' http://localhost/health -o /dev/null
"$root/bin/python" -I -B deploy/mio/native/smoke_muse.py "$testdir/muse.sock" "$testdir/test.log"
```

詳細ログは合成入力だけに限定する。試験シェルを終了してサーバーを止め、試験用の一時ディレクトリだけを片付ける。

常設では既存のゲートウェイとサービス設定を退避する。新版の [インストーラー](../install.sh) でゲートウェイを配置し、`release/` を `$root/native-pr14/` として権限700で別置きする。配下の `pages/` も権限700で作り、`$root/gateway/engramer` から `../native-pr14/engramer` を参照させる。既存の推論バイナリは維持する。

`mio-muse.service` の追加設定

```ini
[Service]
Environment=MIO_NATIVE_MUSE=%h/.local/share/amatsukaze/native-pr14/bin
Environment=MIO_MUGEN_DIR=%h/.local/share/amatsukaze/native-pr14/pages
```

`mio-swarm.service` の追加設定。既存の記憶連携・回答審査を有効にしておく。

```ini
[Service]
Environment=MIO_FLEX_WSS=1 MIO_ENGRAMER_SHADOW=1
```

設定の再読込後、対象の2サービスを再起動する。`Engramer shadow ready` を確認し、`"$root/bin/python" -I -B deploy/mio/native/smoke_shadow.py` で合成候補5件の比較を検査する。戻す場合はゲートウェイを止め、上記の追加設定だけを外してゲートウェイの退避版を戻し、設定の再読込後に Muse、ゲートウェイの順に起動する。記憶サービスの再起動や個体データの書き戻しは不要。

## Mac の OpenCode からの確認

設定済みの Mac から `python3 -I -B deploy/mio/native/smoke_opencode_retry.py` を実行する。OpenCode 2.6.4 の一時データ領域で新規の算数問題を送り、そのセッションだけをエクスポートする。複製した履歴に誤答を設定し、見直し後の正答、FLEx の進捗、回答審査、ツール呼び出しがないことを検査する。通常のセッションを読み書きしない。

サーバー側は `journalctl --user -u mio-muse -o cat` の `mio-native` 行で退避・復元、再利用した入力数、WSS と FLEx の開始、重み復帰を確認できる。`restored prefix` は復元した状態と一致する長さ、続く `input` 行の `reused` は実際に再計算を省いた長さ。直前の入力がスロットに残っているだけでも `reused` は増えるため、Mugen による復元を確認する際は両方を見る。

## 実測

RTX 3060 12 GB、GPU 30層、Q8 K/V、65,536トークン、1スロット。以下は個別の計測で、平均値ではない。

- [隔離試験](smoke_muse.py)で A → B → A の順に送信。A の初回は458トークン処理で2.185秒。別入力の後に12,996,512バイトを復元すると457トークンを再利用し、1トークン処理で0.561秒。生成文は同じ。常設版にもともとある RAM キャッシュとの速度差は測っていない。
- 足し算では4条件の差を識別できなかった。候補の多い命名課題では通常・WSS・FLEx・併用で出力確率に差があり、通常に戻した2回は基準と一致した。通常3.264秒、併用4.406秒。実装成功率の改善は未評価。
- Mac の OpenCode から短い誤答を見直す試験では、補助入力195トークン、正規化テンソル313個の変更と復帰、修正後の回答審査を確認した。個体に合成記憶を書き込んでいない。
- 別の作業を挟み、新しい OpenCode セッションから同じ算数問題を再送した。180,055,768バイトの退避状態を復元し、19,279トークン中19,076トークンを再利用。ゲートウェイで測った処理時間は初回82.33秒、再送時3.19秒。通常の回答向けのキャッシュであり、WSS で重みを変えている間は再利用しない。
- 2ファイルの実装、読み取り、編集、シェルでのテストと回答審査までの OpenCode の実行時間は191.39秒。最初の入力の再利用は1トークン。編集中の個々のリクエストでは1万トークン以上を再利用できたが、作業全体が以前より速くなることは確認できていない。
