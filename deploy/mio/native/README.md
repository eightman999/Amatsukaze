# Mugen の KV 退避と FLEx・WSS の隔離試験

常設 Mio の [会話履歴の選択](../README.md)とは別に、推論処理の中で何が変わるかを調べる。実装対象は llama.cpp b13171 の CPU 版。モデルと履歴を共有するサーバーへの組み込みは行っていない。

| 試験 | 実測 | 確認できた範囲 |
|---|---|---|
| Mugen / Muse Glimmer / Linux x64 | 52層、うち回転なし13層。最大 KV 相対誤差 0.000226605。入力変更時の logits 相対誤差 0.499982、復元後 0 | CPU、FP16 KV、元の位置に32トークンを復元 |
| Mugen / Qwen3-0.6B Q8_0 / macOS | 28層。最大 KV 相対誤差 0.000225933。入力変更時 0.2733、復元後 0 | 同条件で次トークンの全候補を比較 |
| flex-wss-kit / 同じ Qwen3 / macOS | 通常・WSS・FLEx・併用の4通りで生成記録が異なり、通常設定に戻した2回は基準に一致 | 113個の正規化テンソルの変更と復帰、負例の読み込み2回、GGUF のハッシュ不変 |

いずれも合成入力での機能確認。実装依頼の成功率や速度の改善は未測定。Linux の Muse では同版の既存ライブラリと動的 CPU バックエンドに試験プログラムをリンクし、別プロセスで KV だけを検証した。

## 再現手順

Git、Bash、Python 3.11 以降、CMake、C++17、Rust と Cargo が必要。以下の取得だけが外部通信を伴う。既に該当コミットがある場合はその Git ディレクトリを使える。作業用に新しいディレクトリを選び、Amatsukaze のルートで実行する。

```bash
umask 077
work=$(mktemp -d)
fetch_source() {
    git init -q "$work/$1" &&
    git -C "$work/$1" fetch --depth=1 --no-tags "https://github.com/$2.git" "$3"
}
fetch_source llama ggml-org/llama.cpp 88405c1afe4557e6e90e078650d94d61a3a568aa
fetch_source mugen King-of-Jimoto/Mugen e88ec70d8a5c5989d103c4a04e2af66298f8d432
fetch_source flex Parumezatizu/flex-wss-kit 4628c4a17221b8a72228964c7ee50954901a493e

bash deploy/mio/native/build.sh "$work/llama" "$work/mugen" "$work/flex" "$work/lab"
python3 -I -B deploy/mio/native/smoke_native.py "$work/lab" /path/to/Qwen3-0.6B-Q8_0.gguf --mode both
python3 -I -B deploy/mio/native/smoke_native.py "$work/lab" /path/to/muse.gguf --mode kv
```

- [ビルド](build.sh)は各コミットを新規ディレクトリに展開し、作業ツリーを変更しない。Cargo はオフラインで実行する。外部ソースのライセンスを保持する（[llama.cpp MIT](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/LICENSE)、[Mugen FUNYA LICENSE](https://github.com/King-of-Jimoto/Mugen/blob/e88ec70d8a5c5989d103c4a04e2af66298f8d432/LICENSE)、[flex-wss-kit MIT](https://github.com/Parumezatizu/flex-wss-kit/blob/4628c4a17221b8a72228964c7ee50954901a493e/LICENSE)）。
- [試験ドライバー](smoke_native.py)はモードごとに必要なバイナリだけを使う。KV 用に動的 CPU バックエンドを指定する場合は `--cpu-backend /path/to/libggml-cpu-*.so` の実ファイルを1つ指定する。FLEx だけなら `--mode flex` を使う。
- 退避ファイルとソケットはプロセス専用の一時ディレクトリに置き、試験終了時に片付ける。ソースとビルド結果は `$work` に残る。常設のサービス定義、API キー、個体データは不要。

## KV を戻したことをどう判定するか

[試験コード](kv_roundtrip.cpp)は固定の65トークンを入力し、各層の attention 直前の K と V を取得する。位置32〜63の1ページを Mugen のリングから退避し、ディスクに書き出してセッションを閉じる。新しいセッションでモデルのハッシュから作った識別子を照合し、同じ位置に1ページが割り当てられたことを確認する。

Muse には隣り合う要素を回転する層と回転しない層がある。最初に Mugen の標準の回転を適用した試験では、次トークンの予測値の相対誤差が約0.0325となり、判定基準の0.02を超えた。そこで、位置情報を反映済みの K を `mugen_tap_pre_rope` に格納し、復元時に Mugen が追加した NeoX 形式の回転だけを打ち消す。**同じ絶対位置に限った試験形式**であり、標準の回転前 K として他の処理に渡せない。

入力の該当32トークンを別の ID に差し替え、そのまま実行した場合と、計算中に復元した KV を書き戻した場合を比べる。各層の K と V の相対 L2 誤差は0.005未満、次トークンの全 logits の相対 L2 誤差は0.02未満かつ差し替えのみの10分の1未満、最上位トークンは基準と同一であることを要求する。

現状は入力の再計算を行う。実運用には GPU・Q8 KV での直接書き戻し、再計算の省略、長い会話での位置移動、セッションの分離・消去、ツール実行後の一致確認が残る。

## 失敗後の生成を変える試験

[移植処理](port_flex.py)は配布パッチと `server-context.cpp` の SHA-256 を検査し、b13171 のテキスト用トークナイザーとログ出力に合わせてから `git apply --check` を通す。マルチモーダル入力は対象外。

専用の Unix ソケットで CPU サーバーを起動し、並列数を1に固定する。通常、WSS、通常、FLEx、併用、通常の順で6回生成する。WSS はメモリ上の重みを一時変更し、FLEx は `twice(3)` のテストに失敗した架空の回答を負例として与える。生成コードは実行しない。トークン列と小数第5位に丸めた対数確率を比較し、サーバーログでも適用と解除を確認する。

共有サーバーでは重みの変更が別の依頼に混入するおそれがある。常設ゲートウェイは実験用の設定と負例を受け渡さない。実運用を検討する場合は独立プロセスで、失敗したテストの再合格率、再試行込みの所要時間、追加メモリ、異常終了後の復帰を測る。

## 記憶の候補を選ぶ Engramer

[Engramer v0.03 の確認用データ](https://github.com/Summer110622/Engramer/blob/d8abca278d4263a4613312208d8837a2a0e20b1f/benchmarks/results/v003/confirmation_queries.csv)を再集計した。日英の40通りの設問に16個の ID を組み合わせた640件で、Mio での追試は行っていない。

| 条件 | 対象の記憶を正しく選択 | 対象外の質問を誤って受理 |
|---|---:|---:|
| 既定の閾値0.5 | 192/256 | 144/384 |
| 調整後 | 144/256 | 112/384 |
| 厳格 | 64/256 | 32/384 |

既定値では対象外の37.5%を受理し、厳格にすると正しい選択も25%まで下がる。試すなら、まず出典付きの記憶候補を既存の検索結果と並行して順位付けし、訂正・引用・否定を含む日本語で比較する。自動保存、本人の同定、ツール実行の許可には使わない。今回のコードには組み込んでいない。
