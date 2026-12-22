# Qwen4 と MiniDora の検索を組み合わせる

[OpenCode の設定](README.md)に追加できる任意の構成です。既定の起動では Muse のモデルを検証します。Qwen4 の場合は利用者が別途、重みの出所とハッシュ、実行ファイルの互換性を確認します。リポジトリにモデルやインデックスは含めていません。

## 推論と再評価を分ける

`mio-muse.service` の設定例です。`MIO_MODEL` は実際のファイルに合わせます。[muse.sh](muse.sh) が使う `--lazy-mode`、`--moe-cache-mib`、`--moe-cache-cpu-share`、`-cmoe` に対応するサーバーが必要です。標準の Muse 用バイナリと同じ機能を仮定しないでください。

```ini
[Service]
Environment=MIO_QWEN4=1
Environment=MIO_MODEL=%h/.local/share/amatsukaze/models/qwen4.gguf
Environment=MIO_CTX=65536
Environment=MIO_SLOTS=2
```

`mio-swarm.service` 側には次の設定を使います。通常の生成にスロット0、判断や再評価にスロット1を使います。2スロットの利用を起動時に確認できない場合は再評価を無効にします。

```ini
[Service]
Environment=MIO_DUAL_SLOT=1
Environment=MIO_DECISION_MODE=qwen4
Environment=MIO_SWARM_SIZE=12
Environment=MIO_RANK_RERANK=1
```

- `MIO_DECISION_MODE` は JevLite のみの `jev`、不確かな場合に投票する `hybrid`、直接投票する `qwen4` を選択できます。判断結果はツール選択の参考情報です。実行と権限確認はクライアントが担います。
- `MIO_SWARM_SIZE` の既定値は9、最小値は3です。任意の WIDX を使う場合は NumPy と tokenizers を用意し、`MIO_WIDX_INDEX` と `MIO_WIDX_TOKENIZER` に対応するファイルを指定します。行番号だけを計算する経路では重みの値は読み出しません。混合係数 `MIO_WIDX_WEIGHT` の既定値は 0.55 です。
- 再評価の対象は `/v1/minidora/rank` の2〜6候補です。選んだ1件を先頭に移し、残りの相対順は維持します。入力が長い場合、混雑時、不正な応答や時間切れの際は元の順位を使います。再評価だけを止めるには `MIO_RANK_RERANK=0` を設定し、ユニットを再読込して `mio-swarm` を再起動します。
- Muse に戻す際は、先にゲートウェイ側で再評価と2スロットの設定を外し、Qwen4 専用のモデル、スロット数、起動引数の設定を元に戻します。インストーラーは設定の再読込までを行います。

## 実装と検証の履歴

| 版 | 主な変更 |
| --- | --- |
| v1〜v3 | Qwen4 の起動、MiniDora の複数視点、WIDX 行番号計算と参照実装の照合 |
| v4〜v5 | 一時的な取得失敗をキャッシュから除外。スロットとツール応答の検査を追加 |
| v6〜v8 | 接続処理を修正し、否定表現やツール失敗を成功と判定するケースを修正 |
| v9〜v10 | 検索の再評価を追加し、投票と再評価による同一スロットの競合を抑制 |
| v11〜v12 | スロット数の検査、起動時の再試行、タイムアウト後の再評価抑制を追加 |

同じ日本語の合成36問を各6候補で測定した結果です。応答時間は通信と元の順位計算を含みます。

| 構成 | 正解が1位 | 中央値 | 95パーセンタイル |
| --- | ---: | ---: | ---: |
| v11、再評価なし | 6/36 | 0.513秒 | 0.616秒 |
| v12、再評価あり | 35/36 | 1.598秒 | 1.682秒 |

別の合成30問では28問正解でした。条件が矛盾する1問を除くと27/29問、候補の順序を変えると29/29問でした。合成問題の結果には順序依存があり、一般の会話精度は評価していません。ツール出力のない通常生成では、長さ制限による途中終了が残ります。

NumPy を導入した Python 3.11 以降で、リポジトリ直下から `python3 -B -m unittest discover -s deploy/mio` を実行できます。インストール試験は一時ディレクトリと代替の systemctl を使います。モデルの推論試験は含みません。
