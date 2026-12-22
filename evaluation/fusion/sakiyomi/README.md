# sakiyomi 併用時の検索評価

2026年12月20日、Mac のローカル実行。既存の作業ツリーに追加した `--sakiyomi` を切り替え、学習済み係数と基盤モデルを固定した。既定は従来の検索のまま。[集計と入力ハッシュ](./results.json)を参照。

| 条件 | 正解 | 直接質問 | 言い換え | 未記録で保留 | 誤答 | 取りこぼし |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全候補・従来 | 188/216 | 67/72 | 51/72 | 70/72 | 2 | 26 |
| 全候補・併用 | 189/216 | 67/72 | 52/72 | 70/72 | 2 | 25 |
| 全候補・一律で最大加点 | 193/216 | 67/72 | 56/72 | 70/72 | 2 | 21 |
| 既存会話・従来 | 62/72 | 24/24 | 14/24 | 24/24 | 0 | 10 |
| 既存会話・併用 | 63/72 | 24/24 | 15/24 | 24/24 | 0 | 9 |
| 追加会話・従来 | 51/72 | 20/24 | 12/24 | 19/24 | 5 | 16 |
| 追加会話・併用 | 52/72 | 20/24 | 13/24 | 19/24 | 5 | 15 |

併用でそれぞれ1問が保留から正解になり、正解からの悪化は0問だった。全候補と既存会話で改善したのは同じ「プレゼン用スライドは全部で何ページ？」で、根拠は「スライドの枚数は二十枚です。」。全候補では首位スコアが 0.5272 から 0.7525 に変わり、同じ再確認モデルの判定値 0.1053 と組み合わせると採用条件を満たした。追加会話では「木の鉢置きの背丈は何センチ？」に対して高さ四十センチの発言を選べた。似た名前・型番を集めた36問は両方式とも27問正解。追加会話では実験室の外線を内線で答えるなど、未記録の項目への誤答が両方式で同じ5件残った。

全候補の対照条件 `unconditional_bonus` は属性・順位差・同名の競合・R0・再確認を有効にしたまま、首位のオッズを一律に4倍にした。これは語句照合に固有の効果を調べるため、併用結果を見てから追加した評価専用の比較である。併用版の上積みを語句検索の寄与とは断定できない。一律加点の実運用上の安全性も未検証。いずれも既定に採用していない。

## 評価の範囲

- 全候補は audit・heldout・blind・external の合成72話題。`verified` の最終判定を集計した。併用で候補順の反転による選択の不一致は0問、R0 の情報消去後の採用は0件。
- 既存会話は blind と heldout を再利用するので、全候補と合算できない。追加会話には併用結果を見る前に固定した [似た対象](./similar.tsv) と [日常の発言](./everyday.tsv) を使用した。各会話試験では一時個体に2組の会話を作り、12発言の登録と再起動後の36問を各組で実行した。計96ターン中、採点対象は72問。正しい発言の引用と根拠 ID、または未記録時の保留で正解とした。
- 既存設問は開発中にも参照済み。追加設問も今回作成した小規模な合成例であり、実ユーザーの履歴や長期運用での効果は未測定。正解差は各1問で一般化には足りない。併用を外すと変更前の全候補と会話の判定を再現できた。
- 追加したのは最終候補に対する語句検索。前段の候補から漏れた発言や、意味検索で首位にならなかった発言は拾えない。[実装と有効化手順](../../../docs/individual.md)を参照。

## 再現手順

リポジトリ直下で実行する。モデルと実行ファイルを準備済みなら最初の行は省略できる。

```bash
scripts/amatsukaze --resident-api --prepare --sakiyomi
scripts/amatsukaze --resident-api --evaluate
scripts/amatsukaze --resident-api --evaluate --sakiyomi
scripts/amatsukaze --resident-api --conversation-check --no-writer
scripts/amatsukaze --resident-api --conversation-check --no-writer --sakiyomi
scripts/amatsukaze --resident-api --smoke --no-writer --sakiyomi
```

追加会話では一時ディレクトリにだけテストファイルを配置する。既存の TSV は変更しない。`--checkpoint` の指定はローカル配置に合わせる。

```bash
(
  set -eu
  root=$PWD
  tmp=$(mktemp -d)
  trap 'rm -f "$tmp/evaluation/fusion/blind.tsv" "$tmp/evaluation/fusion/heldout.tsv"; rmdir "$tmp/evaluation/fusion" "$tmp/evaluation" "$tmp"' EXIT
  mkdir -p "$tmp/evaluation/fusion"
  cp evaluation/fusion/sakiyomi/similar.tsv "$tmp/evaluation/fusion/blind.tsv"
  cp evaluation/fusion/sakiyomi/everyday.tsv "$tmp/evaluation/fusion/heldout.tsv"
  cd "$tmp"
  run_conversation() {
    "$root/target/debug/amatsukaze-api" --home "$root/.local/fusion" \
      --checkpoint "$root/../../minidora/2026-12-14/work/master/hf/model.safetensors" \
      --conversation-check --no-writer "$@"
  }
  run_conversation
  run_conversation --sakiyomi
)
```
