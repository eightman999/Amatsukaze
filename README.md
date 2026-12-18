# Amatsukaze

**澪との会話と、過去に決めたことの確認をひとつの画面で。** Kamimusuhi が個体と会話の記録を保ち、Minidora Swarm、Miidu、Babelea が質問に合う本人の発言を探します。あいまいなときは判断を保留し、訂正や撤回を次の選択に反映します。

[English](README.en.md) · [導入ガイド](docs/amatsukaze.md) · [実測と論文](evaluation/fusion/README.md) · [澪の3D](scripts/mio_humanoit/VIEWER.md) · [ランタイムの仕様](deepwiki/README.md)

## まず試す

Rust 1.92 と Bash を使います。モデルを用意する前に、一時的な個体と固定応答で再起動後の会話の引き継ぎを検査できます。既存の個体にも外部の推論サーバーにも接続しません。

```bash
scripts/demo-local
```

## このMacで澪を起動する

Apple Silicon、Xcode Command Line Tools、[指定の Minidora 重み](scripts/fusion/sources.lock.json)が必要です。重みが既定の場所にある場合は次の手順です。初回の準備では、足りない公開モデルとツールを取得します。

```bash
scripts/amatsukaze --prepare
scripts/amatsukaze --check
scripts/amatsukaze --open
```

- 準備済みのMacでは [Amatsukaze.command](scripts/Amatsukaze.command) から起動できます。お試しには `scripts/amatsukaze --temporary --open` を使います。
- 会話で「本棚のラベルは薄明色です」と伝え、後で「本棚のラベルは何色？」と尋ねてください。`/notes` で根拠を、`/help` でコードの確認や計算を含む機能を確認できます。
- 通常の保存先は `.local/fusion/individual` です。ループバック以外には公開しないでください。他の場所の重み、任意の作文モデル、Core ML の確認方法は[導入ガイド](docs/amatsukaze.md)にあります。
- 遠隔推論は既定で無効です。[AXIOM](scripts/fusion/axiom/README.md) を明示的に選んだ場合にだけ SSH 接続し、`/deep` の後に書いた本文を送ります。

## 構成と検証

Rust が会話、検索、訓練、検証、GLB の処理を担当し、C++20 と Objective-C++ が数値処理と Core ML を担当します。画面は JavaScript、WebGL、Three.js、Humanoit を使います。Python 環境は不要です。

| 確認内容 | 入口 |
| --- | --- |
| モデル不要のローカルCI | `bash scripts/ci-local.sh` |
| 一時個体での実モデル試験 | `scripts/amatsukaze --smoke` |
| 会話の記憶と訂正 | `scripts/amatsukaze --conversation-check` |
| モデル別の比較と誤り | [評価記録](evaluation/fusion/README.md) |
| 澪の原型、表情、手指の検証 | [制作データの扱い](scripts/mio_humanoit/BUILD.md) |

このリポジトリは [Kamimusuhi のソース](https://github.com/eightman999/kamimusuhi/tree/afbdf5cb0411e5908e6b93d153892e3cec4abf6d) を起点に、ローカルセットアップの変更を含めて独立させました。個体データ、秘密情報、学習済み基盤モデルの重み、専用の3D原型は含みません。原型がないときは既存の3D衣装で表示します。

[ライセンス](LICENSE) · [適用範囲](LICENSING.md) · [外部素材の表記](scripts/mio_humanoit/LICENSES.md)
