# Amatsukaze

**澪との会話と、過去に決めたことの確認をひとつの画面で。**

Kamimusuhi が個体と会話記録を保持し、Minidora Swarm・Miidu・Babelea が質問に合う本人の発言を探します。あいまいなときは判断を保留し、訂正や撤回を次の選択に反映します。

[English](README.en.md) · [導入ガイド](docs/amatsukaze.md) · [実測と論文](evaluation/fusion/README.md) · [澪の 3D](scripts/mio_humanoit/VIEWER.md) · [ランタイム仕様](deepwiki/README.md)

---

## 1. まず試す（モデル不要）

**必要環境**: Rust 1.92 / Bash

一時的な個体と固定応答を使い、再起動後の会話の引き継ぎを検査します。既存の個体や外部推論サーバーには接続しません。

```bash
scripts/demo-local
```

## 2. この Mac で澪を起動する

**必要環境**: Apple Silicon / Xcode Command Line Tools / [指定の Minidora 重み](scripts/fusion/sources.lock.json)

初回の準備では、不足している公開モデルとツールを取得します。

```bash
scripts/amatsukaze --prepare
scripts/amatsukaze --check
scripts/amatsukaze --open
```

### 起動後の使い方・保存先

- **再起動**: 準備済みの Mac では [Amatsukaze.command](scripts/Amatsukaze.command) から起動できます。一時環境で試す場合は `scripts/amatsukaze --temporary --open` を実行します。
- **試用コマンド**: 会話で「本棚のラベルは薄明色です」と伝え、後で「本棚のラベルは何色？」と尋ねてみてください。`/notes` で根拠を、`/help` でコード確認や計算を含む機能一覧を表示できます。
- **保存先と公開範囲**: 通常データは `.local/fusion/individual` に保存されます。ループバック以外には公開しないでください。別の重み配置、任意の作文モデル、Core ML の確認方法は [導入ガイド](docs/amatsukaze.md) を参照してください。
- **遠隔推論**: 既定では無効です。[AXIOM](scripts/fusion/axiom/README.md) を明示的に選択した場合のみ SSH 接続し、`/deep` に続けた本文だけを送信します。

## 3. 技術構成

| 層 | 技術・役割 |
| --- | --- |
| コア・処理 | Rust（会話・検索・訓練・検証・GLB 処理） |
| 数値計算・推論 | C++20 / Objective-C++（数値処理・Core ML） |
| UI・3D 表示 | JavaScript / WebGL / Three.js / Humanoit |

Python 環境は不要です。

## 4. 検証入口

| 確認内容 | コマンド / 資料 |
| --- | --- |
| モデル不要のローカル CI | `bash scripts/ci-local.sh` |
| 一時個体での実モデル試験 | `scripts/amatsukaze --smoke` |
| 会話の記憶と訂正 | `scripts/amatsukaze --conversation-check` |
| モデル別の比較と誤り | [評価記録](evaluation/fusion/README.md) |
| 澪の原型・表情・手指の検証 | [制作データの扱い](scripts/mio_humanoit/BUILD.md) |

---

## 出自・ライセンス

本リポジトリは [Kamimusuhi のソース](https://github.com/eightman999/kamimusuhi/tree/afbdf5cb0411e5908e6b93d153892e3cec4abf6d) を起点に、ローカルセットアップの変更を加えて独立させたものです。個体データ・秘密情報・学習済み基盤モデルの重み・専用の 3D 原型は含みません（原型が無い場合は既存の 3D 衣装で表示します）。

[ライセンス](LICENSE) · [適用範囲](LICENSING.md) · [外部素材の表記](scripts/mio_humanoit/LICENSES.md)
