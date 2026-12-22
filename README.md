# Amatsukaze

**澪との会話と、過去に決めたことの確認をひとつの画面で。**

Kamimusuhi が個体と会話記録を保持し、Minidora Swarm・Miidu・Babelea が質問に合う本人の発言を探します。あいまいなときは判断を保留し、訂正や撤回を次の選択に反映します。

[English](README.en.md) · [導入ガイド](docs/amatsukaze.md) · [重みの入手と配置](docs/weights.md) · [実測と論文](evaluation/fusion/README.md) · [澪の 3D](scripts/mio_humanoit/VIEWER.md) · [ランタイム仕様](deepwiki/README.md)

---

## Windows x64・Linux x64・Mac の共通端末版

[準備とサーバー接続](docs/portable.md) に従い、1台で会話する場合は `amatsukaze`、推論側は `--serve`、操作側は `--connect` を使います。接続専用のPCには重みも Python も不要です。新しいサーバーの履歴はメモリ上にあり、Kamimusuhi の既存個体にも接続できます。実際の推論と端末間の通信は未検証です。

## ローカル API で澪の会話を引き継ぐ

[個体 API の準備](docs/individual.md)を済ませた Mac では、`scripts/amatsukaze --resident-api` で専用の個体を起動します。[Linux で CUDA を使う手順](deploy/amatsukaze/README.md)もあります。端末版と 3D 画面の起動方法は従来どおりです。

## Mac の OpenCode から使う

[MiniDora Swarm と Muse を Linux に常駐させる手順](deploy/mio/README.md)では、モデル名 `amatsukaze/mio` で接続します。ツールの実行と権限確認は Mac の OpenCode が担当し、Linux 側は SSH 内の専用ソケットで推論を受け付けます。

## 1. まず試す（モデル不要）

**必要環境**: Rust 1.92 / Bash

一時的な個体と固定応答を使い、再起動後の会話の引き継ぎを検査します。既存の個体や外部推論サーバーには接続しません。

```bash
scripts/demo-local
```

## 2. この Mac で澪を起動する

Apple Silicon の Mac、Rust 1.92、Xcode Command Line Tools を使います。

**最初に [Minidora GLA の重み（16.4 MB）を取得](docs/weights.md#minidora-の準備)** し、`.local/minidora.safetensors` に保存します。残りの必須モデルとツールは `--prepare` が取得します。Qwen と AXIOM は任意です。

```bash
scripts/amatsukaze --prepare --checkpoint .local/minidora.safetensors
scripts/amatsukaze --check --checkpoint .local/minidora.safetensors
scripts/amatsukaze --open --checkpoint .local/minidora.safetensors --no-writer
```

### 起動後の使い方・保存先

- **再起動**は上の最後のコマンドだけでできます。一時環境で試すには `--temporary` を加えます。[Amatsukaze.command](scripts/Amatsukaze.command) を Finder から開く場合は [Minidora の既定パス](docs/weights.md#minidora-の準備) が必要です。
- **試用コマンド**: 会話で「本棚のラベルは薄明色です」と伝え、後で「本棚のラベルは何色？」と尋ねてみてください。`/notes` で根拠を、`/help` でコード確認や計算を含む機能一覧を表示できます。
- **保存先と公開範囲**: 通常データは `.local/fusion/individual` に保存されます。ループバック以外には公開しないでください。長めの文案を作る場合は [Qwen の追加方法](docs/weights.md#作文に-qwen-を追加する) を参照してください。
- **遠隔推論**: 既定では無効です。[AXIOM](scripts/fusion/axiom/README.md) を明示的に選択した場合のみ SSH 接続し、`/deep` に続けた本文だけを送信します。

## 3. 技術構成

| 層 | 技術・役割 |
| --- | --- |
| コア・処理 | Rust（会話・検索・訓練・検証・GLB 処理） |
| 数値計算・推論 | C++20 / Objective-C++（数値処理・Core ML） |
| UI・3D 表示 | JavaScript / WebGL / Three.js / Humanoit |

Mac の標準構成では Python 環境は不要です。共通端末版ではモデルを実行する側で PyTorch を使います。

## 4. 検証入口

| 確認内容 | コマンド / 資料 |
| --- | --- |
| モデル不要のローカル CI | `bash scripts/ci-local.sh` |
| 一時個体での実モデル試験 | `scripts/amatsukaze --smoke --no-writer --checkpoint .local/minidora.safetensors` |
| 会話の記憶と訂正 | `scripts/amatsukaze --conversation-check --checkpoint .local/minidora.safetensors` |
| モデル別の比較と誤り | [評価記録](evaluation/fusion/README.md) |
| 澪の原型・表情・手指の検証 | [制作データの扱い](scripts/mio_humanoit/BUILD.md) |

---

## 出自・ライセンス

本リポジトリは [Kamimusuhi のソース](https://github.com/eightman999/kamimusuhi/tree/afbdf5cb0411e5908e6b93d153892e3cec4abf6d) を起点に、ローカルセットアップの変更を加えて独立させたものです。個体データ・秘密情報・学習済み基盤モデルの重み・専用の 3D 原型は含みません（原型が無い場合は既存の 3D 衣装で表示します）。

[ライセンス](LICENSE) · [適用範囲](LICENSING.md) · [外部素材の表記](scripts/mio_humanoit/LICENSES.md)
