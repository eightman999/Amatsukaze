# 天津風 / Amatsukaze

**Kamimusuhi 上で動く常駐対話・コミュニティ小モデル統合・推論ゲートウェイ（Service 層）。**

[Kamimusuhi](https://github.com/eightman999/kamimusuhi) が個体と会話記録の正本を保持し、Minidora Swarm・Miidu・Babelea などのコミュニティ小モデルやローカル推論モデルを組み合わせて、質問に合う本人の発言を探します。あいまいなときは判断を保留し、訂正や撤回を次の選択に反映します。

[English](README.en.md) · [導入ガイド](docs/amatsukaze.md) · [重みの入手と配置](docs/weights.md) · [実測と評価](evaluation/fusion/README.md) · [個体 API](docs/individual.md) · [OpenCode ゲートウェイ](deploy/mio/README.md)

## 3リポジトリ体制

| 役割 | リポジトリ | 担当 |
|---|---|---|
| **Core** | [Kamimusuhi](https://github.com/eightman999/kamimusuhi) | 個体・継続性カーネル・SQLite永続化・権限境界・最小ランタイム／常駐API（Rust） |
| **Experiment** | [Takamimusuhi](https://github.com/eightman999/Takamimusuhi) | 認知器官の23実験系統、負の結果・監査台帳、研究サーベイ |
| **Service** | **Amatsukaze**（このリポジトリ） | Kamimusuhi を依存として利用する常駐対話・コミュニティ小モデル統合・OpenCode 推論ゲートウェイ |

---

## 実行形態

### 1. Windows x64・Linux x64・Mac の共通端末版
[準備とサーバー接続](docs/portable.md) に従い、1台で会話する場合は `amatsukaze`、推論側は `--serve`、操作側は `--connect` を使います。接続専用の PC には重みも Python も不要です。既存の Kamimusuhi 常駐個体にも接続できます。

### 2. ローカル個体 API（Mac / Linux CUDA）
[個体 API の準備](docs/individual.md)を済ませた Mac では、`scripts/amatsukaze --resident-api` で Kamimusuhi 組み込み個体 API（`amatsukaze-api`）を起動します。[Linux で CUDA を使う手順](deploy/amatsukaze/README.md)もあります。

### 3. Mac の OpenCode から使う（Linux ゲートウェイ）
[MiniDora Swarm と Muse / Qwen4 を Linux に常駐させる手順](deploy/mio/README.md)では、モデル名 `amatsukaze/mio` で接続します。ツールの実行と権限確認は Mac の OpenCode が担当し、Linux 側は SSH 内の専用ソケットで推論と記憶照合（`mio-recall`）を受け付けます。

---

## 技術構成

| 層 | 技術・役割 |
| --- | --- |
| 継続性・個体基盤 | [Kamimusuhi](https://github.com/eightman999/kamimusuhi)（Cargo git 依存で参照） |
| サービス・検索・API | Rust（`amatsukaze` / `amatsukaze-api` / `mio-recall`） |
| 数値計算・推論 | C++20 / Objective-C++（Core ML / Accelerate）または PyTorch / llama.cpp |
| OpenCode ゲートウェイ | Python（`deploy/mio/`） |

---

## 検証入口

| 確認内容 | コマンド / 資料 |
| --- | --- |
| モデル不要のローカル CI | `bash scripts/ci-local.sh` |
| 一時個体での実モデル試験 | `scripts/amatsukaze --smoke --no-writer --checkpoint .local/minidora.safetensors` |
| 会話の記憶と訂正 | `scripts/amatsukaze --conversation-check --checkpoint .local/minidora.safetensors` |
| モデル別の比較と誤り | [評価記録](evaluation/fusion/README.md) |

---

## 出自・ライセンス

本リポジトリは [Kamimusuhi](https://github.com/eightman999/kamimusuhi) を Core 依存として利用する Service 層です。個体データ・秘密情報・学習済み基盤モデルの重みは含みません。

[MIT License](LICENSE) · [適用範囲](LICENSING.md) · [第三者の権利表示](THIRD_PARTY_NOTICES.md)
