# Amatsukaze のモデルと重み

Windows・Linux・Mac の [共通端末版](portable.md) は `--prepare` で Minidora も取得します。既存の重みを使う場合は `--checkpoint FILE` を指定します。接続専用の端末では重みは不要です。

**Mac で澪を動かすとき、先に用意する重みは Minidora GLA の1ファイルだけです。** 残りの必須モデルは `--prepare` が取得します。固定応答で会話の引き継ぎだけを試す場合は、重みなしで `scripts/demo-local` を実行できます。

| 必要な場面 | 用意するもの | ファイル容量の目安 |
| --- | --- | ---: |
| 必須・最初に手動で取得 | [Minidora GLA](#minidora-の準備) | 16.4 MB |
| 必須・`--prepare` で自動取得 | [検索や短い雑談に使うモデルと語彙](#自動で取得するファイル) | 約634 MB |
| 任意・一般質問や長めの文案 | [Qwen3.5-4B](#作文に-qwen-を追加する) | 2.74 GB |
| 任意・別のマシンで `/deep` に回答 | [AXIOM とベースモデル](#遠隔推論に-axiom-を使う) | 約75 GB |

容量は配布ファイルの合計です。Rust のビルド、CLI、Core ML の変換結果やキャッシュには別途空き容量が必要です。

## Minidora の準備

Apple Silicon の Mac で Rust 1.92 と Xcode Command Line Tools を用意し、リポジトリ直下で実行します。[summerAIO/minidora の固定版](https://huggingface.co/summerAIO/minidora/blob/53404e26476550a0504575477e7c71235573183c/model.safetensors) の `model.safetensors`（16,363,808 バイト）を、ここでは `.local/minidora.safetensors` として保存します。すでに同じファイルを持っている場合はダウンロードを省き、以降のパスを読み替えてください。

```bash
mkdir -p .local
if [ ! -e .local/minidora.safetensors ] && [ ! -L .local/minidora.safetensors ]; then
  curl -q -fL --remove-on-error --proto '=https' --proto-redir '=https' \
    -o .local/minidora.safetensors \
    'https://huggingface.co/summerAIO/minidora/resolve/53404e26476550a0504575477e7c71235573183c/model.safetensors'
fi
echo '5e795aa0798a65f8213c7e408916cda4ec2ab10bb2de8c584b6b94b0223862ce  .local/minidora.safetensors' | shasum -a 256 -c -
```

`.local/minidora.safetensors: OK` が出たら、次の順に実行します。`--prepare` も最初に [Minidora の SHA-256](../scripts/fusion/sources.lock.json) を照合するため、別の版や同名の別モデルでは先に進めません。

```bash
scripts/amatsukaze --prepare --checkpoint .local/minidora.safetensors
scripts/amatsukaze --check --checkpoint .local/minidora.safetensors
scripts/amatsukaze --open --checkpoint .local/minidora.safetensors --no-writer
```

1. `--prepare` は Git、curl、tar、make、Cargo を使って不足分を取得します。
2. `--check` で `PASS Minidora, JevLite, R0, Akebono, Miidu, reranker, Babelea, lci` と出れば、基本のファイルと CLI が揃っています。
3. `--open` で会話画面が開きます。**次回からは最後のコマンドだけ**で起動できます。`--no-writer` は追加の作文モデルを無効にします。

`--checkpoint` の指定は保存されません。省略時や Finder からの起動時は `../../minidora/2026-12-14/work/master/hf/model.safetensors` を参照します。実際の会話と再起動まで試すには[導入ガイドの検証例](amatsukaze.md#環境と再現)を参照してください。

## 自動で取得するファイル

保存先は既定の `.local/fusion/` からの相対パスです。配布元の版、ファイル名、サイズ、照合値は [models.lock.json](../scripts/fusion/models.lock.json) に、取得対象の選び方は [assets.rs](../crates/amatsukaze/src/assets.rs) にあります。

| 配布元 | 何に使うか | 保存先 | 容量 |
| --- | --- | --- | ---: |
| [Miidu-Embedding-v0.1](https://huggingface.co/natutubaki/Miidu-Embedding-v0.1) | Kaname・Saguru・Tabanu で質問と発言の近さを測る | `models/miidu/` | 105.6 MB |
| [R0 memory gate](https://huggingface.co/eightman999/kamimusuhi-r0-memory-gate) | 選んだ発言の番号を読み戻せるか確認する | `models/r0/coreml/r0_mlp_s0.mlpackage` | 0.29 MB |
| [japanese-reranker-xsmall-v2](https://huggingface.co/hotchpotch/japanese-reranker-xsmall-v2) | 質問と根拠の関連が弱い場合に採用を見送る | `models/reranker/` | 147.1 MB |
| [JevLite-SWEChat-ja](https://huggingface.co/eightman999/jevlite-swechat-ja) | 応答の前後に会話の状態を判定する | `jev/jevlite-512.mlpackage` | 265.9 MB |
| [ModernBERT-ja の語彙と設定](https://huggingface.co/sbintuitions/modernbert-ja-130m) | JevLite と再ランキング用に文章をトークンに分ける。モデル本体は取得しない | `models/tokenizer/` | 8.6 MB |
| [Akebono-27m-chat](https://huggingface.co/hisakata-ai/akebono-27m-chat) | 挨拶や短い雑談の返答を作る | `models/akebono/` | 106.3 MB |

Akebono は取得した重みから `akebono-128.mlpackage` を生成します。検索用の Babelea とテスト選択用の lci は `bin/` に置くコマンドです。

### Kamimusuhi のモデルをすでに持っている場合

[Mac 版](../crates/amatsukaze/native/models.mm)が使う Core ML パッケージのうち、R0 と JevLite は再利用できます。`--prepare` は保存先が空なら次の場所をリポジトリ直下から探し、見つけたパッケージにリンクして中身を照合します。見つからなければ公開版を取得するので、Takamimusuhi や open-jev-coreml を別途クローンする必要はありません。

- **R0** は [2026年11月27日に再学習した MLP の seed 0](https://huggingface.co/eightman999/kamimusuhi-r0-memory-gate/tree/2ea89cce568ce41bdc54d0e08f41fb08250dc305/coreml/r0_mlp_s0.mlpackage) を使います。ほかの seed や PyTorch の学習用ファイルは不要です。[学習時のコードと設定](https://github.com/eightman999/kamimusuhi/tree/26899cda7500650e6b51d5130e674af98a580a5a/experiments/r0) と [移管先の再学習結果](https://github.com/eightman999/Takamimusuhi/blob/ff4042412a7ddfd0a7de9f1890a4f8d523c62a8a/experiments/r0/reports/R0_RESULTS_RECREATED_2026-11-27.md) も参照できます。
  - まず移管先の `../Takamimusuhi/experiments/r0/artifacts/coreml/r0_mlp_s0.mlpackage` を探します。そこになければ、従来の `experiments/r0/artifacts/coreml/r0_mlp_s0.mlpackage` を探します。
- **JevLite** は [512 版](https://huggingface.co/eightman999/jevlite-swechat-ja/tree/f547469aab39e9bb3583ec33c21ea7f37b66c4c5/coreml/jevlite-512.mlpackage) だけを使います。128 版と 256 版は不要です。語彙には上表の ModernBERT-ja を使います。
  - 参照先は `../open-jev-coreml/artifacts/coreml-swechat-ja-ane-v1/jevlite-512.mlpackage` です。

### 研究資料の移管後にR0だけが見つからない場合

旧環境のリンクが移管前の `kamimusuhi/experiments/r0` を指している場合があります。`--prepare` は既存のリンクを上書きしません。既定の保存先を修復するには、`readlink .local/fusion/models/r0/coreml/r0_mlp_s0.mlpackage` で旧パスを指すリンク切れを確認し、そのリンクだけを退避してから `scripts/amatsukaze --prepare` と `scripts/amatsukaze --check` を実行します。`models` を共有している場合は他の利用元にも変更が反映されます。

共有先を変更せずに試すには、ほかの資産が準備済みで、隣の Takamimusuhi に同じ学習済みパッケージがある状態で、評価専用の保存先を用意します。以下は Amatsukaze 直下で実行し、既存のリンクと会話履歴は変更しません。既定以外の Minidora を使う場合は各コマンドに同じ `--checkpoint PATH` を指定します。

```bash
(
  set -eu
  staging=$(mktemp -d)
  echo "評価用の保存先 $staging"
  r0="$PWD/../Takamimusuhi/experiments/r0/artifacts/coreml/r0_mlp_s0.mlpackage"
  test -d "$r0"
  mkdir -p "$staging/models"
  for item in bin jev akebono-128.mlpackage models/akebono models/miidu models/tokenizer models/reranker; do
    ln -s "$PWD/.local/fusion/$item" "$staging/$item"
  done
  scripts/amatsukaze --prepare --home "$staging"
  test "$staging/models/r0/coreml/r0_mlp_s0.mlpackage" -ef "$r0"
  scripts/amatsukaze --home "$staging" --check
  scripts/amatsukaze --home "$staging" --evaluate > "$staging/replay.json"
  python3 evaluation/fusion/verify_snapshot.py --replay "$staging/replay.json"
)
```

評価後に表示された一時ディレクトリだけを片付けます。ハッシュが合わない場合は異なるモデルを使った結果として扱い、固定済みの記録とは分けてください。

## 澪の記憶と重みの関係

[Minidora Swarm](../crates/amatsukaze/native/swarm.hpp) は、同じ文章を末尾の短い範囲、もう少し長い範囲、記号などを残して間引いた範囲の3通りで読み、質問に近い発言を探します。3通りとも同じ重みを使います。Minidora や Miidu が測った類似度など、16個の特徴を組み合わせる[検索用の学習済み係数](../scripts/fusion/head.json)はリポジトリに含まれます。

会話の履歴や訂正の根拠は Kamimusuhi が `.local/fusion/individual/` に保存します。重みだけを別の Mac に用意しても会話は引き継がれません。`--home DIR` を使うとモデルの保存先と個体の保存先が両方変わります。`--checkpoint` は別に指定します。

### 保存済みの実験結果の読み方

| 何を確かめたか | 記録された結果 |
| --- | --- |
| [R0 が候補の番号を読み戻せるか](../evaluation/fusion/native-models.json) | 制御した入力で60件中60件成功。手掛かりを消すと採用は0件。日本語の意味理解の試験は含まない |
| [検索器が正しい発言を選ぶか、根拠がなければ保留するか](../evaluation/fusion/native-results.json) | 合成216問で、関連度の再確認を加えると誤採用は7件から2件に減り、取りこぼしは19件から26件に増えた。再確認後の正解は188件 |
| [再起動を挟んだ会話で思い出せるか](../evaluation/fusion/native-conversation.json) | 72問中62問正解。内訳は直接質問24/24、言い換え14/24、未記録の質問での保留24/24 |

検索と会話の試験では、開発中に確認した問題も使っています。[評価条件と失敗例](../evaluation/fusion/README.md)を含めて読んでください。

## 作文に Qwen を追加する

任意の [Qwen3.5-4B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf) は手動で取得します。ビルド時に Homebrew の llama.cpp、ggml、json-c が必要です。別の量子化版は [writer の SHA-256](../scripts/fusion/sources.lock.json) と一致しません。

```bash
writer="$HOME/Models/Qwen3.5-4B-Q4_K_M.gguf"
scripts/amatsukaze --verify-writer --writer "$writer"
scripts/amatsukaze --open --checkpoint .local/minidora.safetensors --writer "$writer"
```

`writer` は実際の保存場所に合わせます。`--check` の対象に Qwen は含まれません。`--verify-writer` で重みの照合と生成を試せます。通常起動では既定の `../../data/models/gaze-lab/qwen35_4b/Qwen3.5-4B-Q4_K_M.gguf` と対応ライブラリが揃うと、最初の対象質問で読み込みます。無効にするには `--no-writer` を使います。

## 遠隔推論に AXIOM を使う

[AXIOM-0-27B](https://huggingface.co/Negix/AXIOM-0-27B) と [sabi-noema-1.5](https://huggingface.co/sabicap/sabi-noema-1.5) は `--prepare` の対象外です。`--stage-axiom DIR` で一式を取得し、`--check-axiom DIR` で照合できます。`--axiom-host` を指定すると起動時に SSH 接続するため、使う場合だけ[接続先の準備と送信範囲](../scripts/fusion/axiom/README.md)を確認してください。

## 困ったとき

| 表示・症状 | 確認すること |
| --- | --- |
| `開けません`、準備は成功したのに起動できない | 起動時も同じ `--checkpoint` を指定します。相対パスはリポジトリ直下が基準です。 |
| `Minidora チェックポイントが異なります` | 上の `shasum` で確認します。配布ページの HTML や別の版を保存していないか確認してください。 |
| `サイズが違います`、`検証失敗` | 表示されたファイルを固定版と照合します。既存のファイルは保持されます。別の空の `--home` で準備を試す場合は、元の個体を再開するときに元の保存先に戻してください。 |

[導入ガイドに戻る](amatsukaze.md) · [配布物とライセンスの範囲](../LICENSING.md)
