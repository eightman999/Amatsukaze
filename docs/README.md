# Amatsukaze のドキュメント

[個体 API](individual.md)では、澪の会話状態を保持するローカルサーバーと CUDA の準備を説明します。

- [起動、モデル、記憶、3Dと接続範囲](amatsukaze.md)
- [Windows・Linux・Mac 共通端末と API](portable.md) ・ CPU と CUDA、変換と照合、検証範囲
- [モデルの重みを用意する](weights.md) ・ Minidora の入手先、自動取得の範囲、容量、任意の Qwen と AXIOM
- [統合の実測値と失敗例、参考文献](../evaluation/fusion/README.md)
- [澪の表示と操作](../scripts/mio_humanoit/VIEWER.md) ・ [制作データ](../scripts/mio_humanoit/BUILD.md)
- [AXIOMの遠隔推論](../scripts/fusion/axiom/README.md)
- [Kamimusuhi の内部仕様](../deepwiki/README.md) ・ [常駐ノード](../deploy/resident/README.md)
- [タスクの記録](implementation/commitment-engine.md) ・ [ノード間通信](implementation/intercom.md)

## Kamimusuhi の実験資料

Amatsukaze に収録した実験記録のうち、次の5件は一部の図表や関連資料を元のリポジトリに残しています。各リンクから同じ版の記録を開くと、本文中の参照先をたどれます。

- [研究の経緯と実験の採否](https://github.com/eightman999/kamimusuhi/blob/afbdf5cb0411e5908e6b93d153892e3cec4abf6d/docs/research/history.md)
- [G0 v5 の実験の系譜と事前検査](https://github.com/eightman999/kamimusuhi/blob/afbdf5cb0411e5908e6b93d153892e3cec4abf6d/experiments/g0_v5/G0_V5_REPORT.md)
- [K0 E2 の能動的な情報取得の図表と集計](https://github.com/eightman999/kamimusuhi/blob/afbdf5cb0411e5908e6b93d153892e3cec4abf6d/experiments/k0_e2_active_info/artifacts/primary/K0_E2_REPORT.md)
- [K0 F の内部状態と負荷の図表](https://github.com/eightman999/kamimusuhi/blob/afbdf5cb0411e5908e6b93d153892e3cec4abf6d/experiments/k0_f_interoception/results/20260910/K0_F_REPORT.md)
- [T0 の結果と初版の無効化に関する記録](https://github.com/eightman999/kamimusuhi/blob/afbdf5cb0411e5908e6b93d153892e3cec4abf6d/experiments/t0/reports/T0_RESULTS.md)

[トップに戻る](../README.md)
