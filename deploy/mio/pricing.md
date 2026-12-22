# 澪の外部モデル選択と参考料金

2026年12月22日調査。入力・出力はキャッシュを使わない100万トークン当たりの公表単価。定額プランの契約料と従量単価は別の料金体系で、表の金額を契約料金に足すものではありません。

| 経路 | モデル | 入力 | 出力 | 参照先・注意点 |
|---|---|---:|---:|---|
| OpenCode Go | DeepSeek V4.1 Flash | $0.30 | $1.20 | [Go](https://opencode.ai/docs/console/go/) は月額 $10、Plus は $40。[API 料金表](https://opencode.ai/console/models) の1214版の通常価格を使用。調査時の割引価格は $0.12 / $0.48 |
| HAI | Qwen3.8 Flash Next Uncensored | ¥180 | ¥640 | [旧掲載の料金表](https://hai.hcloud.ltd/pricing/) による参考値。最新の一覧では同じモデル名の掲載を確認できず、現行の適用額は未確認 |
| HAI | Qwen3.8 27B Uncensored | ¥70 | ¥480 | [HAI 料金](https://hai.hcloud.ltd/pricing) の Go / Plus / Max は月額 ¥1,980 / ¥4,980 / ¥12,800。対象モデルはプラン別に確認する |
| Groq | GPT OSS 120B | $0.15 | $0.60 | [Groq モデル一覧](https://console.groq.com/docs/models) の従量料金。無料枠内の参照額は0 |
| Mistral | DeepSeek V4.1 Flash 1017 | $0.30 | $1.20 | [Mistral API 料金](https://docs.mistral.ai/inference/pricing)。Vibe 等の定額契約とは区別する |
| Cerebras | GPT OSS 120B | $0.35 | $0.75 | [Developer 料金](https://www.cerebras.ai/pricing)。従量設定のままでは自動選択の対象外 |
| OpenRouter | Gemma 4 31B IT free | $0 | $0 | [無料版](https://openrouter.ai/google/gemma-4-31b-it:free) のみ。無料でもデータ利用条件を満たす必要がある |
| GLM の中継 | GLM-5.3-Flash | $0.15 | $0.50 | [Z.AI 公表単価](https://docs.z.ai/guides/overview/pricing) を参考に使用。中継先の契約額は未確認 |

## 選択方法

1. 使用可能な経路は、運用者がプロバイダーと公開範囲を確認して常駐設定に登録した範囲に限ります。本人の記憶や過去の会話は転送しません。料金区分が不明または従量の経路、設定との不一致、生成失敗、容量不足は候補から外します。外部への依頼は一つの経路に固定し、失敗時は手元に戻します。
2. SQLite の直近1,000件から経路とモデルが一致する試行を最大32件集計します。同一依頼の集計行は数えません。正の費用が記録された経路も除外します。実際に生成できた経路を未計測より優先します。
3. 同じ条件の候補を、失敗・待ち時間・参考価格の合計が小さい順に選びます。重みは安定性60%、速度20%、価格20%を上限にした初期設定です。失敗は 600 × (失敗数 + 1) ÷ (試行数 + 2)。待ち時間は成功時の中央値を100ミリ秒で1点とし、上限200点、未知は100点。価格は入力1,000・出力500トークンの参考額を25マイクロ米ドルで1点とし、上限200点、未知は200点です。各項は整数に切り捨てます。円換算は比較用に1ドル150円と仮定し、固定の試算額を使います。無料枠とローカルの価格点は0です。
4. これは応答を得られた実績と費用の比較です。正答率の測定には別途評価が必要です。料金変更時は個体 API の `router.rs` にある `reference_cost` とこの表を一緒に更新してください。

## 利用枠の注意

[OpenCode Go](https://opencode.ai/docs/console/go/) は Use balance が有効なとき、[HAI](https://hai.hcloud.ltd/pricing) は対象枠を使い切ってクレジットが残っているとき、残高が使われることがあります。ルーターは提供元の課金設定を変更しません。履歴上の未記録とゼロは区別し、追加支出を許さない運用では契約側の上限も確認してください。

DeepSeek の通常の短い応答は、出力予算を思考だけで使い切らないように [thinking の指定](https://api-docs.deepseek.com/guides/thinking_mode/) を使います。この指定は照合済みの OpenCode Go の対象モデルに限り、ほかのモデルや手動でのプロバイダー呼び出しには追加しません。
