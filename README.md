# AI FX シミュレータ（仮想運用・実取引なし）

機械学習 AI が FX を運用した場合の損得をシミュレーションします。
**実際の発注は一切行いません。** AI の判断結果と仮想取引の履歴・収支をログに残すだけです。

## 仕組み

| 項目 | 内容 |
|---|---|
| データ | Yahoo Finance（`yfinance`、無料・APIキー不要）から実際の為替レートを取得し、`data/` にキャッシュ |
| AI | 勾配ブースティング（scikit-learn `HistGradientBoostingClassifier`）。テクニカル指標（リターン、移動平均乖離、RSI、ATR、ボリンジャー、MACD、時間帯など）を入力にする |
| 予測対象（`label_mode`） | `direction`: 「`horizon_bars` 本後に上がる確率」を予測。`barrier`: 買った場合と売った場合のそれぞれで「損切りより先に利確に届く確率」を予測（売買ルールと同じ判定） |
| 他市場データ（`external_symbols`） | 米10年債利回り・VIX・ドル指数・株価指数などを特徴量に追加できる。1時間足は判断時点までに確定した足のみ、日足は前日以前の値のみを使う（未来データ混入防止） |
| 学習データ | 売買対象ペアに加え、`train_pairs` の他の円ペアも学習に混ぜられる。混ぜるのは売買対象ペアと同じ時間帯で、判断時点までに結果が確定した行だけ |
| 学習方式 | ウォークフォワード。`retrain_every_bars` 本ごとに、その時点で結果が確定したデータだけで再学習（未来データは使わない） |
| 売買ルール | `direction`: 上昇確率 ≥ `buy_threshold` で買い、≤ `sell_threshold` で売り。`barrier`: 期待値＝確率×利確幅−(1−確率)×損切り幅−スプレッド が `min_ev_pips` 以上の側で取引。どちらも損切り/利確/保有時間上限/反対シグナルで決済 |
| コスト | スプレッド（`spread_pips`）を考慮。スワップ金利は未考慮 |
| 証拠金 | 必要証拠金＝数量×価格÷`max_leverage`。証拠金維持率が `losscut_level_pct` を下回ると強制ロスカット |
| 約定 | 足の終値で判断し、**次の足の始値**で約定（新規・決済とも）。損切り・利確は足の高値/安値で判定し、同じ足で両方に触れた場合は保守的に損切り扱い |

## 使い方

```bash
.venv\Scripts\python main.py
```

```bash
.venv\Scripts\python main.py --interval 1d --period 20y
```

### 改良が本当に効いたかを測る

- **最終テスト期間**: `config.json` の `holdout_start`（既定 2026-05-01）以降のデータは、普段の実行では読み込みません。設定を決め終えたら、次のコマンドで **1回だけ** その期間の成績を確認します（何度も見ながら調整すると、その期間にも合わせ込んでしまうため）。

```bash
.venv\Scripts\python main.py --final
```

- **ランダム売買との比較**: 毎回、同じ損切り・利確・保有時間・数量のルールで、方向とタイミングだけをランダムにした売買を 200 回シミュレーションします。成績の「ランダムがAI以上に稼いだ割合(%)」が 5% 未満なら、偶然では説明しにくい目安です。

### フォワードテスト（新しいデータでの検証）

設定を固定したまま、開始時点より後の新しいデータだけで AI の成績を記録し続けます。結果を見て設定を調整できないので、もっとも信頼できる検証です。

```bash
.venv\Scripts\python forward.py
```

- 初回実行時に `config.json` を `forward/frozen_config.json` に固定し、その時刻（次の1時間足）から記録を始めます。以後 `config.json` を変えても、フォワードテストは固定した設定のまま続きます。
- 1日1回程度実行してください（何度実行しても結果は同じで、新しい足が増えた分だけ進みます）。Yahoo は1時間足を直近730日分しか返さないため、価格は `forward/prices_*.csv` に貯め続けます。**1か月以上あけないでください。**
- 結果: `forward/report.md`（現在の成績と直近の取引）、`forward/trades.csv`（取引履歴）、`forward/history.csv`（実行ごとの成績の推移）、`forward/forward.log`（警告）
- 定期実行用に `run_forward.bat` があります（出力は `forward/run.log`）。このPCではタスク スケジューラに **`FX_simulator_forward`**（毎日 9:00、PC が切れていた場合は次に起動したとき）として登録済みです。止めるときはタスク スケジューラで無効化するか、PowerShell で `Unregister-ScheduledTask -TaskName FX_simulator_forward` を実行します。
- 実行中は黒い画面を出さず、終わると画面右下に結果を **5秒だけ** 通知します（`notify_forward.ps1`）。内容は「前日から」の決済回数と損益（前日までの最後の実行との差）と、累計の成績です。失敗したときは「実行に失敗しました」と通知します。Windows の通知機能は「応答不可」などで黙って消されることがあるため使わず、通知風の小さな窓を自前で表示します（キーボード入力は奪いません。クリックするとすぐ閉じます）。左端の色は、前日からの損益がマイナスなら赤、それ以外は緑、失敗時は橙です。
- 設定を変えてやり直すときは `--reset`（それまでの記録は `forward_old_日時` フォルダに退避）。

初回のみ環境構築（作成済み）:

```bash
python -m venv .venv && .venv\Scripts\python -m pip install -r requirements.txt
```

改良パターンの比較（1時間足・日足）:

```bash
.venv\Scripts\python compare.py
```

比較の組み合わせは `--set` で選びます。`pairs`（既定）: USD/JPY だけで学習 vs 円ペア7種をまとめて学習、`stops`: 損切り・利確幅（固定 30/60pips と ATR 連動）、`features`: 正解ラベル・他市場データの4パターン。

`--final` を付けると最終テスト期間で比較します。結果は `logs/compare_YYYYMMDD_HHMMSS/comparison.md`（表）と、パターンごとの `trades_*.csv`・`summary_*.json` に出力されます。

## 設定（config.json）

| キー | 意味 |
|---|---|
| `symbol` / `pair_name` | Yahoo Finance のティッカー（例 `USDJPY=X`, `EURJPY=X`）。損益は円で計算するため **XXX/JPY ペアのみ対応** |
| `interval` / `period` | 足種と取得期間。1h 足は直近 730 日まで、1d 足は 20 年程度まで取得可 |
| `initial_balance_jpy` / `trade_units` | 初期資金（円）と 1 回の取引数量（通貨）。既定は学生向けの 10万円・1,000通貨 |
| `min_trade_units` | 最小取引単位。資金に合わせて数量を切り下げるときの単位 |
| `max_leverage` / `losscut_level_pct` | 最大レバレッジ（国内個人は25倍）と、強制ロスカットになる証拠金維持率（%） |
| `max_effective_leverage` | 実効レバレッジ（取引額÷残高）の上限。超える場合は数量を自動で減らす。`null` で制限なし |
| `spread_pips` / `pip_size` | スプレッドと 1pip の大きさ |
| `stop_loss_pips` / `take_profit_pips` / `max_hold_bars` | 損切り幅、利確幅（`stop_mode` が `fixed` のとき）、最大保有本数 |
| `stop_mode` | 損切り・利確幅の決め方。`fixed`: 固定 pips / `atr`: 注文時点の ATR（平均的な1本の値幅）× 倍率。値動きが大きい時ほど広くなる |
| `atr_period` / `sl_atr_mult` / `tp_atr_mult` | `atr` モードの ATR の期間と、損切り・利確の倍率 |
| `min_ev_atr` | `atr` モードで取引するのに必要な期待値（ATR 何本分か。`min_ev_pips` の代わりに使う） |
| `label_mode` | 予測対象。`direction`（方向）または `barrier`（利確が先か） |
| `train_pairs` | 学習にだけ加える他の円ペアと、そのスプレッド（pips）。例 `{"EURJPY=X": 0.5, "GBPJPY=X": 1.0}`。売買するのは `symbol` のペアだけ。空なら売買対象ペアのみで学習 |
| `external_symbols` | 特徴量に加える他市場のティッカー（例 `["^TNX", "^VIX", "DX-Y.NYB", "^GSPC", "^N225"]`）。空なら USD/JPY のみ |
| `min_ev_pips` | `barrier` モードで取引するのに必要な期待値（pips） |
| `horizon_bars` | `direction` モードで AI が予測する「何本先」 |
| `buy_threshold` / `sell_threshold` | エントリーする AI 確率のしきい値 |
| `min_train_bars` / `train_window_bars` / `retrain_every_bars` | 学習に必要な最小本数、学習に使う直近本数、再学習間隔 |
| `holdout_start` | 最終テスト期間の開始日。これ以降は `--final` を付けたときだけ使う。`null` で分離しない |
| `random_baseline_runs` | 比較用のランダム売買を何回シミュレーションするか |

## 出力（logs/）

実行ごとに `logs/run_YYYYMMDD_HHMMSS/` が作られます。

| ファイル | 内容 |
|---|---|
| `trades.csv` | 仮想取引履歴（売買方向、エントリー/決済の日時・価格、決済理由、pips、損益、決済後残高、AI 確率） |
| `simulation.log` | 時系列の取引ログ（新規・決済・残高）と最終収支 |
| `summary.txt` / `summary.json` | 収支サマリ（純損益、収益率、最大ドローダウン、勝率、PF、AI 的中率と AUC、買い持ちとの比較） |
| `ai_decisions.csv` | 全足での AI 判断（上昇確率、または買い/売りそれぞれの利確確率と期待値、シグナル、実行アクション） |
| `equity.csv` / `equity_chart.png` | 資産推移と、価格チャート上の売買ポイント |
| `config_used.json` | その実行で使った設定 |

`logs/run_history.csv` には全実行の結果が 1 行ずつ追記されるので、設定違いの比較に使えます。

## 注意

- バックテストの結果は将来の利益を保証しません。スリッページ、スワップ、約定拒否などは再現していません。
- Yahoo Finance のデータは仲値相当で、実際のブローカーのレートとは多少異なります。
- Yahoo の日足 FX の「終値」は、その日の始まり（00:00 UTC）ごろの値で、高値・安値はその日全体の値です。そのため、日足の終値で約定させると未来の高値・安値を知った状態で取引することになります。本シミュレータは次の足の始値で約定させることでこれを避けています。
"# FX-simulator" 
