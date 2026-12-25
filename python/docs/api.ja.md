# neo2p Python API の一覧

[English (full reference)](api.md) · [パッケージの README](../README.ja.md) · [チュートリアル](tutorial.ja.md) · [設定](settings.ja.md)

`neo2p` パッケージの公開名を、1 行ずつの説明つきで並べます。引数と戻り値の詳しい説明は、各関数の docstring にあります（英語）。`help(neo2p.run)` で読めます。docstring をそのまま並べたものが [api.md](api.md) で、各名前からそこへリンクしています。

このページの名前がパッケージと食い違うと、テストが落ちます。

## 実行

| 名前 | 説明 |
|---|---|
| [`neo2p.run`](api.md#neo2prun) | 記録に処理一式（揺れ補正、サマリー画像、検出、トレース、deconvolution、分類）を実行し、結果を返します（`neo2p --run`）。検出器の既定は neoSoma です。内蔵の neoSoma CNN 1.0 Light は `detector="neosoma-cnn"` 、neoSoma CNN 1.0 Max は `detector="neosoma-residual-cnn"` で選びます。重みは内蔵で、`cnn_weights`（`.n2pm`）で置き換えられます。 |
| [`neo2p.default_settings`](api.md#neo2pdefault_settings) | 実行の設定を、区分ごとの dict で返します。値はすべて `None`（指定なし）です。 |
| [`neo2p.run_args`](api.md#neo2prun_args) | 設定から、`--run` に渡すオプションの並びを作ります（確認用）。 |
| [`neo2p.settings_from_suite2p`](api.md#neo2psettings_from_suite2p) | suite2p の設定（0.14 の `ops`、1.x の `settings`）を neo2p の設定に写します。写せなかったものを理由つきで返します。 |

## 結果

| 名前 | 説明 |
|---|---|
| [`neo2p.load`](api.md#neo2pload) | 結果フォルダ（neo2p の出力、suite2p のフォルダ、`plane<k>` 1 つ）を開きます。 |
| [`neo2p.Result`](api.md#neo2presult) | 結果フォルダ。`planes` は面番号をキーにした `Plane` の dict です。 |
| `Result.log` | `run.txt` の内容（行ったこと、時間、警告）。 |
| `Result.history` | このフォルダの検出の履歴（`neo2p.history` と同じ）。 |
| `Result.postprocess` | この結果のトレースを Post-process の形にします（`neo2p.postprocess` と同じ）。 |
| [`neo2p.Plane`](api.md#neo2pplane) | `plane<k>` フォルダ 1 つ。ファイルは最初に使うときに読みます。 |
| `Plane.F`、`Plane.Fneu`、`Plane.spks` | 蛍光、neuropil、deconvolution の結果（ROI 数 × フレーム数）。 |
| `Plane.iscell` | ROI 数 × 2（ラベル、確率）。 |
| `Plane.stat` | ROI の配列（`ypix`、`xpix`、`lam`、`med` などを持つ dict）。 |
| `Plane.ops` | 設定と、実行が測ったもの（dict）。 |
| `Plane.meanImg`、`Plane.meanImgE`、`Plane.maxImg`、`Plane.minImg`、`Plane.stdImg`、`Plane.Vcorr`、`Plane.max_proj` | サマリー画像。 |
| `Plane.cells` | 細胞とラベルされた ROI の番号。 |
| `Plane.has` | そのファイルが結果にあるかどうか。 |
| `Plane.f_corr` | F − neucoeff × Fneu（dF/F ではありません）。 |
| `Plane.movie` | 実行が残した動画（`mov.npy` または `data.bin`）をディスクから直接開きます。 |
| `Plane.frames` | 揺れ補正済みフレームを、記録から読み直します（`neo2p --frames --from`）。 |
| `Plane.detect` | 実行時に残したビンから ROI を再検出します。輪郭補正は neoSoma で `soma_wand`、neoSoma CNN 1.0 Light で `cnn_wand` を指定します。新規検出は既定でオン、再検出は保存時の設定に従い、旧版で設定がないときはオフです。neoSoma CNN 1.0 Light では `cnn_device` でデバイスを、`cnn_match_diameter` で CNN の入力を直径に合わせるかを、`cnn_extra_candidates` で専用分類器用に候補を増やすかを変更できます。Max でも `cnn_device` と `cnn_match_diameter` を変更でき、保存した重みの SHA-256 を照合します。別のファイルを使うときは `cnn_weights` で指定します。 |
| `Plane.extract` | ROI のトレースを、実行と同じ読み方で記録から取り出します（`neo2p --extract --from`）。 |
| `Plane.correlation_map` | ROI 1 つの Correlation map を作ります（`neo2p --corr-map`）。 |
| `Plane.read_all` | すべてのファイルを今すぐ読み込みます（フォルダを消す前など）。 |
| [`neo2p.CorrelationMap`](api.md#neo2pcorrelationmap) | `Plane.correlation_map` の結果（`maps`、`frames`、`names`、`source`）。 |
| [`neo2p.history`](api.md#neo2phistory) | 結果フォルダの検出の履歴を、新しい順に返します。 |
| [`neo2p.HistoryEntry`](api.md#neo2phistoryentry) | 履歴の 1 項目（ある実行が見つけたもの）。 |
| `HistoryEntry.created` | 残された日時（UTC）。 |
| `HistoryEntry.mode`、`HistoryEntry.program` | 種類（`run` など）と、作ったプログラム（`neo2p` / `neo2p-view`）。 |
| `HistoryEntry.settings`、`HistoryEntry.build` | その実行の設定と、本体の版。 |
| `HistoryEntry.planes`、`HistoryEntry.rois`、`HistoryEntry.cells`、`HistoryEntry.detectors` | 面ごとの記録、ROI と細胞の総数、使われた検出器。 |
| `HistoryEntry.complete` | 結果のファイルが最後まで揃っているかどうか。 |
| `HistoryEntry.load` | その項目の結果を `Result` として読みます（結果フォルダは変えません）。 |

## 記録を読む

| 名前 | 説明 |
|---|---|
| [`neo2p.open`](api.md#neo2popen) | 記録を開き、大きさ、面、フレームレートなどを読みます（`neo2p --info`）。処理は行いません。 |
| [`neo2p.Recording`](api.md#neo2precording) | 開いた記録（`T`、`Z`、`H`、`W`、`shape`、`planes`、`fs`、`um`、`ad_zero`、`value_shift`、`members`、`info`）。 |
| `Recording.frames` | 1 つの面のフレームを int16 で読みます（揺れ補正なし、neo2p が読む値）。 |
| `Recording.close` | 読み取りを終えます（`with` を使えば自動で呼ばれます）。 |

## 段階ごとの関数

| 名前 | 説明 |
|---|---|
| [`neo2p.detect`](api.md#neo2pdetect) | ビン動画から細胞を検出します。既定の検出器は neoSoma です。内蔵の neoSoma CNN 1.0 Light は `detector="neosoma-cnn"`、neoSoma CNN 1.0 Max は `detector="neosoma-residual-cnn"` で選択します。Max は `cnn_weights` がなければ本体（内蔵の重み、CPU または OpenCL）で検出します。`cnn_weights` を渡すときは、`cnn_backend="native"` で本体（`.n2pm`）、省略時は従来の PyTorch 照合（信頼できる state dict、CPU または CUDA）を使います。いずれも既定は CPU です。 |
| [`neo2p.extract`](api.md#neo2pextract) | 与えた ROI のトレース、deconvolution、ラベルを、位置合わせ済みの動画から作ります（`neo2p --extract`）。`classifier="builtin:neosoma-cnn"` には neoSoma CNN 1.0 Light の `cnn_score` が必要です。 |
| [`neo2p.deconvolve`](api.md#neo2pdeconvolve) | トレースから `spks` を作ります（`neo2p --deconvolve`）。 |

## Post-process

| 名前 | 説明 |
|---|---|
| [`neo2p.postprocess`](api.md#neo2ppostprocess) | 実行済みの結果のトレースを、Post-process ウィンドウと同じ形（dF/F など）にします（`neo2p --post-run`）。 |
| [`neo2p.PostTable`](api.md#neo2pposttable) | `postprocess` の結果（`traces`、`rows`、`settings`、`path`、`results`）。 |
| `PostTable.fs`、`PostTable.time` | トレースのフレームレートと、各フレームの時刻（秒）。 |
| `PostTable.cluster_map` | この表のトレースを `cluster_map` にかけます。 |
| `PostTable.roi_image` | 行ごとの数値を、面の ROI の位置に描いた画像を返します。 |
| [`neo2p.cluster_map`](api.md#neo2pcluster_map) | トレースの行を、似ているもの同士にまとめます（`neo2p --cluster-map`）。 |
| [`neo2p.ClusterMap`](api.md#neo2pclustermap) | `cluster_map` の結果（`labels`、`positions`、`clusters`、`dims`）。 |

## 本体

| 名前 | 説明 |
|---|---|
| [`neo2p.find_exe`](api.md#neo2pfind_exe) | `neo2p` 本体のパスを返します（`exe=`、`NEO2P_EXE`、同梱の `bin`、`PATH` の順に探します）。 |
| [`neo2p.exe_version`](api.md#neo2pexe_version) | `neo2p --version` の表示を返します。 |
| [`neo2p.has_progress`](api.md#neo2phas_progress) | 本体が `--progress`（進み具合と穏当な中断）に対応しているか。 |
| [`neo2p.has_frames`](api.md#neo2phas_frames) | 本体が `--info`、`--frames`、`--deconvolve` に対応しているか。 |
| [`neo2p.has_replay`](api.md#neo2phas_replay) | 本体が `--frames --from`（`Plane.frames`）に対応しているか。 |
| [`neo2p.has_extract_run`](api.md#neo2phas_extract_run) | 本体が `--extract --from`（`Plane.extract`）に対応しているか。 |
| [`neo2p.has_post`](api.md#neo2phas_post) | 本体が `--post-run`（`postprocess`）に対応しているか。 |
| [`neo2p.has_corr_map`](api.md#neo2phas_corr_map) | 本体が `--corr-map`（`Plane.correlation_map`）に対応しているか。 |
| [`neo2p.has_cluster_map`](api.md#neo2phas_cluster_map) | 本体が `--cluster-map`（`cluster_map`）に対応しているか。 |
| [`neo2p.Neo2pError`](api.md#neo2pneo2perror) | 本体を実行できなかった、またはエラーで終わったときの例外（`returncode`、`output`、`log`）。 |
