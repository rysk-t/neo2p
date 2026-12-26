<h1 align="center"><img src="res/neo2p-banner.png" alt="neo2p" width="400"></h1>

[English](README.md)

neo2p は、二光子カルシウムイメージング記録をオフライン解析するための C++ 製ツールです。揺れ補正、サマリー画像作成、細胞検出、蛍光トレース抽出、スパイク推定、細胞判定までを一貫して処理できます。GUI（`neo2p-view`）とコマンドライン（`neo2p`）の両方を備え、結果を suite2p 形式で書き出します。

研究室の顕微鏡画像解析向けに開発した研究用ソフトウェアであり、suite2p の開発元とは**無関係**です。現状のまま無保証で提供されます（GPL-3.0、[LICENSE](LICENSE)）。利用および結果の扱いは自己責任で行ってください。

## 特徴

- **単体実行ファイル（インストール不要）**: GUI（`neo2p-view`）と CLI（`neo2p`）は Windows / macOS 14 以降で zip を展開するだけで動きます。Python、ランタイム、管理者権限、CUDA GPU は不要です。
- **中間ファイルを残さない**: 元の記録ファイルを変換せず直接読み込み、揺れ補正後の動画も明示指定しない限り書き出しません。検出用のビン動画は一時フォルダに作成され終了後に自動削除されるため、ディスクに残るのは解析結果と小さな揺れ補正テーブルのみです。
- **高速処理**: CPU だけで、512 × 512・18,000 フレームの公開データ（9.6 GB）の揺れ補正を 12.0 秒で終えます。suite2p 1.1.0 は RTX 3090 の GPU で 82.4 秒、CPU で 255.4 秒でした。2048 × 2048・5,000 フレーム（42 GB）では 51.7 秒に対して 366.9 秒と 1,305.6 秒です（Windows、Intel Core i9-10980XE、18 コア。[ベンチマーク（英語）](docs/benchmark.md)）。Suite2p・LCCD・Hybrid・NeoSoma の各検出器と自動パラメータ調整（`Auto-optimize`）を備えています。
- **ROI の選別**: 細胞判定や独自タグ付けに加え、分類器ファイル不要で順位付けできる `NeoProb` や、手動ラベルからの分類器作成に対応しています。
- **Advanced curation GUI**: `Multi-D feature view` では全 ROI を PCA・UMAP・LDA または任意の 2 指標で散布図表示し、矩形・多角形で囲んだ ROI 群のトレースを並べて確認しながら一括ラベル付けできます。suite2p の指標に加え、`MeanImg`（平均輝度）と 21 種類の追加特徴量（`Show advanced features`。`CoreShell`、`AngularSupport`、`TauMatchZ` など）での並べ替えやヒストグラム範囲選択が可能です。画像上での個別・矩形・多角形選択（`Single` / `Rect` / `Polygon`）、`Magic wand` による輪郭抽出追加、実行履歴の比較・復元も備えています。plane が 2 つ以上ある結果では、画像の上の plane の一覧で `All planes` を選ぶと、全部の plane を並べて表示します。ROI の表（`Plane` 列付き）・ヒストグラム・`Multi-D feature view`（plane ごとに色分け）も全部の plane の ROI になり、選択は表・散布図・タイルで共通で、複数の plane にまたがって選べます。編集は、その ROI がある plane の `plane<k>` フォルダに保存します。しきい値の `Apply` ボタンには、変更する plane の数が出ます。拡大と移動は全部のタイルで連動し、タイルの見出しをダブルクリックするとその plane だけの表示になります。
- **連結読み込みと NAS キャッシュ**: 連続記録を 1 セッションとして開けるほか（`Open joined`）、NAS 上の記録を手元の SSD キャッシュへ一度だけコピーして扱えます。
- **書き出し**: 補正・フィルタ済み動画や投影像を ImageJ 互換 TIFF（µm スケール付き）や AVI で出力でき、`Post-process` のトレース・相関マップ・図を PNG / NPY / CSV で保存できます。
- **suite2p 互換出力**: `F.npy`、`Fneu.npy`、`spks.npy`、`iscell.npy`、`stat.npy`、`ops.npy` のファイル名・配列形状・キーを suite2p に合わせており、suite2p の GUI や既存スクリプトでそのまま読み込めます。
- **suite2p プロジェクトを開ける**: `suite2p` フォルダ（`plane<k>` フォルダ、その中の `stat.npy` でも可）を `neo2p-view` にドロップするか、`neo2p-view --extract PATH` で開くと、suite2p 自身の結果（0.14 系と 1.x）をそのまま選別できます。ラベル、ROI の削除・復元・追加、スパイクの再推定は、同じフォルダに suite2p の形式で書き戻すので、suite2p でそのまま開き直せます。suite2p が最初に書いたファイルは `plane<k>/suite2p_original/` に残し、`ops.npy` は書き換えません。追加した ROI のトレースは suite2p の位置合わせ済み `data.bin` から読みます（ない場合はラベルと削除のみ）。`combined/` と `Fall.mat` は更新しません。

## 入手方法

[Releases](https://github.com/rysk-t/neo2p/releases) から OS に合う zip をダウンロードして展開するだけで使えます。

- **Windows（64 ビット）**: `neo2p-<version>-windows-x64.zip`。「Windows によって PC が保護されました」と表示された場合は **「詳細情報」→「実行」** を選びます。
- **macOS（14 以降、Apple シリコン / Intel）**: `neo2p-<version>-macos.zip`。Apple の Developer ID で署名し、Apple の公証を受けています（v0.9.7 以降）。ダウンロードしたほかのアプリと同じように開けます。

x86-64 環境では **AVX2 と FMA に対応する CPU** が必要です（Intel Haswell / 2013 年以降、または AMD Excavator / Ryzen 以降。一部の Pentium・Celeron・Atom は非対応）。Apple シリコンにはこの制約はありません。

Windows の実行ファイルには発行元の署名がないため、初回のみ Windows の確認ダイアログが表示されます。macOS の実行ファイルは Apple の Developer ID で署名し、公証を受けています。自分でビルドする場合は[ソースからビルド](#ソースからビルド)を参照してください。

## クイックスタート

初回だけ、OS のセキュリティ確認を通します（Windows の実行ファイルには発行元の署名がありません。macOS のものは署名・公証済みです）。

- **Windows**: 展開する前に zip を右クリック →「プロパティ」→「許可する」にチェック →「OK」。そのあと展開すれば確認は出ません。展開済みで「Windows によって PC が保護されました」と出たら **「詳細情報」→「実行」**。
- **macOS**: `neo2p-view.app` を開き、インターネットからダウンロードしたアプリを開くかどうかの確認で **「開く」** を押します。コマンドライン版の `neo2p` も公証済みで、初回の実行時に macOS がオンラインで確認します。（v0.9.7 より前の版は公証を受けていません。**「システム設定」→「プライバシーとセキュリティ」→「このまま開く」** で許可するか、ターミナルで `xattr -dr com.apple.quarantine <展開したフォルダ>` を実行してください。）

1. `neo2p-view.exe`（または `neo2p-view.app`）を起動し、起動画面（`Open`、`Open folder...`、履歴一覧、またはドラッグ＆ドロップ）から記録を開きます。
2. スライダーや `Play` で時間軸を確認し、`Proj`（平均・標準偏差・最大投影）や `Display`（コントラスト・LUT）で見え方を調整します。
3. `Pre-processing` → `Compute` で揺れ補正を測定します。すでに `Signal Extraction` で測定した場合は、`Load saved` で補正済みの動画を表示できます。
4. `Signal Extraction` を開き、フレームレートと減衰時定数（`tau`）を確認（または **Quick config...** / プリセットを選択）して `Run`（あるいは `Auto-optimize and re-run`）を押します。
5. 検出された ROI とトレースを確認しながら選別します。結果は記録の隣の `neo2p/plane<k>/` に suite2p 形式で保存されます。

`Signal Extraction` の `Registration` で `Viewer cache` を選ぶと、メインビューアで保存した補正を再測定せずに使えます。記録の組み合わせと順序、面の分け方、走査補正が同じで、選択した面に使える補正が必要です。走査補正が違う場合は、ビューアの `Scan phase` → `Load` で抽出時の `scan_calibration.json` を読み込み、`Apply scan correction` を確認してから `Load saved` を押してください。連結記録のメインビューアで共有できるのは走査補正なしの表です。

`Auto` は使える補正がなければ測定し、`Measure` は毎回測り直します。測定中は参照画像の作成に続いて、進捗バーとログに処理数と割合を表示します。

`Signal Extraction` の補助機能:

- **Quick config...** では、つなぐ記録を選び（**Select all** で全部）、複数チャンネルの記録では **Each channel as a plane** で各チャンネルを平面として検出・抽出するかを切り替え（オフは最初のチャンネルとその delayed だけ。同じ入力をレーザーパルスからの時間で分けた ScanImage の記録（temporal multiplexing）では最初からオン。揺れ補正は変わりません）、最大投影または平均像の上で直径を決め（**Ellipse** では細胞の中心から縁までドラッグして円を描くか、クリックで円を置いてスライダーで合わせます。**Magic wand** では細胞をクリックすると輪郭を求め、その内側に入る最大の円の直径を入れます。どちらもあとからスライダーで直せます）、指示薬の目安 `tau`、フレームレート、対象構造（soma / dendrite / axon boutons / 1p）と検出器を選びます。1p は検出設定のみを調整します。soma で neoSoma CNN を選ぶと、直径が 4〜8 px のときは **Match CNN input to diameter (coarse imaging)** の下に、このオプションを試せることを表示します。オンにすると倍率を表示します。4〜8 px は粗い撮影の 1 記録での試験に沿った操作の目安で、精度を保証するものではありません。自動でオンになることはありません。変更点を確認し、**Use this configuration** で適用します。**Preset name** は空欄で構いません。提案をプリセットに保存する場合だけ名前を入力し、**Save as preset...** を押します。保存しても現在の設定は変わりません。どちらの操作でも抽出は始まりません。`Run` の前には、選んだ記録ごとに走査方向を判定して補正を校正します。その間は `Run` の下に待機の理由を表示します。
  - `normal (soma)` では、検出器を neoSoma に切り替えると専用分類器を選びます。検出器を変えずに ROI 径を調整すると、Off を含め現在の分類器設定を維持します。**neoSoma CNN 1.0 Light** では学習済みモデルで細胞体の輪郭を推定し、GPU も使えます。
- **Define area**（Registration と Detection の間）: `Draw area...` で画像（今の結果の平均像・最大像、なければ 100 フレームの平均像）を開き、多角形か矩形を描く。検出ははじめからその中だけで ROI を探す。Detection で手で指定した margins も同じ画像に表示される。領域なしなら画像全体。
- **プリセット（`Save preset...`）**: Main / Registration / Detection / Extraction / Deconvolution / Classification の設定を `~/.neo2p/presets/<名前>.json` に保存できます（フレームレート・出力先・記録固有ファイルは除外。画素サイズが既知ならサイズ設定を µm で保存）。独自プリセットボタンは右クリックで上書き・削除できます。
- **実行履歴**: 検出が完了するたび、設定と結果ファイル（`data.bin`、`binned.npy`、`mov.npy` などの大きな動画は除外）が `detection_history/<UTC日時>/` に保存されます。左上のドロップダウンから読み取り専用で比較でき、**Use these settings** で設定を **New run** にコピー、**Restore this result** で現在の状態を `before-restore` として退避したうえで結果を復元できます。
- **Movie** では揺れ補正後・フィルタ前の動画に ROI を重ねて再生できます。上下どちらかのトレースをクリックするか、フレームのスライダーをドラッグすると、その位置に移動します。再生中は同じ速度で再生を続け、一時停止中は停止したままです。トレース上のドラッグではグラフの表示範囲が移動します。スライダーで再生速度（1〜240 fps）と `Average`（1〜16 枚）を選べます。`Auto` は記録速度（上限 30 fps）に戻します。平均は現在と直前のフレームから欠損値を除いて計算し、表示だけに適用します。元記録がオフラインのとき、Movie と相関マップはフィルタ前の `data.bin` と `data.bin.run.json` の対応を確認して読みます。両ファイルは一緒に保管してください。補正条件や動画の由来を確認できない旧結果では元記録や再実行が必要な場合があります。外部から読み込んだ Suite2p プロジェクトではその `data.bin` を直接読みます。

## 対応データ形式

- **TIFF**（16 ビット、非圧縮または PackBits）: ScanImage、ImageJ ハイパースタック（ビッグエンディアンおよび 4 GB 超の単一 IFD を含む）、通常の複数ページ TIFF。オフセットを引いて保存した ScanImage の TIFF（符号付き int16）もそのまま開ける。値は 0 より下も含めて 16384 を足して表示し（0 V が 16384）、−16384 〜 16383 を超える値は端の値になる。fast Z のスライスは、等間隔でも 1 つずつ指定した位置でも、それぞれ別のパスとして開く（flyback のフレームは除く）。ボリュームの途中から始まるファイル（分割された記録の 2 つめ以降）は、次のボリュームの先頭から読む。フレームをスライスに割り当てられないと分かる複数スライスの記録（一部のフレームだけを保存した fast Z、保存時に平均した記録など）は、理由を出して開かない。フレームの番号が続いていない stage の Z stack と、番号からスライスが分からないファイル（番号がない、全部同じ、ボリュームの切れ目で分かれたファイルごとに最初から数え直している）は、ページの順に読み、スライスを確かめられなかったことを注記する。途中で切れたファイルやフレームの抜けは注記する。JSON で書かれた header も読む。以前の版がスライス数を誤って読んでいた記録では、結果とキャッシュを別のフォルダ（`neo2p_slices_<n>/`、`_cached/slices_<n>/`）に作るので、Run をやり直す。ほかのソフトの符号付き TIFF は読まない。
- **Nikon ND2**（非圧縮）。
- **浜松ホトニクス DCIMG**（1 ファイル 1 チャンネルの時系列。カメラカウントは 1/2 スケール）。
- **`.dat` + `Config_*.txt`**（生データ、分割ファイル、複数パス・チャンネル、タイムマルチプレクス対応）。
- **複数平面を交互に撮像した時系列**: N 個の焦点面を順に巡る記録を GUI の `Planes by frame` または CLI の `--planes-by-frame N` で N 平面に分割して読み込み。

## GUI: `neo2p-view`

Windows（`neo2p-view.exe`）および macOS 14 以降（`neo2p-view.app`）で利用できます。ターミナルから `neo2p-view [PATH]`（`.dat`、`Config_*.txt`、`.tif`、`.nd2`、`.dcimg`、またはフォルダ）として起動することも可能です。0.9.7.post1 からは `pip install neo2p` でも入り、`neo2p-view` コマンドで起動できます。

v0.9.7 からツールチップは短くしてあります。詳しい説明は[ツールチップの詳しい説明](docs/gui-tooltips.ja.md)にあります。

- **起動画面とローカルキャッシュ**: サムネイル付きの履歴一覧、フォルダ内記録の一覧表示（`Open folder...`）、連続記録の連結読み込み（`Open joined` または `neo2p-view A B ...`）、NAS 記録のローカル SSD キャッシュへのコピー（`Copy to local cache`、`~/.neo2p/local_cache.json`）。
- **閲覧と前処理**: 複数平面の並列表示、時間・Z の再生、平均・標準偏差・最大投影、画素サイズ（`µm/px`）編集、表示レンジ・LUT 調整、揺れ補正、日をまたぐ位置合わせ（基準日重ね合わせ表示）、手動 ROI、タイリング結合、Z スタック 3D 表示、TIFF / AVI 書き出し。
- **`Signal Extraction`**: Suite2p / LCCD / NeoSoma / Cellpose-SAM 検出器、選択 ROI からの `tau`・細胞径推定、`Auto-optimize and re-run`、ROI 選別（Cell / Not a cell、独自タグ、手描き・`Magic wand` ROI、`NeoProb`、`Make classifier from this run`）、`Multi-D feature view`（PCA / UMAP / LDA / 2 指標散布図での矩形・多角形一括ラベル付け: `G` 細胞、`B` 非細胞、`X` ごみ）。
- **`Post-process`**: 全平面トレース表示（ΔF/F、平滑化、Rastermap 並べ替え、記録区切り・イベントマーカー）、相関マップ、PNG / NPY / CSV 書き出し。

`Post-process` 左上のリストで「現在の結果」と保存済みの run を切り替えます。同じビューアで同じ記録を開いているときは、`Signal Extraction` で選択中の run を引き継ぎます。`neo2p-view --post <出力先>/detection_history/<run>` で履歴を直接開くこともできます。設定のみの履歴には信号がありません。変更した処理設定を残すには、切り替える前に書き出すか、確認画面でキャンセルしてください。

現在の結果は `<出力先>/post/`、履歴は `<出力先>/post/<run>/` 以下に書き出します。履歴の元データは変更しません。一部の plane を再実行して複数の run が同じフォルダに残っている場合は、選択した run の plane だけをまとめて処理し、run ごとに `plane<N>/` フォルダを分けて書き出します。

計算処理と保存ファイルは CLI 版 `neo2p` と共通です（揺れ補正・日をまたぐ位置合わせ・画素サイズは `_cached/`、抽出結果は `neo2p/`）。ウィンドウ位置や表示設定は `~/.neo2p` に自動保存されます。ヘッダの **EN / JP** ボタンでツールチップと Post-process の run 選択に関する表示を英語・日本語に切り替えられます。

<details>
<summary>設定ファイル（~/.neo2p/）とヘッドレス実行オプション</summary>

ユーザー共通の設定は `~/.neo2p/`（Windows では `%USERPROFILE%\.neo2p\`）に保存されます。ファイル・キーはいずれも省略可能です。

- **`~/.neo2p/neo2p-view.json`** — テーマ、ツールチップ言語、`Display` カラーセット（コメント可。**EN / JP** は他のキーを保ったまま `"language"` を更新）:

  ```json
  {
    "theme": "slate",
    "language": "ja",
    "lut": 0,
    "luts": [
      { "name": "Ch0 magenta / Ch1 green", "channels": ["magenta", "green", "red", "cyan"] }
    ]
  }
  ```

  - `theme`: `"slate"`（既定）、`"grey_red"`、`"light"`、`"classic"`、`"night"`。
  - `language`: ホバーツールチップの言語（`"en"` または `"ja"`）。
  - `lut`: 起動時に選ぶカラーセットの 0 始まり番号。
  - `luts`: カスタムカラーセット。`channels` には `"grey"`, `"green"`, `"magenta"`, `"red"`, `"blue"`, `"cyan"`, `"yellow"`, `"#RRGGBB"` またはカラーマップ（`"hot"`, `"viridis"`, `"turbo"`, `"jet"`）を指定可能（単一カラーマップ 4 種は末尾に自動追加）。

- **`~/.neo2p/local_cache.json`** — NAS 上の記録用ローカル SSD キャッシュ（GUI の `Local cache folder...` からも設定可）:

  ```json
  {
    "dir": "D:/neo2p_cache",
    "max_gb": 200
  }
  ```

  - `dir`: ローカルフォルダパス（空で無効。Windows では `/` または `\\`）。
  - `max_gb`: キャッシュ容量上限（GB、`0` で無制限）。超過時は最も古い未使用コピーから自動削除。
  - 実行時の一時ファイル（検出用ビン動画、フィルタ・Auto-optimize の作業領域）は `dir` 設定時に `<dir>/_temp`、未設定時はシステムの TEMP フォルダを使い、終了時に削除されます（`max_gb` には含めません）。

- **`~/.neo2p/neo2p-view_cell_types.json`** — 共有する独自 ROI タグ一覧（`Signal Extraction` からも編集可）:

  ```json
  ["Pyramidal", "Interneuron", "Astrocyte"]
  ```

- **自動管理ファイル（`~/.neo2p/`）**: `neo2p_classifier.json`（`neo2p` / `neo2p-view` が自動読込）、`neo2p-view_state.json`、`neo2p-view_recent.json`、`thumbs/`、日次ログ（`neo2p-view_YYYYMMDD.txt`）。
- **ヘッドレス実行オプション**: `neo2p-view ... --screenshot OUT.png [秒]` はウィンドウを PNG 保存して終了、`--post-run` と `--curate` は GUI を開かずに後処理出力や ROI 選別を実行します。

</details>

## コマンドライン: `neo2p`

バッチ処理やスクリプト実行ではコマンドライン版を使えます。

```
neo2p --run PATH OUTDIR [options]
```

各平面（パス × チャンネル）の結果は `OUTDIR/plane<k>/` に出力されます。

### neoSoma（beta）

[Neurofinder の検出ベンチマーク（英語）](docs/benchmark.md#cell-detection-under-added-pmt-noise-v095)では、neoSoma の **Both** と **Auto** を Suite2p・CaImAn と比較しています。元動画8記録で、Both は Auto より正解と一致したマスクが51件多く、未一致のマスクも210件多くなりました。平均 F1 は Both が **0.3576**、Auto が **0.3612** です。両設定の評価には、評価施設を除く3施設5記録で学習した同じ分類器を使いました。アプリ内蔵の分類器は全13記録で学習しています。

新規解析では **Signal Extraction → Detection** と **Quick config** の検出器は **neoSoma (beta)** が既定です。**diameter** に細胞体の外径を縦・横の画素数で指定します。**neoSoma threshold** は既定の `3.5` から始め、強い候補に絞るときは上げます。**Soma polarity** の既定は **Both** です。明るい細胞と局所的に同期する活動を検出してから、暗い細胞の輪郭を中心から放射状に探して追加します。明るい細胞の検出では、平均画像や最大値と平均値の差に見えるリングについても、向かい合う部分で同時に活動しているか確認します。**Auto** は通常は明るい細胞の検出だけを行い、暗い細胞が優勢な視野では暗い細胞の検出だけに切り替えます。血管や影の多い視野では、この切り替えでほとんどの細胞を取りこぼすことがあります。**Bright** と **Dark** はそれぞれの方式に固定します。時間ビンが4個未満の場合、または縦・横いずれかの直径が5画素未満か、その方向の画像幅の半分を超える場合は、従来の細胞体検出で処理します。

neoSoma を選ぶと専用の分類器も選ばれます。**Use neoSoma classifier (beta)** と **Classification → neoSoma (Neurofinder, beta)** はどちらも同じ分類器の設定で、別の分類器を使うときはここで外します。ROI の形、周囲とのコントラスト、時間変化から Neurofinder の注釈と一致しやすい候補を採点し、`0.30` 以上を最初の Cell 判定とします。スコアは学習データと撮像条件に依存する相対値です。分類後もすべての候補と蛍光抽出の重みを保持します。取りこぼしが気になる場合は、結果を見ながら判定の閾値を下げてください。Suite2p、LCCD に切り替えると元の分類器に戻ります。

- 楕円または **Magic wand** で手動追加した ROI は、スコアにかかわらず最初は Cell です。マスク内の中心画素 `med` と、実行時に選んだ内蔵分類器の **Prob**（`iscell.npy` の第2列）を保存します。neoSoma は波形の抽出中に ROI 周辺の検出用ビンを再構成し、`stat.json` に `soma_score` も記録します。検出専用フィルタを使った場合や ROI が検出範囲をはみ出す場合など、同じ条件で採点できないときはスコアを空欄にします。外部分類器または分類器なしの場合も Prob は空欄です。既存 ROI の値は更新しません。
  - 複数面の同時読み出しで欠けたフレームは、`ops.json` の `soma_excluded_frames` に記録し、手動 ROI の採点でも除外します。その面で取得できた蛍光波形は維持します。以前の結果で検出に使ったフレームが特定できない場合も、neoSoma のスコアは空欄です。
- **Ellipse** と **Magic wand** で追加した ROI は、保存するまで画像では緑の輪郭、表では `no traces` と表示します。輪郭の右クリックか表の `x` で 1 個、**Remove all** で全 plane の未保存の ROI を取り消せます。
- **Extract N added ROIs** を押すと、追加した ROI がある plane ごとに記録を 1 回だけ読み、1 個ずつ足したときと同じ順序で波形を抽出して保存します。選んでいる途中で plane を切り替えたり、**All planes** で複数の plane の ROI を追加したりできます。Cancel や保存エラーのときは、保存できなかった plane の輪郭が残り、再試行できます。
- 抽出か取り消しを済ませるまで、**Run**、過去の run、記録の選択、出力フォルダの変更はできません。ラベルの変更と **Re-deconvolve** は保存済みの ROI に適用します。1 個足すたびに波形を確認するには **Extract when added** をオンにします。
- **Apply neoSoma** は、この面でスコアのある ROI の判定を手動変更分も含めて一括更新します。元の Prob 列と未採点 ROI の判定は保持します。**Show advanced features** で分類スコア（SomaScore）、面内の確認用順位（SomaReview）、残留運動との関連（MotionR2）を確認できます。従来の NeoProb も独立して使えます。
- `stat.json` に `soma_score` を保存します。運動との関連が計算できれば `soma_motion_r2` も保存します。輪郭を広げた部分は `soma_outline_extra` に元画像の `[y,x]` 座標で記録し、画面では薄く表示します。蛍光・周辺信号の抽出と `stat.npy` には重み付きの `ypix`、`xpix`、`lam` を使います。
- 結果画面と実行レポート（`run.txt`）には各面の検出で使った極性を表示します。Auto が選んだ場合は `auto -> dark` のように示します。`ops.json` と `detect.json` に、実際の極性（`soma_polarity_used`）、モデルの識別子（`soma_score_model`）、初期閾値（`soma_score_default_cut`）を保存します。
- **Refine contours with Magic wand** は既定でオンです。検出した円に近いマスクを、ビンの平均画像と時間標準偏差画像に合わせて補正します。smoothness は 0.25 です。中心と面積を保ち、他の ROI と新たに重なる変更を避けます。補正後のマスクで採点と蛍光抽出を行うため、Cell 判定や波形が変わることがあります。元のマスクを使うにはチェックを外すか、`--no-soma-wand` を指定します。設定は `soma_wand`、最終フィルター前の補正件数は `soma_wand_changed` として `ops.json` と `detect.json` に記録します。手描き ROI には適用しません。
- **Expand undersized ROI masks** または `--soma-wand-grow` を指定すると、neoSoma の Wand が外側の輪郭を画像から確認できた場合に、蛍光抽出に使う画素を追加します。元の画素を保ち、他の ROI や検出範囲外にかかる拡張を避けます。この設定は `soma_wand_grow` として保存します。
- CLI の `--run` と `--detect` も neoSoma が既定です。従来の検出器を使うには `--detector suite2p` を指定します。既定の極性（`both`）を変えるときは `--soma-polarity auto|bright|dark` を加えます。`--run` で neoSoma を使うと、別の分類器を指定しない限り `--classifier builtin:neosoma` になります。採点済みの neoSoma の `stat.json` を使う `--extract` では `--classifier builtin:neosoma` を指定します。分類器は内蔵で CPU で動作します。

### 少し小さい細胞と大きい細胞の候補を確認する

neoSoma と neoSoma CNN 1.0 Light の **Search +/-15% soma diameter** は既定でオンです。初回から基準径で検出した後、小さめと大きめの条件で各 1 回追加探索します。基準径だけにするにはチェックを外すか、`--no-soma-multiscale` を指定します。保存済みの結果は変わりません。追加候補を見るには新しい出力先で再検出してください。

- neoSoma では指定径の 0.85 倍と 1.15 倍を使います。neoSoma CNN 1.0 Light は学習時のスケールを基準に、投影画像を 1.18 倍と 0.87 倍に変換して検出し、輪郭を元の画素に戻します。±15% は検出条件を示し、実測した直径とは異なります。
- 基準径の ROI の順序、マスク、ニューロピル領域、初期判定を維持します。中心が近い候補や輪郭が大きく重なる候補を除き、**max_iterations** の残り枠に追加します。追加分は **Prob** が高くても初期状態では **Not a cell** です。分類器がオフでも抽出後に追加候補のスコアを確認できます。
- **Scale** 列に検出時の直径の差（**-15%**、**0%**、**+15%**）を表示します。列見出しをクリックすると、この値で並べ替えられます。手動で追加した ROI は **0%** と表示されます。**Not cells** で候補を選んで **G** キーを押すと **Cells** に移ります。`stat.json` では追加分にだけ `soma_diameter_offset_pct`（-15 または 15）が付きます。探索がオンのときは `ops.json` と `detect.json` の `soma_scale_candidates` にそれぞれの件数を保存します。

### neoSoma CNN 1.0 Light

**Signal Extraction → Detection** または **Quick config** で **neoSoma CNN 1.0 Light** を選びます。`--run` と `--detect` では `--detector neosoma-cnn` を指定します。モデルは内蔵で、CPU だけでも実行できます。Python のインストールやモデルの追加ダウンロードは不要です。

```sh
neo2p --run movie.tif OUTDIR --fs 30 --detector neosoma-cnn --cnn-device auto
```

- `--fs` は 1 面あたりのフレームレートに合わせます。通常は `tau` に関係なく約 1 秒ずつ平均し、検出には 2 ビン以上を使います。`--detect` はビンにまとめた動画を読みます。ビン幅を変えるときは元の動画から再実行してください。
- **CNN device** の既定は **Auto (GPU / CPU)** です。CNN の推論に OpenCL 対応 GPU を使い、利用できない場合や推論に失敗した場合は CPU で再実行します。**CPU** は GPU の探索を省きます。**GPU (OpenCL)** では GPU を使えない場合にエラーで停止します。実際に使ったデバイスをログと `ops.json` の `cnn_backend` に、モデルの ID を `cnn_model` に記録します。
- Neurofinder と Allen のデータで細胞体の中心と輪郭を学習しています。基準の検出では入力画像の画素スケールのまま、各中心の周囲 25 × 25 画素で輪郭を推定します。細胞体の大きさが学習画像と異なる場合は、特にマスクを確認してください。次のオプションがオフなら、**diameter** を変更しても CNN の入力倍率は変わりません。自動最適化は対象外です。
- **Match CNN input to diameter (coarse imaging)** は既定でオフです（`--cnn-match-diameter`、Python では `cnn_match_diameter=True`）。細胞が 12 px よりずっと小さい粗い撮影や、ずっと大きい撮影で使います。細胞の直径を px で指定すると、その直径の 12 / sqrt(y × x) 倍（0.5〜3 倍に制限）にビン済みの動画を拡大・縮小し、直径が検出器の基準径 12 px になるようにします。12 px は製品の既定値で、学習データの細胞を実測した径ではありません。倍率が 1 から 5% 未満（約 11.43〜12.63 px）なら何も変えません。マスクは元の画素に戻します。`ops.json` と `detect.json` の `cnn_match` に、指定から求めた倍率、適用した倍率と格子を記録します。±15% の探索は適用倍率の 1.18 倍と 0.87 倍で行い、格子が既に探索したものと同じパスは省きます。オプションがオフなら、10 px のように直径を指定しても、これまでどおり ROI 統計だけが変わります。直径が不正確だと精度が下がることがあるため、細胞が約 12 px ならオフのままにしてください。直径が既定の 12 px のままなら何も変わらないので、画像で確かめた直径を指定してください。`--auto` とは併用できません。neoSoma CNN 1.0 Max でも使えます（後述）。ビンは少しずつ拡大・縮小し、ファイルには書きません。そのため、ビン済みの動画のほかに要るメモリは拡大・縮小後の画像の大きさで決まり、ビン数では増えません（512 × 512 px の 3 倍で約 0.7 GiB）。足りない場合は確保の前に止まります。
- neoSoma CNN 1.0 Light は面全体の候補を順位付けし、採用する ROI 数を推定します。ログと `cnn_peak_count` に選別前の中心候補数を記録します。**max_iterations**（`--max-iterations`、既定 20,000）は、面積・重なりのフィルターを適用する前の ROI 数の上限です。旧版の結果に `cnn_peak_limit_reached: true` がある場合は、検出をやり直すと従来の上限 2,200 件を超えた候補も評価できます。
- neoSoma CNN 1.0 Light でも **Refine contours with Magic wand** は既定でオンです。smoothness は 0.25 です。元のマスクを使うには `--no-cnn-wand` を指定します。ビンの平均画像・時間標準偏差画像と CNN の画素スコアを使い、円に近い輪郭を補正します。面積と中心を保ち、穴や飛び地、新たな重なりが生じる変更を見送ります。蛍光抽出に使う画素も変わるので、画像と照らして確認してください。`cnn_wand_changed` は共通の ROI フィルターを適用する前の補正件数です。
- 既定は **Classifier → Off** です。基準径の ROI は最初から Cell で、**Prob** は空欄です。**CNN score**（`stat.json` の `cnn_score`）は同じ面内で候補の順位を決める相対値です。
- **normal (soma)** で **Use neoSoma CNN 1.0 Light classifier**（`--classifier builtin:neosoma-cnn`）を選ぶと、基準径の候補を約 1.5 倍に増やし、抽出後に CNN の得点・形状・蛍光波形から判定します。候補数には ROI 上限と重なりの条件が適用されます。**Prob** は正解アノテーションと一致する見込みを示す相対値です。基準径の候補の初期閾値は 0.30 で、それを下回る候補も **Not a cell** に残ります。最小径の指定も判定に影響します。基準径の候補を増やすと細胞や周辺の蛍光を抽出する画素が変わることがあります。
- **Apply CNN Prob** で閾値を変更すると、その面でスコアのある ROI の判定を、手で変更した判定も含めて一括保存します。手描き ROI とスコアは変わりません。Magic wand と分類器は個別に選べます。
- 検出と抽出を分ける場合は `--detect ... --detector neosoma-cnn --cnn-extra-candidates` を実行します。次に、`cnn_score` が残る `stat.json` を `--extract` に渡して `--classifier builtin:neosoma-cnn` を指定します。

### neoSoma CNN 1.0 Max

**Signal Extraction → Detection** または **Quick config** で **neoSoma CNN 1.0 Max** を選びます。モデルは Light と同じく本体に内蔵しており、別途ダウンロードする必要はありません。既定の検出器は引き続き neoSoma です。

```sh
neo2p --run movie.tif OUTDIR --fs 30 --detector neosoma-residual-cnn --keep-binned
neo2p --detect seconds.npy CHECK --detector neosoma-residual-cnn --cnn-device cpu --cnn-diagnostics
```

別の重みを使うときは、**外部の重み** の **...** から変換済みの `.n2pm` を選ぶか、`--cnn-weights FILE.n2pm` を指定します。指定したファイルは必ず内蔵の重みより優先し、読めない場合や検査に通らない場合は実行を止めます。GUI で Max を選んだときは、`neo2p_classifier.json` と同じく、実行ファイルの横、なければ `%USERPROFILE%\.neo2p`（macOS では `~/.neo2p` だけ）にある有効な `.n2pm` が1本だけなら自動で選択します。**内蔵の重みを使う** で戻せます。CLI は探しません。使った重みは `ops.json` の `cnn_weights_builtin`、`cnn_weights`、`cnn_weights_sha256` に記録します。

v0.9.7 から、**Model**（`--max-model`）で内蔵の3つのモデルを選べます。既定の Max 1.0 は従来のままです。**Max 1.0N** は同じネットワークでノイズを加えた画像も使って学習した重み、**Max 1.1ribo-beta** は検出の入力の倍率を自分で決める別のネットワークの試験的なモデルです。この2つの内蔵の重みには独立した評価がありません。測ったことと測っていないことは [Max 1.0N と Max 1.1ribo-beta](docs/neosoma-max-models.ja.md) を参照してください。以下は Max 1.0 の説明です。

ビン生成、32 面の特徴量、64 チャンネルの固定残差ネットワークによる 8 方向推論、マスク生成、信号抽出を本体で処理します。Python や別の推論ランタイムは不要です。Max の初期選択は CPU です。`--cnn-device gpu` では OpenCL 対応 GPU が必要で、エンコーダーに GPU、ほかの処理に CPU を使います。`auto` のときだけ GPU が使えなければ理由を記録して CPU で再実行します。実際のデバイスと切り替え理由は `ops.json` の `cnn_backend` と `cnn_fallback` で確認できます。

細胞が 12 px よりずっと小さい粗い撮影や、ずっと大きい撮影では、Light と同じ **Match CNN input to diameter (coarse imaging)**（`--diameter` と `--cnn-match-diameter`）を使えます。既定はオフです。32 面を作る前の 1 秒ビンに適用し、ROI、中心、波形は元の画素のままです。拡大・縮小した動画は全体を保持せず、ファイルにも書きません。1 秒ビンはこれまでどおり記録の長さに比例してメモリを使い、オプションが加える分は主に拡大・縮小後の画像の大きさで決まります。長い記録では主に時間が延びます。必要なメモリ、時間、制限は[細胞の直径に合わせる](docs/neosoma-max.ja.md#細胞の直径に合わせる粗い撮影)を参照してください。

約 1 秒の完全なビンが 32 個以上、検出範囲が 96 × 96 画素以上必要です。ビンが足りないときは、今の個数と必要なフレーム数を、Quick config の **Use this configuration** の上と `Run` の上に表示します。`Run` と `--run` は、走査補正の校正と揺れ補正の前に止まります。続きの記録をつなぐか、neoSoma CNN 1.0 Light を選んでください。フレームレートを下げると検査は通りますが、ビンが 1 秒でなくなるので避けてください。単独検出には時間・行・列の順の有限な float32 ビンを渡します。開発時の一度だけの変換は [Max の重み・入出力](docs/neosoma-max.ja.md)、本体と PyTorch の使い分けは [Python の例](python/README.ja.md#neosoma-cnn-10-max)を参照してください。

### Cellpose-SAM

[Cellpose-SAM](https://github.com/MouseLand/cellpose) は、1 枚の画像から細胞体を形で見つけるモデルです。これを使う検出器は 3 つあり、**Signal Extraction → Detection** か **Quick config**、または `--detector` で選びます。

| 画面の表示 | `--detector` | 返すもの |
|---|---|---|
| **Cellpose-SAM** | `cellpose-sam` | Cellpose-SAM のマスク。 |
| **neoSoma CNN 1.0 Max × Cellpose-SAM** | `max-cellpose-sam` | neoSoma CNN 1.0 Max の ROI すべてと、それらと同じ細胞でない Cellpose-SAM のマスク。 |
| **Suite2p × Cellpose-SAM** | `suite2p-cellpose-sam` | Suite2p の ROI すべてと、それらと同じ細胞でない Cellpose-SAM のマスク。 |

```sh
neo2p --run movie.tif OUTDIR --fs 30 --detector max-cellpose-sam --cellpose-image mean
neo2p --detect seconds.npy CHECK --detector cellpose-sam --cellpose-image max --cellpose-download no --cellpose-model D:\models\cpsam_v2
```

**Cellpose-SAM input**（`--cellpose-image mean|enhanced|max`）は Cellpose-SAM に読ませる画像で、揺れ補正後の検出用ビンから作ります。平均画像、強調した平均画像、最大値投影のいずれかです。ここでの「Max projection」は画像の種類（最大値投影）で、検出器の **neoSoma CNN 1.0 Max** とは別のものです。

推論は neo2p 本体が CPU で行います。Python も別の推論環境も要りません。モデルファイル `cpsam_v2`（1.23 GB）は neo2p に含まれていません。これらの検出器を初めて使うときに、公開元からユーザーフォルダーの `.neo2p/models/cellpose-sam/` へ 1 回だけダウンロードします。要求するのはこのファイルだけで、画像は送信しません。画面では先に確認を出します。コマンドラインと Python は、スクリプトを止めないために確認を出さず、ダウンロードを始めるときにその旨と配布条件を表示します。途中で止まったダウンロードは次の実行で続きから取得し、サイズと SHA-256 が公式の値と一致したファイルだけを使います。ネットワークがない場合は、別の PC から `cpsam_v2` をコピーし、**Model file** か `--cellpose-model` で指定してください。`--cellpose-download no` はダウンロードを禁止します。他の検出器は何もダウンロードしません。

統合の規則は固定です。先の検出器の ROI は 1 つも捨てず、変更もしません。Cellpose-SAM のマスクは、先の ROI のどれかと小さい方のマスクの半分以上を共有する場合（同じ細胞とみなし、その ROI に両方で見つかったと記録します）と、面積の 4 分の 3 を超えて先の ROI の中にある場合に除きます。検出器どうしの得点は比べません。どの検出器が見つけたかは `stat.json` の `detected_by` と、画面で選択した ROI の行に出ます。Cellpose-SAM のマスクは、活動による分類器の判定に関わらず Cell のままです。

以前の **Hybrid (Suite2p + LCCD)** 検出器は廃止しました。新しい設定では選べませんが、これを指定した設定、プリセット、スクリプトは今までどおり読み込めて実行でき（その旨を表示します）、別の検出器に読み替えることはありません。新しく使う場合は Suite2p か LCCD の単独、または Suite2p × Cellpose-SAM を選んでください。

モデルは BSD-3-Clause として公開されています。Cellpose-SAM が基にしている Segment Anything のコードは Apache-2.0 です。Cellpose の作者は、Cellpose のモデルはすべて CC-BY-NC のデータで学習したと述べています。商用利用の前に [NOTICE.md](NOTICE.md) を確認してください。ダウンロードを始めるときは、画面の確認と、コマンドラインと Python の表示が同じ内容を伝えます。ラベル付きの記録での精度、公式実装との照合、処理時間とメモリは [docs/cellpose-sam.ja.md](docs/cellpose-sam.ja.md) にあります。

### 出力ファイル（`OUTDIR/`）

| ファイル | 内容 |
|---|---|
| `plane<k>/F.npy`、`Fneu.npy`、`spks.npy` | 蛍光トレース、ニューロピル、スパイク推定（ROI × フレーム） |
| `plane<k>/iscell.npy`、`stat.npy`、`ops.npy` | suite2p 互換形式（`ops` に neo2p 独自キーを追加）。`stat.json`・`ops.json` は JSON 版 |
| `plane<k>/meanImg.npy`、`meanImgE.npy`、`maxImg.npy`、`stdImg.npy`、`Vcorr.npy`、`max_proj.npy` | サマリー画像 |
| `_run_artifacts/<run>/motion.json`、`motion.f32` | 全精度の揺れ補正テーブル（`.f32` は高速読込用）。`run_index.json` および `ops.json` の `run_id` で照合 |
| `run.txt` | 処理内容・所要時間・警告・エラーのログ |

既存の揺れ補正テーブルを再利用する場合（`--mc file` または GUI の `File`）、記録・走査座標・選択平面に適合し、必要な各 lane に測定済みシフトが 1 点以上含まれる必要があります。適合しない場合はファイルを明示指定（`--motion-file` / `--mc PATH.json`）するか再計測してください。

<details>
<summary>主なオプションとその他のコマンド</summary>

`--run` の主なオプション（`[ ]` は既定値）:

| オプション | 内容 |
|---|---|
| `--mc none\|rigid\|nonrigid\|file` | 揺れ補正 [nonrigid、128 px ブロック]。`file` は既存の揺れ補正テーブルを再利用 |
| `--mc-interpolation bilinear\|bicubic` | 揺れ補正の最終補間 [保存表の設定、未記録なら bilinear]。`--mc PATH.json` / `.f32` で表を指定可 |
| `--mc-method neo2p\|suite2p` | シフト推定方式 [neo2p] |
| `--mc-block-um` | 画素サイズから非剛体ブロックを試料上でほぼ正方形にする |
| `--tau S`、`--fs HZ` | 指示薬の減衰時間 [1 秒]、フレームレート [記録から取得: フレーム時刻、または ScanImage の TIFF の header] |
| `--preset rcamp3`、`--preset jgcamp7f` | 指示薬プリセット（それより前のオプションは初期化） |
| `--bin N`、`--nbins N` | 検出用ビンのフレーム数 [max(T / nbins, tau × fs)]、最大 [5000] ビン。Light の既定は約 1 秒、Max は 1 秒に最も近い整数フレーム幅に固定しビン数だけを制限 |
| `--diameter D`、`--spatial-scale N`、`--threshold S` | 検出設定 [12 px、自動推定、1]。NeoSoma では `D` が細胞体外径 |
| `--detector suite2p\|lccd\|neosoma\|neosoma-cnn\|neosoma-residual-cnn\|cellpose-sam\|max-cellpose-sam\|suite2p-cellpose-sam` | 検出器 [neosoma]。`neosoma` は CNN を使わない既定の neoSoma、`neosoma-cnn` は内蔵の neoSoma CNN 1.0 Light、`neosoma-residual-cnn` は neoSoma CNN 1.0 Max。Cellpose-SAM を使う 3 つは [Cellpose-SAM](#cellpose-sam) を参照。廃止した `hybrid`（Suite2p の ROI に非重複の LCCD ROI を追加）も引き続き受け付け、その旨を表示します |
| `--cellpose-image mean\|enhanced\|max`、`--cellpose-model FILE`、`--cellpose-download yes\|no` | Cellpose-SAM を使うとき: 読ませる画像 [mean]、この PC にある `cpsam_v2`、モデルファイルをダウンロードしてよいか [yes] |
| `--soma-wand`、`--no-soma-wand` | 採点と抽出の前に円に近い neoSoma マスクの輪郭を補正 [オン] |
| `--soma-multiscale`、`--no-soma-multiscale` | neoSoma と neoSoma CNN 1.0 Light で ±15% の候補も探索 [オン] |
| `--cnn-wand`、`--no-cnn-wand` | 抽出前に円に近い neoSoma CNN 1.0 Light のマスクの輪郭を補正 [オン] |
| `--cnn-match-diameter`、`--no-cnn-match-diameter` | neoSoma CNN 1.0 Light と Max。`--diameter` が基準径 12 px になるようビンを拡大・縮小。倍率は 0.5〜3 倍に制限し、1 との差が 5% 未満なら変えない [オフ]。`--auto` とは併用不可 |
| `--cnn-device auto\|cpu\|gpu` | Light の既定は auto、Max は cpu。auto では GPU が使えないときに CPU で実行 |
| `--cnn-weights FILE.n2pm` | neoSoma CNN 1.0 Max で内蔵の重みの代わりに使う外部の重み |
| `--cnn-weights-sha256 HEX` | Max の重みの SHA-256（16 進数 64 桁、省略可） |
| `--max-model max-1.0\|max-1.0n\|max-1.1ribo-beta` | neoSoma CNN 1.0 Max のモデル [max-1.0]。`max-1.0n` は同じネットワークでノイズを加えて学習した重み、`max-1.1ribo-beta` は試験的な別のネットワーク。[モデルの説明](docs/neosoma-max-models.ja.md)を参照 |
| `--lccd-threshold Z`、`--soma-threshold Z` | LCCD / neoSoma の候補しきい値 [3.5] |
| `--soma-polarity auto\|bright\|dark\|both` | neoSoma の極性 [both]。従来の `--soma-dark-cores` は `both` を選択。 |
| `--optimize`、`--optimize-trials N`、`--optimize-bins N` | 実行前に 1 平面で検出設定を自動調整 [オフ、全試行、最大 1000 ビン]。neoSoma CNN 1.0 Light と Max は対象外 |
| `--denoise` | 検出前に suite2p の PCA denoise を適用 [オフ]（Suite2p と、Suite2p × Cellpose-SAM および廃止した Hybrid の Suite2p 側のみ） |
| `--high-pass N` | 検出用の時間ハイパス窓（ビン数）[100] |
| `--margins T,B,L,R\|auto` | 検出から除外する縁の幅（px）。`auto` は suite2p の `compute_crop` と同じ決め方で、揺れ補正の結果から計算（GUI の既定） |
| `--detect-area X,Y,X,Y,...` | ROI を探す多角形。角を画像に対する割合（0〜1）で並べる。繰り返すと多角形を足せる（合わせた範囲）。GUI では `Define area` の段で描く |
| `--xbin N` | 揺れ補正後に x 方向を N 列ずつ平均 |
| `--auto` | 平均像から細胞径を推定し、直径・空間スケール・`spatial_hp_detect`・最小 ROI サイズを設定 |
| `--min-size UM` | 指定径未満の ROI を非細胞に設定 |
| `--classifier FILE\|builtin:suite2p\|builtin:neosoma\|builtin:neosoma-cnn` | 分類器 [neoSoma では `builtin:neosoma`、両 CNN ではオフ。それ以外は exe 横、次に `~/.neo2p` の `neo2p_classifier.json`、なければ内蔵の suite2p 既定分類器] |
| `--rois FILE` | 検出を省き指定 ROI で抽出 |
| `--join PATH2`、`--depth N` | 複数記録を 1 セッションとして処理。フレームレートが 1 % より違う記録は、`--fs` を与えたときだけ警告を出してつなぐ |
| `--data-bin` | suite2p GUI 用の登録済みバイナリ（`data.bin`）も書き出し |
| `--movie`、`--keep-binned` | 補正済み動画・ビン動画を保持（未指定時は `<cache>/_temp` または TEMP の一時ファイル） |
| `--no-cells` | サマリー画像の作成までで終了 |
| `--threads N` | スレッド数 [全コア] |
| `--progress` | neo2p を動かすプログラム向け（Python パッケージが使用）: 進み具合を `@neo2p-progress {"stage": ..., "done": N, "total": N}` の行で stderr に出力。stdin に `cancel` の行を送ると穏当に中断 |

その他のコマンド: `--export`（TIFF 書き出し）、`--align`（日をまたぐ位置合わせ）、`--roi`（指定 ROI のトレース抽出）、`--detect`（ビン動画からの検出のみ）、`--extract`（指定 ROI と補正済み動画からの抽出、`data.bin` 対応。`--from RUNDIR` を付けると、実行済みの結果のフレームをその実行と同じ読み方で使う）、`--info`（記録の情報を JSON で出力）、`--frames`（記録のフレームを `.npy` に書き出し。`--from OUTDIR` を付けると実行済みの結果の揺れ補正済みフレーム）、`--deconvolve`（`F.npy` / `Fneu.npy` から spks を計算）、`--post-run`（実行済みの結果の Post-process の表。`neo2p-view --post-run` と同じ）、`--corr-map`（実行済みの結果のフレームから ROI の Correlation map を計算。Post-process ウィンドウと同じ計算）、`--cluster-map`（波形の行をクラスタに分ける。Post-process ウィンドウの Cluster map と同じ計算）、`--version`。全オプションは `src/commands.h` を参照してください。

</details>

## Python: `import neo2p`

[python/](python/README.ja.md) の `neo2p` パッケージは、コマンドライン版を Python から実行し、結果を読み込みます（`numpy` が必要です。本体は `PATH` か環境変数 `NEO2P_EXE` で探します）。

```python
import neo2p
res = neo2p.run("recording.tif", "out", tau=0.7, detector="suite2p")   # neo2p --run ... --tau 0.7 --detector suite2p
plane = res.planes[0]
plane.F, plane.spks, plane.iscell, plane.stat, plane.ops, plane.meanImg
```

設定の名前は、上のオプションの `-` を `_` にしたものです。`neo2p.load("out")` で以前の結果を開き、`neo2p.detect` / `neo2p.extract` で段階ごとに実行し、`neo2p.settings_from_suite2p` で suite2p の設定を変換できます。インストールは `pip install neo2p`、uv なら `uv pip install neo2p` です（PyPI には v0.9.7 から。Windows x64 と macOS 14 以降向けで、`neo2p` 本体を同梱しています）。リポジトリのフォルダから `pip install ./python` でも入ります（本体は入りません）。詳しくは [python/README.ja.md](python/README.ja.md) を見てください。[チュートリアル](python/docs/tutorial.ja.md)、[設定の全項目](python/docs/settings.ja.md)、[API の一覧](python/docs/api.ja.md)もあります。

## 細胞分類器

`--detector suite2p` では、外部ファイルがなければ内蔵の suite2p 分類器を使います。独自の suite2p 分類器（`classifier_user.npy` など）を使う場合は、Python（`numpy` のみ必要）で一度だけ変換します。

```
python tools/suite2p_classifier.py <suite2p>/classifiers/classifier.npy neo2p_classifier.json
```

変換した `neo2p_classifier.json` を `neo2p.exe` の横か `~/.neo2p` に置くか（macOS では `neo2p-view.app` 内ではなく `~/.neo2p`）、`--classifier` で指定します。`neo2p`・`neo2p-view` ともに自動で読み込みます。

`Signal Extraction` 内で自分のラベルから直接学習することもできます。

- **`Make classifier from this run`**: 現在のラベルから `neo2p_classifier.json` を作成。
- **`NeoProb`**: 分類器ファイルなしで 11 指標から ROI を採点（ラベル学習済みの分類器も利用可）。`Apply NeoProb >= threshold` で判定を更新。

## 走査・フィルタ前処理（任意）

既定では走査形状を変更しません。往復走査のメタデータがない記録では偶数・奇数行のずれを検査し、ずれを検出するとコンソール・`run.txt`・`ops.json` に警告を記録します（GUI では記録ごとに補正の有無を確認・保存できます）。CLI では `--scan-bidirectional auto` で確度の高い場合のみ自動補正（メタデータ優先）、`--preprocess recommended` で推奨前処理を有効化、`--scan-estimate PATH OUTDIR` で推定のみ実行できます。**Advanced preprocess** では走査補正やフィルタを On-demand / RAM プレビュー（メモリ上限設定可）で確かめ、単一記録または連結セッション用の設定ファイルを保存して `--preprocess file SETTINGS.json` で適用できます。検出と ROI 抽出へのフィルタ適用は個別に切り替えられます（既定は検出のみ。CLI は `--denoise-scope detect|extract|both|none`、旧 `signal` = `both`）。

## ソースからビルド

必要環境は CMake 3.20 以降と C++17 コンパイラです（Windows: `winget install BrechtSanders.WinLibs.POSIX.UCRT` の MinGW-w64 `g++` または Visual Studio Build Tools 同梱の Intel oneAPI `icx`、macOS: Xcode Command Line Tools と `brew install cmake`）。初回ビルド時は GitHub と GitLab から `nlohmann/json`、Dear ImGui、ImPlot、`umappp` とそれが使うライブラリ（Eigen など）を取得するためネット接続が必要です。Linux は未対応です。

リポジトリを clone したディレクトリで以下を実行します。

- **Windows**: `build.bat`（`icx` → `g++` の順で自動検出し、`build\neo2p.exe` と `build\neo2p-view.exe` を生成）。オプション: `test`、`nomkl`（Intel MKL なしの再配布用）、`nogui`、`gcc`（`g++` 強制、`build-gcc` に出力）、`public`。
- **macOS**: `./build.sh`（macOS 14 以降向けに Accelerate vDSP を使った `build/neo2p` と `build/neo2p-view.app` を生成）。オプション: `test`、`nogui`、`universal`（`arm64` + `x86_64`）、`public`。

公開配布用ビルドでは `NEO2P_PUBLIC_BUILD=ON`（Windows は `build.bat public nomkl test`、macOS は `./build.sh public test`）を使用し、研究室内限定の DeepCAD-RT 連携を無効化します（その他の前処理方式は利用可能）。

<details>
<summary>まっさらな Windows PC でのビルド手順</summary>

64 ビット Windows 10（1809 以降）または Windows 11 向けです。すべて `winget` で管理者権限なしに導入できます（`winget` がない場合は Microsoft Store から「アプリ インストーラー」を導入してください）。

1. ターミナル（または PowerShell）で MinGW-w64 `g++`・CMake・Ninja（約 1 GB）を導入します。

   ```
   winget install --id BrechtSanders.WinLibs.POSIX.UCRT -e
   ```

   git を使う場合は追加で導入します: `winget install --id Git.Git -e`

2. ターミナルを開き直し、`g++ --version` が動作することを確認します。
3. ソースを取得（または GitHub の **Code > Download ZIP** で展開）してフォルダに入ります。

   ```
   git clone https://github.com/rysk-t/neo2p.git
   cd neo2p
   ```

4. ビルドと単体テストを実行します（初回はネット接続が必要）。

   ```
   .\build.bat test
   ```

   静的リンクされた `build\neo2p.exe` と `build\neo2p-view.exe` が作成され、そのまま別 PC へコピーして動かせます。

Windows 11 のスマート アプリ コントロールで付属の CMake がブロックされる場合は、Kitware の署名済み CMake（`winget install --id Kitware.CMake -e`、管理者権限必要）を導入してターミナルを開き直してください。

</details>

<details>
<summary>手動の CMake オプション・単体テスト・検証スクリプト</summary>

手動ビルド:

- `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release` のあと `cmake --build build`（`icx` は `-G Ninja -DCMAKE_CXX_COMPILER=icx` を追加）。
- `-DNEO2P_USE_INTEL_LIBS=OFF`: Intel MKL を使わず自前の FFT・線形代数でビルド（速さはほぼ同じ。[docs/benchmark.md](docs/benchmark.md) の 2 つの記録で揺れの計測は MKL ありの 20.6 秒に対して 23.3 秒、9.1 秒に対して 6.4 秒。`g++` ビルドは常に MKL なし）。
- `-DNEO2P_ENABLE_OPENCL=OFF` で両方の neoSoma CNN 検出器を CPU 専用にします。既定のビルドでは利用可能な OpenCL を実行時に読み込みます。
- `-DNEO2P_REQUIRE_AVX2=OFF`（`build.bat noavx2` / `./build.sh noavx2`）: AVX2 / FMA 非対応の古い x86-64 CPU 向け（低速）。
- `-DNEO2P_MAC_VDSP=OFF`（macOS）: Accelerate vDSP ではなく自前 FFT を使用（Apple M2 で揺れ補正は約 4 倍低速）。
- `-DNEO2P_BUILD_GUI=OFF`: CLI とライブラリのみビルド（Windows / macOS 以外では既定）。

単体テスト（記録データ不要）: ビルドフォルダの `neo2p_*_test`。`build.bat test` / `./build.sh test` ですべて実行します（各出力は `test_<名前>.log`）。

Python 検証スクリプト:

- suite2p との揺れ補正比較: `python tools/compare_mc_suite2p.py --synthetic WORK --neo2p PATH/neo2p` または `... MOVIE.tif WORK --fs 30`（suite2p 環境が必要。`--skip-neo2p` / `--skip-suite2p` で片方だけ実行。suite2p 1.1.0 での結果は [docs/benchmark.md](docs/benchmark.md)）。
- suite2p との往復の確認（neo2p で編集した suite2p プロジェクトを suite2p 側から調べる）: `python tools/check_suite2p_roundtrip.py ORIGINAL/suite2p EDITED/suite2p [--gui]`（suite2p 0.14.4 と 1.1.0 で確認済み）。
- suite2p GUI での読み込み確認: `python tools/check_suite2p_gui.py OUTDIR/plane0/stat.npy`（suite2p 0.14.2 で確認済み。動画再生の確認には `--data-bin` を併用）。

</details>

## suite2p との関係と引用

neo2p は独立した C++ 実装であり、suite2p 1.1 のアルゴリズムを移植しているのは細胞検出とその後の抽出・分類のみです。

- **suite2p 1.1 からの移植（C++、GPL-3.0）**: スパース細胞検出（`sparsery`）、ニューロピル・トレース抽出、OASIS スパイク推定、細胞分類器。同一の補正済み入力からは suite2p 1.1 と一致する結果（同一 ROI、`F` 誤差 `4e-7` 以内、同一の細胞判定）を返し、neo2p 独自の揺れ補正を含む全体実行でも suite2p 細胞の 94% が IoU > 0.5 で対応します。
- **neo2p 独自の実装**: 生ファイル読込、区分剛体揺れ補正（NoRMCorre・suite2p と同系統）、自前 FFT・線形代数、GUI、および各原著に着想を得た選択機能 — **LCCD**（`LCCD` 検出）、**PatchWarp**（全体アフィン＋ブロック補正による日をまたぐ位置合わせ）、**Rastermap**（主成分 k-means によるトレース並べ替え）、**Cell Magic Wand**（放射状勾配と動的計画法による輪郭 ROI 追加）。
- **Cellpose 4.2.1.1（C++、BSD-3-Clause）と Segment Anything（Apache-2.0）から移植**: Cellpose-SAM の前処理、ネットワーク、マスクの復元。公式のモデルファイルを変換せずに読みます（neo2p はこのファイルを配布しません）。
- **使用ライブラリ**: Dear ImGui、ImPlot、`umappp`、`nlohmann/json`。カラーマップは matplotlib、Turbo、ColorBrewer。Intel MKL は任意。

研究で neo2p を使用する際は、このリポジトリを引用してください（`CITATION.cff` 対応）。

- **neo2p**: Takeuchi RF. neo2p: offline processing of two-photon calcium imaging recordings (version 0.9.7). https://github.com/rysk-t/neo2p (2026).

使用した手法の原論文の引用も推奨します。

- **suite2p**: Pachitariu M, Stringer C, Dipoppa M, Schröder S, Rossi LF, Dalgleish H, Carandini M, Harris KD. Suite2p: beyond 10,000 neurons with standard two-photon microscopy. bioRxiv 061507 (2017). https://doi.org/10.1101/061507
- **OASIS**: Friedrich J, Zhou P, Paninski L. Fast online deconvolution of calcium imaging data. PLoS Comput Biol 13(3): e1005423 (2017). https://doi.org/10.1371/journal.pcbi.1005423
- **Cellpose-SAM**（Cellpose-SAM を使う 3 つの検出器）: Pachitariu M, Rariden M, Stringer C. Cellpose-SAM: superhuman generalization for cellular segmentation. bioRxiv 2025.04.28.651001 (2025). https://doi.org/10.1101/2025.04.28.651001
- **LCCD**（`LCCD` 検出器）: Ito T, Ota K, Ueno K, Oisi Y, Matsubara C, Kobayashi K, Ohkura M, Nakai J, Murayama M, Aonishi T. Low computational-cost cell detection method for calcium imaging data. Neurosci Res 179: 39-50 (2022). https://doi.org/10.1016/j.neures.2022.02.008
- **PatchWarp**（日をまたぐ位置合わせ）: Hattori R, Komiyama T. PatchWarp: Corrections of non-uniform image distortions in two-photon calcium imaging data by patchwork affine transformations. Cell Rep Methods 2(5): 100205 (2022). https://doi.org/10.1016/j.crmeth.2022.100205
- **Rastermap**（Rastermap 並べ替え）: Stringer C, Zhong L, Syeda A, Du F, Kesa M, Pachitariu M. Rastermap: a discovery method for neural population recordings. Nat Neurosci 28(1): 201-212 (2025). https://doi.org/10.1038/s41593-024-01783-4
- **Cell Magic Wand**（Magic wand ROI 追加）: Walker T. Cell Magic Wand, ImageJ plugin, v1.0 (2014). https://github.com/fitzlab/CellMagicWand
- **UMAP**（`Multi-D feature view`）: McInnes L, Healy J, Melville J. UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426 (2018). https://doi.org/10.48550/arXiv.1802.03426
- **NoRMCorre**（関連）: Pnevmatikakis EA, Giovannucci A. NoRMCorre: An online algorithm for piecewise rigid motion correction of calcium imaging data. J Neurosci Methods 291: 83-94 (2017). https://doi.org/10.1016/j.jneumeth.2017.07.031

## ライセンス

GPL-3.0（[LICENSE](LICENSE)）です。細胞検出・抽出・分類を GPL-3.0 の suite2p から移植しているためです。第三者コンポーネントとそのライセンスは [NOTICE.md](NOTICE.md) に記載しています。
