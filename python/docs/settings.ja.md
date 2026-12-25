# `neo2p.run()` の設定

[English](settings.md) · [パッケージの README](../README.ja.md) · [チュートリアル](tutorial.ja.md) · [API リファレンス](api.ja.md)

実行の設定をすべて、`neo2p.default_settings()` の区分ごとに並べます。設定の名前はコマンドラインのオプションの `-` を `_` にしたものなので、このページは `neo2p --run` のオプションの一覧でもあります。

```python
import neo2p

res = neo2p.run("recording.tif", "out", tau=0.7, mc="rigid")       # 名前で渡す
s = neo2p.default_settings()
s["registration"]["mc"] = "rigid"                                   # dict で渡す
res = neo2p.run("recording.tif", "out", s, tau=0.7)                 # 名前で渡した値が dict より優先
print(neo2p.run_args(s, tau=0.7))                                   # その呼び出しが渡すオプション
```

- `None` のままの設定は渡されず、本体が自分の既定値を使います。下の表の角かっこが既定値です。実行が実際に使った値は `plane.ops` にあります。
- オン / オフの設定は、`True` でオプションだけを渡します。`False` は何も渡しません（表に書いてあるものを除く）。
- リストやタプルは `a,b,c` の形で渡されます。
- このページにない名前は `KeyError` になります。設定のないオプションは `extra_args=[...]` で渡します。

このページとパッケージ、パッケージと本体（`src/commands.cpp`）は、テストで突き合わせています。設定を足したり名前を変えたりすると、ここを直すまでテストが落ちます。

## 最上位

| 設定 | オプション | 値 | 意味 [既定] |
|---|---|---|---|
| `preset` | `--preset` | `"rcamp3"`、`"jgcamp7f"` | 指示薬ごとの設定。ほかのすべての設定より先に適用されます。`rcamp3`: `tau` 1.5、`xbin` 2、`diameter` 10、`spatial_scale` 1、`threshold` 0.5、`high_pass` 50、`denoise` オン、`margins` 20, 4, 16, 16。`jgcamp7f`: `tau` 0.7、`diameter` 10。[なし] |
| `tau` | `--tau` | 秒 | 指示薬の減衰時間。deconvolution と、CNN 以外の自動ビン幅に使います。[1] |
| `fs` | `--fs` | Hz | フレームレート。[記録から取得（ScanImage の TIFF を含む）。フレームレートを持たない TIFF では指定が必要] |
| `diameter` | `--diameter` | px、2〜200 | 細胞の直径。neoSoma では細胞体の外径です。両 CNN では ROI 統計にのみ使います（`cnn_match_diameter` がオンのときを除く）。[12] |
| `auto` | `--auto` | `True` | 平均像から細胞の大きさを推定し、`diameter`、`spatial_scale`、`min_size` を決めます。[オフ] |
| `threads` | `--threads` | 個数 | スレッド数。[0: 論理プロセッサごとに 1] |

## `io`

| 設定 | オプション | 値 | 意味 [既定] |
|---|---|---|---|
| `planes` | `--planes` | 番号のリスト | 処理する面を番号（path × AD チャンネル数 + チャンネル）で選びます。[すべて] |
| `paths` | `--paths` | 番号のリスト | これらの path の面すべて。[すべて] |
| `channel` | `--channel` | 番号 | この AD チャンネルの面だけ。[すべて] |
| `planes_by_frame` | `--planes-by-frame` | 1〜8 | フレームが N 個の焦点を順に回る TIFF / ND2 の時系列を、N 面として読みます（フレーム `t * N + k` が面 `k`）。[ウィンドウでその記録に設定した値、なければ 1] |
| `depth` | `--depth` | 1〜64 | `path` が記録のフォルダのとき、何階層下まで記録を探すか。[1] |
| `xbin` | `--xbin` | 1〜4 | 揺れ補正のあと、x 方向を N 列ずつ平均します。[1] |
| `rois` | `--rois` | `rois.json` | 検出の代わりに、この ROI のトレースを取り出します。形式: `{"um": D, "rois": [{"plane": P, "x": X, "y": Y, "um": D}, ...]}`、または `xpix` / `ypix` を持つ ROI。 |
| `keep_binned` | `--keep-binned` | `True` | 検出が読んだビン動画 `plane<k>/binned.npy` を残します（`plane.detect()` 用）。[オフ] |
| `movie` | `--movie` | `True` | 揺れ補正済みの動画 `plane<k>/mov.npy`（int16）を書きます。[オフ] |
| `data_bin` | `--data-bin` | `True` | suite2p の登録済みバイナリ `plane<k>/data.bin` を書きます。[オフ] |

## `preprocessing`

任意の機能で、既定ではすべてオフです。これらを指定しない実行では、走査の形と画素値を記録のまま扱います。[本体の README](../../README.ja.md) の「走査・フィルタ前処理（任意）」の節も見てください。

| 設定 | オプション | 値 | 意味 [既定] |
|---|---|---|---|
| `preprocess` | `--preprocess` | `"none"`、`"recommended"` | `recommended`: 走査の位相ずれが見つかれば補正し、検出用に時間方向の Gaussian（sigma 1 フレーム）をかけます。`denoise`（`preset="rcamp3"` はこれをオンにするので、`denoise=False` を足します）、`scan`、`denoise_method`、5 つのフィルタ設定とは同時に使えません。[none] |
| `preprocess_file` | `--preprocess file` | 設定の `.json` | ウィンドウの Advanced preprocess で保存した、同じ記録の走査とフィルタの設定。この節の走査とフィルタの設定、`denoise`、`mc`、`motion_file` とは同時に使えません。 |
| `scan` | `--scan` | `"none"`、`"auto"`、`"file"` | 走査補正。記録のフレームから推定する（`auto`）か、保存した校正を使います（`file`）。[none] |
| `scan_file` | `--scan-file` | 校正の `.json` | `scan="file"` が読む校正。[結果フォルダの `scan_calibration.json`] |
| `scan_frames` | `--scan-frames` | 整数、12〜1000000 | 推定に読むフレーム数。[400] |
| `scan_kernel` | `--scan-kernel` | `"short"`、`"long"` | 位相補正の再標本化カーネル。`long` には走査の補正が必要です（`scan`、`scan_bidirectional="auto"`、`preprocess="recommended"` のどれか）。[short] |
| `first_scan_ordinal` | `--first-scan-ordinal` | 0 以上 | 記録の最初のフレームが何番目の走査か（偶数か奇数かだけが効きます）。[0] |
| `scan_bidirectional` | `--scan-bidirectional` | `True`、`"auto"`、`False` | 走査の方式がファイルに書かれていない記録向け。`True`: 往復走査として扱う（`scan="auto"` か `"file"`、または `preprocess="recommended"` が必要）。`"auto"`: 画像からはっきり分かるときだけ補正する。`False`（`no` として渡す）: 片方向として扱う。 |
| `scan_forward` | `--scan-forward` | `"even"`、`"odd"` | 順方向に走る行。`scan_bidirectional` が `True` か `"auto"` のときだけ使えます。[even] |
| `scan_fill` | `--scan-fill` | 0〜1、または `"auto"` | 正弦走査の時間方向の fill fraction（0: 等速）。`auto` は推定します。`scan_bidirectional` が `True` か `"auto"` のときだけ使えます。 |
| `denoise_method` | `--denoise-method` | `"none"`、`"wiener"`、`"mp-hard"`、`"optimal"`、`"xy-gaussian"`、`"xy-median"`、`"time-gaussian"`、`"time-median"`、`"gat-<method>"` | フレームにかけるフィルタを名前で選びます。下の 5 つのフィルタ設定や `denoise` とは同時に使えません。`"deepcad-rt"` は研究室用ビルドだけです。[none] |
| `denoise_scope` | `--denoise-scope` | `"detect"`、`"extract"`、`"both"`、`"none"` | フィルタ後のフレームを読む段階。検出、トレースの抽出、または両方。[detect] |
| `xy_gaussian` | `--xy-gaussian` | `(sx, sy)` px、各 0〜16、どちらかは 0 より大 | x、y 方向の Gaussian の sigma。 |
| `xy_median` | `--xy-median` | `(nx, ny)` px、奇数、1〜31 | x、y 方向の窓の中央値。 |
| `time_gaussian` | `--time-gaussian` | sigma（フレーム）、0 より大きく 21 まで | 時間方向の Gaussian。 |
| `time_mean` | `--time-mean` | フレーム数、奇数、1〜129 | 時間方向の移動平均。 |
| `time_median` | `--time-median` | フレーム数、奇数、1〜129 | 時間方向の移動中央値。 |
| `noise_diagnostics` | `--noise-diagnostics` | `True`、または個数 | 隣り合うフレームの対から求めたノイズの統計を、結果と一緒に記録します（`True`: 64 対）。[オフ] |

## `registration`

| 設定 | オプション | 値 | 意味 [既定] |
|---|---|---|---|
| `mc` | `--mc` | `"none"`、`"rigid"`、`"nonrigid"`、`"file"`、または揺れの表のパス | 揺れ補正。測定する（`rigid`、`nonrigid`）、表から読む（`file`: 同じ出力フォルダへの以前の実行が使った表、なければ記録に付いている表。`.json` / `.f32` のパス: その表）、または行わない。[nonrigid] |
| `mc_interpolation` | `--mc-interpolation` | `"bilinear"`、`"bicubic"` | 補正後のフレームの再標本化。`mc="none"` では使えません。[表を読むときは表の設定、それ以外は bilinear] |
| `mc_block` | `--mc-block` | px、8〜1024 | nonrigid のブロックの一辺。[128] |
| `mc_block_um` | `--mc-block-um` | `True` | 記録の画素サイズから、ブロックを試料上でほぼ正方形にします。[オフ] |
| `mc_method` | `--mc-method` | `"neo2p"`、`"suite2p"` | ずれの測り方。[neo2p] |
| `mc_whiten` | `--mc-whiten` | 0〜1 | スペクトルを白色化する度合い。1 は位相相関、0 はそのままの相互相関。[1] |
| `mc_sigma` | `--mc-sigma` | px、0〜10 | 参照像のスペクトルにかける Gaussian。[3] |
| `mc_ref` | `--mc-ref` | `"first"`、`"spread"` | 参照像。最初の 50 フレームから作るか、記録全体に散らしたフレームから作るか。[spread] |
| `mc_passes` | `--mc-passes` | 1〜8 | 残ったずれに対して測定を繰り返す回数。[1] |
| `mc_channel` | `--mc-channel` | 番号 | 位置合わせに使うチャンネル。[全チャンネルの和] |
| `mc_max_rigid` | `--mc-max-rigid` | px、1〜250 | rigid のずれを探す範囲。neo2p 自身の方法で揺れを測るときだけ使えます（`mc_method="suite2p"`、`mc="none"`、表を読むときは不可）。[40] |
| `mc_max_block` | `--mc-max-block` | px、1〜60 | 各ブロックのずれを、rigid のずれからどこまで探すか。`mc_max_rigid` と同じく、neo2p 自身の方法で揺れを測るときだけ使えます。[6] |
| `motion_file` | `--motion-file` | 揺れの表 | `mc="file"` が、自分で探す表の代わりに読む表。`mc="file"` が必要です。 |
| `align_file` | `--align-file` | `_align.json` | 揺れ補正のあと、このファイルで基準日に位置を合わせます。 |
| `align_ref` | `--align-ref` | 結果フォルダ | 以前の実行の平均像に位置を合わせます。 |

## `detection`

| 設定 | オプション | 値 | 意味 [既定] |
|---|---|---|---|
| `cells` | `--no-cells` | `False` | `False` で、サマリー画像までで止めます（検出、トレース、ラベルは作りません）。[`True`] |
| `detector` | `--detector` | `"neosoma"`、`"neosoma-cnn"`、`"neosoma-residual-cnn"`、`"suite2p"`、`"lccd"`、`"cellpose-sam"`、`"max-cellpose-sam"`、`"suite2p-cellpose-sam"` | `"neosoma"` は既定の neoSoma、`"neosoma-cnn"` は内蔵の neoSoma CNN 1.0 Light、`"neosoma-residual-cnn"` は本体の neoSoma CNN 1.0 Max です。`"cellpose-sam"` は Cellpose-SAM 単独、`"max-cellpose-sam"` は neoSoma CNN 1.0 Max の ROI を残し、同じ細胞でない Cellpose-SAM のマスクを足します。`"suite2p-cellpose-sam"` は Suite2p の ROI に同じ規則で足します（[docs/cellpose-sam.ja.md](../../docs/cellpose-sam.ja.md)）。廃止した `"hybrid"`（suite2p の ROI に、重ならない LCCD の ROI を足す）は、以前のスクリプトのために今も動き、別の検出器に読み替えません。[neosoma] |
| `cnn_device` | `--cnn-device` | `"auto"`、`"cpu"`、`"gpu"` | 既定は Light で自動、Max で CPU。GPU は OpenCL 必須で、Max ではエンコーダーに使います。CPU への切替は自動の場合のみです。 |
| `cnn_weights` | `--cnn-weights` | パス | Max のみ。変換済みの `.n2pm` を指定します。[内蔵の重み] |
| `cnn_weights_sha256` | `--cnn-weights-sha256` | 16 進数 64 桁 | 本体で使う Max の重みの SHA-256 を任意指定できます。一致しなければ停止します。 |
| `max_model` | `--max-model` | `"max-1.0"`、`"max-1.0n"`、`"max-1.1ribo-beta"` | Max のみ（単独、または Cellpose-SAM との併用）。モデルを選びます。`max-1.0n` は同じネットワークでノイズを加えて学習した重み（内蔵の重みのみ）、`max-1.1ribo-beta` は試験的なモデルで `cnn_match_diameter` は使えません。[モデルの説明](../../docs/neosoma-max-models.ja.md)を参照。[`"max-1.0"`] |
| `cnn_wand` | `--cnn-wand`、`--no-cnn-wand` | bool | 蛍光抽出の前に円に近い neoSoma CNN 1.0 Light のマスクを補正します。[True] |
| `cnn_match_diameter` | `--cnn-match-diameter`、`--no-cnn-match-diameter` | bool | 両 CNN。`diameter` が検出器の基準径 12 px（製品の既定値）になるようビンを拡大・縮小して検出します。細胞が 12 px よりずっと小さい粗い撮影や、ずっと大きい撮影向けです。倍率は 12 / `diameter` で 0.5〜3 倍に制限し、1 との差が 5% 未満（約 11.43〜12.63 px）なら何も変えません。マスクは元の画素に戻し、倍率と格子を `ops["cnn_match"]` に記録します。`diameter` が既定の 12 のままなら何も変わりません。`auto` とは併用できません。[False] |
| `cellpose_image` | `--cellpose-image` | `"mean"`、`"enhanced"`、`"max"` | Cellpose-SAM を使うとき、検出用のビンから作って読ませる画像。平均画像、Suite2p の強調平均画像、最大値投影のいずれかです（ここの `"max"` は最大値投影で、検出器の neoSoma CNN 1.0 Max ではありません）。[mean] |
| `cellpose_model` | `--cellpose-model` | パス | Cellpose-SAM を使うとき、この PC にある公式モデルファイル `cpsam_v2`。サイズと SHA-256 を確かめてから使います。[ユーザーフォルダーにダウンロードしたファイル] |
| `cellpose_download` | `--cellpose-download` | `"yes"`、`"no"` | Cellpose-SAM を使うとき、モデルファイル（1.23 GB）が PC にない場合にダウンロードしてよいか。`"no"` では実行を止め、ファイルの置き場所を示します。ダウンロードの前に確認は出ません。始めるときに、その旨と配布条件（NOTICE.md を参照）を `verbose` の指定にかかわらず表示します。[yes] |
| `nbins` | `--nbins` | 個数 | 検出に使うビンの上限。[5000] |
| `bin` | `--bin` | フレーム数 | Light は約 1 秒（最低 2 ビン）、Max は 1 秒分を整数に丸めた幅で固定（最低 32 ビン）です。Max では省略してください。ほかの検出器は `tau` × `fs` が目安で、いずれもビン数の上限は `nbins` です。 |
| `threshold` | `--threshold` | 0.01〜100 | suite2p の `threshold_scaling`。大きいほど ROI が減ります。[1] |
| `spatial_scale` | `--spatial-scale` | 0〜4 | suite2p の空間スケール。0 は推定。[0] |
| `high_pass` | `--high-pass` | ビン数 | 検出用の時間方向ハイパスの窓。[100] |
| `denoise` | `--denoise`、`--no-denoise` | `True`、`False` | 検出の前に suite2p の PCA denoise をかけます（suite2p と、hybrid の suite2p 側）。`False` は `--no-denoise` として渡され、preset のオンを消します。[オフ] |
| `margins` | `--margins` | `(top, bottom, left, right)` px（上、下、左、右）、`"auto"` | 検出から外す縁の幅。揺れ補正の最大の移動量のほうが大きい側は、そちらを使います。`"auto"`: suite2p の `compute_crop` と同じ決め方で、揺れ補正の結果から面ごとに計算します（GUI の既定）。使った px は `ops["margins"]` に残ります。neoSoma CNN 1.0 Max では、値のある 1 秒のビンが 75% に満たない縁の画素も外します（`ops["detect_missing"]`）。[0, 0, 0, 0] |
| `detect_area` | `--detect-area` | 多角形 `[(x, y), ...]`、または多角形のリスト | この中だけで ROI を探します。角は画像に対する割合（0〜1）。複数の多角形は合わせた範囲になります。[画像全体] |
| `max_iterations` | `--max-iterations` | 個数 | ROI の数の上限（suite2p 1.x の `max_ROIs`。反復回数ではありません）。[20000] |
| `connected` | `--connected` | `True` | 各 ROI を、最も強い画素につながった部分だけに切ります。[オフ] |
| `soma_threshold` | `--soma-threshold` | 0 より大きい値 | neoSoma の候補のしきい値。大きいほど強い候補だけが残ります。[3.5] |
| `soma_polarity` | `--soma-polarity` | `"auto"`、`"bright"`、`"dark"`、`"both"` | neoSoma が探す細胞体。明るく活動するもの、明るい輪に囲まれた暗いもの、または両方。`auto`: 暗い輪が優勢でなければ明るいもの、優勢なら暗いものだけ（血管や影のある視野では細胞の大半を失うことがあります）。neoSoma のときだけ使えます。[both] |
| `soma_wand` | `--soma-wand`、`--no-soma-wand` | bool | 採点と蛍光抽出の前に円に近い neoSoma マスクを補正します。[True] |
| `soma_wand_grow` | `--soma-wand-grow` | bool | 外側の輪郭を画像から確認できた場合に neoSoma のマスクへ画素を追加します。`soma_wand` が必要です。[False] |
| `soma_multiscale` | `--soma-multiscale`、`--no-soma-multiscale` | bool | neoSoma と neoSoma CNN 1.0 Light で基準径の ±15% も探索します。追加候補には `stat.json` に `soma_diameter_offset_pct` を記録し、抽出後の初期ラベルを 0 にします。[True] |
| `lccd_threshold` | `--lccd-threshold` | 0 より大きい値 | LCCD の候補のしきい値。[3.5] |
| `min_size` | `--min-size` | µm | これより小さい ROI を「細胞でない」にします。[0: なし] |
| `optimize` | `--optimize` | `True` | 実行の前に、1 つの面で検出の設定を探します。両 CNN では使えません。[オフ] |
| `optimize_trials` | `--optimize-trials` | 個数 | 試行の上限。[0: すべて] |
| `optimize_bins` | `--optimize-bins` | 0、または 2 以上 | 探索に使うビンの上限。[1000。0: すべて] |

## `extraction`

| 設定 | オプション | 値 | 意味 [既定] |
|---|---|---|---|
| `extract_raw` | `--extract-raw` | `True`、`"adjoint"`、`"nearest"`、`"none"`、`False` | F と Fneu を、揺れ補正の前のフレームから取り出します（ROI の方をフレームごとに動かします）。`True` は `adjoint`、`False` は `none` として渡されます。[none] |

## `classification`

| 設定 | オプション | 値 | 意味 [既定] |
|---|---|---|---|
| `classifier` | `--classifier` | 分類器の `.json`、`"builtin:suite2p"`、`"builtin:neosoma"`、`"builtin:neosoma-cnn"` | 2 種類の neoSoma 分類器にはそれぞれ対応する検出器の得点が必要です。neoSoma CNN 1.0 Light 専用の分類器（`builtin:neosoma-cnn`）は既定でオフです。有効にすると候補を増やし、抽出後に波形を使って判定します。`run` では `cells=True` で `rois` を指定せずに検出します。初期閾値は 0.30 です。[neoSoma では `builtin:neosoma`、両 CNN ではオフ。残りの検出器と `rois` を渡したときは、本体の横の `neo2p_classifier.json`、`rcamp3_classifier.json`、`s2p_classifier.json`、次に `~/.neo2p` のもの、なければ `builtin:suite2p`] |

## ほかの関数のオプション

**neoSoma CNN 1.0 Max** は `detector="neosoma-residual-cnn"` で選びます。単独の `neo2p.detect()` に限り `cnn_backend` があります。`cnn_weights` がなければ既定は `"native"` で、本体が内蔵の重みを使います。`cnn_weights` を渡すと既定は従来の PyTorch 照合（`"torch"`）になるため、`.n2pm` を使うときは `"native"` を指定します。いずれも `image`、`crop`、`threads` に対応します。[1 秒平均の入力と使用例](../README.ja.md#neosoma-cnn-10-max)を参照してください。

`neo2p.detect()` が本体の `neo2p --detect` に渡すオプションは次のとおりです。

| オプション | 値 | 意味 [既定] |
|---|---|---|
| `image` | `(Ly, Lx)` | 動画が画像の一部を切り出したものであるときの、画像全体の大きさ。 |
| `crop` | `(y0, x0)` | 切り出しが画像全体のどこから始まるか。 |
| `detector` | `"neosoma"`、`"neosoma-cnn"`、`"neosoma-residual-cnn"`、`"suite2p"`、`"cellpose-sam"`、`"max-cellpose-sam"`、`"suite2p-cellpose-sam"` | `"neosoma"` は既定の neoSoma、`"neosoma-cnn"` は内蔵の neoSoma CNN 1.0 Light です。Max は上記を参照してください。Cellpose-SAM を使う 3 つは実行の設定と同じです。[neosoma] |
| `cnn_device` | `"auto"`、`"cpu"`、`"gpu"`、`"cuda"` | 実行の設定と同じ。PyTorch 照合では CPU（既定）と CUDA（指定時は自動切替なし）のみです。 |
| `cnn_weights` | パス | Max で本体に渡す `.n2pm`［内蔵の重み］、または照合用の信頼できる PyTorch state dict（照合では必須）です。 |
| `cnn_weights_sha256` | 16 進数 64 桁 | 本体で使う Max の重みの SHA-256 を任意指定できます。 |
| `max_model` | `"max-1.0"`、`"max-1.0n"`、`"max-1.1ribo-beta"` | 実行の設定と同じ。後の2つは本体での実行のみです。[`"max-1.0"`] |
| `cnn_diagnostics` | bool | Max で `out` を指定したとき、入力面と中間結果も保存します。[False] |
| `cnn_wand` | bool | Magic wand で円に近い neoSoma CNN 1.0 Light のマスクを補正します。[True] |
| `cnn_match_diameter` | bool | 実行の設定と同じ（両 CNN、`diameter` とともに指定）。PyTorch 照合は、拡大・縮小したビンが 2 GiB を超えるとエラーになります。[False] |
| `cnn_extra_candidates` | bool | `extract(..., classifier="builtin:neosoma-cnn")` 用に候補を約 1.5 倍に広げます。[False] |
| `cellpose_image` | `"mean"`、`"enhanced"`、`"max"` | Cellpose-SAM を使うとき、検出用のビンから作って読ませる画像。平均画像、Suite2p の強調平均画像、最大値投影のいずれかです（ここの `"max"` は最大値投影で、検出器の neoSoma CNN 1.0 Max ではありません）。[mean] |
| `cellpose_model` | パス | Cellpose-SAM を使うとき、この PC にある公式モデルファイル `cpsam_v2`。サイズと SHA-256 を確かめてから使います。[ユーザーフォルダーにダウンロードしたファイル] |
| `cellpose_download` | `"yes"`、`"no"` | Cellpose-SAM を使うとき、モデルファイル（1.23 GB）が PC にない場合にダウンロードしてよいか。`"no"` では実行を止め、ファイルの置き場所を示します。ダウンロードの前に確認は出ません。始めるときに、その旨と配布条件（NOTICE.md を参照）を `verbose` の指定にかかわらず表示します。[yes] |
| `diameter` | px | 実行の設定と同じ。[12] |
| `spatial_scale` | 0〜4 | 実行の設定と同じ。[0] |
| `threshold` | 0.01〜100 | 実行の設定と同じ。[1] |
| `max_iterations` | 個数 | 実行の設定と同じ。[20000] |
| `soma_threshold` | 0 より大きい値 | 実行の設定と同じ。[3.5] |
| `soma_tau_bins` | ビン数 | neoSoma: 指示薬の減衰時間をビン数で表したもの（`tau` × `fs` / ビンの長さ）。実行では自動で決まります。[1] |
| `soma_polarity` | 実行の設定と同じ | 実行の設定と同じ。[both] |
| `soma_wand` | bool | 採点と蛍光抽出の前に円に近い neoSoma マスクを補正します。[True] |
| `soma_wand_grow` | bool | 外側の輪郭を画像から確認できた場合に neoSoma のマスクへ画素を追加します。`soma_wand` が必要です。[False] |
| `soma_multiscale` | bool | neoSoma と neoSoma CNN 1.0 Light で基準径の ±15% も探索します。追加候補には `stat.json` に `soma_diameter_offset_pct` を記録し、抽出後の初期ラベルを 0 にします。[True] |
| `threads` | 個数 | スレッド数。[すべて] |

`neo2p.extract()`（`neo2p --extract`）:

| オプション | 値 | 意味 [既定] |
|---|---|---|
| `fs` | Hz | フレームレート。必須。 |
| `tau` | 秒 | 指示薬の減衰時間。必須。 |
| `image` | `(Ly, Lx)` | 画像の大きさ。横に `ops.json` のない raw int16 の動画で使います。 |
| `classifier` | 実行の設定と同じ | 指定しないと `iscell` は作られません。`builtin:neosoma-cnn` には `detect` または `stat.json` から neoSoma CNN 1.0 Light の `cnn_score` を含む ROI を渡してください。 |
| `valid` | フレームごとの 0 / 1 のベクトル | 使うフレーム。 |
| `threads` | 個数 | スレッド数。[すべて] |

`neo2p.deconvolve()`（`neo2p --deconvolve`）:

| オプション | 値 | 意味 [既定] |
|---|---|---|
| `fs` | Hz | フレームレート。必須。 |
| `tau` | 秒 | 指示薬の減衰時間。必須。 |
| `neucoeff` | 数値 | neuropil の係数。[0.7] |
| `win_baseline` | 秒 | maximin ベースラインの窓。[60] |
| `sig_baseline` | フレーム数 | maximin ベースラインの平滑化。[10] |
| `threads` | 個数 | スレッド数。[すべて] |

`neo2p.postprocess()` の設定は、その docstring にあります（[API リファレンス](api.md)）。
