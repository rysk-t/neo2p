# チュートリアル: 記録から図まで

[English](tutorial.md) · [パッケージの README](../README.ja.md) · [設定](settings.ja.md) · [API リファレンス](api.ja.md)

このページでは [`examples/tutorial.py`](../examples/tutorial.py) を順に説明します。このスクリプトは 1 つの記録に対して、パッケージの機能をひととおり使います。記録を見る、処理一式を実行する、結果を読む、dF/F、揺れ補正済みフレーム、Correlation map、Cluster map、再検出、履歴の順です。

![細胞を丸で囲んだ平均像、細胞の dF/F、ある ROI の Correlation map、Cluster map](images/tutorial.png)

図は、スクリプトが自分で作った合成の記録（128 × 128、400 フレーム、点滅する細胞 14 個）から描いたものです。

## 準備

- `pip install neo2p`、または `uv pip install neo2p`（Windows x64 または macOS 14 以降）。`neo2p` 本体を同梱したパッケージが入ります。または、リポジトリのフォルダで `pip install ./python` を実行し、`neo2p` 本体（v0.9.6 以降）を `PATH` に置くか `NEO2P_EXE` で指定します（[README](../README.ja.md#インストール)）。
- パッケージには `numpy`、図には `matplotlib` が必要です。

```
python python/examples/tutorial.py --synthetic work --figure tutorial.png      # データなしで試す
python python/examples/tutorial.py recording.tif out --tau 0.7 --figure tutorial.png
```

フレームレートを持たない記録（ふつうの TIFF）では、`--fs 30` のように `--fs` も必要です。`--synthetic` を付けると、記録を `work/recording/` に、結果を `work/results/` に書きます。以下の各段階は、スクリプトの `analyse()` の中身です。

## 1. 記録を見る

```python
import neo2p

with neo2p.open("recording.tif") as rec:
    print(rec.T, rec.H, rec.W, len(rec.planes), rec.fs)
    first = rec.frames(t=slice(0, 50))          # int16、50 x H x W、記録のままの値
```

`open` は何も処理しません。`rec.planes` は実行したときに作られる面の一覧です。`rec.fs` はフレームレートで、記録が持っていなければ `None` です。ふつうの TIFF は持っていないので、その場合は実行に `fs=` が必要です。

## 2. 処理一式を実行する

```python
res = neo2p.run("recording.tif", "out", tau=0.7, fs=30, keep_binned=True, progress=True)
```

- 設定は、コマンドラインのオプションを名前で渡します。渡さなかった設定は本体の既定値になります。全項目は[設定](settings.ja.md)にあります。
- `progress=True` で、各段階とその進み具合を表示します。関数を渡すと `progress(stage, done, total)` で呼ばれます。
- `keep_binned=True` で、検出が読んだビンを残します（8 で使います）。
- 実行に失敗すると、本体のメッセージを持った `neo2p.Neo2pError` が送出されます。

合成の記録では、次のように表示されます。

```
Motion correction 0 / 400
Reading (binning) 0 / 400
Detection and traces: Path 0 · Ch0 (1 of 1) 0 / 1
Run summary 1 / 1
```

## 3. 結果を読む

```python
plane = res.planes[0]                   # plane0/。res.planes は面番号をキーにした dict
plane.F, plane.Fneu, plane.spks         # ROI 数 x フレーム数
plane.iscell                            # ROI 数 x 2: ラベル、確率
plane.stat[0]["ypix"]                   # 各 ROI の画素と重み
plane.ops["fs"]                         # 設定と、実行が測ったもの
plane.meanImg                           # Ly x Lx
plane.cells                             # 細胞とラベルされた ROI の番号
```

あとから同じフォルダを開くには `neo2p.load("out")` を使います（suite2p のフォルダも開けます）。各ファイルは、最初に使うときに読み込まれます。

## 4. dF/F

```python
post = res.postprocess(plane=0, signal="dff", scale="none")
post.traces                             # 行数 x フレーム数、float32
post.rows["roi"], post.rows["cell"]     # 各行が何か
post.time                               # 秒
```

`postprocess` は、Post-process ウィンドウが表示・書き出しするのと同じトレースを作ります（neuropil を引き、maximin のベースラインで dF/F にします）。既定では、細胞とラベルされた ROI が行になります。`plane.f_corr()` は F − 0.7 × Fneu だけを返します。

## 5. 揺れ補正済みフレーム

```python
corrected = plane.frames(t=slice(0, 50))        # int16、50 x Ly x Lx
```

実行が残した揺れ補正の表を使って、記録から読み直します。測定はやり直しません。実行時に動画を残しておく必要もありません（`movie=True` なら動画が書かれ、`plane.movie()` で開けます）。

## 6. ROI の Correlation map

```python
import numpy as np

roi = int(post.rows["roi"][np.nanargmax(np.nanstd(post.traces, axis=1))])    # 最も活動した細胞
corr = plane.correlation_map(roi)
corr.maps[plane.index]                  # Ly x Lx。各画素と ROI のトレースの Pearson の r
```

`maps` には、記録の面ごとに 1 枚の画像が入ります。見えていたフレームが少なすぎる画素は NaN です。

## 7. Cluster map

```python
clusters = post.cluster_map(clusters=3)         # 行ごとにラベルと位置を 1 つずつ
painted = post.roi_image(clusters.labels, plane)    # Ly x Lx、ROI のない所は NaN
```

`roi_image` は、行ごとに 1 つの数値（ラベル、応答の大きさ、相関など）を、ROI の位置に描きます。

## 8. 残したビンから再検出する

```python
stricter = plane.detect(soma_threshold=5.0)     # ROI。plane.stat と同じ形
traces = plane.extract(stricter)                # その ROI の F、Fneu、spks
```

`plane.detect()` は、残しておいたビンの上で、変えた設定だけを反映して検出をやり直します。記録は読みません（`plane.extract()` は、実行が残した情報を使って記録を読み直します）。ディスク上の結果は変わりません。合成の記録（スクリプトの `tau` 1.0）では、実行時のしきい値 3.5 で 14 個だった ROI が、5.0 では 7 個になります。

## 9. 履歴

```python
for entry in res.history():                     # 新しい順
    print(entry.created, entry.rois, entry.cells)
latest = res.history()[0].load()                # 項目の結果を読む（[0]: 今回の実行、[1]: 1 つ前）
```

本体は、実行のたびに見つかった結果を `out/detection_history/` に残します。

## 図

スクリプトの `figure()` が、matplotlib で 4 枚を描きます。`plane.meanImg` と各細胞の `plane.stat[i]["med"]`、`post.time` に対する `post.traces`、`corr.maps[plane.index]`、`painted` です。Correlation map は青・灰・赤の配色で、灰色が r = 0 です。クラスタは 1 つずつ別の色で、凡例に名前があります。
