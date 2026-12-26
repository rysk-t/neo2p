# Python から neo2p を使う

[English](README.md) | 日本語

`neo2p` パッケージは、neo2p のコマンドライン版を Python（Jupyter、解析スクリプト）から実行し、suite2p 形式の結果を読み込みます。形は suite2p の API に合わせています（`default_settings()`、処理一式を 1 回で呼ぶ関数、段階ごとの関数）。

Python 3.9 以降と `numpy` が必要です。コマンドライン版を呼ぶ関数には `neo2p` 本体も必要です。`pip install neo2p` で入れた場合は、パッケージに同梱されています。リポジトリのフォルダから入れた場合は、配布版か自分でビルドしたものを別に用意します。コマンドラインと同じオプションを渡すと同じファイルができます。

このページのほかに、次の文書があります。

- [チュートリアル](docs/tutorial.ja.md): 1 つの記録をファイルから図まで。実行できるスクリプトつき。
- [設定](docs/settings.ja.md): `run()` の設定の全項目と、値、既定値。
- [API の一覧](docs/api.ja.md): すべての関数とクラス（docstring つきの全文は [api.md](docs/api.md)）。

## インストール

```
pip install neo2p               # PyPI から（v0.9.7 以降）。neo2p 本体を同梱
uv pip install neo2p            # uv でも同じ（`uv venv` で作った環境に入ります）。uv のプロジェクトでは `uv add neo2p`
pip install ./python            # または、このリポジトリのフォルダから。本体は入りません
```

PyPI にあるのは Windows（x64）用と macOS 14 以降（Apple シリコンと Intel）用の 2 つの wheel だけで、ソース配布はありません。それ以外の環境（Linux、古い macOS）では、`pip install neo2p` は入れるものが見つからず失敗します。Linux 用の `neo2p` 本体はありません。リポジトリのフォルダからのパッケージは Linux にも入り、`neo2p.load` は本体なしで結果を読めます。

本体は、引数 `exe=`、環境変数 `NEO2P_EXE`（本体またはそのフォルダ）、パッケージ内の `bin` フォルダ（下記の、本体を同梱した wheel）、`PATH` の順に探します。`neo2p.exe_version()` で、どの版が見つかったかを確認できます。macOS の本体は v0.9.7 から公証を受けています。それより前の版は、ダウンロードしたまま一度も開いていないと実行を止められます。`xattr -dr com.apple.quarantine フォルダ` で一度許可してください。

### 本体を同梱した wheel

```
python tools/build_wheel.py dist/neo2p-v0.9.7-windows-x64.zip      # -> dist/neo2p-0.9.7.post1-py3-none-win_amd64.whl
pip install dist/neo2p-0.9.7.post1-py3-none-win_amd64.whl
```

- `tools/build_wheel.py` は、配布用の zip（Windows または macOS）から wheel を作ります。その zip の `neo2p` 本体、GUI の `neo2p-view`、`LICENSE`、`NOTICE.md` が入ります。この wheel を `pip install` すれば、ほかの設定は要りません。
- 0.9.7.post1 から、wheel に GUI と `neo2p-view` コマンドが入ります。インストールした環境で `neo2p-view` を実行するとウィンドウが開き、`neo2p-view recording.tif` で録画を開けます。引数はそのまま GUI に渡ります。最初の 0.9.7 の wheel に入っているのはコマンドライン版だけです。`pip install -U neo2p` で 0.9.7.post1 になります（本体は同じ v0.9.7 で、GUI が加わります）。
- wheel は 1 つの OS 向け（`win_amd64` または `macosx_14_0_universal2`）で、Python は 3.9 以降のどれでも使えます。どの OS の上でも作れます。`build` パッケージが必要です。
- パッケージと同じ版の zip だけを受け付けます（パッケージが X.Y.Z.postN のときは X.Y.Z の zip。本体はそのままで、パッケージだけを出し直した版です）。Intel MKL を使ったビルドと、未コミットの変更を含むビルドは拒否します。
- Windows 用と Intel Mac 用の本体は AVX2 対応の CPU が必要です。対応していない CPU では、どの呼び出しも本体のメッセージつきの `Neo2pError` になります。
- v0.9.6 から、[リリースページ](https://github.com/rysk-t/neo2p/releases)に zip と並べてこの 2 つの wheel を置いています。v0.9.7 からは同じ 2 つのファイルが [PyPI](https://pypi.org/project/neo2p/) にもあり、`pip install neo2p` でどちらかが入ります。

## 処理一式を実行する

```python
import neo2p

res = neo2p.run("recording.tif", "out", tau=0.7)        # neo2p --run recording.tif out --tau 0.7
plane = res.planes[0]                                   # plane0/
plane.F, plane.Fneu, plane.spks                         # ROI × フレーム、float32
plane.iscell                                            # ROI × 2: ラベル、確率
plane.stat                                              # dict の配列: ypix, xpix, lam, med, npix, ...
plane.ops                                               # 設定と、実行で測った値
plane.meanImg, plane.meanImgE, plane.maxImg, plane.Vcorr, plane.max_proj
plane.cells                                             # 細胞とされた ROI の番号
plane.f_corr()                                          # F - 0.7 * Fneu（dF/F ではありません）
print(res.log)                                          # run.txt

res = neo2p.load("out")                                 # 以前の結果（suite2p のフォルダも可）
```

`path` には、記録、記録の入ったフォルダ、または時間方向につないで 1 つのセッションにする記録のリストを渡します。`res.planes` は面の番号をキーにした dict なので、`planes=[2, 6]` で実行した結果は `res.planes[2]` と `res.planes[6]` です。

以前使った `out` に実行すると、今回の実行が書かないファイル（ほかの面、`cells=False` のときの細胞のファイル。v0.9.5 までは以前の `mov.npy` も）は本体が残します。返ってくる面にはそれらは含まれません（`plane.has("F.npy")` は偽、`plane.F` は `FileNotFoundError`）。`neo2p.load` はフォルダをあるがままに見せるので、書き出すファイルが変わる設定にしたときは新しいフォルダを使ってください。

実行に失敗すると、本体のエラー文を載せた `neo2p.Neo2pError` が送出されます。

### 進み具合と中断

```python
res = neo2p.run("recording.tif", "out", progress=True)        # "Motion correction 469 / 3000" などを表示

def show(stage, done, total):                                 # 自作の関数でも可（プログレスバー、ログ）
    bar.update(stage, done, total)                            # total が 0 のときは総数不明
res = neo2p.run("recording.tif", "out", progress=show)
```

`progress` は、段階が始まったときと、カウントが進んでいる間は毎秒 5 回ほど呼ばれます。中断（Ctrl-C、Jupyter の停止ボタン）するか、`progress` の中で例外を送出すると、GUI の Cancel と同じ手順で実行が止まります。`run.txt` の末尾は `Canceled` になり、一時ファイルは消され、本体が終了してから例外が `run()` の外に出ます（長くても 30 秒後。空の `plane<k>` フォルダが残ることがあります）。止めるまでに書かれたファイルは残ります。`out` に以前の実行の結果があった場合（`data_bin=True` でなければその場で上書きします）、フォルダには新旧のファイルが混ざるので、最後まで実行し直すか、新しいフォルダを使ってください。

これには `--progress` を持つ本体（v0.9.6 以降。`neo2p.has_progress()` で確認できます）が必要です。古い本体では `progress` は `Neo2pError` になり、中断すると本体はその場で終了します。このとき、結果フォルダと本体の一時ファイル（システムの一時フォルダの binned movie）が途中の状態で残ることがあります。`detect` と `extract` は常にその場で終了します。

## 設定

設定の名前は、コマンドラインのオプションの `-` を `_` にしたものです。`--mc-block 64` は `mc_block=64`、`--data-bin` は `data_bin=True` です。オプションと既定値は[本体の README](../README.ja.md#コマンドライン-neo2p) にあります。設定は名前で渡すか、`default_settings()` の形の dict で渡します。

```python
s = neo2p.default_settings()
s["tau"] = 0.7
s["registration"]["mc"] = "rigid"
s["detection"]["detector"] = "suite2p"
res = neo2p.run("recording.tif", "out", s, threads=8)   # 名前で渡した設定が dict より優先
```

- **`default_settings()` の値はすべて `None`（指定なし）です。** 指定しなければ本体の既定値が使われ、その値は記録（`fs`）、Preset、検出器（分類器）によって変わります。`None` でない設定だけが本体に渡ります。そのため、触っていない設定に `if s["tau"]:` や `s["tau"] * 2` と書いても既定値は見えません。実際に使われた値は `plane.ops` で確認できます。
- 区分: 最上位（`preset`、`tau`、`fs`、`diameter`、`auto`、`threads`）、`io`、`preprocessing`、`registration`、`detection`、`extraction`、`classification`。一部だけの dict も渡せます（`{"detection": {"threshold": 0.5}}`）。
- 設定にない名前は無視されず、`KeyError`（近い名前の候補つき）になります。
- `preset` は最初に適用され、ほかの設定はその上に重なります。`denoise=False` と `cells=False` は `--no-denoise` と `--no-cells` として渡ります。ほかの on/off の設定の `False` は本体の既定のままです。
- `detect_area` には多角形 1 つ、または多角形のリストを渡します（`[(x, y), ...]`、画像に対する割合）。`extract_raw=True`、`scan_bidirectional=True`、`noise_diagnostics=True` は値なしのオプションになり、値を渡すと値つきになります。
- 設定のないオプション（DeepCAD の学習、実験的なもの）は `extra_args=["--option", "value"]` で渡します。
- `neo2p.run_args(settings, **names)` は、呼び出しが本体に渡すオプションを返します（確認用）。

### suite2p の設定から

```python
settings, skipped = neo2p.settings_from_suite2p(ops)            # suite2p 0.14 の ops
settings, skipped = neo2p.settings_from_suite2p(settings, db)   # suite2p 1.x
```

neo2p で同じ意味を持つもの（`tau`、`fs`、`diameter`、rigid / nonrigid とブロックの大きさ、`threshold_scaling`、`spatial_scale`、high-pass、`denoise`、`nbins`、ROI 数の上限、neo2p の `.json` 形式の分類器）を写し、検出器を `suite2p` にします。`skipped` には、設定されているのに引き継がないものと理由が入ります（`maxregshift`、`.npy` の分類器、0.7 以外の neuropil 係数、`nplanes` など）。実行前に確認してください。neo2p の `max_iterations` は ROI 数の上限（suite2p 1.x の `max_ROIs`）で、suite2p の反復回数ではありません。`run_s2p` はありません。suite2p の `db` は、neo2p が使わない形でファイルを指定するためです。

## neoSoma CNN 1.0 Light

```python
result = neo2p.run("rec.tif", "cnn-out", fs=30, detector="neosoma-cnn", cnn_device="auto", keep_binned=True)
plane = result.planes[0]
print(plane.ops["cnn_backend"], plane.ops["cnn_model"])
rois_cpu = plane.detect(cnn_device="cpu")
```

既定の neoSoma（`"neosoma"`）は CNN を使いません。`"neosoma-cnn"` を選ぶと実行ファイルに内蔵の neoSoma CNN 1.0 Light を使います。既定の `"auto"` は OpenCL 対応 GPU を優先し、利用できないときは CPU で推論し直します。`"cpu"` は CPU 固定、`"gpu"` は GPU 必須です。CPU に切り替えた理由は `plane.ops.get("cnn_fallback")` で確認できます。

このモデルは既定で約 1 秒ごとにフレームをまとめ、検出に最低 2 ビンを使います。面ごとに細胞体の候補を順位付けして選別します。基準径で採用した ROI は、既定では Cell、確率は未設定です。`min_size` や別途指定した対応分類器で判定を変更できます。`cnn_score` は順位付けに使った相対スコアです。検出のしきい値は固定で、`optimize=True` は使えません。

neoSoma と neoSoma CNN 1.0 Light は既定で基準径の ±15% も探索します。基準は neoSoma では `diameter`、neoSoma CNN 1.0 Light では学習時のスケールです。追加候補の輪郭は元の画素に戻します。基準径だけで検出するには `soma_multiscale=False` を指定します。`plane.detect()` は保存した設定を使い、旧版の結果は基準径のみで再現します。

追加候補の行番号は `[i for i, r in enumerate(plane.stat) if r.get("soma_diameter_offset_pct")]` で取得できます。値（-15 または 15）は検出条件を示します。追加候補の抽出後の初期ラベルはスコアが高くても 0 です。再抽出の際はこの情報を含む `stat.json` を使ってください。`stat.npy` には含まれません。基準径の ROI のマスクとニューロピル領域は維持します。

neoSoma と neoSoma CNN 1.0 Light は既定で、抽出前に円に近いマスクを Magic wand（smoothness 0.25）で補正します。元のマスクを使うには、neoSoma は `soma_wand=False`、neoSoma CNN 1.0 Light は `cnn_wand=False` を指定します。`plane.detect()` は保存時の設定を使い、補正導入前の結果では補正をオフにします。

neoSoma CNN 1.0 Light の専用分類器は既定でオフです。基準径の候補を増やして抽出後に判定するには `classifier="builtin:neosoma-cnn"` を指定します。分類器は `cnn_score`、形状、蛍光波形を使い、相対スコアを `plane.iscell[:, 1]` に保存します。0.30 未満の候補もラベル 0 で残ります。段階別に実行する場合は `neo2p.detect(..., detector="neosoma-cnn", cnn_extra_candidates=True)` で得た ROI または `stat.json` を `neo2p.extract(..., classifier="builtin:neosoma-cnn")` に渡します。

## neoSoma CNN 1.0 Max

**本体での実行**では、32 面・64 チャンネル・残差 8 段の固定ネットワークに、本体に内蔵した重みを使います。外部の `.n2pm` で置き換えることもできます。`max_model="max-1.0n"` または `"max-1.1ribo-beta"`（試験的）で、内蔵の別のモデルを選べます（本体での実行のみ）。測ったことと測っていないことは [Max 1.0N と Max 1.1ribo-beta](../docs/neosoma-max-models.ja.md) を参照してください。[変換方法と GUI・CLI の使い方](../docs/neosoma-max.ja.md)を参照してください。Python から本体を呼ぶときも PyTorch や SciPy は不要です。

```python
import neo2p

result = neo2p.run("rec.tif", "max-out", fs=30, detector="neosoma-residual-cnn",
                   keep_binned=True)
again = result.planes[0].detect()
stat = neo2p.detect("seconds.npy", "max-detect", detector="neosoma-residual-cnn",
                    cnn_diagnostics=True)
for roi in stat:
    print(roi["residual_center"], roi["residual_score"])
```

`run()` は動画から 1 秒ビンを作り、本体で検出します。`plane.detect()` は保存したビンを使い、実行時に使った重みの SHA-256 を照合します。別の重みを使うときは、変換済みのファイルを `cnn_weights="models/external.n2pm"` のように渡します。単独の `detect()` では `cnn_backend="native"` も指定してください。`plane.detect()` では、ファイルを移動したときなどに保存済みのパスを置き換えます。既定は CPU です。`cnn_device="gpu"` はエンコーダーに OpenCL 対応 GPU を要求し、`"auto"` は失敗時に理由を記録して CPU でやり直します。

**従来の PyTorch 照合**は、単独の `detect()` の Max で `cnn_weights` を渡して `cnn_backend` を省略した場合の既定です。内蔵の重みは本体の中にあるため、`cnn_backend="torch"` でも `cnn_weights` が必要です。`pip install "./python[residual-cnn]"` で追加依存を導入し、信頼できる state dict のみを指定します。既定は CPU、`cnn_device="cuda"` は CUDA 版 PyTorch と bfloat16 対応 GPU が必須で、CPU へは切り替えません。

細胞が 12 px よりずっと小さい粗い撮影や、ずっと大きい撮影では、直径と `cnn_match_diameter=True` を指定します（例：`neo2p.run(..., diameter=8, cnn_match_diameter=True)`）。既定はオフで、`run()`、`plane.detect()`、`detect()` の両方のバックエンドで使えます。倍率は `ops.json` または `detect.json` の `cnn_match` に記録します。PyTorch 照合は拡大・縮小したビンの全体をメモリに置き、2 GiB を超えるとエラーになります。長い記録では本体を使ってください。詳しくは[細胞の直径に合わせる](../docs/neosoma-max.ja.md#細胞の直径に合わせる粗い撮影)を参照してください。

```python
stat = neo2p.detect("seconds.npy", "reference-out", detector="neosoma-residual-cnn",
                    cnn_weights="models/external.pt", threads=2)
```

入力は 1 秒平均を時間・行・列の順に並べた有限値の float32 配列か `.npy` で、32 × 96 × 96 以上が必要です。対数を取るため、各画素の時間平均は −1 より大きくしてください。標準の格子は 2 画素間隔、8 方向です。各 ROI には全体画像を基準にした中心（行、列）と中心確率、`neo2p.extract()` に渡せる `ypix`、`xpix`、`lam` が入ります。`lam` は ROI 内の領域確率を合計が 1 になるよう正規化した値です。中心と確率を残すには検出時の `stat.json` を保管してください。波形分類器 `builtin:neosoma-cnn` には neoSoma CNN 1.0 Light の出力 `cnn_score` が必要です。

`detect.json` にモデル、重みの SHA-256、切り出し範囲、格子、しきい値、実行方式などを保存します。`out` と `cnn_diagnostics=True` を指定すると本体は入力面と中間結果を個別の `.npy` に、PyTorch は `features.npy`、`stages.npz`、`standard.npz` に保存します。演算環境によって得点や境界画素が変わる場合があります。

## 段階ごとの関数

```python
stat = neo2p.detect(binned, detector="neosoma", diameter=12)          # neo2p --detect。binned: ビン × Ly × Lx
plane = neo2p.extract(stat, movie, fs=30, tau=1.0,                    # neo2p --extract
                      classifier="builtin:neosoma")
plane.F, plane.spks, plane.iscell
```

- `detect` は配列か float32 の `.npy`（`run(..., keep_binned=True)` で残る `plane<k>/binned.npy`）を受け取り、`plane.stat` と同じ形の ROI を返します。本体のオプションは `detector`（`neosoma`、`neosoma-cnn`、`neosoma-residual-cnn`、`suite2p`、`cellpose-sam`、`max-cellpose-sam`、`suite2p-cellpose-sam`。Cellpose-SAM では `run` と同じ `cellpose_image`、`cellpose_model`、`cellpose_download`）、`cnn_device`、`cnn_wand`、`cnn_match_diameter`、`cnn_extra_candidates`、`diameter`、`spatial_scale`、`threshold`、`max_iterations`、`soma_threshold`、`soma_tau_bins`、`soma_polarity`、`soma_wand`、`threads`、および大きな画像から切り出した動画のための `image=(Ly, Lx)`、`crop=(y0, x0)` です。
- `extract` は ROI（`detect` の結果、`Plane`、`ypix`・`xpix`・`lam` を持つ自作の dict、`stat.json`）と位置合わせ済みの動画を受け取ります。動画は配列、`.npy`（int16 か float32）、または `plane<k>/data.bin` のような生の int16 ファイルです（`plane.movie()` で開けます）。配列はいったん一時ファイルに書き出すので、大きな動画はファイルで渡してください。`classifier` を指定した場合や別の直径から追加した候補がある場合は `iscell` を保存します。実行済みの結果の `data.bin` や `mov.npy` から取り出すと、画像の端に近い ROI の `Fneu` は実行時のものと変わります（下の `plane.extract` を参照）。
- `extract` に渡す配列は、int16 なら int16 のまま、それ以外の型は float32 で書き出します。
- どちらも `out=フォルダ` を渡すとファイルを残します。渡さなければ、`extract` はその場で読み込みます（`plane.path` は `None`）。

```python
spks = neo2p.deconvolve(plane.F, plane.Fneu, fs=30, tau=0.7)          # neo2p --deconvolve
```

- `deconvolve` は、`run` や `extract` と同じ手順でトレースから `spks` を作ります（F − `neucoeff` × Fneu から maximin のベースラインを引き、OASIS にかける）。動画を読み直さずに、別の `tau` やニューロピル係数を試せます。実行時と同じ `fs` と `tau` を渡すと、その実行の `spks` と完全に一致します。オプションは `neucoeff`（0.7）、`win_baseline`（60 秒）、`sig_baseline`（10 フレーム）、`threads` です。NaN のフレームは NaN のまま返ります。

### 保存したビンから ROI を再検出する

```python
plane = neo2p.run("recording.tif", "out", fs=30, tau=0.7, keep_binned=True).planes[0]
# 保存済みなら plane = neo2p.load("out").planes[0]
stat = plane.detect()                                   # 実行時と同じ条件
changed = plane.detect(soma_threshold=4.0)              # 閾値だけを変更
traces = plane.extract(changed)                         # 新しい ROI の波形
```

`neo2p.detect("out/plane0/binned.npy")` は渡された動画全体を既定の設定で検出します。`plane.detect()` は同じ実行で保存した `binned.npy` と `ops.json` を使い、揺れ補正やマージンによる切り出し範囲、検出器、neoSoma のビン単位の減衰時間などを引き継ぎます。ROI の座標は画像全体を基準に返します。`plane.stat` と保存済みのファイルは変更しません。

Max は上記の設定を使い、`diameter` と `cnn_match_diameter` も指定できます。ほかの 3 つの検出器で `diameter`、`max_iterations`、`threads` を指定できます。neoSoma と neoSoma CNN 1.0 Light で `soma_multiscale` が使えます。neoSoma では `soma_threshold`、`soma_tau_bins`、`soma_polarity`、`soma_wand`、neoSoma CNN 1.0 Light では `cnn_device`、`cnn_wand`、`cnn_match_diameter`、`cnn_extra_candidates`、Suite2p では `threshold`、`spatial_scale` も変更できます。PCA によるノイズ除去や長方形以外の検出領域など、単独の `--detect` で再現できない条件では `ValueError` が出ます。

## 記録を読む

```python
with neo2p.open("recording.tif") as rec:               # neo2p --info。処理は何も走りません
    rec.shape, rec.fs, rec.um, rec.planes              # (T, H, W)、フレームレート、画素の大きさ、--run が作る面
    mov = rec.frames(t=slice(0, 1000))                 # neo2p --frames。int16、1000 × H × W
    one = rec.frames(plane=1, t=250)                   # 2 番目の面の 1 フレーム。H × W
    mov, there = rec.frames(valid=True)                # there[i] が False のフレームは取得されなかったもの（mov では 0）
    big = rec.frames(out="frames.npy")                 # ファイルに残してメモリマップで返す（メモリに載らない量向け）
```

- `open` が受け取るものは `run` と同じです。記録 1 つ、記録のフォルダ、時間方向に連結する記録のリストを渡せます。記録 1 つだけなら、Z スタック（`rec.Z`、`frames(z=...)`）や 1 枚の画像も開けます。
- `frames` が返すのは **neo2p が読む値で、揺れ補正はしていません**。記録の値そのままですが、32767 を超える値は 32767 になり、DCIMG の値は半分になります（このとき `rec.value_shift` は 1）。光がないときの値（`rec.ad_zero`）は引いていません。揺れ補正済みのフレームは下の節を見てください。
- `rec.fs` と `rec.um` は、記録に情報がないとき（素の TIFF など）は `None` です。
- `frames(progress=...)` は `run` と同じように使えます。中断すると読み出しが止まり、`out` に前からあったファイルはそのまま残ります。
- 呼び出すたびに本体を起動して記録を開き直します（小さな TIFF で約 0.03 秒）。1 フレームずつループで読まずに、範囲をまとめて読んでください。

### 実行済みの結果の揺れ補正済みフレーム

```python
plane = neo2p.load("out").planes[0]
mov = plane.frames(t=slice(0, 1000))                   # neo2p --frames --from out。int16、1000 × Ly × Lx
```

- `plane.frames` は、その実行が残した情報（揺れの表と補間方式、x の bin、スキャン補正、日間の位置合わせ）を使って記録を読み直します。測定は走らず、記録の隣には何も書きません。長い記録の一部だけでもすぐ読め、実行時に動画を残していなくても使えます。
- 値は AD zero を引き、`mov.npy` と同じ丸め方をしたものです。抽出にフィルタをかけていない実行では、`mov.npy`（`plane.movie()`）と完全に一致します。抽出にフィルタをかけた実行（`denoise_scope="extract"` か `"both"`）では、`mov.npy` はフィルタ後の動画で、こちらはフィルタなしです。
- 記録は、実行時に読んだ場所から探します。移動した場合は `recording=PATH` を渡してください（セッションならリスト）。その実行のものではない記録は拒否されます。元のファイルが元の場所に残っている間は、そのコピーも拒否されます。
- `t`、`out`、`valid`、`progress` は `rec.frames` と同じです。

これらには v0.9.6 以降の本体が必要です（`neo2p.has_frames()` と `neo2p.has_replay()` で確認できます）。

### 実行済みの結果のフレームから波形を取り出す

```python
plane = neo2p.load("out").planes[0]
again = plane.extract()                                # neo2p --extract --from out。実行時と同じ F、Fneu、spks
mine = plane.extract(my_rois, tau=0.7)                 # 別の ROI、別の tau
```

- `plane.extract` は ROI（`neo2p.extract` と同じ形。省略するとその plane 自身の ROI）を受け取り、実行時の抽出と同じ読み方で記録からフレームを読み直します。実行時と同じ ROI と設定なら、`F`、`Fneu`、`spks` は実行時のものと完全に一致します。`fs` と `tau` は、指定しなければ実行時の値です。それ以外の抽出の設定は、実行時と同じく本体の既定値です。
- 実行時の数字と合わせたいときは、`data.bin` や `mov.npy` に `neo2p.extract` をかけるのではなく、こちらを使ってください。これらのファイルでは、揺れ補正で画面の外から入ってきた画素にも値が入っています。実行時の抽出は、そういう画素を平均から除いています。ファイルから取り出すと `F` は同じですが、ニューロピルが画像の端に届く ROI では `Fneu`（したがって `spks` も）が変わります。
- `recording` と `out` は `plane.frames`、`neo2p.extract` と同じです。raw extraction の実行と、信号にフィルタをかけた実行は拒否します。
- `--extract --from` のある本体が必要です（`neo2p.has_extract_run()` で確認できます）。

### ROI の Correlation map

```python
plane = neo2p.load("out").planes[0]
m = plane.correlation_map(12)                          # neo2p --corr-map。この plane の ROI 12
m.maps[plane.index]                                    # Ly x Lx。各画素と ROI の波形との r
m.frames, m.names, m.source
```

- Post-process ウィンドウの `Correlation map` と同じ計算です。フレームは `plane.frames` と同じ読み方で記録から読み直します（最大 6000 枚、等間隔）。波形は各フレームでの ROI の重みつき平均で、実行時の `F` ではありません（neuropil は引きません）。各画素の値はその波形との Pearson の r で、画素のあるフレームが 10 枚に満たない所は NaN です。
- `maps` には、実行で処理した面だけでなく、記録の全部の面が記録の順に入ります。`maps[plane.index]` が ROI 自身の面です。
- 記録が実行時の場所になく、`recording=` も指定していないときは、実行の `data.bin` を読みます。plane 0 から続けて全部の面の `data.bin` が必要です（全部の面を `data_bin=True` で実行した結果）。そのときは理由つきの警告が出て、`source` が `"data.bin"` になります。この値は int16 に丸められていて、観測されなかった画素は 0 として数えるので、画面の端の近くで地図が少し変わります。
- `threads=1` なら毎回同じ地図になります。指定しないと本体がスレッド数を選び（空きメモリにもよります）、末尾の桁が変わることがあります。
- `--corr-map` のある本体が必要です（`neo2p.has_corr_map()` で確認できます）。

## 結果の読み込み

`stat` と `ops` は、neo2p が書いた `stat.json` / `ops.json` があればそこから読み、`np.load("stat.npy", allow_pickle=True)` と同じ形に直します（画素のリストは配列、値のない統計量は NaN）。`stat.json` には、`stat.npy` に入らない `soma_score`、`cnn_score`、`manual` も必要に応じて保存されます。`ops.json` から読んだ `ops` には、`ops.npy` が埋め込んでいる画像（`meanImg`、`meanImgE`、`max_proj`、`Vcorr`）は入りません。面の属性を使ってください。

suite2p が作ったフォルダには `stat.npy` / `ops.npy` しかありません。これらは Python の pickle で、読むときにコードが実行されることがあります。信用できるフォルダだけを開くか、`load(path, allow_pickle=False)` で読み込みを拒否してください。`.json` より 1 分以上新しい `.npy`（別のプログラムが書き換えたもの）も、`.npy` の方を読みます。

`load(path, mmap=True)` は配列を読み込まずにファイルを対応付けます。Windows では、対応付けたファイル（`plane.movie()` も同じ）は、対応付けが残っている間は上書きできません。同じフォルダにもう一度実行する前に `del` してください。

## Post-process: dF/F など

```python
post = neo2p.postprocess("out", signal="dff", scale="none")     # neo2p --post-run
post.traces                                  # 行 × フレーム、float32
post.rows["plane"], post.rows["roi"]         # 各行が何か
post.settings                                # 実際に使われた設定すべて
```

- `postprocess` は、実行済みの結果の `F` / `Fneu` / `spks` から、neo2p の Post-process ウィンドウと同じ表を作ります。選んだ信号に変換し、平滑化し、スケールをかけ、並べ替えたものです。計算は本体が行うので、数値はウィンドウと同じです。結果フォルダは読むだけです。
- 何も指定しないと、cell の dF/F を行ごとに z-score したものが返ります。dF/F そのままが欲しいときは `scale="none"` を付けてください。

| 設定 | 値 [既定] |
|---|---|
| `signal` | `"f"`、`"fneu"`、`"corrected"`（F − neucoeff·Fneu）、`"minus_baseline"`、`"dff"`、`"spikes"` [`dff`] |
| `baseline` | `"maximin"`（suite2p と同じ）、`"percentile"`、`"none"` [`maximin`]。`win_baseline_s`、`sig_baseline_frames`、`percentile`、`percentile_window_s` |
| `scale` | `"none"`、`"zscore"`、`"minmax"` [`zscore`] |
| `rois` | `"cells"`、`"not_cells"`、`"all"` [`cells`]。`plane_mean=True` で面ごとの平均 |
| `plane` | 面の番号 1 つ [すべての面] |
| `smoothing` | `"none"`、`"mean"`、`"savgol"`（幅は `smoothing_window_s`）[`none`]。`median_frames`、`smoothing_median_frames` |
| `sort` | `"default"`、`"corr"`、`"rastermap"`、`"kmeans"`、`"coupling"` [`default`]。`mix_planes`、`clusters` |
| `neucoeff`、`offset`、`dff_floor_noise` | neuropil 係数 [実行時の値]、光がないときに F に残る値 [0]、dF/F の分母のノイズ下限 [3] |

- `post.rows` は列ごとの dict（numpy 配列）です。列は `plane`、`plane_name`、`roi`（面の平均は −1）、`cell`、`n`、`cluster`、`dff_floor`、`type`、`coupling` です。`pandas.DataFrame(post.rows)` で表にできます。
- 欠損フレームは `post.traces` で NaN になります。フレーム数は、結果の中で最も短い面に合わせられます。
- `out=フォルダ` を付けると、`traces.npy`、`rows.csv`、`settings.json` を残します（`csv=True` で `traces.csv` も）。
- 表は 16384 行までです。それより多い ROI を選ぶと、行を黙って落とさずにエラーにします。面を 1 つずつ指定してください。

v0.9.6 以降の本体が必要です（`neo2p.has_post()` で確認できます）。

### Cluster map

```python
post = neo2p.postprocess("out")                        # ウィンドウに出る行: dF/F、z-score
c = neo2p.cluster_map(post.traces)                     # neo2p --cluster-map。post.cluster_map() でも同じ
c.labels, c.positions, c.clusters                      # 行ごとのラベルと位置
image = post.roi_image(c.labels, neo2p.load("out").planes[0])   # Ly x Lx。ROI のない所は NaN
```

- `cluster_map` は、任意の波形（行 × フレーム）の行を、Post-process ウィンドウの `Cluster map` と同じ方法で分けます。`method="kmeans"` はクラスタを大きい順に番号づけします（最大が 0）。`method="rastermap"` は多めのクラスタを作り、隣どうしが似るように 1 本の線に並べます。Rastermap の考え方に倣ったもので、Rastermap そのものではありません。同じ波形なら毎回同じ結果になります。
- `clusters=None` はウィンドウの初期値です（k-means が 6、rastermap が 30。行が少なければその数まで）。有限の値が 1 つもない行のラベルは -1 です。
- `postprocess(sort="kmeans")` や `sort="rastermap"` とは別物です。そちらは本体の別の関数で表の行を並べ替えるもので、クラスタが一致するとは限りません。
- `post.roi_image(values, plane)` は、行ごとの値をその行の ROI の位置に描きます。各行の面の番号と ROI 番号から ROI を引くので、並べ替えた表や cell だけの表でも正しい ROI に色が付きます。色づけと画像の保存は利用者側で行います（`matplotlib.pyplot.imshow(image)` など）。
- `--cluster-map` のある本体が必要です（`neo2p.has_cluster_map()` で確認できます）。

## 以前の結果: 検出の履歴

```python
for h in neo2p.history("out"):                # 新しい順
    print(h.created, h.mode, h.cells, h.settings["tau"])
earlier = neo2p.history("out")[1].load()      # 1 つ前の実行の結果
earlier.planes[0].F
```

- neo2p は、検出を行った実行が終わるたびに `OUTDIR/detection_history/` に 1 件残します。中身は結果ファイルのコピー（動画は含みません）と、そのときの設定です。`history` はその一覧を返し、`h.load()` は 1 件を `Result` として読みます。コピーも復元もせず、結果フォルダは変えません。
- 1 件には `created`（UTC）、`mode`（`"run"`、`"auto-optimize"`、`"before-restore"`）、`program`、`settings`、`build`、`planes`、`rois`、`cells`、`complete` があります。`complete` でないものは設定だけの記録で、読み込めません。
- `h.settings` は neo2p のウィンドウが設定を保存する形式で、`run()` の設定名とは違います。
- 同じフォルダに何度も実行すると、そのたびに 1 件増えて容量を使います。フォルダは手で消すか、ウィンドウから消せます。以前の結果に戻す操作はウィンドウ（Detection history）で行います。

## まだ無いもの

結果の書き換え（cell のラベル、ROI の削除）、履歴からの復元、Preset、`--export` / `--align` / `--roi`。

## テスト

```
python -m unittest discover -s python/tests            # NEO2P_EXE を設定すると、本体を使うテストも走ります
```

neoSoma CNN 1.0 Max のテストは入力と重みをその場で生成します。本体のテストには `NEO2P_EXE` を指定します。対応 GPU で本体のエンコーダーを試すには `NEO2P_TEST_OPENCL=1` を設定します。`NEO2P_ENABLE_OPENCL=OFF` のビルドで GPU 指定時のエラーと自動選択時の CPU への切り替えを試すには `NEO2P_TEST_NO_OPENCL=1` を指定します。`residual-cnn` の追加依存を導入すると PyTorch との照合テストも有効になります。対応する GPU で小さな CUDA テストも実行する場合は、テスト環境で `NEO2P_TEST_CUDA=1` を設定してください。

テストの 1 つは、`python/neo2p/settings.py` が知っているオプションと `src/commands.cpp` が解釈するオプションを比べます。本体にオプションを足して、こちらに足し忘れると失敗します。別のテストは、`python/docs/` のページとパッケージを突き合わせ（設定と公開名がすべて載っているか、例に出てくる名前が実在するか）、`python/examples/tutorial.py` を実行します。`docs/api.md` は `python tools/python_api_reference.py` で作ります。
