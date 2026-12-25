# neo2p GUI: ツールチップの詳しい説明

v0.9.7 でツールチップを短くしました。短くする前の全文をここに残します。項目名は画面の表示（英語）です。`…` は画面で値が入る場所です。[English](gui-tooltips.md)

## Signal Extraction

- **Quick config: Each channel as a plane**: オン: 全 channel をそれぞれ 1 つの plane として検出・抽出します (plane&lt;k>)。オフ: 最初の channel (とその delayed) だけ。<br>motion correction はどちらでも同じで、同じ path の channel を合わせて測ります。
- **Signal Extraction: a suite2p folder (note)**: suite2p が書いたままの状態で開いています。右で変えた内容 (細胞ラベル、ROI の削除・復元・追加、tau) は、このフォルダに suite2p の形式で書き戻すので、suite2p でそのまま開けます。suite2p が最初に書いたファイルは各 plane フォルダの suite2p_original に残し、ops.npy は書き換えません。ここでは検出は行いません: neo2p で検出するには元の記録を開いてください。
- **Signal Extraction: Recordings**: チェックした記録を時間方向につないで 1 つの記録として抽出する (suite2p がフォルダを読むときと同じ: 揺れ補正は全部のフレームを 1 つの<br>基準に、ROI は全部で 1 組、ops.json の filelist と frames_per_file に各記録とそのフレーム数)。大きさ・パス・チャンネルが同じで、<br>フレームレートの差が 1 % 以内のものだけつなげる。結果は
- **Signal Extraction: Read-only result**: 設定: 下の設定をクリックすると、新しい run にコピーしてそこで編集できます (Use these settings と同じ)<br>結果: ラベルの変更や ROI の追加・削除をしようとすると、この run を復元して編集するか確認します (Restore this result と同じ)
- **Quick config: Ellipse**: 細胞の中心から縁までドラッグすると円を描きます。クリックすると下の Diameter の円を置きます。<br>um で測った円です (X と Y で画素の大きさが違う記録では、画素の上では楕円)。
- **Quick config: Contour (Magic wand)**: 輪郭の面積と同じ面積の円の直径 (ROI の画像の Magic wand に出る値と同じ定義)。Diameter には輪郭の内側に入る最大の円の直径が入るので、それより小さくなります。
- **Signal Extraction: Planes by frame**: フレームが順にめぐる面の数 (ピエゾなどで 1 フレームごとに焦点を替えた記録: フレーム t x 面数 + k が面 k)。1 = 分けない。<br>チェックした記録の全部に同じ数を入れ、各記録の _cached に残す (メインのウィンドウの Planes by frame と同じ設定)。<br>変えると出力のフォルダも変わる (分け方ごとに別の結果: 記録 1 本なら neo2p..._planes_by_frame_&lt;n>、つないだ記録なら末尾の 8 桁)
- **Signal Extraction: Planes by frame, Preview**: いまの分け方で、各面の平均像 (記録全体から 100 フレーム、揺れ補正なし) を右に並べる。面ごとに違う像なら分け方が合っている
- **Signal Extraction: preset RCaMP3**: RCaMP3 の記録向けの設定 (suite2p 0.14.6 で調整): x は正方形の画素に (512 x 512 の記録で 1/2、1.39 µm)、tau 1.5、spatial_scale 1、<br>threshold_scaling 0.5、denoise、high_pass 50、margins は揺れ補正から、diameter 10 (1.39 µm の画素での数。画素の大きさが分かる記録では、同じ µm になる px に直す)。開いたときはこれ
- **Signal Extraction: preset jGCaMP7f**: jGCaMP7f の記録 (主に Nikon の ND2) 用: suite2p の既定 (denoise なし、margins は揺れ補正から、threshold_scaling 1、spatial_scale 推定、high_pass 100) に、<br>tau 0.7 (suite2p が速い GCaMP に使う値)、diameter は RCaMP3 と同じ大きさ (13.9 µm を、画素の大きさが分かる記録ではその px に)。<br>x は正方形に一番近い数 (正方形の画素ならそのまま)。分類器は suite2p のもの (exe の隣か ~/.neo2p の neo2p_classifier.json) にする
- **Signal Extraction: x bin**: x の隣り合う画素を平均する (いま … x … µm → … x … µm)。Square: 記録の画素の大きさから、正方形に一番近くなる数にする<br>(画素の大きさが分かる記録だけ)。1/1、1/2、1/4: 手で決める (ほかのソフトでラインを間引いた記録など)。<br>変えると、diameter の x と左右の margins を同じ µm になる px に直し、spatial_scale も数え直す (0 = 推定 はそのまま)
- **Signal Extraction: tau, Estimate**: 右で開いている結果の細胞から: dF/F (20 パーセンタイルに対して) の 6 SD を超える孤立した山の減衰の時間。<br>約 0.3 秒の移動平均をかけた波形で、山の 60 % から 60 % / e まで下がる時間を測る (雑音で短く出るのを避ける)。<br>振幅別に出し、6-20 SD の中央値を推定にする (大きい山は burst を含み長め)
- **Signal Extraction: Registration mode**: Auto: メインのウィンドウの揺れ補正 (_cached\\&lt;名前>_motion.json) があれば使い、なければ測る。走査補正かフィルタがあるときは、<br>同じ設定・走査補正値で測った結果かキャッシュがあれば使い、なければ測る。Viewer cache: 計測設定が違っても同じ走査座標の保存済み補正だけを使い、再計測しない。Measure: 測り直す (time-multiplex は直進と<br>delayed を別々に。_cached に残すので view でも見られる)。File: 選択 plane の適合表を優先、必要 lane に測定済み shift が最低1つ必要（他は補間）。参照が無ければ他の適合表、記録キャッシュ、記録確認済みの直下互換表の順。不適合や異なる表なら Measure または適合ファイルの明示指定。None: 補正しない
- **Signal Extraction: Registration interpolation**: 保存値 / bilinear: 結果の ops に記録した実効補間を再現（旧結果は bilinear）、表を直接指定した時は表の補間を使用。結果の補間が競合する場合は明示選択または Measure。変更は run に記録します。
- **Signal Extraction: Registration, real scale**: real scale: ブロックを実際の長さでほぼ正方形にする (画素の大きいほうの軸の辺を、画素の比だけ短くする。view の Processing の「Square」と同じ)。<br>行を間引いた記録では、そのままだとブロックが縦に長くなる。x のビニングの前の画素で決める。この記録: … x … px。<br>block_size と同じく測るときだけ効く: Auto で揺れのファイルがあるときはそのファイルのブロックのまま (Measure で測り直す)
- **Signal Extraction: Define area, Draw area...**: ROI を探す領域を (揺れ補正後の) 画像の上に描く: 多角形か矩形、いくつ描いてもその合わせた範囲。検出ははじめからそこだけを読む<br>(Suite2p: 領域の外には候補も ROI の画素もできない。LCCD、neoSoma、neoSoma CNN 1.0 Light: 中心が外にある細胞を作らない)。<br>下の margins (Detection) と揺れ補正の縁の内側で。領域なし: 画像全体。Run の設定として残り、プリセットには入らない
- **Signal Extraction: Detection, detector**: neoSoma は形状と局所活動を使い、専用の分類器で判定します。neoSoma CNN 1.0 Light は中心と輪郭を推定して上位の候補を選びます。追加分類器は初期設定でオフです。Cellpose-SAM は記録の画像 1 枚から細胞を形で切り出します。neoSoma CNN 1.0 Max または Suite2p との併用では、その検出器の ROI に、同じ細胞でないマスクを追加します。
- **Signal Extraction: Hybrid retired (note)**: Hybrid（LCCD と Suite2p の併用）は廃止しました。この以前の設定はそのまま実行できますが、新しく選ぶことはできません。新しい解析では Suite2p か LCCD の単独、または Suite2p × Cellpose-SAM を選んでください。
- **Signal Extraction: neoSoma CNN 1.0 Light (note)**: neoSoma CNN 1.0 Light は学習時のスケールを基準に検出します。設定径は ROI 統計にのみ使います (Match CNN input to diameter がオンのときを除く)。自動設定では約 1 秒ごとにまとめます。検出には 2 ビン以上が必要です。
- **Signal Extraction: cell size, Estimate**: 選んだ plane それぞれの平均像 (Run した後はその出力、前は 200 フレームを読む) の明るい塊の大きさ (ガウスの差、1-12 µm) の中央値から<br>(いちばん小さい大きさに張り付いた plane は雑音として除く)、<br>diameter (y と x の画素それぞれ)、spatial_scale (6 / 12 / 24 / 48 px のうち diameter に近いもの)、min_size (直径の半分) を出す。<br>Use で入れる。Run した後は、見つかった細胞の大きさも出す
- **Signal Extraction: cell size, Use**: diameter … x … px、spatial_scale …、spatial_hp_detect … px (直径の 2 倍)、min_size … µm、<br>lccd_radius 0 (直径の半分) を入れる (いまの画素 … x … µm で)。<br>spatial_scale は検出のしきい値も決める (大きいほど厳しい)
- **Signal Extraction: spatial_scale**: spatial_scale: 1-4 で 6 / 12 / 24 / 48 px。検出のしきい値も決める (threshold_scaling x 5 x spatial_scale)。<br>0 はデータから推定 (いちばん強い 50 個の塊がいちばん強く出る大きさの多数決。run.txt に票)。<br>記録ごとに推定が割れるときは決めて入れる
- **Signal Extraction: min_size**: min_size: 細胞体の大きさ (面積からの直径) がこれより小さい ROI を、Run の後に Not a cell にする (消さない。0 で何もしない)。<br>分類器の判定は iscell_classifier.npy に残る
- **Signal Extraction: high_pass**: high_pass: 時間方向の高域通過 (この数のビンごとの平均を引く。10 未満では suite2p と同じく、この数のビンを σ とするガウスで平滑化したものを引く: 1-photon の記録向け)
- **Signal Extraction: connected**: connected: ROI を、λ が最大の画素とつながった部分だけにする (4 近傍、suite2p の get_connected)。<br>suite2p は sparse_mode を切ったときだけ使い、既定の sparse_mode では効いていない。ここでは検出の後に使う
- **Signal Extraction: denoise**: Suite2p の検出前にビン動画を 64 px ごとに PCA で平滑化します。Hybrid では Suite2p 側だけに適用します。<br>LCCD と NeoSoma では適用されません（NeoSoma は独自の検出用フィルタを使います）。縦縞のような構造的なノイズを減らせることがあります。
- **Signal Extraction: Make classifier from this run**: この出力の全部の plane の ROI と、いまのラベル (Cell / Not a cell、手で直した後のもの) に分類器を当てはめる (skew、compact、npix_norm、snr から。suite2p が自分の分類器を作るのと同じ計算)。<br>出力のフォルダに neo2p_classifier.json として書き、上の欄に入れる。ROI が 200 個以上、どちらのラベルも 10 個以上要る。<br>既定にするには、exe の隣か ~/.neo2p にコピーする
- **Signal Extraction: save_path**: save_path: plane&lt;k> ごとに F.npy、Fneu.npy、spks.npy、iscell.npy、stat.npy (suite2p と同じ形)、stat.json、meanImg / maxImg.npy、ops.json<br>(data.bin (suite2p) を選ぶと、揺れ補正したフレームの data.bin も)
- **Signal Extraction: data.bin (suite2p)**: plane&lt;k>\\data.bin: 揺れ補正したフレームを int16 で (AD のゼロを引いた値、x のビンの後)。suite2p の registered binary<br>(ops の reg_file) なので、suite2p の GUI で動画を見たり、描いた ROI の時系列を出したりできる。1 フレーム Ly x Lx x 2 バイト
- **Signal Extraction: Auto-optimize and re-run (beta)**: 選択 ROI または細胞から tau とサイズを推定し、1 面のビン動画で選択中の検出器を最適化します。<br>Hybrid は両方の検出器を最適化します。採用設定で選択した全平面を実行します。<br>NeoSoma は指定した細胞体外径を維持し、Z 閾値を最適化します。
- **Signal Extraction: Auto-optimize trials**: Auto-optimize: 検出器ごとの試行の数の上限 (今の設定から。0: すべて、NeoSoma は最大 7 回、その他は 12-15 回)。<br>1 回の試行は、その面のビン (中ほどの最大 1000 個) での検出 1 回。
- **Signal Extraction: scan values, Actual (last result)**: 表示中の前回 plane 結果に実際に適用した走査値です。その ops.json から表示するため、現在選択している記録の予定値とは別の場合があります。
- **Signal Extraction: scan values, WARNING actual values differ**: この Run の実行前に表示した予定値と、実際に記録された値が一部異なります。以下の値を比較してください。この結果では実際の値が正です。
- **Signal Extraction: scan values, DIFFERS from displayed plan**: この記録の保存済み判定・走査形状・出どころ・補正値などが実行前の予定値と異なります。「保存された実行前の値」を開いて比較できます。実際の値が適用値です。
- **Signal Extraction: scan values, Matches pre-run plan**: この記録の判定・走査形状・出どころ・補正値などが実行前の予定値と一致しています。表示した値との一致の確認であり、物理的な精度を独立に検証した意味ではありません。
- **Signal Extraction: result read with other slices (note)**: この結果は、記録を別のスライス数・フレーム数として読んだときのもので、平面・画像・時系列に別のスライスが混ざっています。今の読み方は … plane × … フレームです。Run をやり直してください (この結果を残すなら別の出力フォルダに)。
- **Signal Extraction: Multi-D feature view**: Multi-D feature view (別の小さいウィンドウ): ROI を 1 点ずつ、特徴量の主成分 2 つ、UMAP、LDA、または選んだ特徴量 2 つで描く。<br>図の上で範囲や多角形を描いて、その ROI を選んだりラベルを付けたりできる。もう一度押すと閉じる
- **Signal Extraction: Extract N added ROIs**: 記録を plane ごとに 1 回だけ読み、追加した ROI 全部の時系列を抽出し、spks と Prob を計算して保存します。<br>画像では緑の輪郭、table では「no traces」と出ている ROI はまだ保存されていません。
- **Signal Extraction: All planes**: All planes: 結果の全部の plane を並べて表示する。ROI の table と Multi-D feature view は全部の plane のもので、選択も plane をまたぐ。<br>Cell / Not a cell / Junk、Type、Apply はどの plane の ROI にも効き、それぞれの plane のフォルダに保存する。ROI の追加、選択した ROI からの<br>推定、左の設定は枠の付いた plane を使う (タイルをクリックすると枠が移る)。拡大と移動は全部のタイルで連動する。
- **Signal Extraction: background Movie**: この結果の揺れ補正済み・フィルタなしのフレームを ROI と重ねて再生する (相関マップと同じ読み方)。<br>最初に記録を開く。表示範囲は平均像と最大像から決めて固定する (横の LUT で調整)。<br>上下いずれかのトレースをクリックすると、その時刻に移動します。再生中は同じ速度で再生を続け、一時停止中は停止したままです。
- **Signal Extraction: background LUT**: 背景の LUT: 黒にするパーセンタイルと白にするパーセンタイル [%]。この像の画素の分布から (像ごとに覚える)。<br>白が多い (サチる) ときは右を上げる。ダブルクリックで数値を入力
- **Signal Extraction: Magic wand**: Cell Magic Wand モード: 像の上で細胞の中をクリックして輪郭候補を表示し、ホイールで直径範囲を調整、<br>Enter または Confirm で手動 ROI として追加 (Esc または右クリックで取り消し)。
- **Signal Extraction: Magic wand diameter**: Magic wand の最小・最大直径 [µm]（既定: 設定 diameter の 0.5〜2 倍）。<br>候補の表示中はホイールで最大直径、Shift+ホイールで最小直径を調整できます。
- **Signal Extraction: Rect**: 像の上で四角をドラッグ: 中心が中にある ROI を選ぶ (Ctrl を押していれば今の選択に足す)。<br>クリックは 1 つの ROI を選ぶ。中ボタンのドラッグ: 移動
- **Signal Extraction: Polygon**: 像の上で多角形で ROI を選ぶ: 角をクリックで置き、最初の角のクリック、ダブルクリック、右クリック、Enter で閉じる<br>(Ctrl を押していれば今の選択に足す)。中心が中にある ROI を選ぶ。Esc: やめる
- **Signal Extraction: Junk (X)**: 選択した ROI を全部消す (検出した ROI も、手で足した ROI も。X / Delete でも)。全部のファイルから除き、最初に消したときに<br>Run の結果を plane のフォルダの detected\\ に残す。細胞でないことにするだけなら Not a cell (B)
- **Signal Extraction: Apply (neoSoma CNN 1.0 Light score)**: この面で neoSoma CNN 1.0 Light の判定値がある ROI の Cell 判定を一括保存し、手で変更した判定も上書きします。手描き ROI と Prob は保持します。初期閾値は … です。スコアは相対値です。
- **Signal Extraction: Apply (neoSoma score)**: この面でスコアのある ROI の Cell 判定を一括更新し、手で変更した判定も上書きします。Prob 列は保持します。組み込み neoSoma の閾値は … です。スコアは相対値です。
- **Signal Extraction: Show advanced features**: 表の列を増やす: MaxF (F の 99 パーセンタイル)、NeuCorr (F と Fneu の相関)、Asym (F - c Fneu の (p99 - p50) / (p50 - p1))、<br>ImgCorr (ROI の重みとまわりの像の相関)、Overlap (ほかの ROI にも入っている画素の割合)。<br>PeakZ (F - c Fneu の 99 パーセンタイルから中央値を引き、速い雑音で割ったもの) と F/Fneu (F の中央値 / Fneu の中央値) はいつも出る。<br>SpksZ と MaxFExZ は雑音で正規化。VcorrRing と MaxPRing は ROI とその周囲を比較する。
- **Signal Extraction: trace Signal**: 表示専用: 補正蛍光、蛍光 F、ニューロピル、保存済み spks、または F と c Fneu の比較。2つの ROI trace に共通。抽出ファイルは変更しない
- **Signal Extraction: trace Baseline**: None: そのまま。Subtract: X − F0。ΔF/F: (X − F0) / F0 (F0 が非正なら空白)。maximin は抽出時の窓幅と Gaussian σ、percentile は横で決める窓 (0: トレース全体) での移動パーセンタイル (post-process の窓と同じ)。どれも結合記録の各メンバー内で計算する。spks には適用しない
- **Signal Extraction: trace smoothing width**: 移動平均・移動中央値は中心付きの窓幅 (奇数フレーム)、Gaussian は σ。最大 1000 フレーム。端では有効サンプルだけを使い、欠測位置は空白のまま
- **Signal Extraction: trace baseline label**: 選択した信号の maximin ベースライン (抽出時の窓幅と σ)。F と c Fneu の比較ではそれぞれの曲線に適用。fs 不明時は窓幅をフレームとして扱う
- **Multi-D feature view: PCA**: 選んだ特徴量の第 1、第 2 主成分。既定はコア 11 指標。ロバストな z スコアをクリップしてから各指標の標準偏差を 1 にそろえる。
- **Multi-D feature view: UMAP neighbours**: num_neighbors (既定 30)。少ない (5-15): 細かい塊に分かれ、全体の形は失われる。多い (50-200): 全体の形が出て、細かい塊はまとまる。ダブルクリックで数字を打てる
- **Multi-D feature view: UMAP**: 同じ特徴量 (同じ変換) の UMAP (2 次元、umappp)。近傍の数と min_dist は横で決める。plane の ROI について別スレッドで計算し (数千個で数秒)、plane のフォルダに残す (All planes: 全部の plane の ROI をまとめて計算し、残さない)。<br>軸そのものに意味はない: 近い点は特徴量の似た ROI
- **Multi-D feature view: LDA**: いまのラベル (Cell / Not a cell) での線形判別分析: x は 2 つをいちばんよく分ける向き (LD1、細胞が右)、<br>y は LD1 で説明できない残りの第 1 主成分 (2 クラスでは判別の軸は 1 本なので、y は判別の軸ではない)。ラベルを変えると図も変わる。<br>特徴量でいまのラベルがどれだけ分けられるかを見る図: 反対側にいる ROI が見直す候補
- **Multi-D feature view: LDA Function x structure**: 選んだ function の特徴量 (x) と structure の特徴量 (y) から別々に判別軸を求める。<br>細胞は右と上。右にあって下にある ROI は、時系列では細胞らしく、形では細胞らしくないもの (逆も同じ)
- **Signal Extraction: margins**: 検出で除く縁。Auto: その Run の揺れ補正から suite2p 1.1.0 (compute_crop) と同じ決め方で計算します。x と y それぞれの最大の移動量を切り上げ、両側に同じ幅。<br>はっきり合わなかったフレーム、外れ値、探索範囲の端のフレームは数えません。揺れ補正なしなら 0。フレームは除きません。<br>Manual: 上、下、左、右 (Run の画素。x を平均するならその後)。揺れ補正の最大の移動量のほうが大きい側はそちらを使います
- **Signal Extraction: Convert by the file's pixel size**: diameter は画像の細胞に合わせて入力してください。画素サイズが分かるときは、メインのウィンドウの µm/px に入力すると、この記録ではその値で換算します。<br>このボタンは、ウィンドウを閉じるまでファイルの値をそのまま使います
- **Signal Extraction: Use neoSoma CNN 1.0 Light classifier**: 候補を約 1.5 倍まで広げ、抽出後に neoSoma CNN 1.0 Light の得点、形状、蛍光波形で判定します。基準径で Prob が … 以上なら Cell、別の直径から追加した候補は Not cells から始めます。
- **Signal Extraction: Search +/-15% soma diameter**: 基準径と、その前後 15% の大きさで検出します。追加分は Not cells から始まり、ROI 一覧の Scale 列で基準径との差を確認できます。neoSoma CNN 1.0 Light の基準は学習時のスケールです。
- **Signal Extraction: Match CNN input to diameter (coarse imaging)**: 既定はオフです。オンにすると neoSoma CNN 1.0 Light と Max は、この直径が検出器の基準径 12 px (製品の既定値) になるようビン済みの動画を拡大・縮小して検出します (細胞が 12 px よりずっと小さい粗い撮影や、ずっと大きい撮影向け)。倍率は 12 / sqrt(y x)、0.5-3 倍に制限し、1 との差が 5% 未満なら変えません。ROI は元の画素に戻します。細胞が約 12 px ならオフのままにしてください。直径が不正確だと精度が下がることがあります。
- **Signal Extraction: Match CNN input to diameter (coarse imaging)**: Auto は対応する GPU を使い、利用できない場合は CPU で再実行します。GPU 指定には OpenCL 対応ドライバーが必要です。CNN の推論に使ったデバイスを実行ログに記録します。
- **Signal Extraction: Cellpose-SAM input**: Cellpose-SAM に渡す画像です。揺れ補正後のビン済み動画から作ります: 平均 (Mean)、強調した平均 (Enhanced、Suite2p の meanImgE と同じ処理)、最大値投影 (Max projection)。ここでの Max は画像の種類 (最大値投影) で、検出器の neoSoma CNN 1.0 Max とは別のものです。
- **Signal Extraction: Cellpose-SAM (note)**: Cellpose-SAM は neo2p の中で CPU で動きます (Python は不要)。設定は公式の既定値で、画像は拡大・縮小しません。上の diameter は ROI の統計にだけ使います。Cellpose-SAM のマスクは、活動による分類器の判定に関わらず Cell のままです。
- **Signal Extraction: Cellpose-SAM joining (note)**: 統合の規則: 先の検出器の ROI はすべて残します。Cellpose-SAM のマスクは、先の ROI と小さい方のマスクの半分以上を共有する場合 (同じ細胞) と、画素の 4 分の 3 より多くが先の ROI の中にある場合を除いて追加します。検出器どうしの得点は比べません。どの検出器が見つけたかは、選んだ ROI の行に出ます。
- **Signal Extraction: neoSoma CNN 1.0 Max, Model**: 既定は Max 1.0 です。Max 1.0N は同じネットワークで、ノイズを加えた画像でも学習した重みです（ノイズの多い記録向け）。Max 1.1ribo-beta は試験的なモデルです。別のネットワークで、細胞体に局在するセンサー（Ribo）の記録も学習に使い、検出の入力の倍率を自分で決めます。どちらも同梱の重み（40記録で学習）には独立した評価がありません（ドキュメント「neoSoma CNN 1.0 Max」を参照）。
- **Signal Extraction: Max 1.1ribo-beta (note)**: 試験的なモデルです。Max 1.1ribo-beta は 8 方向で推論します。検出範囲は 96 x 96 画素以上、約 1 秒のビンが 32 個以上必要です。はじめに複数の倍率を試すので、Max 1.0 より時間がかかります。OpenCL 使用時はネットワークを GPU で処理し、要約画像の計算とマスクの作成は CPU で行います。
- **Signal Extraction: Use neoSoma classifier (beta)**: Neurofinder の正解ラベルと PMT 模擬ノイズで学習した分類器です。形状、局所コントラスト、時間変化から Cell の初期判定とスコアを付けます。すべての ROI を後で見直せます。

## Post-process

- **Post-process: Sort**: 行の並べ方。Default: 平面、ROI 番号の順。<br>Coupling: population coupling の高い順。各 ROI と、ほかの全部の ROI (選んだ平面の全部、自分は除く) の平均の時系列との相関。Signal で選んだ信号 (dF/F、Spikes など) で計算する。<br>Corr: その平面の集団応答 (選んだ ROI の平均の時系列) との相関が高い順 (平面を混ぜても、相関は各 ROI の平面の集団応答と)。<br>Rastermap: 似た時系列が隣り合うように (rastermap の考え方を自前で: 主成分を k-means で最大 100 群に分け、似た群が隣になるように<br>群を並べ、群の中は前後の群への近さで。rastermap パッケージそのものではない)。<br>K-means: 同じ群分けで、大きい群から、群の中は群の中心に近い順
- **Post-process: Signal**: F - F0 は F - c·Fneu (神経網の補正の後) からその baseline を引いたもの。dF/F はそれを、F そのものの baseline で割ったもの<br>(F - c·Fneu の baseline は暗い細胞で 0 に近づき、割ると飛び値になるため)。分母はその ROI の雑音の Floor 倍 (F の隣り合うフレームの差から) より小さくしない。<br>Spikes は抽出の spks (OASIS)
- **Post-process: Offset**: 光がないときに F と Fneu に残っている値 (AD のオフセット)。最初に両方から引く。<br>neo2p の抽出結果は引いてあるので 0。System の記録から作った結果などでは約 8000 (0 V の AD 値) を入れる。<br>dF/F は (F − c·Fneu − その F0) を、F そのものの baseline (オフセットを引いたもの) で割る。オフセットが残っていると dF/F が小さく出る。<br>負の値を入れると、その分だけ F と Fneu を持ち上げる
- **Post-process: Floor**: dF/F の分母 (F の baseline) の下限: その ROI の雑音 (F の隣り合うフレームの差から出した SD) のこの倍数より小さくしない。既定 3、0 でなし。<br>光のほとんどない ROI では F の baseline も 0 付近になり、そのまま割ると飛び値になる。下限に当たった ROI は rows.csv の dff_floor に 1<br>(いま表示している … 個のうち … 個)
- **Post-process: Median [frames]**: 飛び値の補正: 信号 (F、Fneu、F - c·Fneu) の各点を、前後あわせてこの数のフレームの中央値に置き換える (baseline と平滑化の前)。<br>0 か 1 でなし。偶数は 1 つ増やして奇数にする (いまは … フレーム)。1 フレームだけの飛びには 3、2 フレーム続くものには 5。端に近い点は、その端の同じ数のフレームで取る。Spikes には使わない
- **Post-process: Median first [frames]**: 下の平滑化の直前 (baseline の後) にかける中央値: 各点を前後あわせてこの数のフレームの中央値に置き換える。<br>0 か 1 でなし。偶数は 1 つ増やして奇数にする (いまは … フレーム)。Spikes には使わない (上の Median [frames] は baseline の前にかけるもの)
- **Post-process: smoothing method**: 平滑化のやり方。Savitzky-Golay は窓の中を多項式で最小二乗にあてはめた値 (山の高さと形を保ちやすい)。<br>端は最初 / 最後の窓にあてはめた多項式 (scipy の savgol_filter の mode interp と同じ)
- **Post-process: Population coupling map**: 別の小さいウィンドウに、表示している ROI を population coupling (ほかの全部の ROI の平均の時系列との相関。Signal で選んだ信号で) の色で塗って、その平面の平均像に重ねる
- **Post-process: Cluster map**: 別の小さいウィンドウに、表示している ROI を時系列 (Signal で選んだ信号を ROI ごとに z-score) で k-means か Rastermap 風の並びに分け、<br>クラスタの色で平均像か最大像に重ねて描く
- **Post-process: Correlation map**: 各画素とこの ROI の時系列の相関 (ピアソンの r) を、全部の plane の視野全体について出す。記録のフレームをもう一度読む (結果を作ったときと同じ揺れ補正で。<br>6000 フレームまでは全部、それより多ければ等間隔に間引く)。ROI の時系列は、そのフレームでの ROI の画素の平均 (結果と同じ重み)。<br>赤: ROI と一緒に動く画素、青: 逆に動く画素、白: どちらでもない。ROI 自身の画素は赤いかたまりになり、一緒に活動するほかの細胞や突起は、同じ plane やほかの plane の別の場所に出る
- **Cluster map: k-means**: 行の主成分 (最大 32。各行を最大 1000 の時間ビンで z-score) に k-means。k-means++ で始め、5 回のうち一番よいもの。<br>同じ行なら同じクラスタになる。クラスタの番号は大きい順 (0 が最大)
- **Cluster map: Rastermap-style**: 多めの k-means クラスタを、隣どうしが似るように 1 本の線に並べる (重心のコサイン類似度。貪欲に繋いでから 2-opt)。<br>線上の位置の色 (turbo) で塗る。Rastermap (Stringer et al.) の考え方に倣ったもので、Rastermap そのものではない
- **Correlation map: ROI mask**: ROI マスク。Whole map: 全部の画素に色を付ける。Inside cells / all ROIs: その plane の細胞 (または全部の ROI) の画素にだけマップを出す。その外ではマップを完全に透明にして、<br>平均像だけを見せる (その plane の平均像がなければ黒)
- **Correlation map: outlines**: マップに輪郭を描く ROI。Seed ROI: このマップのもとの ROI を、マゼンタの輪郭とそれを囲む輪で (ROI のある plane で。ほかの plane を 1 つだけ出したときは、その位置に輪だけ。All planes では ROI のある plane の tile だけ)。<br>Cells / all ROIs: その plane の ROI を細い線で (RdBu では黒、turbo では白)

## Scan correction values

- **Scan values: fill**: 正の fill は共振走査の半周期のうち画像を取得する時間の割合です。正弦走査での列ごとの画素滞在時間を決めます。0 は等速（一定滞在時間）モデルで、取得画素がないという意味ではありません。角括弧は画像から推定できた場合のおおよその不確かさの区間です。
- **Scan values: summary**: 記録数と補正する lane の数、最初の補正 lane の Δ と τ（中央画素の滞在時間単位）です。詳細には全記録の画像判定、走査形状、lane ごとの値があります。
- **Scan values: Image phase**: 画像から判定した奇数行・偶数行の水平方向の位相ずれです。ありは再現性のあるずれを検出、なしは有意なずれを検出せず、不明は画像だけでは判定できない状態です。なし・不明でも片方向走査とは断定できません。
- **Scan values: Source**: 選択した走査形状・補正の出どころです。記録メタデータ、画像からの自動判定、_cached に保存した記録ごとの選択、ユーザー指定・校正、またはオフです。
- **Scan values: Geometry**: 補正に用いる走査形状です。往復は x が増える走査線と減る走査線が交互に並ぶモデルです。往復の仮定なしはこの補正モデルを使わないという意味で、装置が片方向であると断定するものではありません。
- **Scan values: Forward**: 偶数番目の物理走査フレームで x が増える方向（往路）に走査した行です。行番号は 0 始まりです。1 フレームの物理走査線数が奇数なら次の物理フレームでは偶奇が反転します。
- **Scan values: Interpolation kernel**: 走査位相補正の補間方法です。Short は位相のみ補正する局所 6 タップ Lanczos-3、Long は長い有界 FIR を使います。独立に同定できた応答の尾 τ > 0 も補正する場合は Short 指定でも一般の FIR を使います。
- **Scan values: P/C Δ τ**: P/C は 1 始まりの path と AD lane です。Δ は走査方向の符号付き時間ずれ、τ は PMT・増幅器などの一次応答の尾の時定数です。単位はともに中央画素の滞在時間です。実効位相 Δ+τ だけ同定できる場合、Δ 欄にその値、τ=0 と表示し位相だけを補正します。物理的な尾がゼロとは断定できません。
- **Scan values: Δ interval**: 方向別位相の推定からブロック単位で求めた近似 95% 不確かさの区間です。位相のみの場合は実効位相、分離時は joint Δ の区間で、単位は中央画素の滞在時間です。装置の計測による校正済みの信頼区間ではありません。

## Viewer: controls

- **Main window: Open...**: 記録 (Config_*.txt、.dat、TIFF、ND2、DCIMG) を選ぶ。フォルダやファイルをウィンドウにドロップしても開ける。<br>記録の入ったフォルダの親なら、その中の記録を新しい順に並べる
- **Main window: 3D, Show**: Z の段を 3D のボリュームに組み立てて、好きな向きから見る (下に設定が出る)。時刻は今の t、パスは下で選ぶ。<br>タイリングはつないだ像の段ごと。Z の段の間隔は x、y の画素よりずっと粗いので、段の間を補間する。<br>逆畳み込み (Richardson-Lucy) で、PSF (点像) の広がりを戻すこともできる
- **Main window: projection Max frames**: 時間方向の投影に使うフレームの数の上限 (この記録は … フレーム)。0 = 全部。少ないときは記録全体から等間隔に取る<br>(Max の median はその並びで)。画面の投影だけで、TIFF の書き出しの投影は全フレーム。_cached には枚数別に残す (..._n&lt;枚数>.f32)
- **Main window: Signal extraction**: suite2p (1.1) と同じ検出・時系列・スパイク推定・分類を別のウインドウで: run-suite2p の設定と実行、<br>見つかった ROI の手での選別 (細胞 / 細胞でない) と、Alt + 左クリックでの ROI の追加。結果は既定で記録のフォルダの neo2p に
- **Main window: Post-process**: この記録の Signal Extraction で選択中の run を開きます。Post-process 左上で run を切り替えられます。<br>抽出結果の時系列を、全平面 (または 1 平面) の ROI を縦に並べて一望する別のウインドウで: baseline (maximin / パーセンタイル)、<br>dF/F、移動平均、Z-score、平面ごとの平均。PNG / NPY / CSV に書き出す (抽出結果は書き換えない)
- **Main window: Export**: TIFF に書き出すものは、この欄のチェックだけで決まる。<br>表示の設定 (Display の表示レンジ・Subtract min・補間・色・揺れ補正済み、Paths、t / Z の投影、Processing の Median / Gaussian) は効かない
- **Main window: Export, square pixels**: 画素を正方形にして書く: … を補間して … x … → … x … 画素 (… x … µm/画素)。…<br>増やす向きは線形、減らす向きは覆う画素の平均。TIFF と Movie の 16-bit に (AVI と RGB は x なら幅で、ほかは高さで正方形に)
- **Main window: Export, Subtract offset**: AD の 0 V (…) を引いた値を int16 で書く (0 V = 0、負の値も残る)。<br>外すと AD の値そのまま (uint16、0 未満は 0)。ImageJ は符号付き 16 bit を 32768 足して開く (表示の値は元のまま)。<br>この TIFF は neo2p-view では開けない
- **Main window: Export, Subtract pixel min**: 画素ごとに、記録全体 (全部の t と Z) で一番暗い値を引いて書く: F − Fmin、uint16 (0 未満は 0)。<br>Display の Subtract min > Per pixel と同じ最小値 (_cached\\&lt;名前>_pxmin.u16。1 回だけ測る)。0 V の値も含むので、<br>Subtract offset はいっしょにかからない。フレーム (揺れ補正の前に。測った場所のまま) と Mean / Max (補正後のフレームの投影から) に。<br>3D フィルタのときはフィルタ後のフレームから。Std にはかけない。揺れ補正があると、投影とフィルタ後のフレームでは補正前の場所の最小値を引く<br>(揺れが小さければ差も小さい)。ファイル名は _minsub で終わる
- **Main window: Export, Movie**: 上で選んだパスを並べた動画 (全部の t。Z スタックは全部の段)。揺れ補正と基準に合わせるは上のチェックのまま。<br>AVI と TIFF RGB は Display の色・レンジ・ch (Merge / Split)・Subtract min・補間で描く (画素は正方形に)。<br>TIFF 16-bit は生の値 (ImageJ のチャンネル = AD のチャンネル、µm の目盛り付き)
- **Main window: Missing blocks**: 記録中にフレームが届かず、取得ソフトがゼロで埋めたブロック (&lt;name>_frames.csv の filled)。<br>投影、ROI のトレース (NaN)、揺れ補正からは外す。表示と書き出しではゼロのまま (書き出すと &lt;ファイル名>_missing.csv に一覧)
- **Main window: Planes by frame**: フレームごとに焦点を切り替えて撮った時系列 (ND2 の時間ループなど) を面に分ける。<br>n = 2 なら偶数フレーム (0, 2, ...) と奇数フレーム (1, 3, ...) が 2 つの面になる。t は n フレームで 1 つ進む。<br>選ぶと記録を開き直す。選んだ数は _cached に残り、次に開いたときと信号抽出にも使われる。1 で元に戻す
- **Main window: Ratio**: もう 1 枚、パスどうしを画素ごとに割った像を出す ((分子 − オフセット) / (分母 − オフセット)。どちらも先に 0 V の値を引く)。<br>ratio の像に置いた ROI は、ROI の画素ごとの比の平均を時系列にする (分母がオフセット以下の画素は除く。baseline・ΔF/F はかかる。<br>Subtract neuropil は蛍光の値から引くもので比にはかけない)
- **Main window: Ratio, same path**: 同じパスどうしは時間の変化を出す: R = F / F0、ΔR/R0 = F / F0 − 1 (dF/F0)。<br>F0 は画素ごとの時間平均の F (「F0 from」以降の Max frames 枚、表示しているとおりの像で)。どちらも 0 V の値と Offset を引いてから。<br>この像に置いた ROI は F (同じく引いた値) を時系列にする。変化はグラフの ΔF/F で
- **Main window: Ratio, camera offset**: Offset をファイルにあるカメラのオフセットにする: … カウント… = 表示の値で … (HCImage の eOffset1。電子数 = (カウント − オフセット) × eCoeff1)。比の範囲も Auto と同じに決め直す
- **Main window: Ratio, ΔR/R0**: 画素ごとに、その画素の時間平均の比に対する比: R / R0 − 1。R0 = その画素の R(t) の時間平均 (「R0 from」以降の、Max frames 枚を均等に。<br>揺れ補正を表示しているときは補正した像で。選んだときと Offset を変えたときに計算する)。場所ごとの違い (血管、脳の内と外) は打ち消し合い、<br>時間の変化だけが残る (比の dF/F。mean(g) / mean(v) で割る形もある)
- **Main window: Display, Average**: 表示だけ: 今のフレームとその前の N - 1 枚 (欠けたフレームは除く) の平均を出す。揺れ補正済みなら補正してから平均し、基準に合わせるはその後。<br>ROI の時系列、投影、書き出しは変わらない。投影を出している間は効かない
- **Main window: Display, Subtract min**: 記録全体 (全部の t と Z) で一番暗い値を、パスごと ch ごとに引いて見る: その値を 0 V (…) として、表示レンジをその分ずらす。<br>0 (データなし) の画素と欠けたブロックは数えない。初めての記録は全部を読んで測り、_cached\\&lt;名前>_min.json に残す。<br>Auto once と Reset はずらした上での値。表示だけ: TIFF の書き出し、投影、ROI、値の読み取りは元の値のまま…
- **Main window: Display, Subtract min, Per pixel**: 代わりに、画素ごとに記録全体 (全部の t と Z) で一番暗い値を引く: 像は F − Fmin (0 V が 0)。<br>場所による違い (脳の内と外、血管、照明のむら) はほぼ消える。最小値は記録のままのフレーム (揺れ補正の前) から取り、<br>ノイズの一番低いところを拾うので暗レベルより少し低い。初めての記録は全部を読んで測り、_cached\\&lt;名前>_pxmin.u16 に残す。<br>表示だけ (値の読み取りも F − Fmin)。TIFF の書き出しには別に Subtract pixel min がある
- **Main window: Display, per-plane range**: plane ごとに表示レンジを持つ (Auto once は表示中の各 plane を自分の像から決める。Reset は全部)。<br>色と表示する ch は共通。動画の書き出しも plane ごとのレンジで
- **Main window: Display, Interp x**: x (レゾナントの向き) を補間する: サンプルの入らなかった画素を同じ行の隣から埋める。外すと生の画素 (その画素は紺)。<br>サンプルの入らなかった画素: 1 フレーム … 画素、… % (session.json の scan.samples_per_pixel から)
- **Main window: Display, Align to ref**: この日のフレームを基準の日 (…) の画素に直して見る (揺れ補正の後に。ROI の時系列も)。外すと元の位置。<br>TIFF には Export の「基準に合わせる」で
- **Main window: Display, Overlay**: 基準の日の平均 (赤) と、この日の平均 (水色。「基準に合わせる」なら合わせた後) を重ねて見る。重なると白。<br>ファイルから読んだときは平均の像を作り直す (基準の記録が要る)。投影中は出さない

## Viewer: corrections

- **Main window: Scan phase**: 往路と復路の行の位相を生の走査座標で推定し、揺れ補正より前に適用する。走査メタデータがあれば自動で使う。推定値は _cached に残し、CLI の --scan file と共用できる。
- **Main window: Apply scan correction**: 表示範囲を変えずに補正前後を比較。フレーム、投影、ROI 時系列、すべての書き出しに適用し、指紋が異なる揺れ補正・位置合わせは使わない。
- **Main window: scan correction Δ τ**: 適用する時間ずれ Δ と応答尾の時定数 τ（中央画素滞在時間単位）。位相のみの場合は実効 Δ+τ を適用し、分離できないため τ=0 とします。
- **Main window: Ref day**: 別の日の同じ視野に合わせる (同じ細胞を日をまたいで見るため)。<br>両方の平均と最大の像 (揺れ補正を測ってあれば補正後) から、回転と平行移動、ブロックのずれに当てはめたアフィン変換、残りのブロックごとの補正を求める。<br>結果は記録のフォルダの _cached\\&lt;名前>_align.json に残し、次に開いたときはそれを使う。見るのは Display の「基準に合わせる」と「重ねる」、TIFF には Export の「基準に合わせる」で。<br>時系列か 1 枚の像どうし、パスごとに同じ画素数のときだけ
- **Main window: Motion**: 。全部のパスを裏で測る (time-multiplex は直進と delayed の像を別々に測り、それぞれの ch にかける)。<br>ずれ (剛体と、非剛体ならブロックごと) だけを記録のフォルダの _cached\\&lt;名前>_motion.json に残し、次に開いたときはそれを使う。<br>見るのは Display の「揺れ補正済み」で (計算が終わると入る)。表示、投影、3D に効く。TIFF には Export の「揺れ補正」で (タイルの合成には使わない)
- **Main window: Motion, Block**: ブロックの一辺。半分ずつ重ねて並べる。小さいほど細かい変形を追えるが、構造の少ないブロックは測れない<br>(測れないブロックは、隣のブロックの相関とならして測る。suite2p と同じ)
- **Main window: Motion, Square**: ブロックを、画素の数ではなく実際の長さでほぼ正方形にする: 画素の大きいほうの軸の辺を、画素の比 (2 のべき乗に丸める) だけ短くする (16 px まで)。<br>行を間引いた記録 (y の画素が x の何倍もある) では、そのままだとブロックが縦に長く、行の数も少なくなる。<br>Block [px] は長いほうの辺。変えたら「計算」で測り直す。画素がほぼ正方形の記録では選べない
- **Main window: Motion, Dots**: 各ブロックの中心を像の上に。白: 並びだけ (この大きさで「計算」する前、投影、ずれのないフレーム)、<br>黄: 表示しているフレームで測れた、灰: 測れず、隣のブロックとならして測った
- **Main window: Motion, Arrows**: 表示しているフレームの、各ブロックの剛体のずれからの残りのずれを 5 倍の矢印で (ブロックの中心から。<br>この大きさで「計算」した後、投影でないとき)
- **Main window: Motion, Passes**: 揺れ補正を何回かけるか。2 回目からは、それまでの補正をかけたフレームで参照を作り直し、残ったずれを測って足す。<br>時間は回数倍
- **Main window: Motion, Max shift**: ずれを探す範囲。これより大きく動いたフレームは正しく測れない (たいていは補正しない。範囲の端のずれで補正されることもある)。<br>広げすぎると、離れた似た構造と取り違えやすくなる。変えたら「計算」で測り直す
- **Main window: 3D filter Median**: 3D の中央値フィルタ。窓の大きさ x、y [px]、z [段] (奇数、1 = その向きにはかけない)。<br>チェックは表示、Z の投影、3D に。TIFF には Export の「Median」で (窓はここの値)
- **Main window: 3D filter Gaussian**: 3D のガウスフィルタ。σ x、y [px]、z [段] (0 = その向きにはかけない。±3σ まで)。<br>チェックは表示、Z の投影、3D に。TIFF には Export の「Gaussian」で (σ はここの値)

## Viewer: image

- **Main window: image**: 像の上で右クリックで ROI を追加 / 削除 (その像だけ。右に時系列)。Ctrl + 右クリックで、表示しているすべての像の同じ場所に。<br>左クリックで ROI を選び、ドラッグで動かす。選んだ ROI は Delete で消す

## Viewer: ROIs

- **Main window: ROI plot mode**: 輝度: ROI の画素の平均 − AD の 0 V の値 (Baseline のときは F − F0)<br>ΔF/F: (F − F0) / F0。F0 は Baseline のときはその値、ほかはその ROI の記録全体の 20 パーセンタイル (1 未満は 1)
- **Main window: ROIs, Clear all**: ROI を全部消し、_cached の ROI と時系列 (&lt;名前>_rois.json、_traces_obs5.f32) も消す。1 つずつなら選んで X か Delete、または像の上で右クリック
- **Main window: ROI diameter**: これから置く ROI の直径 (いま … x … 画素)。置いてある ROI の大きさは変わらない。<br>像の上で右クリックで追加 / 削除 (その像だけ: パス、直進と delayed、ch ごとの像は別)。Ctrl + 右クリックで、表示しているすべての像の同じ場所に。<br>左クリックで選び、ドラッグで動かす (時系列は離したときに計算し直す)。計算中に置いた ROI はその計算に加わる。<br>「揺れ補正済み」のときは、補正した後の像で計算する
- **Main window: ROIs, Baseline**: F0 を各点の前後 (窓) の X パーセンタイルにする (褪色などのゆっくりした変化を除く)。ΔF/F はこの F0 で割り、輝度は F − F0 を描く。<br>順に neuropil を引く → baseline → 時間フィルタ。表示だけ

## Viewer: volume

- **Main window: 3D, Deconvolve**: Richardson-Lucy: PSF (点像の広がり、ガウス形) で、補間した後のボリュームを逆畳み込みする。正の値を保つ反復法。<br>PSF は下の FWHM (半値全幅)。既定は記録の対物 (Config の Objective lens) の NA と波長からの 2 光子の PSF (回折限界、組織の中では普通もっと広い)。<br>反復を増やすほど締まるが、ノイズも強まる
- **Main window: 3D, Apply to PSF**: 2 光子励起の PSF (Zipfel, Williams & Webb 2003): 回折限界の値。NA と液浸は記録の対物 (Config の Objective lens) から。<br>後ろ側の開口を満たしていない、組織の収差がある、などのときは実際にはもっと広い
- **Main window: 3D, Rebuild**: 上限は組み立てるときの空きメモリから決める: メモリはその半分まで (1 ボクセル・1 ch あたり 6 バイト、逆畳み込みは 12 バイト足す)、GPU は 6 割まで (3D テクスチャ 2 バイト)。超えるときは x / y の間引きを上げる
