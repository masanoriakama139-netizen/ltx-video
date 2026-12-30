# 2026-12-30 組み立て#13失敗（No space left on device、36分）の修正版。
# 原因: 品質ローラ4つ（2,349,076,392バイト）を足して合計約56.5GBになり、
# 組み立て場所（GitHubランナー）の空きを超えた。#11成功時は約54.2GB。
# 対策（おすすめ）: 今のアプリで使っていない Edit Anything
# （edit_anything_v1.1_r256.safetensors、2,617,380,088バイト）を外す。
# 品質ローラ追加分より大きいので、合計は約53.9GBとなり、成功した
# #11（約54.2GB）より下がる。動画修正は今IC-LoRA方式で、Edit Anythingは
# アプリで重ねていないため、今の使い方は壊れない。失うのは「組み立て直し
# なしでEdit Anything方式に戻す」予備だけ。戻すときはこのRUNを復活させて
# 再組み立てする（その場合は別の容量対策が要る）。
# あわせて小さい容量対策も入れた:
# - pip install --no-compile（__pycache__を作らない）
# - 登録確認の後の __pycache__ 削除を同じRUNの中で行う
#   （別RUNで消しても前のレイヤーに残って容量は戻らないため）
# 既存部品（本体・指示読み・蒸留・IC-LoRA・取り出し部品・Best FaceID・
# 品質ローラ4つ）と部品登録確認は全部維持。外すのはEdit Anythingだけ。
# build.yml側の追加削除（fix2/.github/workflows/build.yml）と合わせると
# さらに余裕が出るが、このDockerfileだけでも#11より小さい。
#
# 2026-12-30 組み立て#12失敗の修正: 品質ローラ4つのSHA-256が全部間違っていた
# （大きさは正しい）。配布元Hugging Face APIで再確認した正しい値に直した。
# Crisp 02052937..., Soft 47681fb3..., OmniNFT 204b491f..., BetterMotion 3cd5aeef...
# 2026-12-30 品質ローラ追加版。土台は組み立て#11成功版
# （best-faceid/fix/Dockerfile）で、既存部品は全部残す。
# マサ承認「ローラを入れたら（高くならない形で）やってみて」。
# ステップ・解像度・長さは変えないため、1本あたり金額は今と同じ
# 見込み（10秒・768x1344で約8〜10円、ローラ読み込み数秒は未実測）。
# 追加は品質ローラ4ファイル（合計2,349,076,392バイト）だけ:
# - Crisp Enhance: LTX2.3_Crisp_Enhance.safetensors（705,198,392バイト）
#   vrgamedevgirl作 LTX 2.3 - Enhancers。細部・シャープさ・コントラスト。
#   配布はCivitai原作の写し EllaPriest45/LTX2.3（匿名ダウンロード可）。
#   強さ目安0.5〜1.0、標準0.6〜0.7。強すぎると肌が荒れる。
# - Soft Enhance: LTX2.3_Soft_Enhance.safetensors（352,679,864バイト）
#   同じ作者の対。自然な細部回復、強いコントラストを和らげる。
#   Crispと併用可（作者明記）。強さ目安0.3〜0.8、併用時0.4前後。
# - OmniNFT RL: LTX-2.3-OmniNFT-RL-Lora_bf16.safetensors
#   （616,948,520バイト）zghhui/OmniNFT のLTX-2.3版を
#   Kijai/LTX2.3_comfy がComfyUI形式・bf16に変換したもの。
#   動きと音の一致・時間方向の安定。Kijai指定で強さ2.0が原設定相当。
# - Better Motion: mvmt_lora_v2_600.safetensors（674,249,616バイト）
#   AdaptiveVision作（Civitai原作、写し Alex995647/loras-ltxv-2.3）。
#   動きの滑らかさ。作者の推奨強さ公表なし、0.8前後から試す想定。
# どれもLTX-2.3 22B用通常ローラで専用ノード不要（LoraLoaderModelOnly）。
# 10Eros v1.2＋蒸留condsafe＋Best FaceIDとの組み合わせ実績は未確認。
# 合計は既存約54.2GB＋約2.35GB＝約56.5GBだったが、#13で容量不足に
# なったためEdit Anythingを外し、約53.9GBにした（先頭の説明）。
# 組み立て容量対策（1ファイル1レイヤー、直接pushのbuild.yml）は維持。
# ダウンロード後に正確なバイト数とSHA-256を照合し、違えば失敗させる。
#
# 2026-12-29 組み立て#9容量不足（No space left on device、34分19秒）の修正版。
# 対策: (1) モデルを1ファイル1レイヤーに分割（失敗時のやり直し範囲と
# 書き出し時のピークを下げる） (2) .git/__pycache__ の削除を、作った
# RUNと同じレイヤー内で行う（別レイヤーで消しても容量は戻らないため）
# (3) build.yml側でBuildxコンテナドライバ直接push＋追加削除。
# 部品登録確認はそのまま維持。入れるものは変えていない。
#
# LTX-2.3 エロ焼き込み版（10Eros v1.2）機械のレシピ。Best FaceID 追加版。
# 2026-12-29: 画像から動画で顔が変わる対策として、候補1（固定0.85・
# 二重固定やめる＝アプリ側）と候補11（Best FaceIDローラ＝この機械側）を
# 合わせて実施する承認を受けて準備。土台は組み立て#8成功版
# （ic-lora-fix/Dockerfile）で、既存部品は全部残す。追加は下記2点だけ。
# - Best FaceID v1.0 ローラ: Best_FaceID_v1.0_LoRA.safetensors
#   （2,466,643,384バイト、Alissonerdx/LTX-Best-Face-ID、rank128）。
#   顔写真1枚を参考にして顔を保つ。配置は models/loras/。
#   ダウンロード後に正確なバイト数と SHA-256 を照合し、違えば失敗させる。
# - 専用部品 BFS Nodes: alisson-anjos/ComfyUI-BFSNodes をコミット固定で
#   custom_nodes/ComfyUI-BFSNodes へ。使うノードは LTXIdentityTransfer。
#   依存は requirements.txt（torch/numpy/Pillow/safetensors/librosa/
#   opencv-python/scenedetect）＋ pyproject の transformers>=4.55.0 / scipy。
#   opencv は既存の opencv-python-headless と競合しないよう入れ直さない
#   （requirements.txt をそのまま入れると GUI版で上書きされるため除く）。
# - 顔認識（insightface＋buffalo_l＋ArcFace projector 69,308,896バイト）は
#   作者が「効果はわずか、Noneでよい」としているため入れない。
#   アプリ側で projector は無効（disable）にする。実行時の自動
#   ダウンロードを起こさないため。
# 合計は既存約51.7GB＋約2.47GB＝約54.2GB。ディスク80GBに収まる。
#
# LTX-2.3 エロ焼き込み版（10Eros v1.2）で短い動画を修正する機械のレシピ。
# Wan / MiniMax H3 / Qwen 画像の機械とは別物。そちらは触らない。
# 2026-12-28 修正版: 組み立て #5 で LTXAddVideoICLoRAGuide が
# missing_node_type になった件の直し。原因は LTXVideo ノード集の依存
# （colour-science 等）を入れていなかったため、部品集ごと読み込みに失敗し、
# ノードが1つも登録されなかったこと（grep 確認では分からなかった）。
# この版では依存を入れ、ノード集をコミット固定し、組み立て時に実際に
# ComfyUI を起動して /object_info で必要ノードの登録を確認する。
# 無ければ組み立てを失敗させる（壊れた機械を作らない）。
# 2026-12-28 追加: 公式 IC-LoRA Union を正しく使うための取り出し部品を足した版。
# 元動画から姿勢・輪郭・奥行きだけを取り出して動きを写し、見た目は
# 指示どおり 10Eros v1.2 で作り直す。edit-anything/Dockerfile との差分は
# この見出し、ノード追加の RUN、最後の取り出し部品ダウンロードの3か所。
# Edit Anything は当時残していたが、2026-12-30の#13容量不足で外した
# （先頭の説明）。以下の入れるもの一覧は当時の記録。
#
# 入れるもの（合計約51.7GB）:
# - 本体: 10Eros_v1.2_fp8mixed_learned.safetensors（約34GB、VAE込みの全部入り）
#   TenStrip/LTX2.3-10Eros。LTX-2.3 のエロ焼き込み版（常時オン、切り替えなし）。
#   v1.4 以降は蒸留との組み合わせで露骨な動きが弱くなったと作者が書いているため、
#   露骨さ優先で v1.2 を選んだ。
# - 指示を読む部品: gemma-3-12b-it-ablit-norms-biproj-fp8mixed.safetensors（約12.8GB）
#   同じリポジトリの text_encoders/。検閲を外した版。
# - 速くする部品: ltx-2.3-22b-distilled-lora-1.1_fro90_ceil72_condsafe.safetensors
#   （約0.66GB）TenStrip/LTX2.3_Distilled_Lora_1.1_Experiments。
#   作者が「大きい蒸留ローラは本体の効きを害する、condsafe を使え」としている版。
# - 動画修正の部品: ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors
#   （654,465,352バイト）Lightricks 公式。姿勢・輪郭・奥行きを借りる修正用。
#   今回これを正規の使い方（専用読み込みノード＋取り出した絵を guide に渡す）で使う。
# - 取り出し部品（新規、合計約1.02GB）:
#   * 姿勢: DWPose（comfyui_controlnet_aux の DWPreprocessor）。
#     yolox_l.torchscript.pt（217,697,649バイト、hr16/yolox-onnx）と
#     dw-ll_ucoco_384_bs5.torchscript.pt（135,059,124バイト、
#     hr16/DWPose-TorchScript-BatchSize5）。どちらも TorchScript 版で
#     GPU 上の PyTorch で動く（公式ワークフローの yolox_l.onnx と同じ
#     モデルの形式違い。onnx 版は onnxruntime の GPU 版が CUDA と合わないと
#     CPU に落ちて遅くなるため避ける）。
#   * 輪郭: CannyEdgePreprocessor（同じノード集、モデルファイルなし）。
#   * 奥行き: ComfyUI 標準の MoGe ノード（LoadMoGeModel / MoGeInference /
#     MoGeRender）＋ moge_2_vitl_normal_fp16.safetensors
#     （661,859,924バイト、Comfy-Org/MoGe、models/geometry_estimation/）。
#     ComfyUI 公式テンプレートの奥行き取り出しと同じ組み合わせ。
#     Lightricks 公式ワークフローの VideoDepthAnything 方式は専用ノード集と
#     依存が増えるため入れない（NOTES.md 参照）。
# - Edit Anything: edit_anything_v1.1_r256.safetensors（約2.47GB、rank 256）
#   Alissonerdx/EditAnything（Apache-2.0）。LTX-2.3 向け、参考画像なしで
#   元動画＋指示文だけで直す版（Add / Remove / Replace / Style）。
#   通常のローラとして読める単体ファイルで、専用ノード集（BFSnodes）は不要。
#   作者公式ワークフロー（Alissonerdx/LTX-LoRAs の
#   workflows/ltx23_edit_anything_v1.1.json）も通常のローラ読み＋
#   guide 方式。LTX-2.5 向け v2 は本体が違うので入れない。
#
# 取り出し部品3ファイルは 2026-12-28 に匿名 HEAD で入手可・正確なバイト数を
# 確認済み。ダウンロード後に正確なバイト数と SHA-256 を照合し、違えば失敗させる。
# DWPose の2ファイルはノード集が実行時に探す場所
# （custom_nodes/comfyui_controlnet_aux/ckpts/<配布リポジトリ名>/）へ焼き込むので、
# 実行時の自動ダウンロードは起きない。

FROM runpod/worker-comfyui:5.10.0-base

# 5.10.0-base は H3 / Qwen 機械で実績のある土台。
# LTX-2.3 用ノードが要るため、H3 機械と同じ ComfyUI v0.43.1 へ更新し、
# 公式の LTXVideo ノード集を入れて、必要なノードがあるか確認する。
# 失敗したら組み立て自体を失敗させる。
ARG COMFYUI_VERSION=v0.43.1
# ノード集はコミット固定（2026-12-28 時点の master / main 先頭）。
# 版が勝手に進んで壊れるのを防ぐ。
ARG LTXVIDEO_COMMIT=ced6bad92b82f90028e1e1fd5a37527302550fc5
ARG CONTROLNET_AUX_COMMIT=31f5a0558a8453ba1305d5fc10b4f75ed8f82b7c
# BFS Nodes は 2026-12-27 時点の main 先頭で固定。
ARG BFSNODES_COMMIT=e378febb96e93055d55dd383de349bab66fe0def
RUN cd /comfyui && \
    git fetch --tags --depth 1 origin "refs/tags/${COMFYUI_VERSION}:refs/tags/${COMFYUI_VERSION}" && \
    git checkout "${COMFYUI_VERSION}" && \
    pip install --no-cache-dir --no-compile -r requirements.txt && \
    git clone https://github.com/Lightricks/ComfyUI-LTXVideo.git custom_nodes/ComfyUI-LTXVideo && \
    git -C custom_nodes/ComfyUI-LTXVideo checkout "${LTXVIDEO_COMMIT}" && \
    git clone https://github.com/Fannovel16/comfyui_controlnet_aux.git custom_nodes/comfyui_controlnet_aux && \
    git -C custom_nodes/comfyui_controlnet_aux checkout "${CONTROLNET_AUX_COMMIT}" && \
    git clone https://github.com/alisson-anjos/ComfyUI-BFSNodes.git custom_nodes/ComfyUI-BFSNodes && \
    git -C custom_nodes/ComfyUI-BFSNodes checkout "${BFSNODES_COMMIT}" && \
    pip install --no-cache-dir --no-compile \
        -r custom_nodes/ComfyUI-LTXVideo/requirements.txt \
        -r custom_nodes/comfyui_controlnet_aux/requirements.txt \
        onnxruntime opencv-python-headless shapely \
                librosa scenedetect "transformers>=4.55.0" scipy && \
    python3 -c "import cv2, yaml, onnxruntime, colour, matplotlib, skimage, shapely, librosa, scenedetect, transformers, scipy; print('extractor + BFS deps OK')" && \
    rm -rf .git custom_nodes/ComfyUI-LTXVideo/.git custom_nodes/comfyui_controlnet_aux/.git custom_nodes/ComfyUI-BFSNodes/.git && \
    find /comfyui /usr/local/lib -type d -name __pycache__ -prune -exec rm -rf {} + && \
    rm -rf /root/.cache /var/lib/apt/lists/* /tmp/* && df -h /

# 登録確認: grep ではなく、実際に ComfyUI を CPU で起動して
# /object_info に必要ノードが全部あるか確認する。GPU なしで動く。
# 1つでも無ければ組み立てを失敗させる（モデルを落とす前に分かる）。
# LTXVideo ノード集は __init__.py が hdr_nodes（colour 必須）等を
# 一括 import するため、依存が1つ欠けると集ごと無効になる。
# comfyui_controlnet_aux はノードごとに読み込むため、DW/Canny だけ確認する。
RUN cd /comfyui && python3 - <<'PYEOF' && find /comfyui /usr/local/lib -type d -name __pycache__ -prune -exec rm -rf {} + && rm -rf /root/.cache /tmp/* && df -h /
import json, subprocess, sys, time, urllib.request

need = [
    "LTXAddVideoICLoRAGuide", "LTXICLoRALoaderModelOnly",
    "LTXVImgToVideoConditionOnly", "DWPreprocessor",
    "CannyEdgePreprocessor", "LoadMoGeModel", "MoGeInference",
    "MoGeRender", "LTXAVTextEncoderLoader", "LTXVAddGuide",
    "LTXVCropGuides", "EmptyLTXVLatentVideo", "LTXVConditioning",
    "ManualSigmas", "LTXIdentityTransfer", "LoraLoaderModelOnly",
]
proc = subprocess.Popen(
    [sys.executable, "main.py", "--cpu", "--disable-auto-launch",
     "--listen", "127.0.0.1", "--port", "8189"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
info = None
deadline = time.time() + 600
while time.time() < deadline:
    if proc.poll() is not None:
        break
    try:
        with urllib.request.urlopen(
                "http://127.0.0.1:8189/object_info", timeout=10) as r:
            info = json.load(r)
        break
    except Exception:
        time.sleep(5)
out = ""
try:
    proc.terminate()
    out, _ = proc.communicate(timeout=30)
except Exception:
    proc.kill()
    out, _ = proc.communicate()
if info is None:
    print(out[-8000:])
    sys.exit("ComfyUI did not start for node registration check")
missing = [n for n in need if n not in info]
if missing:
    print(out[-8000:])
    sys.exit(f"missing nodes: {missing}")
if "IMPORT FAILED" in out or "Failed to import" in out or "Cannot import" in out:
    print(out[-8000:])
    sys.exit("node pack import failed during registration check")
print("node registration OK:", ", ".join(need))
PYEOF

# 本体と部品を焼き込む。匿名ダウンロード前提（トークンは使わない）。
# 落とした後に大きさの範囲を照合し、途中で切れたら失敗させる。
RUN mkdir -p /comfyui/models/checkpoints /comfyui/models/text_encoders /comfyui/models/loras && \
    cd /comfyui/models/checkpoints && \
    wget -q -O 10Eros_v1.2_fp8mixed_learned.safetensors \
        https://huggingface.co/TenStrip/LTX2.3-10Eros/resolve/main/10Eros_v1.2_fp8mixed_learned.safetensors && \
    size=$(stat -c%s 10Eros_v1.2_fp8mixed_learned.safetensors) && \
    echo "checkpoint bytes: $size" && \
    test "$size" -gt 28000000000 && test "$size" -lt 40000000000
RUN cd /comfyui/models/text_encoders && \
    wget -q -O gemma-3-12b-it-ablit-norms-biproj-fp8mixed.safetensors \
        https://huggingface.co/TenStrip/LTX2.3-10Eros/resolve/main/text_encoders/gemma-3-12b-it-ablit-norms-biproj-fp8mixed.safetensors && \
    size=$(stat -c%s gemma-3-12b-it-ablit-norms-biproj-fp8mixed.safetensors) && \
    echo "text encoder bytes: $size" && \
    test "$size" -gt 10000000000 && test "$size" -lt 16000000000
RUN cd /comfyui/models/loras && \
    wget -q -O ltx-2.3-22b-distilled-lora-1.1_fro90_ceil72_condsafe.safetensors \
        https://huggingface.co/TenStrip/LTX2.3_Distilled_Lora_1.1_Experiments/resolve/main/ltx-2.3-22b-distilled-lora-1.1_fro90_ceil72_condsafe.safetensors && \
    size=$(stat -c%s ltx-2.3-22b-distilled-lora-1.1_fro90_ceil72_condsafe.safetensors) && \
    echo "distilled lora bytes: $size" && \
    test "$size" -gt 300000000 && test "$size" -lt 1500000000
RUN cd /comfyui/models/loras && wget -q -O ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors \
        https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control/resolve/main/ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors && \
    size=$(stat -c%s ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors) && \
    echo "ic-lora bytes: $size" && \
    test "$size" -gt 300000000 && test "$size" -lt 1500000000
# Edit Anything（2,617,380,088バイト）は組み立て#13容量不足のため外した。
# 今のアプリ（IC-LoRA方式）では使っていない。詳細は先頭の説明。
RUN cd /comfyui/models/loras && wget -q -O Best_FaceID_v1.0_LoRA.safetensors \
        https://huggingface.co/Alissonerdx/LTX-Best-Face-ID/resolve/main/Best_FaceID_v1.0_LoRA.safetensors && \
    size=$(stat -c%s Best_FaceID_v1.0_LoRA.safetensors) && \
    echo "best faceid bytes: $size" && \
    test "$size" -eq 2466643384 && \
    echo "7aaab2f1bff2af121e0751120ad16a3e443b4223a04b78c51740029d25f17994  Best_FaceID_v1.0_LoRA.safetensors" | sha256sum -c -
RUN mkdir -p /comfyui/models/geometry_estimation \
        /comfyui/custom_nodes/comfyui_controlnet_aux/ckpts/hr16/yolox-onnx \
        /comfyui/custom_nodes/comfyui_controlnet_aux/ckpts/hr16/DWPose-TorchScript-BatchSize5 && \
    cd /comfyui/models/geometry_estimation && \
    wget -q -O moge_2_vitl_normal_fp16.safetensors \
        https://huggingface.co/Comfy-Org/MoGe/resolve/main/geometry_estimation/moge_2_vitl_normal_fp16.safetensors && \
    size=$(stat -c%s moge_2_vitl_normal_fp16.safetensors) && \
    echo "moge bytes: $size" && \
    test "$size" -eq 661859924 && \
    echo "cb1a692d03235671e959e81360d7b4d9f44aefadb1f852d6ca6aa17799d5e31f  moge_2_vitl_normal_fp16.safetensors" | sha256sum -c -
RUN cd /comfyui/custom_nodes/comfyui_controlnet_aux/ckpts/hr16/yolox-onnx && \
    wget -q -O yolox_l.torchscript.pt \
        https://huggingface.co/hr16/yolox-onnx/resolve/main/yolox_l.torchscript.pt && \
    size=$(stat -c%s yolox_l.torchscript.pt) && \
    echo "yolox bytes: $size" && \
    test "$size" -eq 217697649 && \
    echo "80bc14b13c260c24b3014cd42c02994bf52296ab8fa2d80a60b6afe08c93ef42  yolox_l.torchscript.pt" | sha256sum -c -
RUN cd /comfyui/custom_nodes/comfyui_controlnet_aux/ckpts/hr16/DWPose-TorchScript-BatchSize5 && \
    wget -q -O dw-ll_ucoco_384_bs5.torchscript.pt \
        https://huggingface.co/hr16/DWPose-TorchScript-BatchSize5/resolve/main/dw-ll_ucoco_384_bs5.torchscript.pt && \
    size=$(stat -c%s dw-ll_ucoco_384_bs5.torchscript.pt) && \
    echo "dwpose bytes: $size" && \
    test "$size" -eq 135059124 && \
    echo "d86a0b2b59fddc0901a7076e9f59c9f8602602133ed72511c693fd11eea23d91  dw-ll_ucoco_384_bs5.torchscript.pt" | sha256sum -c - && \
    ls -lh /comfyui/models/checkpoints /comfyui/models/text_encoders /comfyui/models/loras /comfyui/models/geometry_estimation

# 品質ローラ（2026-12-30追加）。1ファイル1レイヤーで容量ピークを抑える。
RUN cd /comfyui/models/loras && wget -q -O LTX2.3_Crisp_Enhance.safetensors \
        https://huggingface.co/EllaPriest45/LTX2.3/resolve/main/LTX2.3_Crisp_Enhance.safetensors && \
    size=$(stat -c%s LTX2.3_Crisp_Enhance.safetensors) && \
    echo "crisp enhance bytes: $size" && \
    test "$size" -eq 705198392 && \
    echo "020529377ce07b1235d8050505dd38adc3bc9dc49a191f318a7ccf3921354053  LTX2.3_Crisp_Enhance.safetensors" | sha256sum -c -
RUN cd /comfyui/models/loras && wget -q -O LTX2.3_Soft_Enhance.safetensors \
        https://huggingface.co/EllaPriest45/LTX2.3/resolve/main/LTX2.3_Soft_Enhance.safetensors && \
    size=$(stat -c%s LTX2.3_Soft_Enhance.safetensors) && \
    echo "soft enhance bytes: $size" && \
    test "$size" -eq 352679864 && \
    echo "47681fb3c11a90d95f826838400c69d5dfe210721ea277cc7872f7c98903d12a  LTX2.3_Soft_Enhance.safetensors" | sha256sum -c -
RUN cd /comfyui/models/loras && wget -q -O LTX-2.3-OmniNFT-RL-Lora_bf16.safetensors \
        https://huggingface.co/Kijai/LTX2.3_comfy/resolve/main/loras/LTX-2.3-OmniNFT-RL-Lora_bf16.safetensors && \
    size=$(stat -c%s LTX-2.3-OmniNFT-RL-Lora_bf16.safetensors) && \
    echo "omninft bytes: $size" && \
    test "$size" -eq 616948520 && \
    echo "204b491f76da5c7ef0998dee636b4db695a00d28729ebccfda8dfdc3c37df63c  LTX-2.3-OmniNFT-RL-Lora_bf16.safetensors" | sha256sum -c -
RUN cd /comfyui/models/loras && wget -q -O mvmt_lora_v2_600.safetensors \
        https://huggingface.co/Alex995647/loras-ltxv-2.3/resolve/main/better-motion-ltx-minimax-h3/mvmt_lora_v2_600.safetensors && \
    size=$(stat -c%s mvmt_lora_v2_600.safetensors) && \
    echo "better motion bytes: $size" && \
    test "$size" -eq 674249616 && \
    echo "3cd5aeeff4e079510527650af4c45c1ec8a51495996de34c8d155fe35b6ed6a5  mvmt_lora_v2_600.safetensors" | sha256sum -c - && \
    ls -lh /comfyui/models/loras
