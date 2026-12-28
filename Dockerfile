# LTX-2.3 エロ焼き込み版（10Eros v1.2）で短い動画を修正する機械のレシピ。
# Wan / MiniMax H3 / Qwen 画像の機械とは別物。そちらは触らない。
# 2026-12-28 追加: Edit Anything v1.1（動画修正専用ローラ）を足した版。
# 既存 Dockerfile との差分は、この見出しと下の「Edit Anything」2か所だけ。
#
# 入れるもの（合計約50.5GB）:
# - 本体: 10Eros_v1.2_fp8mixed_learned.safetensors（約34GB、VAE込みの全部入り）
#   TenStrip/LTX2.3-10Eros。LTX-2.3 のエロ焼き込み版（常時オン、切り替えなし）。
#   v1.4 以降は蒸留との組み合わせで露骨な動きが弱くなったと作者が書いているため、
#   露骨さ優先で v1.2 を選んだ。
# - 指示を読む部品: gemma-3-12b-it-ablit-norms-biproj-fp8mixed.safetensors（約12.8GB）
#   同じリポジトリの text_encoders/。検閲を外した版。
# - 速くする部品: ltx-2.3-22b-distilled-lora-1.1_fro90_ceil72_condsafe.safetensors
#   （約0.66GB）TenStrip/LTX2.3_Distilled_Lora_1.1_Experiments。
#   作者が「大きい蒸留ローラは本体の効きを害する、condsafe を使え」としている版。
# - 動画修正の部品: ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors（約0.65GB）
#   Lightricks 公式。姿勢・輪郭・奥行きを借りる修正用（今回は使わないが残す）。
# - Edit Anything: edit_anything_v1.1_r256.safetensors（約2.47GB、rank 256）
#   Alissonerdx/EditAnything（Apache-2.0）。LTX-2.3 向け、参考画像なしで
#   元動画＋指示文だけで直す版（Add / Remove / Replace / Style）。
#   通常のローラとして読める単体ファイルで、専用ノード集（BFSnodes）は不要。
#   作者公式ワークフロー（Alissonerdx/LTX-LoRAs の
#   workflows/ltx23_edit_anything_v1.1.json）も通常のローラ読み＋
#   guide 方式。LTX-2.5 向け v2 は本体が違うので入れない。
#
# 注意: 入手先が鍵付き（gated）かどうかは未確定。公開で落とせるという報告と、
# トークンが要るという報告の両方がある。匿名で落とせなければ組み立てが
# ここで失敗する（壊れた機械はできない）。その場合は鏡（ミラー）か
# 別版（ChrisColeTech の uncensored v1.4 分割版など）を検討する。
# 正確なバイト数が確認できていないため、大きさの範囲で照合する。

FROM runpod/worker-comfyui:5.10.0-base

# 5.10.0-base は H3 / Qwen 機械で実績のある土台。
# LTX-2.3 用ノードが要るため、H3 機械と同じ ComfyUI v0.43.1 へ更新し、
# 公式の LTXVideo ノード集を入れて、必要なノードがあるか確認する。
# 失敗したら組み立て自体を失敗させる。
ARG COMFYUI_VERSION=v0.43.1
RUN cd /comfyui && \
    git fetch --tags --depth 1 origin "refs/tags/${COMFYUI_VERSION}:refs/tags/${COMFYUI_VERSION}" && \
    git checkout "${COMFYUI_VERSION}" && \
    pip install --no-cache-dir -r requirements.txt && \
    git clone --depth 1 https://github.com/Lightricks/ComfyUI-LTXVideo.git custom_nodes/ComfyUI-LTXVideo && \
    grep -rq "class LTXAVTextEncoderLoader" comfy_extras/ && \
    grep -rq "LTXVAddGuide" comfy_extras/ && \
    grep -rq "LTXICLoRALoaderModelOnly" custom_nodes/ComfyUI-LTXVideo/ && \
    grep -rq "LTXAddVideoICLoRAGuide" custom_nodes/ComfyUI-LTXVideo/ && \
    grep -rq "class LTXVCropGuides" comfy_extras/ && \
    grep -rq "class EmptyLTXVLatentVideo" comfy_extras/ && \
    grep -rq "class LTXVConditioning" comfy_extras/ && \
    rm -rf .git custom_nodes/ComfyUI-LTXVideo/.git && \
    find /comfyui -type d -name __pycache__ -prune -exec rm -rf {} + && \
    rm -rf /root/.cache /var/lib/apt/lists/* /tmp/* && \
    echo "ComfyUI ${COMFYUI_VERSION} / LTX-2.3 nodes OK"

# 本体と部品を焼き込む。匿名ダウンロード前提（トークンは使わない）。
# 落とした後に大きさの範囲を照合し、途中で切れたら失敗させる。
RUN mkdir -p /comfyui/models/checkpoints /comfyui/models/text_encoders /comfyui/models/loras && \
    cd /comfyui/models/checkpoints && \
    wget -q -O 10Eros_v1.2_fp8mixed_learned.safetensors \
        https://huggingface.co/TenStrip/LTX2.3-10Eros/resolve/main/10Eros_v1.2_fp8mixed_learned.safetensors && \
    size=$(stat -c%s 10Eros_v1.2_fp8mixed_learned.safetensors) && \
    echo "checkpoint bytes: $size" && \
    test "$size" -gt 28000000000 && test "$size" -lt 40000000000 && \
    cd /comfyui/models/text_encoders && \
    wget -q -O gemma-3-12b-it-ablit-norms-biproj-fp8mixed.safetensors \
        https://huggingface.co/TenStrip/LTX2.3-10Eros/resolve/main/text_encoders/gemma-3-12b-it-ablit-norms-biproj-fp8mixed.safetensors && \
    size=$(stat -c%s gemma-3-12b-it-ablit-norms-biproj-fp8mixed.safetensors) && \
    echo "text encoder bytes: $size" && \
    test "$size" -gt 10000000000 && test "$size" -lt 16000000000 && \
    cd /comfyui/models/loras && \
    wget -q -O ltx-2.3-22b-distilled-lora-1.1_fro90_ceil72_condsafe.safetensors \
        https://huggingface.co/TenStrip/LTX2.3_Distilled_Lora_1.1_Experiments/resolve/main/ltx-2.3-22b-distilled-lora-1.1_fro90_ceil72_condsafe.safetensors && \
    size=$(stat -c%s ltx-2.3-22b-distilled-lora-1.1_fro90_ceil72_condsafe.safetensors) && \
    echo "distilled lora bytes: $size" && \
    test "$size" -gt 300000000 && test "$size" -lt 1500000000 && \
    wget -q -O ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors \
        https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control/resolve/main/ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors && \
    size=$(stat -c%s ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors) && \
    echo "ic-lora bytes: $size" && \
    test "$size" -gt 300000000 && test "$size" -lt 1500000000 && \
    wget -q -O edit_anything_v1.1_r256.safetensors \
        https://huggingface.co/Alissonerdx/EditAnything/resolve/main/edit_anything_v1.1_r256.safetensors && \
    size=$(stat -c%s edit_anything_v1.1_r256.safetensors) && \
    echo "edit anything bytes: $size" && \
    test "$size" -eq 2617380088 && \
    echo "29c03f00148e3d0651c4585aa873458934ccf163014b819e7aa960c5f460edc8  edit_anything_v1.1_r256.safetensors" | sha256sum -c - && \
    ls -lh /comfyui/models/checkpoints /comfyui/models/text_encoders /comfyui/models/loras
