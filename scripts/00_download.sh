#!/bin/sh
# Only needed to rebuild the catalogue. About 830 MB, all public.
set -e; mkdir -p data/raw/models; cd data/raw
curl -L -O https://amazon-berkeley-objects.s3.amazonaws.com/archives/abo-listings.tar
curl -L -O https://amazon-berkeley-objects.s3.amazonaws.com/images/metadata/images.csv.gz
curl -L -o models/siglip2.onnx https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/main/onnx/vision_model.onnx
curl -L -o models/dinov2s.onnx https://huggingface.co/Xenova/dinov2-small/resolve/main/onnx/model.onnx
curl -L -o models/isnet.onnx https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx
