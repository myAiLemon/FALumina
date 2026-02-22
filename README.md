# FALumina
支持SDXL模型(E预测)`DirectAlign`训练方法

## 开源模型
|HuggingFace🤗|ModelScope🤖|
|:--:|:--:|
|[ilemon/DirectAlignMitigatesRewardTamperingLoRA](https://huggingface.co/ilemon/DirectAlignMitigatesRewardTamperingLoRA)|[AiLieLemon/DirectAlignMitigatesRewardTamperingLoRA](https://www.modelscope.cn/models/AiLieLemon/DirectAlignMitigatesRewardTamperingLoRA)|

## 环境配置
项目使用*python3.11*搭建
```
pip3 install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
pip install deepspeed
pip install diffusers transformers peft datasets pillow lpips
pip install flash-attn --no-build-isolation
```

## 启动命令
### DirectAlign

```
deepspeed --num_gpus=1 DirectAlign-SDXL.py \
    configs/DA_xl_config.toml \
    --deepspeed_config configs/DA_ds_config.json
```
