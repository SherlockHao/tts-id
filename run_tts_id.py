import os

# 为新GPU设置向后兼容模式（在导入torch之前设置）
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['CUDA_MODULE_LOADING'] = 'LAZY'
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0+PTX'  # 使用PTX即时编译支持新架构
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'

import torch

# 强制使用较旧的GPU架构代码（向后兼容）
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# 禁用一些可能不兼容的优化
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

from huggingface_hub import snapshot_download

# ================= 配置部分 =================
# 模型ID
REPO_ID = "jerichosiahaya/vits-tts-id"
# 模型下载/保存的本地路径（修改为 model 目录）
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "vits-tts-id")
# 输出音频文件名
OUTPUT_WAV = "tts-id\output.wav"
# 要转换的文本 (印尼语模型，建议输入印尼语测试)
TEXT = "Halo, ini adalah tes suara menggunakan model VITS bahasa Indonesia di Windows."
# ===========================================

def get_device():
    """自动检测可用设备（参考 fish-speech batch_inference.py）"""
    if torch.cuda.is_available():
        # 检查GPU是否真正可用（某些新GPU可能不被当前PyTorch版本支持）
        try:
            # 尝试在GPU上创建一个小张量来测试兼容性
            test_tensor = torch.zeros(1).cuda()
            del test_tensor
            print("[OK] CUDA 可用且测试通过")
            return "cuda"
        except Exception as e:
            print(f"[WARNING] CUDA检测到但不可用: {e}")
            print("回退到CPU模式")
            return "cpu"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"

def download_model():
    """下载模型文件到本地"""
    # 确保目录存在
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 检查模型是否已存在
    checkpoint_file = os.path.join(MODEL_DIR, "checkpoint_1260000-inference.pth")
    if os.path.exists(checkpoint_file):
        print(f"模型已存在: {MODEL_DIR}")
        return MODEL_DIR

    print(f"正在下载模型 {REPO_ID} 到 {MODEL_DIR} ...")
    path = snapshot_download(repo_id=REPO_ID, local_dir=MODEL_DIR)
    print(f"模型已下载至: {path}")
    return path

def main():
    print("=" * 60)
    print("TTS-ID 印尼语语音合成")
    print("=" * 60)

    # 1. 检测设备
    device = get_device()
    if device == "cuda":
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA 版本: {torch.version.cuda}")
        print(f"PyTorch 版本: {torch.__version__}")
    else:
        print(f"使用设备: {device}")
        if device == "cpu":
            print("[WARNING] 未使用 GPU，速度会较慢")

    # 2. 下载或确认模型文件存在
    model_path = download_model()

    # 这里的路径是根据仓库中的实际文件名硬编码的
    # 如果仓库更新了文件名，可能需要手动修改
    checkpoint_file = os.path.join(model_path, "checkpoint_1260000-inference.pth")
    config_file = os.path.join(model_path, "config.json")

    # 3. 初始化 TTS 模型 (使用低级 API)
    print("正在加载模型...")
    try:
        from TTS.utils.synthesizer import Synthesizer

        # 切换到模型目录,因为 config.json 中使用相对路径引用 speakers.pth
        original_dir = os.getcwd()
        os.chdir(model_path)

        try:
            synthesizer = Synthesizer(
                tts_checkpoint=checkpoint_file,
                tts_config_path=config_file,
                use_cuda=(device == "cuda")
            )
            print("模型加载成功!")
        finally:
            # 恢复原始工作目录
            os.chdir(original_dir)

    except Exception as e:
        print(f"加载模型失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # 4. 执行推理
    print(f"正在生成语音: '{TEXT}'")
    try:
        # 获取可用说话人列表
        if hasattr(synthesizer.tts_model, 'speaker_manager') and synthesizer.tts_model.speaker_manager:
            available_speakers = synthesizer.tts_model.speaker_manager.speaker_names

            # 打印音色信息
            print("\n" + "=" * 60)
            print(f"可用音色数量: {len(available_speakers)} 个")
            print("=" * 60)
            print("音色列表:")

            # 每行显示 5 个音色
            for i in range(0, len(available_speakers), 5):
                batch = available_speakers[i:i+5]
                line = "  ".join([f"[{i+j:2d}] {spk}" for j, spk in enumerate(batch)])
                print(f"  {line}")

            print("=" * 60)

            # 测试3个印尼语音色：ardi, gadis, wibowo
            target_speakers = [
                (80, "ardi"),
                (81, "gadis"),
                (82, "wibowo")
            ]

            print("\n开始生成3个印尼语音色的音频...")
            for idx, speaker_name in target_speakers:
                print(f"\n{'='*60}")
                print(f"[{idx}] 使用音色: {speaker_name}")
                print(f"{'='*60}")

                try:
                    # 运行 TTS
                    wav = synthesizer.tts(text=TEXT, speaker_name=speaker_name)

                    # 保存文件（每个音色单独文件）
                    output_file = f"tts-id\\output_{speaker_name}.wav"
                    synthesizer.save_wav(wav, output_file)
                    print(f"[OK] 成功! 音频已保存为: {os.path.abspath(output_file)}")

                    # 清理显存
                    del wav
                    if device == "cuda":
                        torch.cuda.empty_cache()

                except Exception as e:
                    print(f"[ERROR] 音色 {speaker_name} 生成失败: {e}")
                    import traceback
                    traceback.print_exc()

            print("\n" + "=" * 60)
            print("所有音频生成完成!")
            print("=" * 60)

        else:
            print("单说话人模型,无需指定说话人")
            # 运行 TTS
            wav = synthesizer.tts(text=TEXT)
            synthesizer.save_wav(wav, OUTPUT_WAV)
            print(f"成功! 音频已保存为: {os.path.abspath(OUTPUT_WAV)}")

    except Exception as e:
        print(f"推理过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()