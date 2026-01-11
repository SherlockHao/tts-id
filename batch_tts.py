import os
import time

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
# 模型下载/保存的本地路径
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "vits-tts-id")
# 输出目录
OUTPUT_DIR = "tts-id\\batch_output"

# 15个印尼语文本（示例）
TEXTS = [
    # 男声1 (ardi) - 5个文本
    "Selamat pagi, bagaimana kabar Anda hari ini?",
    "Saya sangat senang bisa membantu Anda dengan teknologi ini.",
    "Indonesia adalah negara yang kaya akan budaya dan bahasa.",
    "Sistem kecerdasan buatan terus berkembang pesat.",
    "Mari kita belajar bahasa Indonesia bersama-sama.",

    # 男声2 (wibowo) - 5个文本
    "Teknologi text-to-speech sangat berguna untuk aksesibilitas.",
    "Kami berkomitmen untuk memberikan layanan terbaik.",
    "Pengembangan perangkat lunak memerlukan dedikasi tinggi.",
    "Inovasi adalah kunci kemajuan di era digital.",
    "Terima kasih telah menggunakan sistem kami.",

    # 女声 (gadis) - 5个文本
    "Halo, selamat datang di dunia sintesis suara.",
    "Suara ini dihasilkan menggunakan model VITS yang canggih.",
    "Kami harap teknologi ini dapat membantu banyak orang.",
    "Bahasa Indonesia memiliki keindahan tersendiri.",
    "Sampai jumpa di kesempatan berikutnya."
]

# 音色配置：(文本起始索引, 文本结束索引, 音色名称, 性别标签)
SPEAKER_CONFIG = [
    (0, 5, "ardi", "男声1"),
    (5, 10, "wibowo", "男声2"),
    (10, 15, "gadis", "女声")
]
# ===========================================

def get_device():
    """自动检测可用设备"""
    if torch.cuda.is_available():
        try:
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
    os.makedirs(MODEL_DIR, exist_ok=True)

    checkpoint_file = os.path.join(MODEL_DIR, "checkpoint_1260000-inference.pth")
    if os.path.exists(checkpoint_file):
        print(f"模型已存在: {MODEL_DIR}")
        return MODEL_DIR

    print(f"正在下载模型 {REPO_ID} 到 {MODEL_DIR} ...")
    path = snapshot_download(repo_id=REPO_ID, local_dir=MODEL_DIR)
    print(f"模型已下载至: {path}")
    return path

def main():
    print("=" * 70)
    print("TTS-ID 批量语音合成")
    print("=" * 70)

    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 记录总开始时间
    total_start_time = time.time()

    # 1. 检测设备
    print("\n[步骤 1/4] 检测计算设备...")
    device = get_device()
    if device == "cuda":
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA 版本: {torch.version.cuda}")
        print(f"PyTorch 版本: {torch.__version__}")
    else:
        print(f"使用设备: {device}")
        if device == "cpu":
            print("[WARNING] 未使用 GPU，速度会较慢")

    # 2. 下载/确认模型
    print("\n[步骤 2/4] 检查模型文件...")
    model_path = download_model()
    checkpoint_file = os.path.join(model_path, "checkpoint_1260000-inference.pth")
    config_file = os.path.join(model_path, "config.json")

    # 3. 加载模型（只加载一次）
    print("\n[步骤 3/4] 加载 TTS 模型（仅加载一次）...")
    load_start_time = time.time()

    try:
        from TTS.utils.synthesizer import Synthesizer

        original_dir = os.getcwd()
        os.chdir(model_path)

        try:
            synthesizer = Synthesizer(
                tts_checkpoint=checkpoint_file,
                tts_config_path=config_file,
                use_cuda=(device == "cuda")
            )
            load_time = time.time() - load_start_time
            print(f"[OK] 模型加载成功! 耗时: {load_time:.2f} 秒")
        finally:
            os.chdir(original_dir)

    except Exception as e:
        print(f"[ERROR] 加载模型失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # 4. 批量生成语音
    print("\n[步骤 4/4] 批量生成语音...")
    print("=" * 70)

    inference_times = []
    success_count = 0
    fail_count = 0

    for start_idx, end_idx, speaker_name, speaker_label in SPEAKER_CONFIG:
        print(f"\n>>> 音色: {speaker_name} ({speaker_label}) - 处理文本 {start_idx+1} 到 {end_idx}")
        print("-" * 70)

        for i in range(start_idx, end_idx):
            text = TEXTS[i]
            text_preview = text if len(text) <= 50 else text[:47] + "..."
            print(f"\n[{i+1:2d}/15] {speaker_label}: {text_preview}")

            try:
                # 推理计时
                inference_start = time.time()
                wav = synthesizer.tts(text=text, speaker_name=speaker_name)
                inference_time = time.time() - inference_start
                inference_times.append(inference_time)

                # 保存文件
                output_file = os.path.join(OUTPUT_DIR, f"{i+1:02d}_{speaker_name}.wav")
                synthesizer.save_wav(wav, output_file)

                print(f"        [OK] 生成成功! 耗时: {inference_time:.3f}秒 -> {output_file}")
                success_count += 1

                # 清理显存
                del wav
                if device == "cuda":
                    torch.cuda.empty_cache()

            except Exception as e:
                print(f"        [ERROR] 生成失败: {e}")
                fail_count += 1
                import traceback
                traceback.print_exc()

    # 计算总耗时
    total_time = time.time() - total_start_time
    total_inference_time = sum(inference_times)
    avg_inference_time = total_inference_time / len(inference_times) if inference_times else 0

    # 打印统计信息
    print("\n" + "=" * 70)
    print("批量生成完成 - 统计信息")
    print("=" * 70)
    print(f"总文本数量:       15 个")
    print(f"成功生成:         {success_count} 个")
    print(f"失败:             {fail_count} 个")
    print(f"使用音色:         ardi (男声1, 5个) | wibowo (男声2, 5个) | gadis (女声, 5个)")
    print("-" * 70)
    print(f"模型加载耗时:     {load_time:.2f} 秒")
    print(f"总推理耗时:       {total_inference_time:.2f} 秒")
    print(f"平均推理耗时:     {avg_inference_time:.3f} 秒/个")
    print(f"总运行时间:       {total_time:.2f} 秒")
    print("-" * 70)
    if inference_times:
        print(f"最快推理:         {min(inference_times):.3f} 秒")
        print(f"最慢推理:         {max(inference_times):.3f} 秒")
    print("=" * 70)
    print(f"\n所有音频文件已保存到: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    main()
