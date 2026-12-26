"""统一启动引导：把 pip 安装的 NVIDIA 运行库 DLL 目录挂进进程，之后才能用 GPU。"""
import os
import sys
import glob

_PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime", "python", "Lib", "site-packages", "nvidia")


def register_cuda_dlls():
    added = []
    if not os.path.isdir(_PKG):
        return added
    for sub in ("cublas", "cudnn", "cuda_nvrtc"):
        for d in glob.glob(os.path.join(_PKG, sub, "*")):
            bin_dir = os.path.join(d, "bin")
            target = bin_dir if os.path.isdir(bin_dir) else d
            if os.path.isdir(target):
                try:
                    os.add_dll_directory(target)
                    added.append(target)
                except OSError:
                    pass
    # 兼容部分旧版 ctranslate2 走 PATH 查找
    if added:
        os.environ["PATH"] = os.pathsep.join(added) + os.pathsep + os.environ.get("PATH", "")
    return added


if __name__ == "__main__":
    dirs = register_cuda_dlls()
    print("已注册 DLL 目录:", len(dirs))
    for d in dirs:
        print("  ", d)
    import ctranslate2
    print("ctranslate2:", ctranslate2.__version__)
    print("CUDA 设备数:", ctranslate2.get_cuda_device_count())
    try:
        print("支持的计算类型:", ctranslate2.get_supported_compute_types("cuda"))
    except Exception as e:
        print("查询计算类型失败:", e)
