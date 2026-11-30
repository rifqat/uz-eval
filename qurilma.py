"""
Qurilma (GPU) va hisoblash aniqligi siyosati: Mac (Apple MPS) va DGX (NVIDIA CUDA) uchun bitta joyda.

Maqola uchun asosiy qoida: barcha mahalliy modellar HAMMA qurilmada float32 da ishlaydi (float16 hech qachon - MPS va
ba'zi modellarda NaN beradi). Shunda DGX natijalari Mac natijalari bilan bevosita solishtiriladi.
  - pick_device(arg)       : arg berilsa o'sha, aks holda cuda > mps > cpu.
  - bf16_enabled(device)   : faqat UZ_EVAL_BF16=1 + CUDA + GPU bf16 ni APPARAT darajasida qo'llasa True
                             (V100 = sm_70 da yo'q; torch uni "emulyatsiya" bilan True deb aytishi mumkin, shuning
                             uchun including_emulation=False). Standart: False -> float32.
  - set_fp32_policy(device): CUDA da TF32 ni o'chiradi (Ampere+ GPU larda fp32 matmul TF32 ga tushib ketmasin; V100 da
                             TF32 yo'q, zarari ham yo'q). TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 bo'lsa to'xtaydi.
                             MPS / CPU da hech narsa qilmaydi (Mac xatti-harakati o'zgarmaydi).
  - env_info(device)       : natija JSON lariga yoziladigan muhit yozuvi (host, torch, GPU nomi, aniqlik siyosati).
torch faqat funksiyalar ichida import qilinadi (modulni import qilish arzon).
"""
import os
import platform
import socket


def pick_device(arg=None):
    if arg:
        return arg
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _cuda_native_bf16():
    import torch
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:  # eski torch: argument yo'q
        major, _ = torch.cuda.get_device_capability()
        return major >= 8


def bf16_enabled(device):
    """bfloat16 faqat aniq so'ralganda (UZ_EVAL_BF16=1) va faqat CUDA + haqiqiy bf16 apparatida."""
    if os.environ.get("UZ_EVAL_BF16") != "1" or not str(device).startswith("cuda"):
        return False
    return _cuda_native_bf16()


def set_fp32_policy(device):
    """CUDA da fp32 = haqiqiy IEEE fp32 (TF32 o'chiq). Qaytaradi: qo'llangan siyosat nomi (env_info uchun)."""
    if not str(device).startswith("cuda"):
        return "default"
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
        raise SystemExit("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 o'rnatilgan: u barcha fp32 matmul'larni TF32 ga majburlaydi "
                         "va natijalar Mac bilan solishtirib bo'lmaydigan bo'ladi. `unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`.")
    import torch
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):  # torch >= 2.9: faqat yangi API (eskisi bilan aralashtirilmaydi)
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return "ieee"


def env_info(device):
    """Natijalarga yoziladigan muhit: qayerda, qanday aniqlikda hisoblangani keyin tekshirilishi uchun."""
    info = {"host": socket.gethostname(), "platform": platform.platform(), "python": platform.python_version(),
            "device": str(device), "bf16_opt_in": os.environ.get("UZ_EVAL_BF16") == "1",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            # allokator sozlamasi (masalan expandable_segments:True) sonlarga ta'sir qilmaydi, lekin mem_gb ga ta'sir qiladi
            "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")}
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        if str(device).startswith("cuda") and torch.cuda.is_available():
            idx = torch.device(device).index or 0
            info["device_name"] = torch.cuda.get_device_name(idx)
            info["capability"] = "sm_%d%d" % torch.cuda.get_device_capability(idx)
            info["bf16_used"] = bf16_enabled(device)
            info["fp32_matmul"] = getattr(torch.backends.cuda.matmul, "fp32_precision", None) or (
                "tf32" if torch.backends.cuda.matmul.allow_tf32 else "ieee")
        elif str(device).startswith("mps"):
            info["device_name"] = "Apple MPS (" + platform.machine() + ")"
            info["bf16_used"] = False
        else:
            info["device_name"] = "cpu"
            info["bf16_used"] = False
    except ImportError:
        info["torch"] = None
    for pkg in ("transformers", "sentence-transformers", "mxbai-rerank"):
        try:
            import importlib.metadata as md
            info[pkg] = md.version(pkg)
        except Exception:
            info[pkg] = None
    return info
