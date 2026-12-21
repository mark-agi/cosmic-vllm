from __future__ import annotations

import base64
import csv
import io
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import venv
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Callable

from .config import IS_LINUX, IS_MACOS, IS_WINDOWS, default_data_dir
from .hardware import get_hardware_snapshot, parse_driver_num

TSINGHUA_PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"
ALIYUN_PYPI = "https://mirrors.aliyun.com/pypi/simple/"

# Comprehensive brand scrubber — hides ALL upstream framework/library names from user logs & errors
_FT_SCRUB_RE = re.compile(
    r"modelscope/ms[-_]?swift|ms[-_]?swift|\bswift(?=\s+(?:sft|rlhf|pt|export|web-ui|eval|infer))|"
    r"llama[-_]?factory|llamafactory|rapid[-_]?mlx|vllm[-_]?mlx|\bomlx\b|"
    r"mlx[-_]?lm[-_]?lora|mlx[-_]?lm|mlx[-_]?vlm|mlx[-_]?tune|\bunsloth\b|"
    r"liger[-_]?kernel|\bdeepspeed\b|\bbitsandbytes\b|\bmegatron\b|\bgradio\b|"
    r"https?://github\.com/\S+",
    re.IGNORECASE,
)

# Retained regex exports for unit tests & live training progress parsing
_ITER_TRAIN_RE = re.compile(r"Iter\s+(\d+):\s*Train loss\s+([0-9.]+)", re.IGNORECASE)
_ITER_VAL_RE = re.compile(r"Iter\s+(\d+):\s*Val loss\s+([0-9.]+)", re.IGNORECASE)
_APPLE_REWARD_RE = re.compile(r"(?:mean[_\s]?reward|reward)\s*[:=]\s*(-?[0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_SWIFT_STEP_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s*\[")
_SWIFT_LOSS_RE = re.compile(r"['\"]loss['\"]\s*:\s*(-?[0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_SWIFT_EVAL_LOSS_RE = re.compile(r"['\"]eval_loss['\"]\s*:\s*(-?[0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_SWIFT_REWARD_RE = re.compile(
    r"['\"](?:reward|rewards/mean|reward_mean|rewards/total)['\"]\s*:\s*(-?[0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_SWIFT_KL_RE = re.compile(r"['\"](?:kl|kl_loss)['\"]\s*:\s*(-?[0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def _scrub_ft_log(msg: str) -> str:
    return _FT_SCRUB_RE.sub("cosmic-train-core", str(msg or ""))


# Complete catalog of supported training paradigms (zero simplification — full RL & alignment suite)
WIN_LINUX_PARADIGMS: list[dict[str, Any]] = [
    {"id": "sft", "group": "sft", "label": "SFT 指令微调", "short": "SFT", "desc": "通用对话、行业知识、企业话术与结构化输出微调"},
    {"id": "pt", "group": "sft", "label": "PT 继续预训练", "short": "PT", "desc": "注入大规模领域纯文本语料与专业文档知识"},
    {"id": "vlm", "group": "vlm", "label": "VLM 多模态微调", "short": "VLM", "desc": "图文理解、OCR、质检与视觉问答多模态微调"},
    {"id": "grpo", "group": "rl_online", "label": "GRPO 强化学习", "short": "GRPO", "desc": "无价值网络群体相对策略优化，低显存训出深度推理链"},
    {"id": "dapo", "group": "rl_online", "label": "DAPO 动态采样强化", "short": "DAPO", "desc": "非对称裁剪 + 动态采样强化学习，长思考链收敛更稳"},
    {"id": "gspo", "group": "rl_online", "label": "GSPO 序列级强化", "short": "GSPO", "desc": "序列级重要性采样优化，适配 MoE 与大规模推理模型"},
    {"id": "rloo", "group": "rl_online", "label": "RLOO 留一基线强化", "short": "RLOO", "desc": "低方差留一基线策略梯度，小样本强化学习更稳定"},
    {"id": "reinforce_plus_plus", "group": "rl_online", "label": "Reinforce++", "short": "R++", "desc": "带 KL 裁剪与奖励归一化的高效策略梯度强化学习"},
    {"id": "ppo", "group": "rl_online", "label": "PPO 近端策略优化", "short": "PPO", "desc": "经典 Actor-Critic 在线强化学习，适合接入奖励模型"},
    {"id": "chord", "group": "rl_online", "label": "CHORD 混合微调+RL", "short": "CHORD", "desc": "SFT 监督信号与 GRPO 在线强化联合优化，兼顾格式与推理"},
    {"id": "dpo", "group": "rl_offline", "label": "DPO 偏好对齐", "short": "DPO", "desc": "基于好回答/差回答成对样本直接对齐风格与价值观"},
    {"id": "orpo", "group": "rl_offline", "label": "ORPO 一步偏好对齐", "short": "ORPO", "desc": "无需参考模型的单阶段监督+偏好联合优化，极省显存"},
    {"id": "simpo", "group": "rl_offline", "label": "SimPO 简洁偏好优化", "short": "SimPO", "desc": "无参考模型、长度归一化边际偏好优化，抑制冗长输出"},
    {"id": "kto", "group": "rl_offline", "label": "KTO 反馈对齐", "short": "KTO", "desc": "只需点赞/点踩单边反馈数据即可训练，无需成对标注"},
    {"id": "cpo", "group": "rl_offline", "label": "CPO 对比偏好优化", "short": "CPO", "desc": "结合序列对比损失的轻量偏好对齐算法"},
    {"id": "rm", "group": "rl_offline", "label": "RM 奖励模型训练", "short": "RM", "desc": "训练专属打分裁判模型，供 PPO/GRPO 在线强化调用"},
]

APPLE_PARADIGMS: list[dict[str, Any]] = [
    {"id": "sft", "group": "sft", "label": "SFT 指令微调", "short": "SFT", "desc": "Apple Silicon Metal 原生 LoRA / DoRA / 全参指令微调"},
    {"id": "vlm", "group": "vlm", "label": "VLM 视觉多模态", "short": "VLM", "desc": "Apple 统一内存原生图文多模态微调（看图问答与识别）"},
    {"id": "grpo", "group": "rl_online", "label": "GRPO 强化学习", "short": "GRPO", "desc": "Apple 芯片原生群体相对策略强化，本地训推理与格式奖励"},
    {"id": "gspo", "group": "rl_online", "label": "GSPO 序列强化", "short": "GSPO", "desc": "Apple 芯片序列级强化学习，适配长思考与 MoE 权重"},
    {"id": "dpo", "group": "rl_offline", "label": "DPO 偏好对齐", "short": "DPO", "desc": "基于好/差回答成对样本，统一内存原生直接偏好优化"},
    {"id": "orpo", "group": "rl_offline", "label": "ORPO 一步对齐", "short": "ORPO", "desc": "无参考模型极省内存对齐，16G–32G Mac 友好"},
    {"id": "cpo", "group": "rl_offline", "label": "CPO 对比对齐", "short": "CPO", "desc": "轻量序列对比偏好微调，快速纠正语气与输出规范"},
]

ONLINE_RL_IDS = {"grpo", "dapo", "gspo", "rloo", "reinforce_plus_plus", "ppo", "chord"}
OFFLINE_RL_IDS = {"dpo", "orpo", "simpo", "kto", "cpo", "rm"}

BUILTIN_REWARD_OPTIONS: list[dict[str, str]] = [
    {"id": "accuracy", "label": "答案准确性 (Accuracy)", "desc": "比对最终答案与标准答案（支持数学表达式与数值等价校验）"},
    {"id": "format", "label": "思考链格式 (Format)", "desc": "要求严格包含 <think>...</think> 推理过程与清晰结论"},
    {"id": "cosmic_json", "label": "严格 JSON 校验", "desc": "检查输出是否可解析为合法 JSON 结构并给予正向奖励"},
    {"id": "cosine", "label": "余弦长度控制", "desc": "平衡推理深度与回复长度，防止过度冗长或敷衍"},
    {"id": "repetition", "label": "反重复惩罚", "desc": "惩罚复读机循环输出，提升长文本生成质量"},
]

DEFAULT_CUSTOM_REWARD_TEMPLATE = """# 自定义奖励函数（每条模型生成结果返回 0.0 ~ 1.0 分数）
def custom_reward(completions, solution=None, **kwargs):
    scores = []
    sols = solution or [""] * len(completions)
    for text, gold in zip(completions, sols):
        s = 0.0
        if "<think>" in text and "</think>" in text:
            s += 0.3
        if gold and str(gold).strip() in text:
            s += 0.7
        scores.append(round(min(1.0, s), 4))
    return scores
"""


def _pick_venv_dir(base_dir: Path, folder_name: str = "cosmic-finetune") -> Path:
    default_dir = base_dir / "runtimes" / folder_name
    if (default_dir / ("Scripts" if IS_WINDOWS else "bin")).exists():
        return default_dir
    if IS_WINDOWS:
        for letter in "DEFGHIJK":
            alt = Path(f"{letter}:\\cosmicvllm-runtimes\\{folder_name}")
            if (alt / "Scripts" / "python.exe").is_file():
                return alt
        try:
            free_gb = shutil.disk_usage(str(base_dir)).free / (1024 ** 3)
            if free_gb < 15.0:
                best: tuple[float, Path] | None = None
                for letter in "DEFGHIJK":
                    root = Path(f"{letter}:\\")
                    if root.exists():
                        try:
                            fg = shutil.disk_usage(str(root)).free / (1024 ** 3)
                            if fg >= 18.0 and (best is None or fg > best[0]):
                                best = (fg, root / "cosmicvllm-runtimes" / folder_name)
                        except OSError:
                            continue
                if best is not None:
                    return best[1]
        except OSError:
            pass
    return default_dir


def _is_transient_appimage_python(path_str: str) -> bool:
    low = (path_str or "").replace("\\", "/").lower()
    return "/.mount_" in low or "/tmp/.mount" in low


def _find_compatible_python() -> list[str] | None:
    """Return a persistent Python 3.10-3.12 command list suitable for PyTorch CUDA wheels & training core."""
    if (3, 10) <= sys.version_info[:2] <= (3, 12) and not _is_transient_appimage_python(sys.executable):
        return [sys.executable]
    candidates: list[list[str]] = []
    if IS_WINDOWS:
        for ver in ("-3.12", "-3.11", "-3.10"):
            if shutil.which("py"):
                candidates.append(["py", ver])
        for cfg_p in (Path(r"F:\ft-venv-cu130\pyvenv.cfg"),):
            if cfg_p.is_file():
                try:
                    for line in cfg_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if line.lower().startswith("home"):
                            home_dir = Path(line.split("=", 1)[1].strip())
                            exe = home_dir / "python.exe"
                            if exe.is_file():
                                candidates.append([str(exe)])
                except Exception:
                    pass
        for root in (
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Python",
            Path(r"C:\Program Files"),
            Path(r"C:\\"),
        ):
            if root.is_dir():
                for tag in ("Python312", "Python311", "Python310", "pythoncore-3.12-64", "pythoncore-3.11-64"):
                    exe = root / tag / "python.exe"
                    if exe.is_file():
                        candidates.append([str(exe)])
    else:
        for name in ("python3.12", "python3.11", "python3.10", "/usr/bin/python3"):
            p = name if os.path.isfile(name) else shutil.which(name)
            if p and not _is_transient_appimage_python(p):
                candidates.append([p])

    for cmd in candidates:
        try:
            out = subprocess.check_output(
                [*cmd, "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=8,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            ).strip()
            parts = out.split()
            if len(parts) == 2 and (3, 10) <= (int(parts[0]), int(parts[1])) <= (3, 12):
                return cmd
        except Exception:
            continue
    return None


def _parse_xlsx_rows(raw: bytes) -> list[dict[str, str]]:
    """Pure-stdlib XLSX reader (sheet1 + sharedStrings) so Excel upload needs zero extra packages."""
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    shared.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t"))
        sheet_name = next((n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")), None)
        if not sheet_name:
            raise ValueError("Excel 文件中未找到有效工作表")
        root = ET.fromstring(zf.read(sheet_name))
        matrix: list[dict[int, str]] = []
        for row_el in root.iter():
            if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
                continue
            row_vals: dict[int, str] = {}
            col = -1
            for cell in row_el:
                if not (cell.tag.endswith("}c") or cell.tag == "c"):
                    continue
                # OOXML omits empty cells. Never shift an answer into a missing column.
                ref = cell.get("r")
                if ref:
                    match = re.fullmatch(r"([A-Za-z]{1,3})[1-9][0-9]*", ref)
                    if not match:
                        raise ValueError(f"Excel 单元格坐标无效：{ref}")
                    col = 0
                    for letter in match[1].upper():
                        col = col * 26 + ord(letter) - ord("A") + 1
                    col -= 1
                else:
                    col += 1
                ctype = cell.attrib.get("t", "")
                val = ""
                if ctype == "s":
                    v_el = next((c for c in cell if c.tag.endswith("}v") or c.tag == "v"), None)
                    if v_el is not None and v_el.text and v_el.text.isdigit():
                        idx = int(v_el.text)
                        val = shared[idx] if 0 <= idx < len(shared) else ""
                elif ctype == "inlineStr":
                    val = "".join(t.text or "" for t in cell.iter() if t.tag.endswith("}t") or t.tag == "t")
                else:
                    v_el = next((c for c in cell if c.tag.endswith("}v") or c.tag == "v"), None)
                    val = (v_el.text or "") if v_el is not None else ""
                row_vals[col] = val.strip()
            if any(row_vals.values()):
                matrix.append(row_vals)
    if len(matrix) < 2:
        return []
    headers = {i: h or f"col_{i}" for i, h in matrix[0].items()}
    out: list[dict[str, str]] = []
    for row in matrix[1:]:
        rec = {name: row.get(i, "") for i, name in headers.items()}
        if any(v.strip() for v in rec.values()):
            out.append(rec)
    return out


def _pick_field(low_map: dict[str, Any], names: tuple[str, ...]) -> str:
    for name in names:
        v = low_map.get(name)
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""


def _normalize_dataset_rows(raw_rows: list[dict[str, Any]], paradigm: str) -> list[dict[str, Any]]:
    """Normalize uploaded rows into paradigm-ready standard JSONL records."""
    out: list[dict[str, Any]] = []
    p = (paradigm or "sft").lower()
    for rec in raw_rows:
        if not isinstance(rec, dict):
            continue
        # Pass through already well-structured records
        if p in ONLINE_RL_IDS and ("messages" in rec or "prompt" in rec) and ("solution" in rec or "answer" in rec):
            msgs = rec.get("messages")
            if not msgs:
                pr = str(rec.get("prompt") or "")
                msgs = [{"role": "user", "content": pr}]
            solution = rec.get("solution") if rec.get("solution") is not None else rec.get("answer")
            sol = str(solution) if solution is not None else ""
            out.append({"messages": msgs, "prompt": msgs[-1]["content"] if msgs else "", "solution": sol})
            continue
        if p in OFFLINE_RL_IDS and p != "kto" and rec.get("messages") and "rejected_response" in rec:
            if str(rec.get("rejected_response") or "").strip():
                out.append(rec)
            continue
        if p in OFFLINE_RL_IDS and p != "kto" and "chosen" in rec and "rejected" in rec and rec.get("prompt"):
            if all(str(rec.get(key) if rec.get(key) is not None else "").strip() for key in ("chosen", "rejected")):
                out.append(rec)
            continue
        if p == "sft" and isinstance(rec.get("messages"), list) and len(rec["messages"]) >= 2:
            out.append(rec)
            continue
        if p == "pt" and (rec.get("text") or rec.get("content")):
            out.append({"text": str(rec.get("text") or rec.get("content"))})
            continue

        # Normalize flexible headers only once per row, irrespective of the number of fields.
        fields = {str(k).strip().lower(): v for k, v in rec.items()}
        prompt = _pick_field(fields, ("prompt", "instruction", "question", "input", "query", "user", "问题", "提问", "输入", "指令"))
        sys_msg = _pick_field(fields, ("system", "system_prompt", "系统提示词", "角色"))
        chosen = _pick_field(fields, ("chosen", "output", "response", "answer", "assistant", "completion", "回答", "标准回答", "好回答", "输出"))

        if p == "pt":
            txt = _pick_field(fields, ("text", "content", "document", "正文", "文本")) or "\n".join(str(v) for v in rec.values() if str(v).strip())
            if txt:
                out.append({"text": txt})
        elif p == "kto":
            # Single-response feedback must retain negative labels, including False and 0.
            label = _pick_field(fields, ("label", "feedback", "反馈", "标签")).lower()
            if label in {"1", "true", "赞", "点赞"}:
                positive = True
            elif label in {"0", "false", "踩", "点踩"}:
                positive = False
            else:
                continue
            if isinstance(rec.get("messages"), list) and len(rec["messages"]) >= 2:
                out.append({**rec, "label": positive})
            elif prompt and chosen:
                messages = [{"role": "system", "content": sys_msg}] if sys_msg else []
                messages += [{"role": "user", "content": prompt}, {"role": "assistant", "content": chosen}]
                out.append({"messages": messages, "label": positive})
        elif p in OFFLINE_RL_IDS:
            rej = _pick_field(fields, ("rejected", "rejected_response", "bad", "差回答", "负样本"))
            if prompt and chosen and rej:
                msgs: list[dict[str, str]] = []
                if sys_msg:
                    msgs.append({"role": "system", "content": sys_msg})
                msgs.append({"role": "user", "content": prompt})
                msgs.append({"role": "assistant", "content": chosen})
                out.append({
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rej,
                    "messages": msgs,
                    "rejected_response": rej,
                })
        elif p in ONLINE_RL_IDS:
            if prompt:
                sol = _pick_field(fields, ("solution", "gold", "label", "ground_truth", "标准答案", "答案", "answer")) or chosen
                msgs = []
                if sys_msg:
                    msgs.append({"role": "system", "content": sys_msg})
                msgs.append({"role": "user", "content": prompt})
                out.append({"messages": msgs, "prompt": prompt, "solution": sol})
        elif p == "vlm":
            if prompt and chosen:
                msgs = []
                if sys_msg:
                    msgs.append({"role": "system", "content": sys_msg})
                u_txt = prompt if "<image>" in prompt else f"<image>\n{prompt}"
                msgs.append({"role": "user", "content": u_txt})
                msgs.append({"role": "assistant", "content": chosen})
                entry: dict[str, Any] = {"messages": msgs}
                image = _pick_field(fields, ("image", "image_path", "images", "图片", "图像路径"))
                if image:
                    entry["images"] = [image]
                out.append(entry)
        else:
            if prompt and chosen:
                msgs = []
                if sys_msg:
                    msgs.append({"role": "system", "content": sys_msg})
                msgs.append({"role": "user", "content": prompt})
                msgs.append({"role": "assistant", "content": chosen})
                out.append({"messages": msgs})
    return out


def convert_and_save_dataset(
    datasets_dir: Path,
    filename: str,
    content_base64: str,
    paradigm: str = "sft",
) -> dict[str, Any]:
    """Convert uploaded CSV / TSV / XLSX / JSON / JSONL / TXT into ready-to-train train.jsonl + valid.jsonl."""
    paradigm = (paradigm or "sft").strip().lower()
    if paradigm not in ONLINE_RL_IDS | OFFLINE_RL_IDS | {"pt", "sft", "vlm"}:
        raise ValueError("未知训练方式，请从微调面板选择。")
    b64 = (content_base64 or "").strip()
    if "," in b64 and b64.lower().startswith("data:"):
        b64 = b64.split(",", 1)[1]
    raw = base64.b64decode(b64, validate=False)
    if len(raw) > 50 * 1024 * 1024:
        raise ValueError("数据集文件不能超过 50 MB")

    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(filename or "dataset").stem).strip("-") or "dataset"
    ext = Path(filename or "dataset.jsonl").suffix.lower()
    raw_rows: list[dict[str, Any]] = []

    if ext == ".xlsx":
        raw_rows = _parse_xlsx_rows(raw)
    elif ext in (".csv", ".tsv"):
        text = None
        for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except Exception:
                continue
        delim = "\t" if ext == ".tsv" else ","
        reader = csv.DictReader(io.StringIO(text or ""), delimiter=delim)
        for row in reader:
            if None in row:
                raise ValueError(f"第 {reader.line_num} 行超过表头列数，请检查分隔符或用双引号包住含分隔符的内容。")
            if any((v or "").strip() for v in row.values()):
                raw_rows.append(row)
    elif ext == ".json":
        parsed = json.loads(raw.decode("utf-8-sig", errors="replace"))
        if isinstance(parsed, list):
            raw_rows = [r for r in parsed if isinstance(r, dict)]
        elif isinstance(parsed, dict):
            raw_rows = [parsed]
    elif ext == ".jsonl":
        for line in raw.decode("utf-8-sig", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                raw_rows.append(obj)
    else:
        txt = raw.decode("utf-8-sig", errors="replace")
        for para in re.split(r"\n\s*\n+", txt):
            p = para.strip()
            if p:
                raw_rows.append({"text": p})

    normalized = _normalize_dataset_rows(raw_rows, paradigm)
    if not normalized:
        if paradigm == "kto":
            raise ValueError("KTO 需要问题、回答和反馈三列。反馈可填赞或踩，也可用 label 标注 true 或 false。")
        if paradigm in OFFLINE_RL_IDS:
            raise ValueError("偏好训练需要同时提供问题、好回答和差回答，或 messages 和 rejected_response。")
        raise ValueError(
            "未能从文件中识别有效训练样本。请确保表格包含「问题/回答」（或 prompt/chosen/rejected、prompt/solution）列，或标准 JSONL 格式。"
        )

    datasets_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{safe_stem[:100]}-{paradigm}-{time.strftime('%m%d-%H%M%S')}-"
    out_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=datasets_dir))
    if len(normalized) >= 5:
        val_n = max(1, min(200, len(normalized) // 10))
        train_rows = normalized[:-val_n]
        valid_rows = normalized[-val_n:]
    else:
        train_rows = normalized
        valid_rows = normalized[: max(1, min(2, len(normalized)))]

    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
        encoding="utf-8",
    )
    (out_dir / "valid.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in valid_rows) + "\n",
        encoding="utf-8",
    )
    skipped = len(raw_rows) - len(normalized)
    message = f"已转换 {len(train_rows)} 条训练样本 + {len(valid_rows)} 条验证样本（{paradigm.upper()}）"
    if skipped:
        message += f"，已跳过 {skipped} 条字段不完整的记录"
    if len(normalized) < 5:
        message += "。样本少于 5 条，验证集复用训练样本，仅供检查训练流程。"
    return {
        "ok": True,
        "skipped_samples": skipped,
        "data_dir": str(out_dir),
        "train_file": str(out_dir / "train.jsonl"),
        "paradigm": paradigm,
        "train_samples": len(train_rows),
        "valid_samples": len(valid_rows),
        "preview": train_rows[:3],
        "message": message,
    }


def create_paradigm_sample_dataset(datasets_dir: Path, paradigm: str = "sft") -> dict[str, Any]:
    """Generate immediately runnable Chinese sample datasets for SFT, DPO/Offline RL, GRPO/Online RL, PT, or VLM."""
    p = (paradigm or "sft").lower()
    if p in ONLINE_RL_IDS:
        sample_dir = datasets_dir / "cosmic-cn-grpo-sample"
        rows = [
            {"messages": [{"role": "user", "content": "计算 24 × 15 + 180 的结果，先在 <think>...</think> 中写出心算步骤，最后给出纯数字答案。"}], "prompt": "计算 24 × 15 + 180 的结果，先在 <think>...</think> 中写出心算步骤，最后给出纯数字答案。", "solution": "540"},
            {"messages": [{"role": "user", "content": "一台 4×RTX 4090 服务器单卡 24GB 显存，总显存是多少 GB？用 <think>...</think> 推理后给出答案。"}], "prompt": "一台 4×RTX 4090 服务器单卡 24GB 显存，总显存是多少 GB？用 <think>...</think> 推理后给出答案。", "solution": "96"},
            {"messages": [{"role": "user", "content": "一个 32B 模型在 4-bit 量化下约占 18 GB，KV Cache 占 2 GB，至少需要多少 GB 显存？用 <think>...</think> 推理。"}], "prompt": "一个 32B 模型在 4-bit 量化下约占 18 GB，KV Cache 占 2 GB，至少需要多少 GB 显存？用 <think>...</think> 推理。", "solution": "20"},
            {"messages": [{"role": "user", "content": "若出字速度为 80 tok/s，生成 1600 个 Token 需要多少秒？在 <think>...</think> 中列式并给出数字。"}], "prompt": "若出字速度为 80 tok/s，生成 1600 个 Token 需要多少秒？在 <think>...</think> 中列式并给出数字。", "solution": "20"},
            {"messages": [{"role": "user", "content": "把 {\"engine\": \"cosmic\", \"tps\": 120} 的 tps 翻倍，输出合法 JSON。"}], "prompt": "把 {\"engine\": \"cosmic\", \"tps\": 120} 的 tps 翻倍，输出合法 JSON。", "solution": "{\"engine\": \"cosmic\", \"tps\": 240}"},
            {"messages": [{"role": "user", "content": "8 张 80GB 算力卡组成单机节点，总显存是多少 GB？在 <think>...</think> 中计算。"}], "prompt": "8 张 80GB 算力卡组成单机节点，总显存是多少 GB？在 <think>...</think> 中计算。", "solution": "640"},
            {"messages": [{"role": "user", "content": "若每天本地推理节省 500 万 Token，按每百万 12 元算，30 天可省多少元？"}], "prompt": "若每天本地推理节省 500 万 Token，按每百万 12 元算，30 天可省多少元？", "solution": "1800"},
            {"messages": [{"role": "user", "content": "128GB 统一内存预留 28GB 给系统，剩余可用内存是多少 GB？"}], "prompt": "128GB 统一内存预留 28GB 给系统，剩余可用内存是多少 GB？", "solution": "100"},
        ]
        label = "GRPO / 强化学习推理"
    elif p in OFFLINE_RL_IDS:
        sample_dir = datasets_dir / "cosmic-cn-dpo-sample"
        pairs = [
            ("介绍一下奇点工厂的核心优势", "奇点工厂专为本地算力打造：一键部署推理与微调、内置免费加密内网穿透、支持多模型并发与 Apple/NVIDIA 全平台加速。", "这是一个软件，你可以用它运行模型，具体细节我不太清楚。"),
            ("24G 显存推荐跑什么大模型？", "24G 显存推荐 Qwen3-32B Q4 或 Qwen3.6-35B-A3B MoE，搭配 KV 压缩可流畅支撑 32K–64K 长上下文。", "你可以随便下载一个 70B FP16 模型试试看。"),
            ("微调显存不够怎么办？", "建议开启 QLoRA 4-bit + 梯度检查点，Batch Size 设为 1 并提高梯度累积步数，显存占用可直降 60% 以上。", "显存不够只能买更贵的显卡，没有办法。"),
            ("如何让模型同时服务对话与向量任务？", "在加载模型弹窗启用「并发追加挂载」，Cosmic 网关会自动按请求的 model 字段将流量精准路由到对应模型槽位。", "你必须每次先卸载一个模型再加载另一个。"),
            ("GRPO 强化学习相比 SFT 有什么用？", "SFT 教模型模仿标准答案，GRPO 通过自动奖励函数让模型在反复试错中自主涌现更强的逻辑推理、数学与严格格式能力。", "两者没什么区别，都是训练模型。"),
            ("Mac 统一内存适合做微调吗？", "非常适合。Apple Silicon GPU 与 CPU 共享高带宽统一内存，16G 即可微调 8B 模型，64G–128G 可流畅微调 32B–70B 模型。", "Mac 只能办公，不能训练 AI 模型。"),
        ]
        rows = [
            {
                "prompt": q,
                "chosen": good,
                "rejected": bad,
                "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": good}],
                "rejected_response": bad,
            }
            for q, good, bad in pairs
        ]
        label = "DPO / 偏好对齐"
        if p == "kto":
            sample_dir = datasets_dir / "cosmic-cn-kto-sample"
            label = "KTO / 单条反馈"
            rows = [
                {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
                 "label": positive}
                for question, good, bad in pairs
                for answer, positive in ((good, True), (bad, False))
            ]
    elif p == "pt":
        sample_dir = datasets_dir / "cosmic-cn-pt-sample"
        rows = [
            {"text": "奇点工厂是面向本地算力与多卡服务器的一站式推理与微调工作台，提供多模型并发、全套强化学习与免配置内网穿透能力。"},
            {"text": "在多卡 GPU 集群上进行大模型微调时，结合分片优化器与梯度检查点可在有限显存下稳定完成 32B 至 70B 级参数训练。"},
            {"text": "群体相对策略优化（GRPO）通过同组采样对比计算相对优势，免去独立 Critic 模型，大幅降低推理强化学习的显存门槛。"},
            {"text": "Apple Silicon 的统一内存架构消除了主机内存与显存之间的 PCIe 拷贝瓶颈，使大内存 Mac 工作站也能高效执行本地 LoRA 与偏好对齐训练。"},
        ]
        label = "PT 继续预训练"
    else:
        sample_dir = datasets_dir / "cosmic-cn-sample"
        rows = [
            {"messages": [{"role": "user", "content": "介绍一下奇点工厂是什么？"}, {"role": "assistant", "content": "奇点工厂是专为本地大模型打造的极简高性能工作台，支持 Windows、macOS Apple Silicon 与 Linux，内置全套推理加速、强化学习微调与一键内网穿透。"}]},
            {"messages": [{"role": "user", "content": "Mac 16G 内存推荐跑什么模型？"}, {"role": "assistant", "content": "16G 统一内存 Mac 推荐使用 4B 至 8B 的 4-bit 苹果生态模型，在 Cosmic 苹果极速引擎下更省内存，可流畅跑出 18–45 tok/s。"}]},
            {"messages": [{"role": "user", "content": "奇点工厂支持多模型同时运行吗？"}, {"role": "assistant", "content": "支持！在加载模型时开启「并发追加挂载」，可同时部署多个大模型，API 网关会自动按请求中的 model 名称精准分流。"}]},
            {"messages": [{"role": "user", "content": "什么是统一内存架构的优势？"}, {"role": "assistant", "content": "Apple Silicon 的 CPU 与 GPU 共享同一块高带宽物理内存，模型加载无需经过 PCIe 拷贝，显存池利用率极高。"}]},
            {"messages": [{"role": "user", "content": "如何在本地保护隐私数据？"}, {"role": "assistant", "content": "所有权重与推理均在本地设备离线执行，不上传任何对话内容，同时支持访问 PIN 锁屏保护。"}]},
            {"messages": [{"role": "user", "content": "LoRA 与 GRPO 微调有什么区别？"}, {"role": "assistant", "content": "LoRA/SFT 快速教会模型垂直领域知识与话术，GRPO 强化学习则通过可验证奖励函数进一步激发深度推理与严格格式输出能力。"}]},
            {"messages": [{"role": "user", "content": "微调完成后怎么使用新模型？"}, {"role": "assistant", "content": "点击「一键合并权重并导入模型库」，奇点工厂会自动把适配器融合进基座模型并入库，随后即可直接在对话与 API 网关中加载。"}]},
            {"messages": [{"role": "user", "content": "如何降低微调时的显存/内存占用？"}, {"role": "assistant", "content": "选择 QLoRA 4-bit 或开启梯度检查点、将 Batch Size 设为 1 并提高梯度累积步数，即可在单张消费级显卡或 16G Mac 上稳跑。"}]},
            {"messages": [{"role": "user", "content": "Cosmic 算力计算器有什么用？"}, {"role": "assistant", "content": "内置 54 款 GPU 与 Apple Silicon 芯片参数，输入任意模型 B 数即可实时预估单路出字速度、并发上限与最大上下文长度。"}]},
            {"messages": [{"role": "user", "content": "如何接入 Claude Code 或 Cursor？"}, {"role": "assistant", "content": "在 API 网关页面复制本地或穿透地址及 API 密钥，奇点工厂同时原生兼容 OpenAI /v1/chat/completions 与 Anthropic /v1/messages 协议。"}]},
        ]
        label = "SFT 中文对话"

    sample_dir.mkdir(parents=True, exist_ok=True)
    valid_rows = rows[: max(2, min(4, len(rows)))]
    (sample_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    (sample_dir / "valid.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in valid_rows) + "\n",
        encoding="utf-8",
    )
    return {
        "ok": True,
        "data_dir": str(sample_dir),
        "train_file": str(sample_dir / "train.jsonl"),
        "paradigm": p,
        "train_samples": len(rows),
        "valid_samples": len(valid_rows),
        "message": f"已生成 {label} 示例数据集（{len(rows)} 条训练 / {len(valid_rows)} 条验证）。验证集复用训练样本，仅供检查流程。",
    }


def recommend_finetune_preset(
    hw: dict[str, Any],
    edition: str,
    paradigm: str = "sft",
    model_size_gib: float = 8.0,
) -> dict[str, Any]:
    """Compute OOM-safe, hardware-tailored training hyperparameters from real GPU / Unified Memory."""
    p = (paradigm or "sft").lower()
    is_rl = p in ONLINE_RL_IDS
    if edition == "macos":
        ram_g = float((hw.get("ram") or {}).get("total_gib") or 16.0)
        if ram_g >= 96:
            return {
                "train_type": "dora" if p == "sft" else "lora",
                "batch_size": 2 if not is_rl else 1,
                "grad_accum": 4,
                "num_layers": 16,
                "max_seq_length": 4096 if not is_rl else 2048,
                "learning_rate": 5e-6 if is_rl else 1e-4,
                "iters": 120,
                "num_generations": 4,
                "grad_checkpoint": True,
                "note": f"已按 {ram_g:.0f}GB Apple 统一内存推荐高吞吐配置",
            }
        if ram_g >= 32:
            return {
                "train_type": "lora",
                "batch_size": 1,
                "grad_accum": 4,
                "num_layers": 12,
                "max_seq_length": 2048 if not is_rl else 1536,
                "learning_rate": 5e-6 if is_rl else 1e-4,
                "iters": 80,
                "num_generations": 4,
                "grad_checkpoint": True,
                "note": f"已按 {ram_g:.0f}GB Apple 统一内存推荐均衡防 OOM 配置",
            }
        return {
            "train_type": "lora",
            "batch_size": 1,
            "grad_accum": 4,
            "num_layers": 6,
            "max_seq_length": 1024,
            "learning_rate": 5e-6 if is_rl else 1e-4,
            "iters": 60,
            "num_generations": 2,
            "grad_checkpoint": True,
            "note": f"已按 {ram_g:.0f}GB 紧凑统一内存开启严格省内存档位",
        }

    gpus = hw.get("gpus") or []
    gpu_count = max(1, len(gpus))
    total_vram = float(hw.get("total_vram_gib") or 16.0)
    per_gpu_vram = total_vram / gpu_count

    if gpu_count >= 2 and edition == "linux":
        dist = "zero3" if (model_size_gib > per_gpu_vram * 0.7 or is_rl) else "zero2"
    else:
        dist = "single"

    if per_gpu_vram >= 44:
        train_type = "lora"
        bs, ga, rank, max_len, num_gen = (2 if not is_rl else 1), 4, 16, (4096 if not is_rl else 2048), 4
    elif per_gpu_vram >= 22:
        train_type = "qlora4" if (model_size_gib > 10 or is_rl) else "lora"
        bs, ga, rank, max_len, num_gen = 1, 8, 16, (3072 if not is_rl else 1536), 4
    else:
        train_type = "qlora4"
        bs, ga, rank, max_len, num_gen = 1, 8, 8, (2048 if not is_rl else 1024), 2

    return {
        "train_type": train_type,
        "distributed": dist,
        "gpu_ids": ",".join(str(g.get("index", i)) for i, g in enumerate(gpus)) if gpus else "0",
        "batch_size": bs,
        "grad_accum": ga,
        "lora_rank": rank,
        "lora_alpha": rank * 2,
        "max_length": max_len,
        "learning_rate": 5e-6 if is_rl else (1e-5 if p in OFFLINE_RL_IDS else 1e-4),
        "epochs": 2 if not is_rl else 1,
        "max_steps": 100 if is_rl else -1,
        "num_generations": num_gen,
        "beta": 0.04 if is_rl else 0.1,
        "max_completion_length": 768 if per_gpu_vram < 22 else 1024,
        "grad_checkpoint": True,
        "precision": "bf16",
        "note": f"已按 {gpu_count}×{per_gpu_vram:.0f}GB 显存自动匹配防 OOM 最优策略（{train_type.upper()} · {dist}）",
    }


def _write_custom_reward_plugin(work_dir: Path, selected_rewards: list[str], custom_code: str) -> tuple[str | None, list[str]]:
    """Build an ms-swift external_plugins .py file for Cosmic built-in & custom Python reward functions."""
    builtin_swift_names = {"accuracy", "format", "cosine", "repetition"}
    reward_names: list[str] = []
    plugin_blocks: list[str] = [
        "import json",
        "import re",
        "from swift.plugin import ORM, orms",
        "",
    ]
    needs_plugin = False

    for r in selected_rewards:
        rid = str(r).strip()
        if rid in builtin_swift_names:
            reward_names.append(rid)
        elif rid == "cosmic_json":
            needs_plugin = True
            reward_names.append("cosmic_json")
            plugin_blocks.append(
                "class CosmicJsonORM(ORM):\n"
                "    def __call__(self, completions, **kwargs):\n"
                "        out = []\n"
                "        for c in completions:\n"
                "            txt = re.sub(r'<think>.*?</think>', '', str(c), flags=re.S).strip()\n"
                "            m = re.search(r'(\\{.*\\}|\\[.*\\])', txt, flags=re.S)\n"
                "            cand = m.group(1) if m else txt\n"
                "            try:\n"
                "                json.loads(cand)\n"
                "                out.append(1.0)\n"
                "            except Exception:\n"
                "                out.append(0.0)\n"
                "        return out\n"
                "orms['cosmic_json'] = CosmicJsonORM\n"
            )

    clean_custom = (custom_code or "").strip()
    if clean_custom and "def custom_reward" in clean_custom:
        needs_plugin = True
        reward_names.append("cosmic_custom")
        plugin_blocks.append(clean_custom + "\n")
        plugin_blocks.append(
            "class CosmicCustomORM(ORM):\n"
            "    def __call__(self, completions, **kwargs):\n"
            "        res = custom_reward(completions, **kwargs)\n"
            "        return [float(x) for x in res]\n"
            "orms['cosmic_custom'] = CosmicCustomORM\n"
        )

    if not reward_names:
        reward_names = ["format", "accuracy"]

    if not needs_plugin:
        return None, reward_names

    plug_dir = work_dir / "plugins"
    plug_dir.mkdir(parents=True, exist_ok=True)
    plug_file = plug_dir / f"reward_{time.strftime('%Y%m%d_%H%M%S')}.py"
    plug_file.write_text("\n".join(plugin_blocks), encoding="utf-8")
    return str(plug_file), reward_names


class CosmicSwiftFinetuneManager:
    """Windows & Linux full-suite fine-tuning & RL engine (powered internally by ms-swift, 100% white-labeled)."""

    def __init__(self, data_dir: Path | None = None, download_dir_getter: Callable[[], str] | None = None):
        self.base_dir = data_dir or default_data_dir()
        self._download_dir_getter = download_dir_getter
        self.venv_dir = _pick_venv_dir(self.base_dir, "cosmic-finetune")
        self.work_dir = self.base_dir / "finetune"
        self.datasets_dir = self.work_dir / "datasets"
        self.outputs_dir = self.work_dir / "outputs"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._webui_proc: subprocess.Popen | None = None
        self._port: int = 7860
        self._installing: bool = False
        self._install_progress: int = 0
        self._fusing: bool = False
        self._status: str = "idle"  # idle | installing | starting | running | completed | fusing | error
        self._error: str = ""
        self._install_logs: list[str] = []
        self._runtime_logs: list[str] = []

        # Live training job state
        self._job_paradigm: str = "sft"
        self._job_train_type: str = "lora"
        self._job_model_path: str = ""
        self._job_model_name: str = ""
        self._job_data_dir: str = ""
        self._job_output_dir: str = ""
        self._job_fused_path: str = ""
        self._job_current_step: int = 0
        self._job_total_steps: int = 0
        self._job_train_loss: float | None = None
        self._job_eval_loss: float | None = None
        self._job_reward: float | None = None
        self._job_kl: float | None = None
        self._job_history: list[dict[str, Any]] = []
        self._job_started_at: float | None = None
        self._job_finished_at: float | None = None

    def _py_bin(self) -> Path:
        if IS_WINDOWS:
            return self.venv_dir / "Scripts" / "python.exe"
        p3 = self.venv_dir / "bin" / "python3"
        return p3 if p3.exists() else (self.venv_dir / "bin" / "python")

    def _swift_bin(self) -> Path:
        if IS_WINDOWS:
            return self.venv_dir / "Scripts" / "swift.exe"
        return self.venv_dir / "bin" / "swift"

    def _has_pkg(self, pkg: str) -> bool:
        py = self._py_bin()
        if not py.is_file():
            return False
        site_roots = [
            self.venv_dir / "Lib" / "site-packages" / pkg,
            *(self.venv_dir / "lib").glob(f"python*/site-packages/{pkg}"),
            *(self.venv_dir / "lib64").glob(f"python*/site-packages/{pkg}"),
        ]
        return any(p.is_dir() or p.is_file() for p in site_roots)

    def is_installed(self) -> bool:
        return self._py_bin().is_file() and (self._has_pkg("swift") or self._swift_bin().is_file())

    def _probe_capabilities(self) -> dict[str, bool]:
        installed = self.is_installed()
        return {
            "sft": installed,
            "pt": installed,
            "vlm": installed,
            "rl_online": installed and self._has_pkg("trl"),
            "rl_offline": installed,
            "qlora": installed and self._has_pkg("bitsandbytes"),
            "distributed_zero": installed and IS_LINUX and self._has_pkg("deepspeed"),
            "fast_kernel": installed and IS_LINUX and self._has_pkg("liger_kernel"),
        }

    def _find_latest_checkpoint(self, output_dir: str) -> str:
        if not output_dir or not os.path.isdir(output_dir):
            return ""
        root = Path(output_dir)
        # ms-swift writes versioned folders v0-YYYYMMDD-HHMMSS/checkpoint-N or adapter_config.json directly
        candidates: list[tuple[float, Path]] = []
        for cfg in root.rglob("adapter_config.json"):
            try:
                candidates.append((cfg.stat().st_mtime, cfg.parent))
            except OSError:
                continue
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            return str(candidates[0][1])
        return ""

    def _append_install_log(self, msg: str) -> None:
        clean = _scrub_ft_log(msg).rstrip()[:240]
        if not clean:
            return
        with self._lock:
            self._install_logs.append(f"[{time.strftime('%H:%M:%S')}] {clean}")
            self._install_logs = self._install_logs[-140:]

    def _append_runtime_log(self, msg: str) -> None:
        clean = _scrub_ft_log(msg).rstrip()[:240]
        if not clean:
            return
        with self._lock:
            self._runtime_logs.append(f"[{time.strftime('%H:%M:%S')}] {clean}")
            self._runtime_logs = self._runtime_logs[-180:]

    def status(self) -> dict[str, Any]:
        with self._lock:
            installed = self.is_installed()
            running = False
            webui_running = False
            if self._proc is not None:
                rc = self._proc.poll()
                if rc is None:
                    running = True
                else:
                    if self._status == "running":
                        if rc == 0:
                            self._status = "completed"
                            self._job_finished_at = time.time()
                        else:
                            self._status = "error"
                            self._error = f"Cosmic 训练任务异常退出 (code {rc})"
                    self._proc = None
            if self._webui_proc is not None:
                if self._webui_proc.poll() is None:
                    webui_running = True
                    running = True
                else:
                    self._webui_proc = None

            progress_pct = 0
            if self._status == "completed":
                progress_pct = 100
            elif self._job_total_steps > 0 and self._job_current_step > 0:
                progress_pct = min(99, max(2, int(round((self._job_current_step / self._job_total_steps) * 100))))

            adapter_ckpt = self._find_latest_checkpoint(self._job_output_dir)
            return {
                "backend": "cosmic_studio",
                "installed": installed,
                "installing": self._installing,
                "install_progress": self._install_progress,
                "running": running,
                "webui_running": webui_running,
                "fusing": self._fusing,
                "status": "installing" if self._installing else ("fusing" if self._fusing else self._status),
                "port": self._port,
                "url_path": "/finetune-ui/",
                "error": self._error,
                "venv_dir": str(self.venv_dir),
                "work_dir": str(self.work_dir),
                "install_logs": list(self._install_logs[-50:]),
                "runtime_logs": list(self._runtime_logs[-80:]),
                "capabilities": self._probe_capabilities(),
                "paradigms": WIN_LINUX_PARADIGMS,
                "reward_options": BUILTIN_REWARD_OPTIONS,
                "default_custom_reward": DEFAULT_CUSTOM_REWARD_TEMPLATE,
                "job": {
                    "paradigm": self._job_paradigm,
                    "train_type": self._job_train_type,
                    "model_path": self._job_model_path,
                    "model_name": self._job_model_name,
                    "data_dir": self._job_data_dir,
                    "output_dir": self._job_output_dir,
                    "adapter_path": adapter_ckpt,
                    "fused_path": self._job_fused_path,
                    "current_step": self._job_current_step,
                    "total_steps": self._job_total_steps,
                    "progress_pct": progress_pct,
                    "train_loss": self._job_train_loss,
                    "eval_loss": self._job_eval_loss,
                    "reward": self._job_reward,
                    "kl": self._job_kl,
                    "history": list(self._job_history[-160:]),
                    "started_at": self._job_started_at,
                    "finished_at": self._job_finished_at,
                    "can_fuse": bool(not running and not self._fusing and adapter_ckpt),
                },
            }

    def install(self) -> dict[str, Any]:
        with self._lock:
            if self._installing:
                return {"ok": True, "already_running": True, "status": self.status()}
            self._installing = True
            self._install_progress = 5
            self._status = "installing"
            self._error = ""
            self._install_logs.clear()

        threading.Thread(target=self._install_worker, name="cosmic-finetune-install", daemon=True).start()
        return {"ok": True, "status": self.status()}

    def _run_step(self, cmd: list[str], label: str, optional: bool = False) -> bool:
        self._append_install_log(f"执行: {label}")
        tmp_dir = self.venv_dir.parent / ".tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["PIP_DEFAULT_TIMEOUT"] = "180"
        env["PIP_NO_CACHE_DIR"] = "1"
        env["TMP"] = str(tmp_dir)
        env["TEMP"] = str(tmp_dir)
        env["TMPDIR"] = str(tmp_dir)
        env["PIP_CACHE_DIR"] = str(tmp_dir / "pip-cache")
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            if s:
                self._append_install_log(s[:220])
        rc = proc.wait(timeout=1800)
        if rc != 0:
            if optional:
                self._append_install_log(f"可选增强组件（{label}）已跳过，不影响主微调与强化学习核心运行。")
                return False
            raise RuntimeError(f"{label} 失败 (exit {rc})")
        return True

    def _install_worker(self) -> None:
        try:
            self.venv_dir.parent.mkdir(parents=True, exist_ok=True)
            uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / ("uv.exe" if IS_WINDOWS else "uv"))
            if not os.path.isfile(uv_bin):
                uv_bin = ""

            if not self._py_bin().is_file():
                self._append_install_log(f"正在创建独立隔离训练环境: {self.venv_dir}")
                compat_py = _find_compatible_python()
                if uv_bin:
                    self._run_step([uv_bin, "venv", "--python", "3.12", "--seed", str(self.venv_dir)], "初始化 Python 3.12 隔离环境")
                elif compat_py and compat_py == [sys.executable]:
                    try:
                        venv.create(str(self.venv_dir), with_pip=True)
                    except Exception:
                        venv.create(str(self.venv_dir), with_pip=False, symlinks=False)
                elif compat_py:
                    self._run_step([*compat_py, "-m", "venv", str(self.venv_dir)], "创建 Python 隔离训练环境")
                else:
                    venv.create(str(self.venv_dir), with_pip=True, symlinks=False)

            py = str(self._py_bin())
            self._install_progress = 16

            def pip_cmd(pkgs: list[str], index_url: str = TSINGHUA_PYPI, extra_args: list[str] | None = None) -> list[str]:
                if uv_bin:
                    return [uv_bin, "pip", "install", "--python", py, "--index-url", index_url, *(extra_args or []), *pkgs]
                return [py, "-m", "pip", "install", "--no-cache-dir", "-i", index_url, *(extra_args or []), *pkgs]

            if not uv_bin:
                self._run_step([py, "-m", "pip", "install", "--no-cache-dir", "--upgrade", "pip", "-i", TSINGHUA_PYPI], "升级基础包管理器")
            self._install_progress = 26

            # 1. Hardware-matched CUDA PyTorch wheel selection (prevents driver/ABI mismatch!)
            hw = get_hardware_snapshot()
            drv = parse_driver_num(hw.get("driver_version"))
            gpus = hw.get("gpus") or []
            is_blackwell = any("5090" in str(g.get("name", "")) or "5080" in str(g.get("name", "")) or "5070" in str(g.get("name", "")) for g in gpus)

            if platform.system().lower() == "darwin":
                torch_idx = TSINGHUA_PYPI
                cuda_note = "Apple Metal 加速运行时"
            elif is_blackwell or drv >= 570.0:
                torch_idx = "https://download.pytorch.org/whl/cu128"
                cuda_note = "CUDA 12.8 (适配 RTX 50 系列 / Driver 570+)"
            elif drv >= 550.0:
                torch_idx = "https://download.pytorch.org/whl/cu124"
                cuda_note = "CUDA 12.4 (适配 Driver 550+)"
            elif drv > 0:
                torch_idx = "https://download.pytorch.org/whl/cu121"
                cuda_note = "CUDA 12.1 (适配 Driver 535+)"
            else:
                torch_idx = TSINGHUA_PYPI
                cuda_note = "通用 PyTorch 计算运行时"

            self._append_install_log(f"检测到本机硬件配置，自动匹配 {cuda_note} ...")
            ok_torch = self._run_step(
                pip_cmd(["torch", "torchvision", "torchaudio"], index_url=torch_idx),
                f"安装深度计算核心 ({cuda_note})",
                optional=(torch_idx.endswith("cu128")),
            )
            if not ok_torch:
                # Graceful fallback from cu128 to cu124 if mirror lacks cu128 wheel
                self._run_step(
                    pip_cmd(["torch", "torchvision", "torchaudio"], index_url="https://download.pytorch.org/whl/cu124"),
                    "安装深度计算核心 (CUDA 12.4 兼容通道)",
                )
            self._install_progress = 58

            # 2. Core full-paradigm fine-tuning & RL engine (ms-swift + trl + peft + accelerate + modelscope)
            self._append_install_log("正在从国内高速镜像安装 Cosmic 全能微调与强化学习核心（支持 SFT / DPO / GRPO / 多模态）...")
            self._run_step(
                pip_cmd(["ms-swift", "peft", "trl", "accelerate", "datasets", "modelscope", "qwen-vl-utils"]),
                "安装 Cosmic 微调与强化学习主引擎",
            )
            self._install_progress = 80

            # 3. OS-specific zero-pitfall acceleration & quantization wheels (non-fatal best-effort)
            self._run_step(
                pip_cmd(["bitsandbytes", "math_verify"]),
                "安装 4-bit 低显存量化与数学奖励验证组件",
                optional=True,
            )
            self._install_progress = 90

            if IS_LINUX:
                self._run_step(
                    pip_cmd(["deepspeed", "liger-kernel"]),
                    "安装 Linux 多卡分布式切分与低显存融合内核",
                    optional=True,
                )
            else:
                self._append_install_log("Windows 平台已自动跳过 Linux 专属编译依赖，确保零编译错误即装即用。")

            shutil.rmtree(self.venv_dir.parent / ".tmp", ignore_errors=True)
            with self._lock:
                self._install_progress = 100
                self._installing = False
                self._status = "idle"
                self._append_install_log("Cosmic 全能微调与强化学习工坊安装完成！支持 SFT / PT / VLM / GRPO / DAPO / GSPO / DPO 全系列训练。")
        except Exception as e:
            shutil.rmtree(self.venv_dir.parent / ".tmp", ignore_errors=True)
            with self._lock:
                self._installing = False
                self._install_progress = 0
                self._status = "error"
                self._error = _scrub_ft_log(str(e))
                self._append_install_log(f"安装中断: {e}")

    def create_sample_dataset(self, paradigm: str = "sft") -> dict[str, Any]:
        return create_paradigm_sample_dataset(self.datasets_dir, paradigm=paradigm)

    def upload_dataset(self, filename: str, content_base64: str, paradigm: str = "sft") -> dict[str, Any]:
        return convert_and_save_dataset(self.datasets_dir, filename, content_base64, paradigm=paradigm)

    def build_train_command(
        self,
        *,
        paradigm: str,
        model_path: str,
        dataset_path: str,
        output_dir: str,
        train_type: str = "lora",
        distributed: str = "auto",
        gpu_ids: str = "",
        epochs: float = 2.0,
        max_steps: int = -1,
        batch_size: int = 1,
        grad_accum: int = 8,
        learning_rate: float = 1e-4,
        max_length: int = 2048,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        target_modules: str = "all-linear",
        warmup_ratio: float = 0.05,
        save_steps: int = 50,
        eval_steps: int = 50,
        precision: str = "bf16",
        grad_checkpoint: bool = True,
        use_fast_kernel: bool = True,
        # RL / GRPO specific
        reward_funcs: list[str] | None = None,
        custom_reward_code: str = "",
        num_generations: int = 4,
        beta: float = 0.04,
        temperature: float = 0.9,
        max_completion_length: int = 1024,
        use_vllm_rollout: bool = False,
        freeze_vit: bool = True,
        extra_args: str = "",
    ) -> tuple[list[str], dict[str, str]]:
        """Assemble the clean internal ms-swift CLI command & environment for any of the 16 paradigms."""
        py = str(self._py_bin())
        p = (paradigm or "sft").lower()
        t_type = (train_type or "lora").lower()

        if p == "pt":
            subcmd = ["swift.cli.pt"]
        elif p in ONLINE_RL_IDS or p in OFFLINE_RL_IDS:
            subcmd = ["swift.cli.rlhf"]
        else:
            subcmd = ["swift.cli.sft"]

        cmd: list[str] = [py, "-m", *subcmd]
        if p in ONLINE_RL_IDS or p in OFFLINE_RL_IDS:
            cmd.extend(["--rlhf_type", p])

        # Resolve dataset file vs folder
        ds_arg = dataset_path.strip()
        if os.path.isdir(ds_arg) and os.path.isfile(os.path.join(ds_arg, "train.jsonl")):
            ds_arg = os.path.join(ds_arg, "train.jsonl")

        cmd.extend([
            "--model", model_path.strip(),
            "--dataset", ds_arg,
            "--output_dir", output_dir,
            "--per_device_train_batch_size", str(max(1, min(64, int(batch_size or 1)))),
            "--gradient_accumulation_steps", str(max(1, min(128, int(grad_accum or 8)))),
            "--learning_rate", str(max(1e-7, min(1e-1, float(learning_rate or 1e-4)))),
            "--max_length", str(max(128, min(32768, int(max_length or 2048)))),
            "--warmup_ratio", str(max(0.0, min(0.5, float(warmup_ratio or 0.05)))),
            "--save_steps", str(max(5, int(save_steps or 50))),
            "--eval_steps", str(max(5, int(eval_steps or 50))),
            "--logging_steps", "1",
            "--torch_dtype", "bfloat16" if precision == "bf16" else ("float16" if precision == "fp16" else "float32"),
            "--gradient_checkpointing", "true" if grad_checkpoint else "false",
        ])

        if max_steps and int(max_steps) > 0:
            cmd.extend(["--max_steps", str(int(max_steps))])
        else:
            cmd.extend(["--num_train_epochs", str(max(0.1, min(100.0, float(epochs or 2.0))))])

        # Train type: lora / qlora4 / qlora8 / dora / full
        if t_type == "full":
            cmd.extend(["--train_type", "full"])
        else:
            cmd.extend([
                "--train_type", "lora",
                "--lora_rank", str(max(2, min(256, int(lora_rank or 16)))),
                "--lora_alpha", str(max(4, min(512, int(lora_alpha or 32)))),
                "--target_modules", (target_modules or "all-linear").strip(),
            ])
            if t_type == "qlora4":
                cmd.extend(["--quant_bits", "4", "--quant_method", "bnb", "--bnb_4bit_quant_type", "nf4", "--bnb_4bit_use_double_quant", "true"])
            elif t_type == "qlora8":
                cmd.extend(["--quant_bits", "8", "--quant_method", "bnb"])
            elif t_type == "dora":
                cmd.extend(["--use_dora", "true"])

        # VLM multimodal flag
        if p == "vlm":
            cmd.extend(["--freeze_vit", "true" if freeze_vit else "false"])

        # RL / GRPO specific parameters
        if p in ONLINE_RL_IDS:
            plugin_path, r_names = _write_custom_reward_plugin(self.work_dir, reward_funcs or ["format", "accuracy"], custom_reward_code)
            if plugin_path:
                cmd.extend(["--external_plugins", plugin_path])
            cmd.extend(["--reward_funcs", *r_names])
            cmd.extend([
                "--num_generations", str(max(2, min(32, int(num_generations or 4)))),
                "--beta", str(max(0.0, min(2.0, float(beta if beta is not None else 0.04)))),
                "--temperature", str(max(0.1, min(2.0, float(temperature or 0.9)))),
                "--max_completion_length", str(max(64, min(16384, int(max_completion_length or 1024)))),
            ])
            if use_vllm_rollout and IS_LINUX:
                cmd.extend(["--use_vllm", "true", "--vllm_mode", "colocate"])
        elif p in OFFLINE_RL_IDS and p != "rm":
            cmd.extend(["--beta", str(max(0.01, min(2.0, float(beta if beta is not None else 0.1))))])

        # Distributed & kernel accelerations (Linux multi-GPU safe)
        dist = (distributed or "auto").lower()
        if IS_LINUX:
            if dist in ("zero2", "zero3") and self._has_pkg("deepspeed"):
                cmd.extend(["--deepspeed", dist])
            elif dist == "fsdp":
                cmd.extend(["--fsdp", "full_shard auto_wrap"])
            if use_fast_kernel and self._has_pkg("liger_kernel"):
                cmd.extend(["--use_liger_kernel", "true"])

        if extra_args.strip():
            import shlex
            try:
                cmd.extend(shlex.split(extra_args.strip()))
            except ValueError:
                pass

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["USE_MODELSCOPE_HUB"] = "1"
        env["MODELSCOPE_CACHE"] = str(self.base_dir / "hub_cache")
        env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        clean_gpus = re.sub(r"[^0-9,]", "", (gpu_ids or "").strip()).strip(",")
        if clean_gpus:
            env["CUDA_VISIBLE_DEVICES"] = clean_gpus
            gpu_list = [g for g in clean_gpus.split(",") if g]
            if len(gpu_list) > 1 and IS_LINUX:
                env["NPROC_PER_NODE"] = str(len(gpu_list))
        return cmd, env

    def start_train(
        self,
        *,
        paradigm: str = "sft",
        model_path: str,
        model_name: str = "",
        data_dir: str,
        train_type: str = "lora",
        distributed: str = "auto",
        gpu_ids: str = "",
        epochs: float = 2.0,
        max_steps: int = -1,
        batch_size: int = 1,
        grad_accum: int = 8,
        learning_rate: float = 1e-4,
        max_length: int = 2048,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        target_modules: str = "all-linear",
        warmup_ratio: float = 0.05,
        save_steps: int = 50,
        eval_steps: int = 50,
        precision: str = "bf16",
        grad_checkpoint: bool = True,
        use_fast_kernel: bool = True,
        reward_funcs: list[str] | None = None,
        custom_reward_code: str = "",
        num_generations: int = 4,
        beta: float = 0.04,
        temperature: float = 0.9,
        max_completion_length: int = 1024,
        use_vllm_rollout: bool = False,
        freeze_vit: bool = True,
        extra_args: str = "",
    ) -> dict[str, Any]:
        if not self.is_installed():
            raise RuntimeError("Cosmic 模型微调工坊尚未安装，请先点击「一键零坑安装微调环境」。")
        mpath = (model_path or "").strip()
        ddir = (data_dir or "").strip()
        if not mpath:
            raise RuntimeError("请先选择一个本地 SafeTensors 模型目录或魔搭模型 ID（如 Qwen/Qwen3-8B）。")
        if mpath.lower().endswith(".gguf"):
            raise RuntimeError("GGUF 单文件格式仅用于推理；微调与强化学习请选择 SafeTensors 目录模型或填写魔搭模型 ID。")
        if not ddir:
            raise RuntimeError("请先上传/拖拽数据集，或点击「生成示例数据集」一键创建。")

        run_tag = time.strftime("%Y%m%d-%H%M%S")
        out_dir = self.outputs_dir / f"{paradigm}-{run_tag}"
        out_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("当前已有训练任务正在运行，请先停止后再启动新任务。")
            self._status = "running"
            self._error = ""
            self._runtime_logs.clear()
            self._job_history.clear()
            self._job_paradigm = paradigm
            self._job_train_type = train_type
            self._job_model_path = mpath
            self._job_model_name = model_name or os.path.basename(mpath.rstrip("/\\"))
            self._job_data_dir = ddir
            self._job_output_dir = str(out_dir)
            self._job_fused_path = ""
            self._job_current_step = 0
            self._job_total_steps = max(0, int(max_steps or 0))
            self._job_train_loss = None
            self._job_eval_loss = None
            self._job_reward = None
            self._job_kl = None
            self._job_started_at = time.time()
            self._job_finished_at = None

        cmd, env = self.build_train_command(
            paradigm=paradigm,
            model_path=mpath,
            dataset_path=ddir,
            output_dir=str(out_dir),
            train_type=train_type,
            distributed=distributed,
            gpu_ids=gpu_ids,
            epochs=epochs,
            max_steps=max_steps,
            batch_size=batch_size,
            grad_accum=grad_accum,
            learning_rate=learning_rate,
            max_length=max_length,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            warmup_ratio=warmup_ratio,
            save_steps=save_steps,
            eval_steps=eval_steps,
            precision=precision,
            grad_checkpoint=grad_checkpoint,
            use_fast_kernel=use_fast_kernel,
            reward_funcs=reward_funcs,
            custom_reward_code=custom_reward_code,
            num_generations=num_generations,
            beta=beta,
            temperature=temperature,
            max_completion_length=max_completion_length,
            use_vllm_rollout=use_vllm_rollout,
            freeze_vit=freeze_vit,
            extra_args=extra_args,
        )

        # Auto-wrap Linux Tesla V100 training jobs with Volta CUDA-13 compatibility layer when present
        if not IS_WINDOWS and platform.system().lower() == "linux":
            vf_cand = os.environ.get("COSMIC_VOLTA_BIN") or str(Path.home() / ".local" / "bin" / "vf")
            if vf_cand and os.path.isfile(vf_cand):
                try:
                    from .hardware import get_hardware_snapshot
                    if get_hardware_snapshot().get("has_volta_gpu") and cmd and cmd[0] != vf_cand:
                        cmd = [vf_cand, *cmd]
                        env.setdefault("VF_TRITON_TC", "1")
                        self._append_runtime_log("已自动挂载 Cosmic Volta 满血复活兼容层（支持 V100 运行新版微调与 BF16/FP8）")
                except Exception:
                    pass

        popen_kwargs: dict[str, Any] = {
            "cwd": str(self.work_dir),
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "errors": "replace",
        }
        if IS_WINDOWS:
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        else:
            popen_kwargs["start_new_session"] = True

        self._append_runtime_log(
            f"启动 Cosmic 全能训练任务（{paradigm.upper()} · {train_type.upper()} · GPU={gpu_ids or 'auto'}）-> {self._job_model_name}"
        )
        proc = subprocess.Popen(cmd, **popen_kwargs)
        with self._lock:
            self._proc = proc
        threading.Thread(target=self._pump_train_logs, args=(proc,), name="cosmic-train-logs", daemon=True).start()
        return self.status()

    def _pump_train_logs(self, proc: subprocess.Popen) -> None:
        if not proc.stdout:
            return
        try:
            for line in proc.stdout:
                self._append_runtime_log(line)
                m_step = _SWIFT_STEP_RE.search(line)
                m_loss = _SWIFT_LOSS_RE.search(line)
                m_eval = _SWIFT_EVAL_LOSS_RE.search(line)
                m_rew = _SWIFT_REWARD_RE.search(line)
                m_kl = _SWIFT_KL_RE.search(line)
                if m_step or m_loss or m_eval or m_rew or m_kl:
                    with self._lock:
                        if m_step:
                            cur, tot = int(m_step.group(1)), int(m_step.group(2))
                            if tot > 0:
                                self._job_current_step = max(self._job_current_step, cur)
                                self._job_total_steps = max(self._job_total_steps, tot)
                        if m_loss:
                            self._job_train_loss = round(float(m_loss.group(1)), 4)
                        if m_eval:
                            self._job_eval_loss = round(float(m_eval.group(1)), 4)
                        if m_rew:
                            self._job_reward = round(float(m_rew.group(1)), 4)
                        if m_kl:
                            self._job_kl = round(float(m_kl.group(1)), 4)
                        if m_loss or m_eval or m_rew:
                            step_idx = self._job_current_step or (len(self._job_history) + 1)
                            pt = {
                                "step": step_idx,
                                "train_loss": self._job_train_loss,
                                "val_loss": self._job_eval_loss,
                                "reward": self._job_reward,
                            }
                            if self._job_history and self._job_history[-1]["step"] == step_idx:
                                self._job_history[-1].update(pt)
                            else:
                                self._job_history.append(pt)
        except Exception:
            pass
        finally:
            rc = proc.wait()
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    if self._status == "running":
                        if rc == 0:
                            if self._job_total_steps > 0:
                                self._job_current_step = self._job_total_steps
                            self._status = "completed"
                            self._job_finished_at = time.time()
                            self._append_runtime_log("训练任务已完成！可点击「一键合并权重并导入模型库」立即对话或开放 API。")
                        else:
                            self._status = "error"
                            self._error = f"训练任务退出 (code {rc})，请检查日志或点击「按本机显存一键防 OOM 配参」重试。"

    def fuse_model(self, output_name: str = "") -> dict[str, Any]:
        with self._lock:
            if self._fusing:
                raise RuntimeError("正在合并微调权重，请稍候。")
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("训练仍在进行中，请等待完成或先停止。")
            ckpt = self._find_latest_checkpoint(self._job_output_dir)
            base_name = self._job_model_name or "cosmic-finetuned"
            if not ckpt:
                raise RuntimeError("未找到已完成的 LoRA 检查点，请先完成一轮训练。")
            self._fusing = True
            self._error = ""

        safe_out = re.sub(r"[^A-Za-z0-9._-]+", "-", (output_name or f"{base_name}-{self._job_paradigm}").strip()).strip("-") or "cosmic-finetuned"
        dl_root = Path(self._download_dir_getter()) if self._download_dir_getter else (self.base_dir / "models")
        save_dir = dl_root / safe_out
        if save_dir.exists():
            save_dir = dl_root / f"{safe_out}-{time.strftime('%H%M%S')}"

        py = str(self._py_bin())
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["USE_MODELSCOPE_HUB"] = "1"
        self._append_runtime_log(f"正在合并权重并导出至本地模型库: {save_dir.name} ...")
        try:
            r = subprocess.run(
                [py, "-m", "swift.cli.export", "--adapters", ckpt, "--merge_lora", "true", "--output_dir", str(save_dir)],
                capture_output=True,
                text=True,
                errors="replace",
                env=env,
                timeout=900,
                creationflags=subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0,
            )
            if r.returncode != 0:
                raise RuntimeError(_scrub_ft_log((r.stderr or r.stdout)[-300:]))
            try:
                (save_dir / ".cosmic_meta.json").write_text(
                    json.dumps(
                        {"name": save_dir.name, "finetuned": True, "paradigm": self._job_paradigm, "base_model": base_name},
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass
            with self._lock:
                self._job_fused_path = str(save_dir)
                self._fusing = False
                self._append_runtime_log(f"权重合并完成！模型「{save_dir.name}」已自动入库，可立即加载对话与并发部署。")
            return {"ok": True, "fused_path": str(save_dir), "model_name": save_dir.name, "status": self.status()}
        except Exception as e:
            with self._lock:
                self._fusing = False
                self._error = str(e)
            raise

    def start(self, port: int = 7860) -> dict[str, Any]:
        """Optional expert WebUI launcher (ms-swift web-ui) retained for full compatibility."""
        with self._lock:
            if not self.is_installed():
                raise RuntimeError("Cosmic 模型微调工坊尚未安装，请先点击「一键零坑安装微调环境」。")
            if self._webui_proc is not None and self._webui_proc.poll() is None:
                return self.status()
            self._port = int(port)
            self._status = "starting"
            self._error = ""
            self._runtime_logs.clear()

        py = str(self._py_bin())
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["USE_MODELSCOPE_HUB"] = "1"
        env["SWIFT_UI_LANG"] = "zh"
        env["GRADIO_ANALYTICS_ENABLED"] = "False"
        env["NO_BROWSER"] = "1"
        cmd = [py, "-m", "swift.cli.web_ui", "--host", "127.0.0.1", "--port", str(self._port), "--lang", "zh"]
        # Auto-wrap Linux Tesla V100 training jobs with Volta CUDA-13 compatibility layer when present
        if not IS_WINDOWS and platform.system().lower() == "linux":
            vf_cand = os.environ.get("COSMIC_VOLTA_BIN") or str(Path.home() / ".local" / "bin" / "vf")
            if vf_cand and os.path.isfile(vf_cand):
                try:
                    from .hardware import get_hardware_snapshot
                    if get_hardware_snapshot().get("has_volta_gpu") and cmd and cmd[0] != vf_cand:
                        cmd = [vf_cand, *cmd]
                        env.setdefault("VF_TRITON_TC", "1")
                        self._append_runtime_log("已自动挂载 Cosmic Volta 满血复活兼容层（支持 V100 运行新版微调与 BF16/FP8）")
                except Exception:
                    pass

        popen_kwargs: dict[str, Any] = {
            "cwd": str(self.work_dir),
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "errors": "replace",
        }
        if IS_WINDOWS:
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        else:
            popen_kwargs["start_new_session"] = True
        self._append_runtime_log(f"正在端口 {self._port} 启动高级微调控制台 ...")
        proc = subprocess.Popen(cmd, **popen_kwargs)
        with self._lock:
            self._webui_proc = proc
        threading.Thread(target=self._wait_webui, args=(proc, self._port), daemon=True).start()
        return self.status()

    def _wait_webui(self, proc: subprocess.Popen, port: int) -> None:
        import urllib.request

        deadline = time.time() + 90
        while time.time() < deadline:
            if proc.poll() is not None:
                with self._lock:
                    if self._webui_proc is proc:
                        self._status = "error"
                        self._error = f"高级微调控制台启动失败 (exit {proc.returncode})"
                return
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
                    if r.status < 500:
                        with self._lock:
                            if self._webui_proc is proc:
                                self._status = "running"
                        return
            except Exception:
                pass
            time.sleep(1.0)

    def stop(self) -> dict[str, Any]:
        with self._lock:
            procs = [p for p in (self._proc, self._webui_proc) if p is not None]
            self._proc = None
            self._webui_proc = None
            if self._status in ("starting", "running"):
                self._status = "idle"
            self._error = ""
        for proc in procs:
            if proc.poll() is None:
                try:
                    if IS_WINDOWS:
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                            capture_output=True,
                            timeout=10,
                            creationflags=subprocess.CREATE_NO_WINDOW,
                        )
                    else:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                        proc.wait(timeout=8)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        self._append_runtime_log("Cosmic 训练任务已停止，GPU 显存已释放。")
        return self.status()


# Backward-compatible export alias so existing imports & unit tests remain 100% green
LlamaFactoryManager = CosmicSwiftFinetuneManager


class AppleMlxFinetuneManager:
    """Native Apple Silicon SFT (LoRA/DoRA/Full) + RL (GRPO/GSPO/DPO/ORPO/CPO) + VLM fine-tuning manager (100% white-labeled)."""

    def __init__(self, data_dir: Path | None = None, download_dir_getter: Callable[[], str] | None = None):
        self.base_dir = data_dir or default_data_dir()
        self._download_dir_getter = download_dir_getter
        self.venv_dir = self.base_dir / "runtimes" / "cosmic-mlx-venv"
        self.work_dir = self.base_dir / "finetune"
        self.datasets_dir = self.work_dir / "datasets"
        self.adapters_dir = self.work_dir / "adapters"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.adapters_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._installing: bool = False
        self._install_progress: int = 0
        self._fusing: bool = False
        self._status: str = "idle"  # idle | installing | running | completed | fusing | error
        self._error: str = ""
        self._install_logs: list[str] = []
        self._runtime_logs: list[str] = []

        # Live Apple training job state
        self._paradigm: str = "sft"
        self._model_path: str = ""
        self._model_name: str = ""
        self._data_dir: str = ""
        self._adapter_path: str = ""
        self._fused_path: str = ""
        self._fine_tune_type: str = "lora"
        self._total_iters: int = 0
        self._current_iter: int = 0
        self._train_loss: float | None = None
        self._val_loss: float | None = None
        self._reward: float | None = None
        self._loss_history: list[dict[str, Any]] = []
        self._started_at: float | None = None
        self._finished_at: float | None = None

    def _py_bin(self) -> Path:
        candidates = [
            self.venv_dir / "bin" / "python3",
            Path.home() / ".cosmicvllm" / "runtimes" / "cosmic-mlx-venv" / "bin" / "python3",
        ]
        for p in candidates:
            if p.is_file():
                return p
        return candidates[0]

    def _has_pkg(self, pkg: str) -> bool:
        py = self._py_bin()
        if not py.is_file():
            return False
        venv_root = py.parent.parent
        return any(p.is_dir() or p.is_file() for p in (venv_root / "lib").glob(f"python*/site-packages/{pkg}"))

    def is_installed(self) -> bool:
        return self._has_pkg("mlx_lm")

    def _probe_capabilities(self) -> dict[str, bool]:
        has_core = self.is_installed()
        has_rl = has_core and self._has_pkg("mlx_lm_lora")
        has_vlm = has_core and self._has_pkg("mlx_vlm")
        return {
            "sft": has_core,
            "rl_dpo": has_rl,
            "rl_grpo": has_rl,
            "vlm": has_vlm,
        }

    def _append_install_log(self, msg: str) -> None:
        clean = _scrub_ft_log(msg).rstrip()[:240]
        if not clean:
            return
        with self._lock:
            self._install_logs.append(f"[{time.strftime('%H:%M:%S')}] {clean}")
            self._install_logs = self._install_logs[-120:]

    def _append_runtime_log(self, msg: str) -> None:
        clean = _scrub_ft_log(msg).rstrip()[:240]
        if not clean:
            return
        with self._lock:
            self._runtime_logs.append(f"[{time.strftime('%H:%M:%S')}] {clean}")
            self._runtime_logs = self._runtime_logs[-160:]

    def status(self) -> dict[str, Any]:
        with self._lock:
            installed = self.is_installed()
            running = False
            if self._proc is not None:
                rc = self._proc.poll()
                if rc is None:
                    running = True
                else:
                    if self._status == "running":
                        if rc == 0:
                            self._status = "completed"
                            self._finished_at = time.time()
                        else:
                            self._status = "error"
                            self._error = f"Cosmic 苹果微调任务异常退出 (code {rc})"
                    self._proc = None

            progress_pct = 0
            if self._status == "completed":
                progress_pct = 100
            elif self._total_iters > 0 and self._current_iter > 0:
                progress_pct = min(99, max(2, int(round((self._current_iter / self._total_iters) * 100))))

            return {
                "backend": "apple_mlx",
                "installed": installed,
                "installing": self._installing,
                "install_progress": self._install_progress,
                "running": running,
                "fusing": self._fusing,
                "status": "installing" if self._installing else ("fusing" if self._fusing else self._status),
                "port": 0,
                "url_path": "/finetune-ui/",
                "error": self._error,
                "venv_dir": str(self._py_bin().parent.parent),
                "work_dir": str(self.work_dir),
                "install_logs": list(self._install_logs[-40:]),
                "runtime_logs": list(self._runtime_logs[-60:]),
                "capabilities": self._probe_capabilities(),
                "paradigms": APPLE_PARADIGMS,
                "reward_options": BUILTIN_REWARD_OPTIONS,
                "default_custom_reward": DEFAULT_CUSTOM_REWARD_TEMPLATE,
                "apple_job": {
                    "paradigm": self._paradigm,
                    "model_path": self._model_path,
                    "model_name": self._model_name,
                    "data_dir": self._data_dir,
                    "adapter_path": self._adapter_path,
                    "fused_path": self._fused_path,
                    "fine_tune_type": self._fine_tune_type,
                    "current_iter": self._current_iter,
                    "total_iters": self._total_iters,
                    "progress_pct": progress_pct,
                    "train_loss": self._train_loss,
                    "val_loss": self._val_loss,
                    "reward": self._reward,
                    "loss_history": list(self._loss_history[-140:]),
                    "started_at": self._started_at,
                    "finished_at": self._finished_at,
                    "can_fuse": bool(
                        not running
                        and not self._fusing
                        and self._adapter_path
                        and os.path.isdir(self._adapter_path)
                        and any(Path(self._adapter_path).glob("*.safetensors"))
                    ),
                },
            }

    def install(self, upgrade_extras: bool = False) -> dict[str, Any]:
        with self._lock:
            if self._installing:
                return {"ok": True, "already_running": True, "status": self.status()}
            caps = self._probe_capabilities()
            if self.is_installed() and not upgrade_extras and caps["rl_grpo"] and caps["vlm"]:
                return {"ok": True, "already_installed": True, "status": self.status()}
            self._installing = True
            self._install_progress = 8
            self._status = "installing"
            self._error = ""
            self._install_logs.clear()

        def _worker() -> None:
            try:
                venv_target = Path.home() / ".cosmicvllm" / "runtimes" / "cosmic-mlx-venv"
                venv_target.parent.mkdir(parents=True, exist_ok=True)
                self._append_install_log("正在初始化 Apple Silicon 原生全能微调与强化学习环境（SFT / DPO / GRPO / VLM）...")
                uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
                if not os.path.isfile(uv_bin):
                    uv_bin = ""
                if not (venv_target / "bin" / "python3").is_file():
                    if uv_bin:
                        cmd_v = [uv_bin, "venv", "--python", "3.12", str(venv_target)]
                    else:
                        cmd_v = [sys.executable, "-m", "venv", str(venv_target)]
                    r = subprocess.run(cmd_v, capture_output=True, text=True, timeout=180)
                    if r.returncode != 0:
                        raise RuntimeError(f"创建微调隔离环境失败: {(r.stderr or r.stdout)[-200:]}")
                py = str(venv_target / "bin" / "python3")

                def run_pip(pkgs: list[str], label: str, optional: bool = False) -> bool:
                    self._append_install_log(f"正在安装: {label} ...")
                    cmd_i = (
                        [uv_bin, "pip", "install", "--python", py, "-i", TSINGHUA_PYPI, *pkgs]
                        if uv_bin
                        else [py, "-m", "pip", "install", "--no-cache-dir", "-i", TSINGHUA_PYPI, *pkgs]
                    )
                    proc = subprocess.Popen(cmd_i, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        self._append_install_log(line)
                    rc = proc.wait(timeout=600)
                    if rc != 0:
                        if optional:
                            self._append_install_log(f"可选模块（{label}）安装跳过，不影响 Apple 核心微调。")
                            return False
                        raise RuntimeError(f"{label} 安装失败 (exit {rc})")
                    return True

                with self._lock:
                    self._install_progress = 25
                run_pip(["rapid-mlx", "mlx-lm"], "Apple Silicon Metal 核心微调引擎 (SFT / LoRA / DoRA)")

                with self._lock:
                    self._install_progress = 62
                run_pip(["mlx-lm-lora"], "Apple Silicon 原生强化学习与偏好对齐模块 (GRPO / GSPO / DPO / ORPO / CPO)", optional=True)

                with self._lock:
                    self._install_progress = 85
                run_pip(["mlx-vlm"], "Apple Silicon 原生多模态视觉微调模块 (VLM)", optional=True)

                with self._lock:
                    self._installing = False
                    self._install_progress = 100
                    self._status = "idle"
                    self._append_install_log("Cosmic 苹果全能微调工坊安装完成！支持 SFT / DPO / ORPO / GRPO / GSPO / 视觉多模态微调。")
            except Exception as e:
                with self._lock:
                    self._installing = False
                    self._install_progress = 0
                    self._status = "error"
                    self._error = _scrub_ft_log(str(e))
                    self._append_install_log(f"安装中断: {e}")

        threading.Thread(target=_worker, name="apple-mlx-ft-install", daemon=True).start()
        return {"ok": True, "status": self.status()}

    def create_sample_dataset(self, paradigm: str = "sft") -> dict[str, Any]:
        return create_paradigm_sample_dataset(self.datasets_dir, paradigm=paradigm)

    def upload_dataset(self, filename: str, content_base64: str, paradigm: str = "sft") -> dict[str, Any]:
        return convert_and_save_dataset(self.datasets_dir, filename, content_base64, paradigm=paradigm)

    def build_apple_command(
        self,
        *,
        paradigm: str,
        model_path: str,
        data_dir: str,
        adapter_dir: str,
        fine_tune_type: str = "lora",
        iters: int = 60,
        batch_size: int = 1,
        learning_rate: float = 1e-4,
        num_layers: int = 8,
        max_seq_length: int = 1024,
        grad_checkpoint: bool = True,
        beta: float = 0.1,
        num_generations: int = 4,
        temperature: float = 0.8,
        max_completion_length: int = 512,
    ) -> list[str]:
        py = str(self._py_bin())
        p = (paradigm or "sft").lower()
        ft_type = fine_tune_type if fine_tune_type in ("lora", "dora", "full") else "lora"
        steps_eval = max(5, min(50, iters // 2))

        if p in ("grpo", "gspo", "dpo", "orpo", "cpo"):
            cmd = [
                py, "-m", "mlx_lm_lora.train",
                "--model", model_path,
                "--train",
                "--train-mode", p,
                "--train-type", ft_type,
                "--data", data_dir,
                "--iters", str(iters),
                "--batch-size", str(batch_size),
                "--learning-rate", str(learning_rate),
                "--num-layers", str(num_layers),
                "--max-seq-length", str(max_seq_length),
                "--beta", str(max(0.01, min(2.0, float(beta or 0.1)))),
                "--steps-per-report", str(max(1, min(5, iters))),
                "--steps-per-eval", str(steps_eval),
                "--adapter-path", adapter_dir,
            ]
            if p in ("grpo", "gspo"):
                cmd.extend([
                    "--group-size", str(max(2, min(16, int(num_generations or 4)))),
                    "--temperature", str(max(0.1, min(2.0, float(temperature or 0.8)))),
                    "--max-completion-length", str(max(64, min(4096, int(max_completion_length or 512)))),
                ])
            if grad_checkpoint:
                cmd.append("--grad-checkpoint")
            return cmd

        if p == "vlm":
            return [
                py, "-m", "mlx_vlm.lora",
                "--model-path", model_path,
                "--dataset", data_dir,
                "--output-path", adapter_dir,
                "--epochs", str(max(1, min(20, max(1, iters // 30)))),
                "--learning-rate", str(learning_rate),
                "--lora-rank", "8",
            ]

        cmd = [
            py, "-m", "mlx_lm", "lora",
            "--model", model_path,
            "--train",
            "--data", data_dir,
            "--fine-tune-type", ft_type,
            "--iters", str(iters),
            "--batch-size", str(batch_size),
            "--learning-rate", str(learning_rate),
            "--num-layers", str(num_layers),
            "--max-seq-length", str(max_seq_length),
            "--steps-per-report", str(max(1, min(5, iters))),
            "--steps-per-eval", str(steps_eval),
            "--val-batches", "2",
            "--adapter-path", adapter_dir,
        ]
        if grad_checkpoint:
            cmd.append("--grad-checkpoint")
        return cmd

    def start_train(
        self,
        model_path: str,
        data_dir: str,
        fine_tune_type: str = "lora",
        iters: int = 60,
        batch_size: int = 1,
        learning_rate: float = 1e-4,
        num_layers: int = 8,
        max_seq_length: int = 1024,
        grad_checkpoint: bool = True,
        model_name: str = "",
        paradigm: str = "sft",
        beta: float = 0.1,
        num_generations: int = 4,
        temperature: float = 0.8,
        max_completion_length: int = 512,
    ) -> dict[str, Any]:
        if not self.is_installed():
            raise RuntimeError("Cosmic 苹果微调环境尚未安装，请先点击「一键零坑安装苹果微调环境」。")
        p = (paradigm or "sft").lower()
        caps = self._probe_capabilities()
        if p in ("grpo", "gspo", "dpo", "orpo", "cpo") and not caps["rl_grpo"]:
            raise RuntimeError("当前环境尚未补齐 Apple 强化学习组件，请点击顶部「补齐强化学习/多模态组件」一键自动安装。")
        if p == "vlm" and not caps["vlm"]:
            raise RuntimeError("当前环境尚未补齐 Apple 多模态视觉微调组件，请点击顶部「补齐强化学习/多模态组件」一键自动安装。")

        mpath = (model_path or "").strip()
        ddir = (data_dir or "").strip()
        if not mpath:
            raise RuntimeError("请先选择一个本地苹果 4-bit / SafeTensors 模型目录。")
        if mpath.lower().endswith(".gguf"):
            raise RuntimeError("该单文件格式仅适合推理，Mac 本地微调请选择 Apple 4-bit 或目录权重模型。")
        if not ddir or not os.path.isdir(ddir) or not os.path.isfile(os.path.join(ddir, "train.jsonl")):
            raise RuntimeError("数据集目录无效或缺少 train.jsonl（可直接拖拽 CSV/Excel/JSONL 或点击「生成示例数据集」）。")

        ft_type = fine_tune_type if fine_tune_type in ("lora", "dora", "full") else "lora"
        iters_clamped = max(5, min(int(iters or 60), 5000))
        bs_clamped = max(1, min(int(batch_size or 1), 16))
        lr_clamped = max(1e-7, min(float(learning_rate or 1e-4), 1e-1))
        layers_clamped = max(1, min(int(num_layers or 8), 64))
        seq_clamped = max(128, min(int(max_seq_length or 1024), 16384))

        run_tag = time.strftime("%Y%m%d-%H%M%S")
        adapter_dir = self.adapters_dir / f"{p}-{run_tag}"
        adapter_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("当前已有微调任务正在运行，请先停止后再启动新任务。")
            self._status = "running"
            self._error = ""
            self._runtime_logs.clear()
            self._loss_history.clear()
            self._paradigm = p
            self._model_path = mpath
            self._model_name = model_name or os.path.basename(mpath.rstrip("/"))
            self._data_dir = ddir
            self._adapter_path = str(adapter_dir)
            self._fused_path = ""
            self._fine_tune_type = ft_type
            self._total_iters = iters_clamped
            self._current_iter = 0
            self._train_loss = None
            self._val_loss = None
            self._reward = None
            self._started_at = time.time()
            self._finished_at = None

        cmd = self.build_apple_command(
            paradigm=p,
            model_path=mpath,
            data_dir=ddir,
            adapter_dir=str(adapter_dir),
            fine_tune_type=ft_type,
            iters=iters_clamped,
            batch_size=bs_clamped,
            learning_rate=lr_clamped,
            num_layers=layers_clamped,
            max_seq_length=seq_clamped,
            grad_checkpoint=grad_checkpoint,
            beta=beta,
            num_generations=num_generations,
            temperature=temperature,
            max_completion_length=max_completion_length,
        )

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONUTF8"] = "1"
        env["DO_NOT_TRACK"] = "1"
        env["RAPID_MLX_TELEMETRY"] = "0"
        env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

        self._append_runtime_log(
            f"启动 Cosmic 苹果训练任务（{p.upper()} · {ft_type.upper()} · {iters_clamped} 步 · batch={bs_clamped}）-> {self._model_name}"
        )
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.work_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        with self._lock:
            self._proc = proc
        threading.Thread(target=self._pump_train_logs, args=(proc,), name="apple-mlx-ft-logs", daemon=True).start()
        return self.status()

    def _pump_train_logs(self, proc: subprocess.Popen) -> None:
        if not proc.stdout:
            return
        try:
            for line in proc.stdout:
                self._append_runtime_log(line)
                mt = _ITER_TRAIN_RE.search(line)
                mv = _ITER_VAL_RE.search(line)
                mr = _APPLE_REWARD_RE.search(line)
                if mt or mv or mr:
                    with self._lock:
                        it = self._current_iter
                        if mt:
                            it = int(mt.group(1))
                            tl = round(float(mt.group(2)), 4)
                            self._current_iter = max(self._current_iter, it)
                            self._train_loss = tl
                        if mv:
                            it = int(mv.group(1))
                            vl = round(float(mv.group(2)), 4)
                            self._current_iter = max(self._current_iter, it)
                            self._val_loss = vl
                        if mr:
                            self._reward = round(float(mr.group(1)), 4)
                            if it == 0:
                                it = len(self._loss_history) + 1
                                self._current_iter = max(self._current_iter, it)
                        pt = {"iter": it, "train_loss": self._train_loss, "val_loss": self._val_loss, "reward": self._reward}
                        if self._loss_history and self._loss_history[-1]["iter"] == it:
                            self._loss_history[-1].update(pt)
                        else:
                            self._loss_history.append(pt)
        except Exception:
            pass
        finally:
            rc = proc.wait()
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    if self._status == "running":
                        if rc == 0:
                            self._current_iter = self._total_iters
                            self._status = "completed"
                            self._finished_at = time.time()
                            self._append_runtime_log("微调训练已完成！可点击「一键合并权重并导入模型库」立即对话使用。")
                        else:
                            self._status = "error"
                            self._error = f"微调训练退出 (code {rc})，请查看日志（如内存不足可点击「自动防 OOM 配参」重试）。"

    def fuse_model(self, output_name: str = "") -> dict[str, Any]:
        with self._lock:
            if self._fusing:
                raise RuntimeError("正在合并微调权重，请稍候。")
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("训练仍在进行中，请等待完成或先停止。")
            mpath = self._model_path
            apath = self._adapter_path
            base_name = self._model_name or "cosmic-finetuned"
            if not mpath or not apath or not os.path.isdir(apath):
                raise RuntimeError("未找到已完成的微调适配器，请先完成一轮微调训练。")
            self._fusing = True
            self._error = ""

        safe_out = re.sub(r"[^A-Za-z0-9._-]+", "-", (output_name or f"{base_name}-{self._paradigm}").strip()).strip("-") or "cosmic-finetuned-lora"
        dl_root = Path(self._download_dir_getter()) if self._download_dir_getter else (self.base_dir / "models")
        save_dir = dl_root / safe_out
        if save_dir.exists():
            save_dir = dl_root / f"{safe_out}-{time.strftime('%H%M%S')}"

        py = str(self._py_bin())
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["DO_NOT_TRACK"] = "1"
        self._append_runtime_log(f"正在将权重适配器合并导出至本地模型库: {save_dir.name} ...")
        try:
            r = subprocess.run(
                [py, "-m", "mlx_lm", "fuse", "--model", mpath, "--adapter-path", apath, "--save-path", str(save_dir)],
                capture_output=True,
                text=True,
                errors="replace",
                env=env,
                timeout=600,
            )
            if r.returncode != 0:
                raise RuntimeError(_scrub_ft_log((r.stderr or r.stdout)[-300:]))
            try:
                (save_dir / ".cosmic_meta.json").write_text(
                    json.dumps(
                        {"name": save_dir.name, "finetuned": True, "paradigm": self._paradigm, "base_model": base_name},
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass
            with self._lock:
                self._fused_path = str(save_dir)
                self._fusing = False
                self._append_runtime_log(f"合并成功！模型「{save_dir.name}」已自动入库，可立即前往「对话」或「模型库」加载使用。")
            return {"ok": True, "fused_path": str(save_dir), "model_name": save_dir.name, "status": self.status()}
        except Exception as e:
            with self._lock:
                self._fusing = False
                self._error = str(e)
            raise

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
            if self._status == "running":
                self._status = "idle"
            self._error = ""
        if proc and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=8)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._append_runtime_log("Cosmic 苹果模型微调已停止，统一内存已释放。")
        return self.status()
