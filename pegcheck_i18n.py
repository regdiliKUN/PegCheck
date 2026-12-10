# -*- coding: utf-8 -*-
"""界面语言：简体中文 / English / 日本語

用法：源码里的界面文字写成 _T("中文原文")，带参数的写成 _T("间隙 {gap:.3f}mm").format(gap=g)。
中文原文就是查表的键，对照表在 pegcheck_i18n_data.py；查不到时原样显示中文。

语言在本模块第一次导入时就定下来（各模块的常量在导入时就会翻译），顺序：
  1. 环境变量 PEGCHECK_LANG（zh / en / ja）——测试、截图用，也用来传给子进程
  2. 设置文件 %APPDATA%/PegCheck/language.txt（界面里“语言”菜单写的）
  3. 系统界面语言：中文 → zh，日文 → ja，其他 → en
切换语言后要重启软件才生效。

_T 返回的字符串带着中文原文（.zh），程序里需要按文字判断的地方（例如结论里有没有“干涉”）
用 contains() / startswith()，这样换成英文/日文界面判断结果也不变。
"""
import os
import sys

LANGS = [("zh", "简体中文"), ("en", "English"), ("ja", "日本語")]
_CODES = [c for c, _ in LANGS]


def _settings_file():
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    return os.path.join(base, "PegCheck", "language.txt")


def system_lang():
    code = ""
    try:
        if sys.platform == "win32":
            import ctypes
            lid = ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF
            code = {0x04: "zh", 0x11: "ja"}.get(lid, "en")
        else:
            import locale
            loc = (locale.getlocale()[0] or os.environ.get("LANG", "")).lower()
            code = "zh" if loc.startswith("zh") else "ja" if loc.startswith("ja") else "en"
    except Exception:
        code = "zh"
    return code or "zh"


def saved_lang():
    """设置文件里的语言；'' = 跟随系统"""
    try:
        with open(_settings_file(), encoding="utf-8") as f:
            v = f.read().strip()
        return v if v in _CODES else ""
    except Exception:
        return ""


def save_lang(code):
    """code = '' 表示跟随系统。重启后生效。"""
    p = _settings_file()
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(code or "")
        return True
    except Exception:
        return False


def _decide():
    v = os.environ.get("PEGCHECK_LANG", "").strip().lower()
    if v in _CODES:
        return v
    return saved_lang() or system_lang()


LANG = _decide()
os.environ["PEGCHECK_LANG"] = LANG          # 子进程（并行读取 / GPU / 3D 探测）跟主进程一致
_IDX = {"en": 0, "ja": 1}.get(LANG)

try:
    from pegcheck_i18n_data import T as _TABLE
except Exception:                           # 对照表坏了也不影响使用：全部显示中文
    _TABLE = {}


def _zh(x):
    return getattr(x, "zh", x) if isinstance(x, str) else x


class TStr(str):
    """翻译后的字符串，.zh 是中文原文。format / join 之后仍然带着中文原文。"""
    def __new__(cls, text, zh=None):
        o = super().__new__(cls, text)
        o.zh = text if zh is None else zh
        return o

    def __reduce__(self):
        return (TStr, (str(self), self.zh))

    def format(self, *args, **kw):
        out = str.format(self, *args, **kw)
        try:
            zh = str.format(self.zh, *[_zh(a) for a in args], **{k: _zh(v) for k, v in kw.items()})
        except Exception:
            zh = out
        return TStr(out, zh)

    def __add__(self, other):
        if not isinstance(other, str):
            return NotImplemented
        return TStr(str.__add__(self, other), self.zh + str(_zh(other)))

    def __radd__(self, other):
        if not isinstance(other, str):
            return NotImplemented
        return TStr(other + str(self), str(_zh(other)) + self.zh)

    def join(self, items):
        items = list(items)
        return TStr(str.join(self, items), str.join(self.zh, [str(_zh(i)) for i in items]))


def _T(text):
    """查表翻译。text 是中文原文；不在表里的（零件名等）原样返回。"""
    if not isinstance(text, str):
        return text
    if isinstance(text, TStr):
        return text
    if _IDX is None:
        return TStr(text)
    row = _TABLE.get(text)
    if not row:
        return TStr(text)
    tr = row[_IDX]
    return TStr(tr if tr else text, text)


def zh(x):
    """取中文原文（不是 _T 产生的字符串就原样返回）"""
    return _zh(x)


def contains(text, word):
    """text 里有没有 word（按中文原文判断，界面语言不影响结果）"""
    text = text or ""
    return word in str(_zh(text)) or (_IDX is not None and str(_T(word)) in text)


def startswith(text, word):
    text = text or ""
    return str(_zh(text)).startswith(word) or (_IDX is not None and text.startswith(str(_T(word))))


def ui_font_family():
    """界面字体：日文用日文字体（中文字体显示日文汉字字形不对）"""
    if LANG == "ja":
        return '"Yu Gothic UI", "Meiryo UI", "Meiryo", "Segoe UI"'
    if LANG == "en":
        return '"Segoe UI", "Microsoft YaHei UI", "Yu Gothic UI"'
    return '"Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI"'


def html_lang():
    return {"zh": "zh-CN", "en": "en", "ja": "ja"}[LANG]
