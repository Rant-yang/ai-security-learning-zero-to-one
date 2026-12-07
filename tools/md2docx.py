"""
把 report.md 转成 Word（.docx）

为什么自己写而不是用 pandoc：这台机器没装 pandoc，装一个只为转一次不划算。
只处理本报告实际用到的语法：标题、表格、图片、代码块、引用块、列表、粗体/斜体/行内代码。

几条针对本报告的具体处理：

- **多行段落/列表项会合并**。md 里为了好读硬换行了，不合并的话每个换行都变成一个段落，
  列表项的续行还会掉到左边距去。
- **跳过开头的"图的占位约定"引用块**。那是给自己看的编辑说明，不该出现在交出去的文档里。
- **图 2/3/5/6/7 的占位块自动换成图**：从占位块里写的路径取 PNG，取不到才保留文字。
- **表格跨页时重复表头**，且不允许单行被页断切开。

运行：
    python tools/md2docx.py
产出：
    report.docx
"""

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

DEFAULT_ROOT = Path(__file__).resolve().parent.parent

BODY_FONT = "宋体"
HEAD_FONT = "黑体"
CODE_FONT = "Consolas"
IMG_WIDTH = Cm(15.0)

# \* 的占位符：先换成它，免得被当成斜体标记，最后再还原
ESCAPED_STAR = ""

# 一行的开头是不是"块级元素"，用来判断哪些行该并入上一段
BLOCK_START = re.compile(r"^(#{1,6}\s|\||```|!\[|>|---\s*$|[-*]\s+|\d+\.\s+)")

CJK = re.compile(r"[一-鿿　-〿＀-￯]")


# ---------------- 字体与页面 ----------------

def set_run_font(run, name, size=None, bold=None, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color


def setup_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)

    for name, size in {"Title": 22, "Heading 1": 16,
                       "Heading 2": 14, "Heading 3": 12}.items():
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.element.rPr.rFonts.set(qn("w:eastAsia"), HEAD_FONT)
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(6)


def add_page_number_footer(doc):
    paragraph = doc.sections[0].footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)
    set_run_font(run, BODY_FONT, 10)


# ---------------- 行内格式 ----------------

INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\*[^*\n]+?\*)")


def add_inline(paragraph, text, base_size=12, bold=False):
    """处理 **粗体**、`行内代码`、*斜体*，其余按普通文字写入。"""
    text = text.replace("\\*", ESCAPED_STAR)
    for piece in INLINE.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**") and len(piece) > 4:
            run = paragraph.add_run(piece[2:-2].replace(ESCAPED_STAR, "*"))
            set_run_font(run, BODY_FONT, base_size, bold=True)
        elif piece.startswith("`") and piece.endswith("`") and len(piece) > 2:
            run = paragraph.add_run(piece[1:-1].replace(ESCAPED_STAR, "*"))
            set_run_font(run, CODE_FONT, base_size - 1)
        elif piece.startswith("*") and piece.endswith("*") and len(piece) > 2:
            run = paragraph.add_run(piece[1:-1].replace(ESCAPED_STAR, "*"))
            set_run_font(run, BODY_FONT, base_size, bold=False)
            run.font.italic = True
        else:
            run = paragraph.add_run(piece.replace(ESCAPED_STAR, "*"))
            set_run_font(run, BODY_FONT, base_size, bold)


# ---------------- 块级元素 ----------------

def _row_props(row, repeat_header=False):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))
    if repeat_header:
        header = OxmlElement("w:tblHeader")
        header.set(qn("w:val"), "true")
        trPr.append(header)


def add_table(doc, rows):
    header = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    body = [[c.strip() for c in line.strip().strip("|").split("|")] for line in rows[2:]]

    table = doc.add_table(rows=len(body) + 1, cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for j, text in enumerate(header):
        cell = table.cell(0, j)
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_inline(paragraph, text, base_size=10, bold=True)
    _row_props(table.rows[0], repeat_header=True)

    for i, cells in enumerate(body, start=1):
        for j in range(len(header)):
            text = cells[j] if j < len(cells) else ""
            cell = table.cell(i, j)
            cell.text = ""
            add_inline(cell.paragraphs[0], text, base_size=10)
        _row_props(table.rows[i])

    doc.add_paragraph()


def add_image(doc, path: Path, caption=None):
    if not path.exists():
        add_inline(doc.add_paragraph(), f"[缺图：{path.name}]", base_size=10)
        return
    doc.add_picture(str(path), width=IMG_WIDTH)
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption:
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(caption)
        set_run_font(run, BODY_FONT, 10)
        run.font.italic = True


def add_code_block(doc, lines):
    for line in lines:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.left_indent = Cm(0.8)
        run = paragraph.add_run(line if line.strip() else " ")
        set_run_font(run, CODE_FONT, 9)
    doc.add_paragraph()


def smart_join(parts):
    """把硬换行拼回一段：中文之间不加空格，西文之间加一个空格。"""
    out = parts[0]
    for part in parts[1:]:
        if out and CJK.match(out[-1]):
            out += part
        else:
            out += " " + part
    return out


def absorb_continuation(lines, i):
    """从 i+1 行起，把不是块级元素开头的非空行并入当前段落。"""
    parts = []
    n = len(lines)
    j = i + 1
    while j < n:
        stripped = lines[j].strip()
        if not stripped or BLOCK_START.match(stripped):
            break
        parts.append(stripped)
        j += 1
    return parts, j


# ---------------- 主流程 ----------------

def convert(src: Path, out: Path, root: Path):
    lines = src.read_text(encoding="utf-8").splitlines()
    doc = Document()
    setup_styles(doc)
    add_page_number_footer(doc)

    i, n = 0, len(lines)
    first_heading = True

    while i < n:
        stripped = lines[i].strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # 标题
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            if level == 1 and first_heading:
                paragraph = doc.add_paragraph(style="Title")
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                set_run_font(paragraph.add_run(text), HEAD_FONT, 22, bold=True)
                first_heading = False
            else:
                heading = doc.add_heading(level=min(level, 3))
                size = {1: 16, 2: 14, 3: 12}[min(level, 3)]
                set_run_font(heading.add_run(text), HEAD_FONT, size, bold=True)
            i += 1
            continue

        # 代码块
        if stripped.startswith("```"):
            block = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1
            add_code_block(doc, block)
            continue

        # 表格（下一行是 |---| 分隔行才算）
        if stripped.startswith("|") and i + 1 < n and \
                set(lines[i + 1].replace("|", "").strip()) <= set("-: "):
            block = []
            while i < n and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            add_table(doc, block)
            continue

        # 图片
        image_match = re.match(r"!\[[^\]]*\]\(([^)]+)\)", stripped)
        if image_match:
            add_image(doc, root / image_match.group(1).strip())
            i += 1
            continue

        # 引用块
        if stripped.startswith(">"):
            block = []
            while i < n and lines[i].strip().startswith(">"):
                block.append(lines[i].strip().lstrip(">").strip())
                i += 1

            # 开头的编辑说明：跳过，不写进正式文档
            if "占位约定" in block[0]:
                continue

            # 占位块：有图片路径就换成图，否则保留文字
            if block[0].startswith("【图"):
                joined = " ".join(block)
                path_match = re.search(r"(results/[\w./-]+\.png)", joined)
                number_match = re.search(r"【图\s*(\d+)", block[0])
                desc = re.sub(r"^【图\s*\d+\s*待插入】\s*", "", block[0]).replace("**", "")
                if path_match:
                    caption = f"图 {number_match.group(1)}　{desc}" if number_match else desc
                    add_image(doc, root / path_match.group(1), caption=caption)
                else:
                    for text in block:
                        paragraph = doc.add_paragraph()
                        paragraph.paragraph_format.left_indent = Cm(0.8)
                        run = paragraph.add_run(text.replace("**", ""))
                        set_run_font(run, BODY_FONT, 10)
                        run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
                continue

            for text in block:
                if text:
                    paragraph = doc.add_paragraph()
                    paragraph.paragraph_format.left_indent = Cm(0.8)
                    add_inline(paragraph, text, base_size=10)
            continue

        # 无序列表
        if re.match(r"^[-*]\s+", stripped):
            head = re.sub(r"^[-*]\s+", "", stripped)
            rest, i = absorb_continuation(lines, i)
            paragraph = doc.add_paragraph(style="List Bullet")
            add_inline(paragraph, smart_join([head] + rest))
            continue

        # 有序列表：手写序号，避免跨章节连续编号
        numbered = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if numbered:
            rest, i = absorb_continuation(lines, i)
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.74)
            set_run_font(paragraph.add_run(f"{numbered.group(1)}. "), BODY_FONT, 12)
            add_inline(paragraph, smart_join([numbered.group(2)] + rest))
            continue

        # 普通段落
        rest, i = absorb_continuation(lines, i)
        add_inline(doc.add_paragraph(), smart_join([stripped] + rest))

    doc.save(out)
    print(f"已生成: {out}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="把 report.md 转成 Word")
    parser.add_argument("--src", default=None, help="markdown 文件路径")
    parser.add_argument("--out", default=None, help="输出 docx 路径")
    args = parser.parse_args()

    src = Path(args.src).resolve() if args.src else DEFAULT_ROOT / "report.md"
    out = Path(args.out).resolve() if args.out else src.with_suffix(".docx")
    convert(src, out, src.parent)
