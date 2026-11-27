"""Build the editable Word question-and-answer record from Markdown.

The Markdown file is the stable text source. The generated DOCX keeps the
question and answer text verbatim, including Markdown characters, while using
paragraph styles to make headings, code blocks, and tables easier to read.
"""

from __future__ import annotations

import argparse
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

ENTRY_PATTERN = re.compile(r"^## 问答 (\d+)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class QAEntry:
    number: int
    question: str
    answer: str


def parse_qa_log(path: Path) -> list[QAEntry]:
    text = path.read_text(encoding="utf-8")
    matches = list(ENTRY_PATTERN.finditer(text))
    if not matches:
        raise ValueError(f"No question-and-answer entries found in {path}")

    entries: list[QAEntry] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        block = text[match.end() : end]
        question_marker = "### 问题"
        answer_marker = "### 回答"
        question_position = block.find(question_marker)
        answer_position = block.find(answer_marker)
        if question_position < 0 or answer_position < 0:
            raise ValueError(f"Malformed entry {match.group(1)} in {path}")
        question = block[
            question_position + len(question_marker) : answer_position
        ].strip("\n")
        answer = block[answer_position + len(answer_marker) :].strip("\n")
        entries.append(
            QAEntry(
                number=int(match.group(1)),
                question=question,
                answer=answer,
            )
        )
    return entries


def _paragraph(text: str, style: str | None = None) -> str:
    properties = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    if text == "":
        return f"<w:p>{properties}</w:p>"
    return (
        f"<w:p>{properties}<w:r><w:t xml:space=\"preserve\">"
        f"{escape(text)}</w:t></w:r></w:p>"
    )


def _answer_paragraphs(answer: str) -> list[str]:
    paragraphs: list[str] = []
    in_code = False
    for line in answer.splitlines():
        if line.startswith("```"):
            in_code = not in_code
            paragraphs.append(_paragraph(line, "CodeBlock"))
        elif in_code or line.startswith("|"):
            paragraphs.append(_paragraph(line, "CodeBlock"))
        elif line.startswith("### "):
            paragraphs.append(_paragraph(line, "Heading2"))
        elif line.startswith("## "):
            paragraphs.append(_paragraph(line, "Heading1"))
        elif line.startswith("# "):
            paragraphs.append(_paragraph(line, "Heading1"))
        else:
            paragraphs.append(_paragraph(line))
    return paragraphs


def _document_xml(entries: list[QAEntry]) -> str:
    body: list[str] = [
        _paragraph("问题与回答记录", "Title"),
        _paragraph("本记录按问答发生的顺序追加。问题与回答正文保持原样。"),
    ]
    for entry in entries:
        body.append(_paragraph(f"问答 {entry.number}", "Heading1"))
        body.append(_paragraph("问题", "Heading2"))
        body.append(_paragraph(entry.question))
        body.append(_paragraph("回答", "Heading2"))
        body.extend(_answer_paragraphs(entry.answer))

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/'
        'wordprocessingml/2006/main"><w:body>'
        + "".join(body)
        + '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" '
        'w:left="1440" w:header="708" w:footer="708" w:gutter="0"/>'
        "</w:sectPr></w:body></w:document>"
    )


def _styles_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Microsoft YaHei"/>
        <w:sz w:val="22"/>
        <w:szCs w:val="22"/>
      </w:rPr>
    </w:rPrDefault>
    <w:pPrDefault>
      <w:pPr>
        <w:spacing w:after="120" w:line="360" w:lineRule="auto"/>
      </w:pPr>
    </w:pPrDefault>
  </w:docDefaults>
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Title">
    <w:name w:val="Title"/>
    <w:basedOn w:val="Normal"/>
    <w:rPr><w:b/><w:sz w:val="36"/><w:szCs w:val="36"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="240" w:after="120"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="30"/><w:szCs w:val="30"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="180" w:after="80"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="CodeBlock">
    <w:name w:val="Code Block"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>
      <w:spacing w:after="0" w:line="260" w:lineRule="auto"/>
    </w:pPr>
    <w:rPr>
      <w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:eastAsia="SimSun"/>
      <w:sz w:val="19"/>
      <w:szCs w:val="19"/>
    </w:rPr>
  </w:style>
</w:styles>
"""


CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
</Types>
"""

ROOT_RELATIONSHIPS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
</Relationships>
"""

DOCUMENT_RELATIONSHIPS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>
"""

CORE_PROPERTIES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties
  xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
  xmlns:dc="http://purl.org/dc/elements/1.1/"
  xmlns:dcterms="http://purl.org/dc/terms/"
  xmlns:dcmitype="http://purl.org/dc/dcmitype/"
  xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>问题与回答记录</dc:title>
  <dc:subject>Lipophilicity 项目问答记录</dc:subject>
  <dc:creator>Codex</dc:creator>
</cp:coreProperties>
"""


def build_docx(entries: list[QAEntry], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        output_path, mode="w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        archive.writestr("[Content_Types].xml", CONTENT_TYPES)
        archive.writestr("_rels/.rels", ROOT_RELATIONSHIPS)
        archive.writestr("word/document.xml", _document_xml(entries))
        archive.writestr("word/styles.xml", _styles_xml())
        archive.writestr("word/_rels/document.xml.rels", DOCUMENT_RELATIONSHIPS)
        archive.writestr("docProps/core.xml", CORE_PROPERTIES)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=project_root / "records" / "qa_log.md",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "问题与回答记录.docx",
    )
    args = parser.parse_args()
    entries = parse_qa_log(args.source.resolve())
    build_docx(entries, args.output.resolve())
    print(f"Built {args.output.resolve()} with {len(entries)} Q&A entries.")


if __name__ == "__main__":
    main()
