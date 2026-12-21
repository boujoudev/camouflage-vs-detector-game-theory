"""rapport.md -> .docx with the standard library only (zipfile + XML). Usage: python3 md2docx.py in.md out.docx"""
import re, sys, zipfile
from pathlib import Path
from xml.sax.saxutils import escape
from PIL import Image

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
lines = src.read_text(encoding="utf-8").splitlines()
TEXT_W = 9638                       # A4 width 11906 - 2 x 1134 margins (DXA)
body, media, nums = [], [], []      # nums: (num_id, abstract_id) of each list, so numbered lists restart at 1


def runs(text, base=""):
    """Inline markdown (**bold**, *italic*, `code`) -> <w:r> runs."""
    out = []
    for tok in re.split(r"(\*\*.+?\*\*|`[^`]+`|\*[^*\s][^*]*?\*)", text):
        if not tok:
            continue
        rpr = base
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            out.extend(runs(tok[2:-2], base + "<w:b/>")); continue
        if tok.startswith("`") and tok.endswith("`"):
            tok, rpr = tok[1:-1], base + '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="19"/>'
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            out.extend(runs(tok[1:-1], base + "<w:i/>")); continue
        out.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(tok)}</w:t></w:r>')
    return "".join(out)


def para(text, style=None, extra="", base=""):
    ppr = (f'<w:pStyle w:val="{style}"/>' if style else "") + extra
    return f"<w:p><w:pPr>{ppr}</w:pPr>{runs(text, base)}</w:p>"


def image(path, caption):
    rid, n = f"rIdImg{len(media) + 1}", len(media) + 1
    media.append((rid, path))
    w, h = Image.open(path).size
    cx = min(16.0, w / 96 * 2.54) * 360000          # at most 16 cm wide (EMU)
    cy = cx * h / w
    cx, cy = int(cx), int(cy)
    pic = (f'<w:p><w:pPr><w:jc w:val="center"/><w:keepNext/></w:pPr><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
           f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{n}" name="Figure {n}"/>'
           f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
           f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="{n}" name="fig{n}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
           f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
           f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
           f'</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')
    return pic + para(f"Figure {n} — {caption}", "Caption")


def table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-+:?", c) for c in r)]
    ncol = max(len(r) for r in cells)
    lens = [max(len(re.sub(r"[*`]", "", r[i])) if i < len(r) else 0 for r in cells) for i in range(ncol)]
    lens = [min(max(l, 6), 60) for l in lens]
    widths = [int(TEXT_W * l / sum(lens)) for l in lens]
    widths[-1] += TEXT_W - sum(widths)
    b = '<w:{0} w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
    borders = "".join(b.format(s) for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
    xml = [f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_W}" w:type="dxa"/><w:tblBorders>{borders}</w:tblBorders>'
           f'<w:tblCellMar><w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'
           + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>"]
    for i, r in enumerate(cells):
        head = i == 0
        xml.append("<w:tr>" + ('<w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>' if head else '<w:trPr><w:cantSplit/></w:trPr>'))
        for j in range(ncol):
            shade = '<w:shd w:val="clear" w:color="auto" w:fill="DCE6F2"/>' if head else ""
            xml.append(f'<w:tc><w:tcPr><w:tcW w:w="{widths[j]}" w:type="dxa"/>{shade}</w:tcPr>'
                       + para(r[j] if j < len(r) else "", "TableText", base="<w:b/>" if head else "") + "</w:tc>")
        xml.append("</w:tr>")
    xml.append("</w:tbl>")
    return "".join(xml) + para("", "TableGap")


def new_list(numbered):
    nid = len(nums) + 1
    nums.append((nid, 1 if numbered else 0))
    return nid


# Cover page: the "# title", then every line before the first "##"
i, cover = 0, []
while i < len(lines) and not lines[i].startswith("## "):
    if lines[i].strip():
        cover.append(lines[i].strip())
    i += 1
body.append(para("", extra='<w:spacing w:before="2400"/>'))
for k, l in enumerate(cover):
    if l.startswith("# "):
        body.append(para(l[2:], "Title"))
    else:
        body.append(para(l, "Subtitle"))
body.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

list_id, list_kind, buf = None, None, []


def flush():
    global buf
    if buf:
        body.append(para(" ".join(buf)))
        buf = []


while i < len(lines):
    l = lines[i]
    s = l.strip()
    if s.startswith("```"):
        flush(); list_id = None
        i += 1
        while i < len(lines) and not lines[i].strip().startswith("```"):
            body.append(f'<w:p><w:pPr><w:pStyle w:val="Code"/></w:pPr><w:r><w:t xml:space="preserve">{escape(lines[i])}</w:t></w:r></w:p>')
            i += 1
        body.append(para("", "TableGap"))
    elif s.startswith("|"):
        flush(); list_id = None
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            rows.append(lines[i]); i += 1
        body.append(table(rows)); continue
    elif m := re.match(r"!\[(.*)\]\((.*)\)", s):
        flush(); list_id = None
        body.append(image(src.parent / m.group(2), m.group(1)))
    elif s.startswith("### "):
        flush(); list_id = None
        body.append(para(s[4:], "Heading2"))
    elif s.startswith("## "):
        flush(); list_id = None
        body.append(para(s[3:], "Heading1", '<w:pageBreakBefore w:val="0"/><w:spacing w:before="360"/>' if s[3:] == "Plan du rapport" else ""))
    elif m := re.match(r"(- |\d+\. )(.*)", s):
        flush()
        kind = "num" if m.group(1)[0].isdigit() else "bul"
        if list_id is None or kind != list_kind:
            list_id, list_kind = new_list(kind == "num"), kind
        body.append(para(m.group(2), "ListParagraph", f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{list_id}"/></w:numPr>'))
    elif not s:
        flush(); list_id = None
    elif re.match(r"\[\d+\] ", s):                                 # one reference per paragraph
        flush(); list_id = None
        body.append(para(s, extra='<w:ind w:left="454" w:hanging="454"/><w:jc w:val="left"/>'))
    else:
        list_id = None
        buf.append(s)
    i += 1
flush()

NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"')
sect = ('<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter"/><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" w:header="567" w:footer="567" w:gutter="0"/>'
        '<w:titlePg/></w:sectPr>')
document = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {NS}><w:body>{"".join(body)}{sect}</w:body></w:document>'


def style(sid, name, ppr="", rpr="", based="Normal", kind="paragraph"):
    return (f'<w:style w:type="{kind}" w:styleId="{sid}"><w:name w:val="{name}"/><w:basedOn w:val="{based}"/><w:qFormat/>'
            f'<w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>')


F = '<w:rFonts w:ascii="{0}" w:hAnsi="{0}" w:cs="{0}"/>'
styles = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
          f'<w:docDefaults><w:rPrDefault><w:rPr>{F.format("Calibri")}<w:sz w:val="22"/><w:lang w:val="fr-FR"/></w:rPr></w:rPrDefault>'
          '<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/><w:jc w:val="both"/></w:pPr></w:pPrDefault></w:docDefaults>'
          '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>'
          + style("Title", "Title", '<w:jc w:val="center"/><w:spacing w:after="480"/>', F.format("Calibri Light") + '<w:b/><w:color w:val="1F3864"/><w:sz w:val="48"/>')
          + style("Subtitle", "Subtitle", '<w:jc w:val="center"/><w:spacing w:after="240"/>', '<w:color w:val="404040"/><w:sz w:val="26"/>')
          + style("Heading1", "heading 1", '<w:keepNext/><w:pageBreakBefore/><w:spacing w:before="0" w:after="200"/><w:jc w:val="left"/><w:outlineLvl w:val="0"/>',
                  F.format("Calibri Light") + '<w:b/><w:color w:val="1F3864"/><w:sz w:val="34"/>')
          + style("Heading2", "heading 2", '<w:keepNext/><w:spacing w:before="280" w:after="120"/><w:jc w:val="left"/><w:outlineLvl w:val="1"/>',
                  F.format("Calibri Light") + '<w:b/><w:color w:val="2E74B5"/><w:sz w:val="27"/>')
          + style("ListParagraph", "List Paragraph", '<w:spacing w:after="80"/><w:ind w:left="567" w:hanging="283"/>')
          + style("TableText", "Table Text", '<w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="left"/>', '<w:sz w:val="18"/>')
          + style("TableGap", "Table Gap", '<w:spacing w:after="120"/>', '<w:sz w:val="12"/>')
          + style("Caption", "caption", '<w:jc w:val="center"/><w:spacing w:after="240"/>', '<w:i/><w:color w:val="404040"/><w:sz w:val="19"/>')
          + style("Code", "Code", '<w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="left"/><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>',
                  F.format("Consolas") + '<w:sz w:val="18"/>')
          + style("Footer", "footer", '<w:jc w:val="center"/>', '<w:sz w:val="18"/><w:color w:val="808080"/>')
          + "</w:styles>")

lvl = lambda fmt, text: (f'<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="{fmt}"/><w:lvlText w:val="{text}"/><w:lvlJc w:val="left"/>'
                         '<w:pPr><w:ind w:left="567" w:hanging="283"/></w:pPr></w:lvl>')
numbering = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
             f'<w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="singleLevel"/>{lvl("bullet", "•")}</w:abstractNum>'
             f'<w:abstractNum w:abstractNumId="1"><w:multiLevelType w:val="singleLevel"/>{lvl("decimal", "%1.")}</w:abstractNum>'
             + "".join(f'<w:num w:numId="{n}"><w:abstractNumId w:val="{a}"/>'
                       + ('<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride>' if a else "") + "</w:num>" for n, a in nums)
             + "</w:numbering>")

footer = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
          '<w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr><w:r><w:t xml:space="preserve">Le jeu du camouflage — </w:t></w:r>'
          '<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
          '<w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>')

R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'<Relationship Id="rIdStyles" Type="{R}/styles" Target="styles.xml"/>'
        f'<Relationship Id="rIdNum" Type="{R}/numbering" Target="numbering.xml"/>'
        f'<Relationship Id="rIdFooter" Type="{R}/footer" Target="footer1.xml"/>'
        + "".join(f'<Relationship Id="{rid}" Type="{R}/image" Target="media/{rid}.png"/>' for rid, _ in media)
        + "</Relationships>")
ctypes = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
          '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
          '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
          '<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>'
          '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
          '</Types>')
root_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
             f'<Relationship Id="rId1" Type="{R}/officeDocument" Target="word/document.xml"/></Relationships>')

with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml", ctypes)
    z.writestr("_rels/.rels", root_rels)
    z.writestr("word/document.xml", document)
    z.writestr("word/styles.xml", styles)
    z.writestr("word/numbering.xml", numbering)
    z.writestr("word/footer1.xml", footer)
    z.writestr("word/_rels/document.xml.rels", rels)
    for rid, p in media:
        z.write(p, f"word/media/{rid}.png")
print(f"{dst}: {len(body)} blocks, {len(media)} figures, {len(nums)} lists")
