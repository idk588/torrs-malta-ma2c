# -*- coding: utf-8 -*-
"""Builds a chapter .docx on top of LITERATURE REVIEW.docx, so styles, fonts and page match."""
import re
import struct
import zipfile
from xml.sax.saxutils import escape

TEMPLATE = 'LITERATURE REVIEW.docx'
TEXT_W = 9026            # A4 with 2.54 cm margins, in twentieths of a point


def _run(text, b=False, i=False, hl=False, va=None, sz=None):
    pr = ''
    if b:
        pr += '<w:b/>'
    if i:
        pr += '<w:i/>'
    if sz:
        pr += '<w:sz w:val="%d"/><w:szCs w:val="%d"/>' % (sz, sz)
    if hl:
        pr += '<w:highlight w:val="yellow"/>'
    if va:
        pr += '<w:vertAlign w:val="%s"/>' % va
    return '<w:r>%s<w:t xml:space="preserve">%s</w:t></w:r>' % ('<w:rPr>%s</w:rPr>' % pr if pr else '', escape(text))


TOKEN = re.compile(r'(\*\*.+?\*\*|\*[^*]+?\*|\[\[.+?\]\]|~[^~]+?~|\^[^^]+?\^)')


def runs(text, sz=None, b=False):
    """Inline marks: **bold**, *italic*, [[highlight]], ~sub~, ^sup^."""
    out = ''
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith('**') and part.endswith('**'):
            out += _run(part[2:-2], b=True, sz=sz)
        elif part.startswith('[[') and part.endswith(']]'):
            out += _run(part[2:-2], hl=True, sz=sz, b=b)
        elif len(part) > 2 and part[0] == part[-1] == '*':
            out += _run(part[1:-1], i=True, sz=sz, b=b)
        elif len(part) > 2 and part[0] == part[-1] == '~':
            out += _run(part[1:-1], va='subscript', sz=sz, b=b)
        elif len(part) > 2 and part[0] == part[-1] == '^':
            out += _run(part[1:-1], va='superscript', sz=sz, b=b)
        else:
            out += _run(part, sz=sz, b=b)
    return out


# ---- equations (OMML) ------------------------------------------------------------------------
def mr(t, plain=False):
    pr = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ''
    return ('<m:r>%s<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
            '<m:t xml:space="preserve">%s</m:t></m:r>' % (pr, escape(t)))


def msub(a, b):
    return '<m:sSub><m:e>%s</m:e><m:sub>%s</m:sub></m:sSub>' % (a, b)


def msum(sub, body):
    return ('<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/><m:supHide m:val="1"/></m:naryPr>'
            '<m:sub>%s</m:sub><m:sup/><m:e>%s</m:e></m:nary>' % (sub, body))


def macc(body, ch='̃'):
    return '<m:acc><m:accPr><m:chr m:val="%s"/></m:accPr><m:e>%s</m:e></m:acc>' % (ch, body)


class Doc:
    def __init__(self):
        self.body = []
        self.media = []
        self.words = 0

    def _count(self, text):
        self.words += len(re.sub(r'[*~^\[\]]', '', text).split())

    def h1(self, t):
        self.body.append('<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>%s</w:p>' % _run(t))

    def h2(self, t):
        self.body.append('<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr>%s</w:p>' % _run(t))

    def p(self, t):
        self._count(t)
        self.body.append('<w:p><w:pPr><w:jc w:val="both"/></w:pPr>%s</w:p>' % runs(t))

    def eq(self, omml, number):
        self.body.append(
            '<w:p><w:pPr><w:tabs><w:tab w:val="center" w:pos="%d"/><w:tab w:val="right" w:pos="%d"/></w:tabs>'
            '</w:pPr><w:r><w:tab/></w:r><m:oMath>%s</m:oMath><w:r><w:tab/><w:t>(%d)</w:t></w:r></w:p>'
            % (TEXT_W // 2, TEXT_W, omml, number))

    def caption(self, t, keep_next):
        self.body.append(
            '<w:p><w:pPr>%s<w:spacing w:before="%d" w:after="%d"/><w:jc w:val="left"/></w:pPr>%s</w:p>'
            % ('<w:keepNext/>' if keep_next else '', 160 if keep_next else 60, 80 if keep_next else 240,
               runs(t, sz=20)))

    def table(self, caption, widths, rows, align=None, note=None):
        """rows[0] is the header. widths are relative; align is a string such as 'lrrr'."""
        self.caption(caption, True)
        total = sum(widths)
        w = [int(TEXT_W * x / total) for x in widths]
        w[-1] += TEXT_W - sum(w)
        align = align or 'l' * len(w)
        line = lambda side, sz: '<w:%s w:val="single" w:sz="%d" w:space="0" w:color="000000"/>' % (side, sz)
        xml = ('<w:tbl><w:tblPr><w:tblW w:w="%d" w:type="dxa"/><w:tblBorders>%s%s</w:tblBorders>'
               '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="70" w:type="dxa"/>'
               '<w:right w:w="70" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>%s</w:tblGrid>'
               % (TEXT_W, line('top', 8), line('bottom', 8), ''.join('<w:gridCol w:w="%d"/>' % x for x in w)))
        for r, row in enumerate(rows):
            assert len(row) == len(w), (caption, row)
            xml += '<w:tr><w:trPr><w:cantSplit/>%s</w:trPr>' % ('<w:tblHeader/>' if r == 0 else '')
            for c, cell in enumerate(row):
                bottom = '<w:tcBorders>%s</w:tcBorders>' % line('bottom', 4) if r == 0 else ''
                jc = 'right' if align[c] == 'r' else 'center' if align[c] == 'c' else 'left'
                keep = '<w:keepNext/>' if r < len(rows) - 1 or note else ''
                xml += ('<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/>%s<w:vAlign w:val="%s"/></w:tcPr>'
                        '<w:p><w:pPr>%s<w:spacing w:before="30" w:after="30" w:line="240" w:lineRule="auto"/>'
                        '<w:jc w:val="%s"/></w:pPr>%s</w:p></w:tc>'
                        % (w[c], bottom, 'bottom' if r == 0 else 'top', keep, jc, runs(cell or '\u00a0', sz=18, b=(r == 0))))
            xml += '</w:tr>'
        self.body.append(xml + '</w:tbl>')
        self.body.append('<w:p><w:pPr><w:spacing w:before="%d" w:after="%d" w:line="240" w:lineRule="auto"/>'
                         '<w:jc w:val="left"/>%s</w:pPr>%s</w:p>'
                         % ((60, 240, '', runs(note, sz=18)) if note else
                            (0, 120, '<w:rPr><w:sz w:val="12"/></w:rPr>', '')))

    def figure(self, path, caption, alt, width_cm=15.9):
        with open(path, 'rb') as f:
            data = f.read()
        px, py = struct.unpack('>II', data[16:24])
        n = len(self.media) + 1
        self.media.append(('image%d.png' % n, data))
        cx = int(width_cm * 360000)
        cy = int(cx * py / px)
        self.body.append(
            '<w:p><w:pPr><w:keepNext/><w:spacing w:before="160" w:after="60"/><w:jc w:val="center"/></w:pPr><w:r>'
            '<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="%d" cy="%d"/>'
            '<wp:docPr id="%d" name="Figure %d" descr="%s"/><a:graphic xmlns:a="http://schemas.openxmlformats.org/'
            'drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr>'
            '<pic:cNvPr id="%d" name="image%d.png"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill>'
            '<a:blip r:embed="rIdImg%d"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm>'
            '<a:off x="0" y="0"/><a:ext cx="%d" cy="%d"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            '</pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
            % (cx, cy, n, n, escape(alt, {'"': '&quot;'}), n, n, n, cx, cy))
        self.caption(caption, False)

    def save(self, out, title):
        src = zipfile.ZipFile(TEMPLATE)
        doc = src.read('word/document.xml').decode('utf-8')
        head = doc[:doc.index('<w:body>') + 8]
        for pre, uri in (('m', 'http://schemas.openxmlformats.org/officeDocument/2006/math'),
                         ('wp', 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'),
                         ('r', 'http://schemas.openxmlformats.org/officeDocument/2006/relationships')):
            assert 'xmlns:%s="%s"' % (pre, uri) in head, pre
        sect = doc[doc.rindex('<w:sectPr'):]
        new = head + ''.join(self.body) + sect
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
            for name in src.namelist():
                if name.endswith('/'):
                    continue
                data = src.read(name)
                if name == 'word/document.xml':
                    data = new.encode('utf-8')
                elif name == 'word/_rels/document.xml.rels':
                    rel = ''.join('<Relationship Id="rIdImg%d" Type="http://schemas.openxmlformats.org/'
                                  'officeDocument/2006/relationships/image" Target="media/%s"/>' % (i + 1, m[0])
                                  for i, m in enumerate(self.media))
                    data = data.decode('utf-8').replace('</Relationships>', rel + '</Relationships>').encode('utf-8')
                elif name == '[Content_Types].xml' and self.media:
                    s = data.decode('utf-8')
                    if 'Extension="png"' not in s:
                        s = re.sub(r'(<Types[^>]*>)', r'\1<Default Extension="png" ContentType="image/png"/>', s, count=1)
                    data = s.encode('utf-8')
                elif name == 'docProps/core.xml':
                    s = data.decode('utf-8')
                    s = re.sub(r'<dc:title>.*?</dc:title>|<dc:title/>', '<dc:title>%s</dc:title>' % escape(title), s)
                    data = s.encode('utf-8')
                z.writestr(name, data)
            for name, data in self.media:
                z.writestr('word/media/' + name, data)
