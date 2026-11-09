"""Builds REPORT.html: one RTL page, all figures embedded as base64, Hebrew captions (plan, Stage E).
Text lives in report_text.py so that numbers can be checked against the JSON in one place.

    python build_report.py      -> REPORT.html
"""
import base64
import html
from pathlib import Path

import report_text as T

HERE = Path(__file__).resolve().parent
CSS = """
:root{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--rule:#e4e3df;--card:#ffffff;--blue:#2a78d6;--orange:#eb6834;--aqua:#1baf7a}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--rule:#3a3936;--card:#232321}}
:root[data-theme="dark"]{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--rule:#3a3936;--card:#232321}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 system-ui,-apple-system,"Segoe UI",Arial,sans-serif}
main{max-width:1060px;margin:0 auto;padding:28px 16px 64px}
h1{font-size:26px;line-height:1.3;margin:0 0 6px}
h2{font-size:20px;margin:40px 0 10px;padding-top:14px;border-top:1px solid var(--rule)}
h3{font-size:17px;margin:22px 0 6px}
.sub{color:var(--ink2);margin:0 0 20px}
.tldr{background:var(--card);border:1px solid var(--rule);border-inline-start:4px solid var(--blue);border-radius:8px;padding:14px 18px;margin:16px 0 8px}
.tldr li{margin:4px 0}
figure{margin:18px 0 26px}
figure img{width:100%;height:auto;border:1px solid var(--rule);border-radius:6px;background:#fcfcfb}
figcaption{margin-top:8px;color:var(--ink)}
figcaption .what{display:block;color:var(--ink2);font-size:14.5px}
.eq{direction:ltr;text-align:left;unicode-bidi:isolate;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:14px;background:var(--card);
    border:1px solid var(--rule);border-radius:6px;padding:10px 14px;overflow-x:auto;white-space:pre}
table{border-collapse:collapse;width:100%;margin:10px 0;font-size:14.5px}
th,td{border-bottom:1px solid var(--rule);padding:6px 8px;text-align:start;vertical-align:top}
th{color:var(--ink2);font-weight:600}
td.num,th.num{text-align:end;direction:ltr;unicode-bidi:isolate;font-variant-numeric:tabular-nums}
code,.ltr{direction:ltr;unicode-bidi:isolate}
.note{color:var(--ink2);font-size:14px}
.tablewrap{overflow-x:auto}
"""


def img(name):
    p = HERE / name
    return 'data:image/png;base64,' + base64.b64encode(p.read_bytes()).decode()


def table(rows, num_cols=()):
    head, *body = rows
    h = ''.join(f'<th class="{"num" if i in num_cols else ""}">{c}</th>' for i, c in enumerate(head))
    b = ''.join('<tr>' + ''.join(f'<td class="{"num" if i in num_cols else ""}">{c}</td>' for i, c in enumerate(r)) + '</tr>' for r in body)
    return f'<div class="tablewrap"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def main():
    parts = [f'<h1>{T.TITLE}</h1><p class="sub">{T.SUBTITLE}</p>',
             '<div class="tldr"><strong>בקצרה</strong><ul>' + ''.join(f'<li>{x}</li>' for x in T.TLDR) + '</ul></div>']
    for sec in T.SECTIONS:
        parts.append(f'<h2>{sec["h"]}</h2>')
        for blk in sec['body']:
            kind, val = blk
            if kind == 'p':
                parts.append(f'<p>{val}</p>')
            elif kind == 'eq':
                parts.append(f'<div class="eq">{html.escape(val)}</div>')
            elif kind == 'ul':
                parts.append('<ul>' + ''.join(f'<li>{x}</li>' for x in val) + '</ul>')
            elif kind == 'table':
                parts.append(table(val['rows'], val.get('num', ())))
            elif kind == 'fig':
                parts.append(f'<figure><img src="{img(val["file"])}" alt="{html.escape(val["alt"])}">'
                             f'<figcaption><strong>{val["title"]}</strong> <span class="what">{val["what"]}</span>{val["read"]}</figcaption></figure>')
            elif kind == 'note':
                parts.append(f'<p class="note">{val}</p>')
    page = (f'<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{T.HTML_TITLE}</title><style>{CSS}</style></head>'
            f'<body><main>{"".join(parts)}</main></body></html>')
    (HERE / 'REPORT.html').write_text(page, encoding='utf-8')
    print('wrote REPORT.html', round(len(page) / 1e6, 2), 'MB')


if __name__ == '__main__':
    main()
